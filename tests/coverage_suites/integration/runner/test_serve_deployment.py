# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Exercise serving dry-runs. Parse generated shell; never execute start/stop commands."""

import json
import os
import re
import shlex
import socket
import subprocess
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from flagscale.runner import runner_serve
from flagscale.runner.backend.backend_native_serve import NativeServeBackend
from flagscale.runner.backend.backend_sglang import SglangBackend
from flagscale.runner.backend.backend_vllm import VllmBackend
from flagscale.runner.runner_serve import CloudServeRunner, SSHServeRunner


def _config(tmp_path, engine="vllm", hosts=None, **runner):
    if hosts:
        hostfile = tmp_path / "hosts"
        hostfile.write_text(hosts)
        runner["hostfile"] = str(hostfile)
    return OmegaConf.create(
        {
            "action": "dryrun",
            "experiment": {
                "exp_dir": str(tmp_path),
                "task": {"type": "serve", "backend": engine},
                "runner": {
                    "type": "ssh",
                    "ssh_port": 2222,
                    "deploy": {"use_fs_serve": True, "port": 8111},
                    **runner,
                },
                "envs": {"OMP_NUM_THREADS": "2"},
                "cmds": {"before_start": "export READY=1", "after_stop": "echo done"},
            },
            "serve": [
                {
                    "serve_id": "chat",
                    "engine": engine,
                    "engine_args": {"model": "/models/base", "port": 8000},
                }
            ],
        }
    )


def _read_script(path):
    path = Path(path)
    assert path.stat().st_mode & 0o111
    subprocess.run(["bash", "-n", str(path)], check=True, timeout=5)
    return path.read_text()


def _render(backend, background=True):
    config = backend.config
    if isinstance(backend, (SSHServeRunner, CloudServeRunner)):
        backend.run(background=background, dryrun=True)
        scripts = Path(config.logging.scripts_dir)
        (path,) = scripts.rglob("*_run.sh")
    else:
        cmd = shlex.join(["python", backend.user_script, *backend.user_args])
        path = backend.generate_run_script(config, "localhost", 0, cmd, background=background)
    return _read_script(path)


@pytest.mark.parametrize(
    "backend", [VllmBackend, NativeServeBackend, SglangBackend, SSHServeRunner]
)
@pytest.mark.parametrize("background", [True, False])
def test_cli_overrides_reach_config_and_log_sinks(tmp_path, backend, background):
    args = {"port": 8222, "model_path": "/models/new", "engine_args": '{"dtype":"bfloat16"}'}
    cfg = _config(
        tmp_path,
        "sglang" if backend is SglangBackend else "vllm",
        no_shared_fs=background,
        cli_args=args,
        device_type="gpu",
        nproc_per_node=2,
    )
    server = backend(cfg)
    log = tmp_path / "serve_logs"
    saved = log / "scripts/serve.yaml"
    assert server.user_args == [f"--config-path={saved}"]
    request = OmegaConf.load(saved)
    assert request.experiment.runner.deploy.port == 8222
    assert request.serve[0].engine_args == {
        "port": 8222,
        "model": "/models/new",
        "dtype": "bfloat16",
    }
    assert "logging" not in request
    run = _render(server, background)
    assert f"python {server.user_script} --config-path={saved}" in run
    assert f"--log-dir={log}" in run
    if background:
        assert f">> {log}/host.output" in run
        assert f"$! > {log}/pids/host_0_localhost.pid" in run
    else:
        assert f"tee -a {log}/host_0_localhost.output" in run and "nohup" not in run
    if backend is SSHServeRunner:
        query = _read_script(server._generate_query_script("localhost", 0))
        assert f"{log}/pids/host_0_localhost.pid" in query
        stop = runner_serve._generate_stop_script(cfg, "localhost", 0)
    else:
        stop = server.generate_stop_script(cfg, "localhost", 0)
    assert "echo done" in _read_script(stop)


@pytest.mark.parametrize("backend", [VllmBackend, NativeServeBackend, SSHServeRunner])
@pytest.mark.parametrize("docker", [None, "serving"])
def test_cluster_workers_join_head_with_node_specific_resources(tmp_path, backend, docker):
    cfg = _config(tmp_path, hosts="head slots=2 type=gpu\nworker slots=6 type=cpu\n", docker=docker)
    cfg.experiment.envs.nodes_envs = {"head": {"SITE": "east"}, "worker": {"SITE": "west"}}
    server = backend(cfg)
    script = _render(server)
    (master,) = [s for s in script.splitlines() if "start --head" in s]
    (worker,) = [s for s in script.splitlines() if "start --address" in s]
    port = re.search(r"--port=(\d+)", master).group(1)
    assert "--num-gpus=2" in master and "SITE=east" in master
    assert f"--address=head:{port} --num-cpus=6" in worker and "SITE=west" in worker
    assert "ssh -n -p 2222 worker" in worker and "SITE=east" not in worker
    assert ("docker exec serving" in worker) is bool(docker)
    if backend is SSHServeRunner:
        path = runner_serve._generate_stop_script(cfg, "localhost", 0)
    else:
        path = server.generate_stop_script(cfg, "localhost", 0)
    stop = _read_script(path)
    assert "ssh -n -p 2222 worker" in stop and "${ray_path} stop" in stop


@pytest.mark.parametrize("backend", [SglangBackend, SSHServeRunner])
def test_sglang_uses_correct_rendezvous_and_rank_for_each_worker(tmp_path, backend):
    cfg = _config(
        tmp_path,
        "sglang",
        "head slots=2\nw1 slots=2\nw2 slots=2\n",
        nnodes=3,
        master_addr="head",
        master_port=29020,
    )
    cfg.serve[0].engine_args_specific = {"sglang": {"chunked_prefill_size": 2048}}
    cfg.experiment.envs.nodes_envs = {"w1": {"SITE": "a"}, "w2": {"SITE": "b"}}
    commands = [
        line for line in _render(backend(cfg)).splitlines() if "-m sglang.launch_server" in line
    ]
    assert len(commands) == 2
    for rank, (cmd, site) in enumerate(zip(commands, "ab"), start=1):
        assert f"ssh -n -p 2222 w{rank}" in cmd and f"SITE={site}" in cmd
        assert f"--node-rank {rank} --nnodes 3 --dist-init-addr head:29020" in cmd
        assert "--chunked-prefill-size 2048" in cmd


@pytest.mark.parametrize("backend", [VllmBackend, CloudServeRunner])
def test_cloud_leader_starts_with_scheduler_slots(tmp_path, backend):
    cfg = _config(
        tmp_path,
        hosts="# scheduler hosts\nhead\n\nworker\n",
        type="cloud",
        master_addr=socket.gethostname(),
        master_port=29733,
    )
    server = backend(cfg)
    slots = int(os.environ.get("AIRS_ACCELERATOR_NUM", "1"))
    assert list(server.resources) == ["head", "worker"]
    assert server.resources["worker"]["slots"] == slots
    script = _render(server)
    assert f"start --head --port=29733 --num-gpus={slots}" in script
    assert "python flagscale/serve/run_fs_serve_vllm.py" in script
    assert "ssh -n" not in script


@pytest.mark.parametrize("backend", [VllmBackend, SSHServeRunner])
def test_disaggregated_prefill_and_decode_own_distinct_cards_and_ports(tmp_path, backend):
    cfg = _config(tmp_path, hosts="head slots=4\n")
    cfg.experiment.runner.deploy.prefill_decode_disaggregation = True
    cfg.experiment.runner.deploy.decode_gpu_memory_utilization = 0.65
    cfg.experiment.envs.VLLM_USE_V1 = "0"
    cfg.serve[0].engine_args.tensor_parallel_size = 2
    server = backend(cfg)
    script = _render(server)
    assert "python flagscale/serve/run_disagg_xpyd_router.py" in script
    ports = set()
    for stage, role, devices in [("p", "kv_producer", "0,1"), ("d", "kv_consumer", "2,3")]:
        (assignment,) = [s for s in script.splitlines() if s.startswith(f"{stage}_0_cmd=")]
        # The shell first assigns a quoted string, then runs that string via bash -c.
        argv = shlex.split(shlex.split(assignment)[0].split("=", 1)[1])
        assert f"CUDA_VISIBLE_DEVICES={devices}" in argv
        assert argv[argv.index("serve") + 1] == "/models/base"
        assert argv[argv.index("--tensor-parallel-size") + 1] == "2"
        kv = json.loads(argv[argv.index("--kv-transfer-config") + 1])
        assert kv["kv_role"] == role
        http = argv[argv.index("--port") + 1]
        assert kv["kv_connector_extra_config"] == {
            "http_port": http,
            "proxy_ip": "head",
            "proxy_port": str(cfg.experiment.runner.deploy.pd_proxy_port),
        }
        if stage == "d":
            assert argv[argv.index("--gpu-memory-utilization") + 1] == "0.65"
        ports.update([http, kv["kv_port"]])
    assert len(ports) == 4


@pytest.mark.parametrize("backend", [VllmBackend, SSHServeRunner])
def test_remote_instances_use_local_indices_and_require_enough_cards(tmp_path, backend):
    cfg = _config(tmp_path, hosts="head slots=1\nworker slots=4\n", docker="engine")
    deploy = cfg.experiment.runner.deploy
    deploy.update(
        prefill_decode_disaggregation=True, prefill_address="worker", decode_address="worker"
    )
    cfg.serve[0].engine_args.pipeline_parallel_size = 2
    server = backend(cfg)
    script = _render(server)
    workers = [s for s in script.splitlines() if "--kv-transfer-config" in s]
    assert len(workers) == 2
    for command, name, cards in zip(workers, ("prefill", "decode"), ("0,1", "2,3")):
        assert "-p 2222 worker" in command and "docker exec engine" in command
        assert f"CUDA_VISIBLE_DEVICES={cards}" in command and f"/{name}_0.log" in command
    deploy.decode_address = "head"
    with pytest.raises(ValueError, match="Insufficient resources"):
        _render(server)


@pytest.mark.parametrize("backend", [SglangBackend, SSHServeRunner])
def test_sglang_rejects_missing_worker_rendezvous(tmp_path, backend):
    cfg = _config(tmp_path, "sglang", "head slots=1\nworker slots=1\n", nnodes=2)
    with pytest.raises(ValueError, match="master_addr, master_port"):
        _render(backend(cfg))


@pytest.mark.parametrize(
    "backend", [VllmBackend, NativeServeBackend, SglangBackend, SSHServeRunner]
)
def test_local_device_requires_explicit_worker_count(tmp_path, backend):
    cfg = _config(tmp_path, "sglang" if backend is SglangBackend else "vllm", device_type="ppu")
    with pytest.raises(ValueError, match="nproc_per_node must be specified"):
        _render(backend(cfg))


def test_automatic_parallel_size_fits_budget_unless_explicit(tmp_path):
    cfg = _config(tmp_path, nnodes=3, nproc_per_node=6)
    cfg.serve[0].profile = {"num_requests": 30}
    defaults = runner_serve._update_auto_engine_args(cfg, new_engine_args={})
    assert defaults.tensor_parallel_size == 4 and defaults.pipeline_parallel_size == 2
    explicit = {"tensor_parallel_size": "2", "pipeline_parallel_size": "1"}
    runner_serve._update_auto_engine_args(cfg, new_engine_args=explicit)
    selected = runner_serve._get_engine_args(cfg)
    assert selected.tensor_parallel_size == 2 and selected.pipeline_parallel_size == 1
    assert selected.model == "/models/base"
    assert runner_serve._get_profile_args(cfg) == {"num_requests": 30}
    cfg.experiment.runner.nnodes = 0
    with pytest.raises(ValueError, match="positive integer"):
        runner_serve._update_auto_engine_args(cfg, new_engine_args={})
