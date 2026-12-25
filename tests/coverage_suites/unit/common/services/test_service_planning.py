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

"""Inspect the launch artifacts of real service runners without running shell scripts."""

import json
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from flagscale.runner import runner_serve
from flagscale.runner.backend import backend_native_serve, backend_vllm
from flagscale.runner.launcher import launcher_ssh
from flagscale.runner.runner_base import Runner
from flagscale.runner.runner_serve import SSHServeRunner


@pytest.fixture
def config(tmp_path, monkeypatch):
    # Both SSH launchers look up a default port even with master_port set.
    monkeypatch.setattr(launcher_ssh, "get_free_port", lambda: 6300)
    for module in (runner_serve, backend_native_serve, backend_vllm):
        ports = iter(range(6400, 6450))
        monkeypatch.setattr(module, "get_free_port", ports.__next__)
    return OmegaConf.create(
        {
            "action": "dryrun",
            "experiment": {
                "exp_dir": str(tmp_path),
                "task": {"type": "serve"},
                "runner": {
                    "type": "ssh",
                    "deploy": {"use_fs_serve": True, "port": 8010},
                    "ssh_port": 2222,
                },
                "envs": {"OMP_NUM_THREADS": "2"},
                "cmds": {"before_start": "source env.sh", "after_stop": "echo finished"},
            },
            "serve": [
                {
                    "serve_id": "chat",
                    "engine": "vllm",
                    "engine_args": {"model": "org/model", "port": 8001, "max_model_len": 4096},
                }
            ],
        }
    )


def _hosts(config, contents):
    hostfile = Path(config.experiment.exp_dir) / "hosts"
    hostfile.write_text(contents)
    config.experiment.runner.hostfile = str(hostfile)


def _scripts(runner, background=True):
    runner.run(background=background, dryrun=True)
    config = runner.config
    if isinstance(runner, SSHServeRunner):
        stop = runner_serve._generate_stop_script(config, "localhost", 0)
    else:
        stop = runner.backend.generate_stop_script(config, "localhost", 0)
    run = Path(config.logging.scripts_dir) / "host_0_localhost_run.sh"
    return run.read_text(), Path(stop).read_text()


@pytest.mark.parametrize(
    ("engine", "entrypoint"),
    [
        ("llama_cpp", "run_inference_engine.py"),
        ("sglang", "run_inference_engine.py"),
        ("vllm", "run_inference_engine.py"),
        ("native", "run_serve.py"),
    ],
)
def test_serve_cli_overrides_reach_worker_yaml_and_launch_command(
    config, tmp_path, engine, entrypoint
):
    config.serve[0].engine = engine if engine != "native" else "vllm"
    if engine == "native":
        config.experiment.task.backend = "native"
        config.experiment.runner.deploy.enable_composition = True
    else:
        config.experiment.runner.deploy.use_fs_serve = False
    config.experiment.runner.cli_args = {
        "port": 8123,
        "model_path": "${experiment.exp_dir}/replacement",
        "engine_args": '{"max_model_len": 8192, "seed": 19}',
    }
    config.logging = {"level": "warning"}
    runner = Runner(config)
    run, stop = _scripts(runner, background=False)
    logs = tmp_path / "serve_logs"
    saved = logs / "scripts/serve.yaml"
    worker = OmegaConf.load(saved)
    assert worker.serve[0].engine_args == {
        "model": str(tmp_path / "replacement"),
        "port": 8123,
        "max_model_len": 8192,
        "seed": 19,
    }
    assert worker.experiment.runner.deploy.port == 8123
    assert worker.logging == {"level": "warning"}
    assert "${experiment.exp_dir}" not in saved.read_text()
    assert f"python flagscale/serve/{entrypoint} --config-path={saved} --log-dir={logs}" in run
    assert f"tee -a {logs}/host_0_localhost.output" in run
    assert ("start --head" in run) == (engine == "native")
    assert stop.rstrip().endswith("echo finished")
    if engine == "llama_cpp":
        assert f"pid=$(cat {logs}/pids/host_0_localhost.pid)" in stop
        assert "llama-server" in stop


@pytest.mark.parametrize(
    "runner_cls,backend", [(Runner, "vllm"), (Runner, "native"), (SSHServeRunner, "vllm")]
)
def test_ray_hostfile_preserves_order_slots_and_per_host_environment(config, runner_cls, backend):
    config.experiment.task.backend = backend
    config.experiment.runner.update(docker="serve", no_shared_fs=True)
    config.experiment.envs.nodes_envs = {
        "z-head": {"OMP_NUM_THREADS": "6"},
        "a-worker": {"CUDA_VISIBLE_DEVICES": "2,3"},
    }
    _hosts(config, "z-head slots=12 type=cpu\na-worker slots=2 type=gpu\n")
    run, stop = _scripts(runner_cls(config))
    head = next(line for line in run.splitlines() if "start --head" in line)
    worker = next(line for line in run.splitlines() if "start --address" in line)
    ray_port = head.split("--port=")[1].split()[0]
    assert "export OMP_NUM_THREADS=6" in head and "--num-cpus=12" in head
    assert run.index(head) < run.index(worker) < run.index('cmd="')
    assert "ssh -n -p 2222 a-worker" in worker and "docker exec serve" in worker
    assert "export CUDA_VISIBLE_DEVICES=2,3" in worker
    assert f"start --address=z-head:{ray_port} --num-gpus=2" in worker
    assert "nodes_envs=" not in run
    assert f">> {config.logging.log_dir}/host.output" in run
    assert f"echo $! > {config.logging.pids_dir}/host_0_localhost.pid" in run
    assert "ssh -n -p 2222 a-worker" in stop and "docker exec serve" in stop
    assert stop.index("ray_path} stop") < stop.index("echo finished")


@pytest.mark.parametrize("runner_cls", [Runner, SSHServeRunner])
def test_sglang_worker_maps_options_without_overriding_local_model(config, runner_cls):
    config.serve[0].engine = "sglang"
    config.serve[0].engine_args_specific = {
        "sglang": {"dist-init-addr": "obsolete:7000", "disable_cuda_graph": True}
    }
    config.experiment.runner.update(nnodes=2, master_addr="head", master_port=29503)
    config.experiment.node_args = {"worker": {"engine_args": {"model": "/cache/local"}}}
    config.experiment.envs.nodes_envs = {"worker": {"CUDA_VISIBLE_DEVICES": "3"}}
    _hosts(config, "head slots=1\nworker slots=1\n")
    runner = runner_cls(config)
    run, stop = _scripts(runner)
    line = next(line for line in run.splitlines() if "python -m sglang.launch_server" in line)
    assert "ssh -n -p 2222 worker" in line and "export CUDA_VISIBLE_DEVICES=3" in line
    assert "--context-length 4096" in line and "--model-path /cache/local" in line
    assert "--disable-cuda-graph" in line
    assert "--node-rank 1 --nnodes 2" in line
    assert line.count("--dist-init-addr") == 1 and "--dist-init-addr head:29503" in line
    assert config.serve[0].engine_args.model == "org/model"
    assert "ssh -n -p 2222 worker" in stop
    if runner_cls is Runner:
        assert "sglang.launch_server" in stop


@pytest.mark.parametrize("runner_cls", [Runner, SSHServeRunner])
@pytest.mark.parametrize("v1", [True, False])
def test_disaggregated_workers_use_distinct_ports_and_per_host_card_ranges(
    config, runner_cls, v1, monkeypatch
):
    monkeypatch.setenv("VLLM_USE_V1", "1" if v1 else "0")
    config.experiment.runner.deploy.update(
        prefill_decode_disaggregation=True,
        prefill_num=1,
        decode_num=2,
        decode_gpu_memory_utilization=0.65,
    )
    config.serve[0].engine_args.tensor_parallel_size = 2
    _hosts(config, "head slots=4\nworker slots=2\n")
    run, stop = _scripts(runner_cls(config))
    assert "python flagscale/serve/run_disagg_xpyd_router.py" in run
    instances = [
        line.replace('\\"', '"') for line in run.splitlines() if "--kv-transfer-config" in line
    ]
    assert len(instances) == 3
    proxy = config.experiment.runner.deploy.pd_proxy_port
    ports = {proxy}
    for i, line in enumerate(instances):
        assert "vllm serve org/model" in line and "--tensor-parallel-size 2" in line
        assert "CUDA_VISIBLE_DEVICES=" + ("2,3" if i == 1 else "0,1") in line
        kv, _ = json.JSONDecoder().raw_decode(line[line.index("{") :])
        assert kv["kv_role"] == ("kv_producer" if i == 0 else "kv_consumer")
        assert kv["kv_connector"] == ("P2pNcclConnector" if v1 else "P2pConnector")
        extra = kv["kv_connector_extra_config"]
        assert extra["proxy_ip"] == "head" and int(extra["proxy_port"]) == proxy
        assert f"--port {extra['http_port']} " in line
        ports.update([int(extra["http_port"]), int(kv["kv_port"])])
        if i:
            assert "--gpu-memory-utilization 0.65" in line
    assert len(ports) == 7
    assert "ssh -f -n -p 2222 worker" in instances[2] and "decode_1.log" in instances[2]
    assert "run_disagg_xpyd_router" in stop and "ssh -n -p 2222 worker" in stop


@pytest.mark.parametrize("engine", ["sglang", "vllm", "native"])
def test_missing_local_device_count_rejected_before_launch(config, engine):
    config.experiment.task.backend = engine
    config.experiment.runner.device_type = "gpu"
    with pytest.raises(ValueError, match="nproc_per_node must be specified"):
        Runner(config).run(dryrun=True)
