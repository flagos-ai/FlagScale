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

"""Cloud node roles, service status and local compression launch artifacts."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf

from flagscale.runner import runner_serve
from flagscale.runner.backend import backend_vllm
from flagscale.runner.launcher import launcher_cloud, launcher_ssh
from flagscale.runner.runner_base import Runner
from flagscale.runner.runner_serve import CloudServeRunner, SSHServeRunner


@pytest.fixture
def cloud(tmp_path, monkeypatch):
    monkeypatch.setenv("AIRS_ACCELERATOR_NUM", "6")
    for module in (runner_serve, launcher_cloud):
        monkeypatch.setattr(module, "get_free_port", lambda: 6381)
    return OmegaConf.create(
        {
            "action": "dryrun",
            "experiment": {
                "exp_dir": str(tmp_path),
                "task": {"type": "serve"},
                "runner": {
                    "type": "cloud",
                    "master_addr": "192.0.2.1",
                    "master_port": 6380,
                    "nnodes": 3,
                    "nproc_per_node": 6,
                    "deploy": {"use_fs_serve": True},
                },
                "cmds": {"before_start": "source env.sh", "after_stop": "echo stopped"},
                "envs": {"CUDA_VISIBLE_DEVICES": "0,1,2,3,4,5"},
            },
            "serve": [
                {
                    "serve_id": "chat",
                    "engine": "vllm",
                    "engine_args": {"model": "org/chat", "port": 8001},
                }
            ],
        }
    )


@pytest.mark.parametrize(
    "runner_cls,module", [(Runner, backend_vllm), (CloudServeRunner, runner_serve)]
)
@pytest.mark.parametrize("role", ["head", "worker", "disconnected"])
def test_cloud_workers_join_existing_cluster_and_only_head_starts_service(
    cloud, runner_cls, module, role, monkeypatch
):
    ip = "192.0.2.1" if role == "head" else "192.0.2.2"
    monkeypatch.setattr(module, "get_addr", lambda: ip)
    monkeypatch.setattr(module, "get_ip_addr", lambda: ip)
    wait = Mock(return_value=role != "disconnected")
    monkeypatch.setattr(module, "wait_for_ray_master", wait)
    runner = runner_cls(cloud)
    if role == "disconnected":
        with pytest.raises(ValueError, match="can not connect to master"):
            runner.run(dryrun=True)
        wait.assert_called_once_with("192.0.2.1", 6380)
        return

    runner.run(dryrun=True)
    scripts = Path(cloud.logging.scripts_dir)
    run = (scripts / ip / "host_0_localhost_run.sh").read_text()
    if role == "head":
        wait.assert_not_called()
        assert "start --head --port=6380 --num-gpus=6" in run
        assert (
            f"python flagscale/serve/run_fs_serve_vllm.py --config-path={scripts}/serve.yaml" in run
        )
        assert f"echo $! > {cloud.logging.pids_dir}/host_0_localhost.pid" in run
    else:
        wait.assert_called_once_with("192.0.2.1", 6380)
        assert "start --address=192.0.2.1:6380 --num-gpus=6" in run
        assert "start --head" not in run and "python " not in run


@pytest.mark.parametrize("backend", [backend_vllm.VllmBackend, CloudServeRunner])
def test_cloud_hostfile_uses_scheduler_slots_and_preserves_rank_order(cloud, tmp_path, backend):
    hosts = tmp_path / "hosts"
    hosts.write_text("# scheduler allocation\nz-head\n\na-worker\nb-worker\n")
    cloud.experiment.runner.hostfile = str(hosts)
    cloud.experiment.runner.deploy.use_fs_serve = False
    plan = backend(cloud)
    assert plan.user_script.endswith("/run_inference_engine.py")
    saved = OmegaConf.load(tmp_path / "serve_logs/scripts/serve.yaml")
    assert "logging" not in saved
    assert saved.nodes == [
        [name, {"slots": 6, "type": "gpu"}] for name in ("z-head", "a-worker", "b-worker")
    ]
    hosts.write_text("# empty\n")
    with pytest.raises(ValueError, match="Hostfile is empty"):
        backend(cloud)


def test_cloud_automatic_parallelism_rounds_down_and_respects_cli_sizes(cloud):
    CloudServeRunner(cloud)
    args = cloud.serve[0].engine_args
    assert (args.tensor_parallel_size, args.pipeline_parallel_size) == (4, 2)
    OmegaConf.set_struct(cloud, False)
    cloud.experiment.runner.cli_args = {
        "engine_args": '{"tensor_parallel_size": "2", "pipeline_parallel_size": "1"}'
    }
    CloudServeRunner(cloud)
    saved = OmegaConf.load(Path(cloud.logging.scripts_dir) / "serve.yaml")
    args = saved.serve[0].engine_args
    assert (args.tensor_parallel_size, args.pipeline_parallel_size) == (2, 1)
    assert args.model == "org/chat" and args.port == 8001


@pytest.mark.parametrize("launcher", ["cloud", "ssh"])
@pytest.mark.parametrize(
    "process_state, expected",
    [("S\n", "RUNNING"), ("Z\n", "COMPLETED_OR_IDLE"), ("", "COMPLETED_OR_IDLE")],
)
def test_status_query_reads_node_pid_and_distinguishes_zombies(
    cloud, monkeypatch, launcher, process_state, expected
):
    cloud.experiment.runner.type = launcher
    if launcher == "cloud":
        module = launcher_cloud
        query = Runner(cloud).query
    else:
        module = runner_serve
        query = SSHServeRunner(cloud)._query_status
    run = Mock(return_value=SimpleNamespace(stdout=process_state))
    monkeypatch.setattr(module, "run_local_command", run)
    assert query().name == expected
    script = Path(cloud.logging.scripts_dir) / "host_0_localhost_query.sh"
    run.assert_called_once_with(f"bash {script}", query=True)
    assert f"pid=$(cat {cloud.logging.pids_dir}/host_0_localhost.pid)" in script.read_text()


@pytest.mark.parametrize("background", [True, False])
def test_compression_uses_saved_hydra_config_and_tracks_output_directories(
    tmp_path, monkeypatch, background
):
    monkeypatch.setattr(launcher_ssh, "get_free_port", lambda: 6381)
    runtime = OmegaConf.create(
        {"runtime": {"output_dir": str(tmp_path)}, "output_subdir": ".hydra"}
    )
    monkeypatch.setattr(HydraConfig, "get", lambda: runtime)
    config = OmegaConf.create(
        {
            "action": "dryrun",
            "experiment": {
                "exp_dir": str(tmp_path),
                "task": {"type": "compress", "entrypoint": "compress.py"},
                "runner": {"type": "ssh", "no_shared_fs": background},
                "cmds": {"before_start": "source env.sh", "after_stop": "echo stopped"},
                "envs": {"CUDA_VISIBLE_DEVICES": "3"},
            },
            "compress": {
                "system": {
                    "save_dir": "${experiment.exp_dir}/quantized",
                    "logging": {"tensorboard_dir": "${experiment.exp_dir}/metrics"},
                }
            },
        }
    )
    saved = tmp_path / ".hydra/config.yaml"
    saved.parent.mkdir()
    OmegaConf.save(config, saved)
    runner = Runner(config)
    runner.run(dryrun=True, background=background)
    logs = tmp_path / "compress_logs"
    run = (logs / "scripts/host_0_localhost_run.sh").read_text()
    assert f"CUDA_VISIBLE_DEVICES=3 python compress.py --config-path={saved}" in run
    for directory in ("quantized", "metrics", "wandb", "compress_logs/pids"):
        assert run.index(f"mkdir -p {tmp_path / directory}") < run.index('cmd="')
    if background:
        assert f">> {logs}/host.output" in run
        assert f"echo $! > {logs}/pids/host_0_localhost.pid" in run
    else:
        assert "set -o pipefail" in run and f"tee -a {logs}/host_0_localhost.output" in run
    stop = Path(runner.backend.generate_stop_script(config, "localhost", 0)).read_text()
    assert f"pid=$(cat {logs}/pids/host_0_localhost.pid)" in stop
    assert stop.index("pkill -P $pid") < stop.index("echo stopped")
