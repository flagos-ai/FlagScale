"""Exercise serve runner lifecycle state and log-tail cleanup on CPU."""

import subprocess
import threading
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from flagscale.runner import runner_serve
from flagscale.runner.runner_serve import SSHServeRunner


def _config(tmp_path):
    return OmegaConf.create(
        {
            "action": "run",
            "experiment": {
                "exp_dir": str(tmp_path),
                "task": {"type": "serve", "backend": "vllm"},
                "runner": {
                    "type": "ssh",
                    "ssh_port": 2222,
                    "master_addr": "127.0.0.1",
                    "master_port": 29711,
                    "nproc_per_node": 4,
                    "deploy": {"use_fs_serve": True, "port": 8111},
                },
                "envs": {"OMP_NUM_THREADS": "2"},
                "cmds": {"before_start": "export READY=1", "after_stop": "echo done"},
            },
            "serve": [
                {
                    "serve_id": "chat",
                    "engine": "vllm",
                    "engine_args": {"model": "/models/base", "port": 8000},
                }
            ],
        }
    )


def test_run_sets_serving_host_and_stops_log_tail_after_launch(tmp_path, monkeypatch):
    cfg = _config(tmp_path)
    tail_stop = threading.Event()
    tail_paths = []
    launch_commands = []

    def start_tail(path):
        tail_paths.append(path)
        return None, tail_stop

    def launch(command, dryrun=False):
        launch_commands.append((command, dryrun))

    monkeypatch.setattr(runner_serve, "start_tail_log", start_tail)
    monkeypatch.setattr(runner_serve, "run_local_command", launch)

    server = SSHServeRunner(cfg)
    server.run(background=True)

    assert server.host == "127.0.0.1"
    assert tail_stop.is_set()
    assert tail_paths == [str(tmp_path / "serve_logs/host_0_localhost.output")]
    assert len(launch_commands) == 1 and launch_commands[0][1] is False
    script_path = Path(launch_commands[0][0].removeprefix("bash "))
    script = script_path.read_text()
    assert "export READY=1" in script
    assert "python flagscale/serve/run_fs_serve_vllm.py" in script
    assert "--log-dir=" + str(tmp_path / "serve_logs") in script


def test_run_propagates_launch_failure_and_stops_log_tail(tmp_path, monkeypatch):
    tail_stop = threading.Event()

    monkeypatch.setattr(
        runner_serve,
        "start_tail_log",
        lambda _path: (None, tail_stop),
    )

    def fail_to_launch(command, dryrun=False):
        raise subprocess.CalledProcessError(127, command)

    monkeypatch.setattr(runner_serve, "run_local_command", fail_to_launch)
    server = SSHServeRunner(_config(tmp_path))

    with pytest.raises(subprocess.CalledProcessError):
        server.run(background=True)

    assert tail_stop.is_set()
    assert server.host is None
