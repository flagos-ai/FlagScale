# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.
"""Exercise the Linux query scripts against short-lived processes owned by this test."""

import subprocess
import sys
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from flagscale.runner.runner_base import Runner
from flagscale.runner.runner_train import SSHTrainRunner


@pytest.mark.skipif(sys.platform != "linux", reason="Generated ps commands require Linux procps")
@pytest.mark.parametrize("legacy", [False, True])
def test_query_tracks_exit_and_replacement_with_new_pid(tmp_path, legacy):
    config = OmegaConf.create(
        {
            "action": "query",
            "experiment": {
                "exp_dir": str(tmp_path),
                "task": {"type": "train", "backend": "megatron", "entrypoint": "train.py"},
                "runner": {"type": "ssh"},
                "envs": {},
            },
            "train": {"system": {}, "model": {"num_layers": 4}, "data": {}},
        }
    )
    launcher = SSHTrainRunner(config) if legacy else Runner(config).launcher
    pid_file = Path(config.train.system.logging.pids_dir) / "host_0_localhost.pid"
    pid_file.parent.mkdir(parents=True, exist_ok=True)
    # A bounded child blocks on our pipe until communicate closes it. Do not use
    # the runner's global stop fallback, which may affect unrelated workers.
    worker = "import select,sys; select.select([sys.stdin], [], [], 30)"
    for code in (1, 0):
        with subprocess.Popen(
            [sys.executable, "-c", f"{worker}; sys.exit({code})"], stdin=subprocess.PIPE
        ) as job:
            pid_file.write_text(str(job.pid))
            assert launcher.query_once().name == "RUNNING"
            assert not launcher._query_sub_process_status()
            job.communicate(timeout=10)
            assert job.returncode == code
        assert launcher.query_once().name == "COMPLETED_OR_IDLE"
