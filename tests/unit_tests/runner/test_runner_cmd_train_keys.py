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

import pytest
from omegaconf import OmegaConf

from flagscale.runner import runner_train
from flagscale.runner.launcher import launcher_ssh


def _make_config(**runner_overrides):
    runner = {
        "per_node_task": False,
        "no_shared_fs": True,
        "rdzv_backend": "static",
        "hostfile": "/tmp/hostfile",
        "ssh_port": 22,
        "nnodes": 2,
        "nproc_per_node": 8,
        "enable_gpu_health_check": True,
        "nsys_bin_path": "/usr/local/bin/nsys",
        "nsys_rep_file_path": "/tmp/nsys/",
        "deploy": {"use_fs_serve": False},
    }
    runner.update(runner_overrides)
    return OmegaConf.create(
        {
            "experiment": {"runner": runner},
            "train": {"system": {"logging": {"details_dir": "/tmp/details"}}},
        }
    )


@pytest.mark.parametrize(
    "get_cmd",
    [launcher_ssh._get_runner_cmd_train, runner_train._get_runner_cmd_train],
    ids=["launcher_ssh", "legacy_runner_train"],
)
def test_runner_only_keys_are_not_forwarded_to_torchrun(get_cmd):
    config = _make_config()
    cmd = get_cmd("10.0.0.2", "10.0.0.1", 29500, 2, 1, 8, config)

    assert cmd[0] == "torchrun"
    for key in (
        "no_shared_fs",
        "hostfile",
        "ssh_port",
        "per_node_task",
        "enable_gpu_health_check",
        "nsys_bin_path",
        "nsys_rep_file_path",
        "deploy",
    ):
        assert f"--{key}" not in cmd, f"--{key} leaked into torchrun command: {cmd}"

    # The real torchrun options must still be there.
    assert cmd[cmd.index("--nnodes") + 1] == "2"
    assert cmd[cmd.index("--node_rank") + 1] == "1"
    assert cmd[cmd.index("--nproc_per_node") + 1] == "8"
    assert cmd[cmd.index("--rdzv_backend") + 1] == "static"
    assert cmd[cmd.index("--rdzv_endpoint") + 1] == "10.0.0.1:29500"
    # no_shared_fs still controls the per-host log directory layout.
    log_dir = cmd[cmd.index("--log_dir") + 1]
    assert "/host/" in log_dir


@pytest.mark.parametrize(
    "get_cmd",
    [launcher_ssh._get_runner_cmd_train, runner_train._get_runner_cmd_train],
    ids=["launcher_ssh", "legacy_runner_train"],
)
def test_generated_torchrun_command_is_accepted_by_torchrun(get_cmd):
    run = pytest.importorskip("torch.distributed.run")
    config = _make_config()
    cmd = get_cmd("10.0.0.2", "10.0.0.1", 29500, 2, 1, 8, config)

    # Must not raise SystemExit("unrecognized arguments").
    args = run.get_args_parser().parse_args([*cmd[1:], "train.py"])
    assert args.nnodes == "2"
    assert args.node_rank == 1
