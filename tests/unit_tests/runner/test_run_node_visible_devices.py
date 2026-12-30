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
from flagscale.runner.utils import get_num_visible_devices


def _call_run_node(run_node, envs, slots=8, nproc_per_node=None, device_type=None):
    calls = []

    def fake_run_each(host, master_addr, master_port, nnodes, node_rank, nproc, **kwargs):
        calls.append({"host": host, "node_rank": node_rank, "nproc_per_node": nproc, **kwargs})

    runner = {"nnodes": 2}
    if nproc_per_node is not None:
        runner["nproc_per_node"] = nproc_per_node
    args = [
        fake_run_each,
        1,
        "10.0.0.2",
        {"slots": slots, "type": device_type},
        OmegaConf.create(envs),
        OmegaConf.create(runner),
        2,
        "10.0.0.1",
        29500,
        True,
        True,
    ]
    if run_node is launcher_ssh.run_node:
        args += [None, False]  # cur_envs, enable_monitoring
    run_node(*args)
    assert len(calls) == 1
    return calls[0]


RUN_NODES = pytest.mark.parametrize(
    "run_node",
    [launcher_ssh.run_node, runner_train.run_node],
    ids=["launcher_ssh", "legacy_runner_train"],
)


@RUN_NODES
def test_run_node_without_visible_devices_uses_hostfile_slots(run_node):
    # Multi-node launch with a hostfile and no *_VISIBLE_DEVICES in envs.
    call = _call_run_node(run_node, {"NCCL_DEBUG": "INFO"}, slots=8)
    assert call["host"] == "10.0.0.2"
    assert call["node_rank"] == 1
    assert call["nproc_per_node"] == 8


@RUN_NODES
def test_run_node_without_any_envs(run_node):
    call = _call_run_node(run_node, {}, slots=4, nproc_per_node=2)
    assert call["nproc_per_node"] == 2


@RUN_NODES
def test_run_node_single_integer_visible_device_limits_nproc(run_node):
    # YAML `CUDA_VISIBLE_DEVICES: 0` is parsed as an int, not a string.
    call = _call_run_node(run_node, {"CUDA_VISIBLE_DEVICES": 0}, slots=8)
    assert call["nproc_per_node"] == 1


@RUN_NODES
def test_run_node_comma_separated_visible_devices(run_node):
    call = _call_run_node(run_node, {"MLU_VISIBLE_DEVICES": "0,1,2,3"}, slots=8)
    assert call["nproc_per_node"] == 4


@pytest.mark.parametrize(
    "envs, expected",
    [
        (None, None),
        ({}, None),
        ({"NCCL_DEBUG": "INFO"}, None),
        ({"CUDA_VISIBLE_DEVICES": "0,1,2,3"}, 4),
        ({"CUDA_VISIBLE_DEVICES": "0, 1"}, 2),
        ({"CUDA_VISIBLE_DEVICES": 3}, 1),
        ({"CUDA_VISIBLE_DEVICES": [0, 1, 2]}, 3),
        ({"CUDA_VISIBLE_DEVICES": ""}, None),
        ({"ASCEND_RT_VISIBLE_DEVICES": "4,5"}, 2),
    ],
)
def test_get_num_visible_devices(envs, expected):
    if envs is not None:
        envs = OmegaConf.create(envs)
    assert get_num_visible_devices(envs) == expected
