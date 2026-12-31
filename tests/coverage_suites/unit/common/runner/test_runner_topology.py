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

from pathlib import Path

import pytest
from omegaconf import OmegaConf

from flagscale.runner.utils import (
    ResourceManager,
    find_latest_stdout_log,
    get_nnodes,
    get_node0_log_file,
    get_nproc_per_node,
    parse_hostfile,
)


def test_auto_allocation_uses_hostfile_order_and_keeps_requests_on_one_node(tmp_path):
    hostfile = tmp_path / "hosts"
    hostfile.write_text(
        "# head first, even if not first alphabetically\n\n"
        "z-head slots=2 type=gpu\n"
        "npu-host slots=8 type=npu\n"
        "a-worker slots=4 type=gpu\n"
    )
    hosts = parse_hostfile(hostfile)
    pool = ResourceManager(hosts.items())
    assert pool.get_whole_card_num() == 6
    assert pool.get_available_card_ids() == ([0], "z-head")
    assert pool.get_available_card_ids(num=3) == ([0, 1, 2], "a-worker")
    assert pool.get_available_card_num() == 2
    assert pool.get_available_card_num("npu") == 8

    # Two free cards on different hosts cannot satisfy one two-card placement.
    with pytest.raises(ValueError, match="insufficient resources"):
        pool.get_available_card_ids(num=2)
    assert pool.get_available_card_ids() == ([1], "z-head")
    assert pool.get_available_card_ids() == ([3], "a-worker")


def test_pinned_allocation_never_falls_back_to_another_host():
    pool = ResourceManager([("head", {"slots": 4}), ("worker", {"slots": 2})])
    assert pool.get_available_card_ids(address="worker") == ([0], "worker")
    with pytest.raises(ValueError, match="Insufficient resources"):
        pool.get_available_card_ids(address="worker", num=2)
    with pytest.raises(ValueError, match="resource type mismatch"):
        pool.get_available_card_ids("npu", address="worker")
    assert pool.get_status()["worker"] == {"type": "gpu", "slots": 2, "used": 1, "available": 1}
    assert pool.get_available_card_num() == 5


def test_duplicate_host_cannot_replace_slot_count(tmp_path):
    hostfile = tmp_path / "hosts"
    hostfile.write_text("node-a slots=2\nnode-b slots=1\nnode-a slots=8\n")
    with pytest.raises(ValueError, match="multiple entries for host: node-a"):
        parse_hostfile(hostfile)


@pytest.mark.parametrize(
    ("hosts", "requested", "expected"),
    [(4, "2:8", 2), (2, "4:8", 2), (None, "3:6", 3), (5, None, 5)],
)
def test_node_count_is_capped_by_hostfile_and_uses_fixed_minimum(hosts, requested, expected):
    assert get_nnodes(hosts, requested) == expected


@pytest.mark.parametrize(
    ("slots", "requested", "visible", "expected"),
    [
        (4, "8", 6, 4),
        (8, "2", None, 2),
        (8, None, 3, 3),
        (4, None, None, 4),
        (None, "4", 2, 2),
        (None, 2, None, 2),
        (None, None, 3, 3),
        (None, None, None, 1),
    ],
)
def test_process_count_respects_available_limits(slots, requested, visible, expected):
    assert get_nproc_per_node(slots, requested, visible) == expected


def test_node_zero_log_follows_first_host_only_on_shared_storage(tmp_path):
    logging = OmegaConf.create({"log_dir": str(tmp_path)})
    hosts = {"z-head": {"slots": 1}, "a-worker": {"slots": 1}}
    assert Path(get_node0_log_file(logging, False, hosts)) == tmp_path / "host_0_z-head.output"
    assert Path(get_node0_log_file(logging, True, hosts)) == tmp_path / "host.output"
    assert Path(get_node0_log_file(logging, False)) == tmp_path / "host_0_localhost.output"


def test_stdout_finder_waits_for_latest_attempt_and_sorts_ranks_numerically(tmp_path):
    details = tmp_path / "details"
    assert find_latest_stdout_log(details) is None
    run = details / "host_0_head" / "20260101_000000" / "run"
    old = run / "attempt_9" / "12" / "stdout.log"
    old.parent.mkdir(parents=True)
    old.touch()
    latest = run / "attempt_10"
    (latest / "12").mkdir(parents=True)
    assert find_latest_stdout_log(details) is None
    for rank in (9, 10):
        output = latest / str(rank) / "stdout.log"
        output.parent.mkdir()
        output.touch()
    assert Path(find_latest_stdout_log(details)) == latest / "10" / "stdout.log"
