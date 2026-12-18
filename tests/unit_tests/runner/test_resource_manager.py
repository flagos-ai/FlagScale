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

from copy import deepcopy

import pytest

from flagscale.runner.utils import ResourceManager


@pytest.fixture
def manager():
    return ResourceManager(
        [
            ("gpu0", {"slots": 4, "type": "gpu"}),
            ("gpu1", {"slots": 2, "type": "gpu"}),
            ("cpu0", {"slots": 3, "type": "cpu"}),
            ("cpu1", {"slots": 2, "type": "cpu"}),
        ]
    )


@pytest.mark.parametrize("resource_type", ["gpu", "cpu"])
@pytest.mark.parametrize("address_kind", ["auto", "0", "1"])
@pytest.mark.parametrize("used", [0, 1])
@pytest.mark.parametrize("num", [-1, -8])
def test_negative_request_preserves_state(manager, resource_type, address_kind, used, num):
    address = "auto" if address_kind == "auto" else resource_type + address_kind
    selected = resource_type + "0" if address == "auto" else address
    manager.get_available_card_ids(resource_type, selected, num=used)
    before = deepcopy(manager.nodes)
    status = manager.get_status()
    available = {kind: manager.get_available_card_num(kind) for kind in ("gpu", "cpu")}

    with pytest.raises(ValueError, match="non-negative"):
        manager.get_available_card_ids(resource_type, address, num=num)

    assert manager.nodes == before
    assert manager.get_status() == status
    assert {kind: manager.get_available_card_num(kind) for kind in ("gpu", "cpu")} == available
    assert manager.get_available_card_ids(resource_type, address, num=1) == ([used], selected)


@pytest.mark.parametrize("resource_type", ["gpu", "cpu"])
@pytest.mark.parametrize("address_kind", ["auto", "0", "1"])
@pytest.mark.parametrize("state", ["empty", "partial", "full"])
def test_zero_request_preserves_state(manager, resource_type, address_kind, state):
    address = "auto" if address_kind == "auto" else resource_type + address_kind
    selected = resource_type + "0" if address == "auto" else address
    slots = manager.get_status()[selected]["slots"]
    used = {"empty": 0, "partial": 1, "full": slots}[state]
    manager.get_available_card_ids(resource_type, selected, num=used)
    before = deepcopy(manager.nodes)

    assert manager.get_available_card_ids(resource_type, address, num=0) == ([], selected)
    assert manager.nodes == before


@pytest.mark.parametrize("resource_type", ["gpu", "cpu"])
def test_positive_requests_follow_node_order_without_duplicates(manager, resource_type):
    status = manager.get_status()
    expected = [
        ([index], address)
        for address, info in status.items()
        if info["type"] == resource_type
        for index in range(info["slots"])
    ]
    other_type = "cpu" if resource_type == "gpu" else "gpu"
    other_available = manager.get_available_card_num(other_type)

    actual = [manager.get_available_card_ids(resource_type) for _ in expected]

    assert actual == expected
    assert manager.get_available_card_num(resource_type) == 0
    assert manager.get_whole_card_num(resource_type) == len(expected)
    assert manager.get_available_card_num(other_type) == other_available


@pytest.mark.parametrize("resource_type", ["gpu", "cpu"])
@pytest.mark.parametrize("address_kind", ["auto", "0", "1"])
def test_insufficient_resources_preserve_state(manager, resource_type, address_kind):
    address = "auto" if address_kind == "auto" else resource_type + address_kind
    for node, info in manager.get_status().items():
        if info["type"] == resource_type and (address == "auto" or address == node):
            manager.get_available_card_ids(resource_type, node, num=info["slots"])
    before = deepcopy(manager.nodes)

    with pytest.raises(ValueError, match="[Ii]nsufficient resources"):
        manager.get_available_card_ids(resource_type, address, num=1)

    assert manager.nodes == before


@pytest.mark.parametrize(
    "resource_type,address", [("gpu", "missing"), ("gpu", "cpu0"), ("tpu", "auto")]
)
def test_invalid_target_preserves_state(manager, resource_type, address):
    manager.get_available_card_ids(num=1)
    before = deepcopy(manager.nodes)

    with pytest.raises(ValueError):
        manager.get_available_card_ids(resource_type, address, num=1)

    assert manager.nodes == before
