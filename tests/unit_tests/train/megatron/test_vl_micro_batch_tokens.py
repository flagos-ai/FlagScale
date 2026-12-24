# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from itertools import combinations, product
from unittest.mock import patch

import pytest
import torch

from megatron.training.datasets.qwenvl_packing import (
    prepare_vl_microbatches,
    split_vl_batch,
    vl_pack_ranges,
)


def test_partition_minimizes_largest_pack():
    for lengths in product((1, 3, 8), repeat=5):
        for count in range(1, 6):
            costs = []
            for cuts in combinations(range(1, 5), count - 1):
                ends = (0, *cuts, 5)
                costs.append(max(sum(lengths[a:b]) for a, b in zip(ends, ends[1:])))
            ranges = vl_pack_ranges(lengths, min(costs), count)
            assert len(ranges) == count
            assert [i for a, b in ranges for i in range(a, b)] == list(range(5))
            assert all(a < b and sum(lengths[a:b]) <= min(costs) for a, b in ranges)


@pytest.mark.parametrize(
    "lengths,limit,count", [([9], 8, 1), ([7, 7], 8, 1), ([1], 8, 2), ([0], 8, 1)]
)
def test_impossible_budget(lengths, limit, count):
    with pytest.raises(ValueError):
        vl_pack_ranges(lengths, limit, count)


def example():
    text = torch.arange(24).reshape(3, 8)
    return {
        "__keys__": ["a", "b", "c"],
        "seq_lengths": torch.tensor([4, 3, 8]),
        "media_counts": torch.tensor([[2, 0], [0, 0], [1, 1]]),
        "text": text,
        "target": text + 1,
        "image_input_mask": text == 1,
        "video_input_mask": text == 16,
        "imgs": torch.arange(16)[:, None],
        "videos": torch.arange(8)[:, None],
        "image_thw_grids": torch.tensor([[1, 2, 2], [1, 2, 2], [1, 4, 2]]),
        "video_thw_grids": torch.tensor([[2, 2, 2]]),
        "second_per_grid_ts": torch.tensor([0.5]),
    }


def test_split_preserves_media_and_labels():
    src = example()
    first, second = split_vl_batch(src, [(0, 2), (2, 3)])
    assert first["__keys__"] == ["a", "b"] and second["__keys__"] == ["c"]
    assert first["videos"].numel() == first["second_per_grid_ts"].numel() == 0
    assert first["imgs"].shape == (8, 1)
    for key in ("imgs", "videos", "image_thw_grids", "video_thw_grids", "second_per_grid_ts"):
        assert torch.equal(torch.cat([first[key], second[key]]), src[key])
    for key in ("text", "target", "image_input_mask", "video_input_mask"):
        assert torch.equal(first[key], src[key][:2, :4])
        assert torch.equal(second[key], src[key][2:])


def test_dp_agreement_and_sample_count():
    def reduce(plan, op):
        assert op == torch.distributed.ReduceOp.MAX
        plan.copy_(torch.maximum(plan, torch.tensor([0, 3, 2])[: len(plan)]))

    with patch.object(torch.distributed, "all_reduce", reduce):
        parts, count = prepare_vl_microbatches(iter([example(), example()]), 2, 8, True, "cpu")
        assert count == 5
        assert [p["__keys__"] for p in parts] == [["a"], ["b"], ["c"], ["a", "b"], ["c"]]
        assert prepare_vl_microbatches(None, 2, 8, False, "cpu") == (None, 5)
        batch = example()
        batch["target"][0].fill_(-100)
        with pytest.raises(ValueError, match="no supervised"):
            prepare_vl_microbatches(iter([batch]), 1, 8, True, "cpu")
