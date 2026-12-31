# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.
"""A restart must keep exactly the unconsumed samples on each DP rank."""

import pytest
import torch

from megatron.training.datasets.data_samplers import (
    HybridCPMegatronPretrainingSampler,
    MegatronPretrainingRandomSampler,
    MegatronPretrainingSampler,
    RandomSeedDataset,
)


@pytest.mark.parametrize("sharded", [False, True])
@pytest.mark.parametrize("epoch", [0, 1])
def test_cyclic_checkpoint_replays_remaining_batches_without_rank_overlap(sharded, epoch):
    # 17 rows, 2 ranks, microbatch 2: each epoch consumes 16 samples.
    def batches(rank, consumed):
        rows = RandomSeedDataset(range(17), seed=101)
        sampler = MegatronPretrainingRandomSampler(rows, 17, consumed, 2, rank, 2, sharded)
        result = list(sampler)
        assert rows.curr_seed == 101 + epoch
        assert sampler.consumed_samples == (epoch + 1) * 16
        return result

    seen = []
    for rank in range(2):
        full = batches(rank, epoch * 16)
        assert len(full) == 4
        assert batches(rank, epoch * 16 + 8) == full[2:]
        seen.extend(index for batch in full for index in batch)
    assert sorted(seen) == list(range(16))


def test_cyclic_rejects_checkpoint_inside_global_microbatch():
    sampler = MegatronPretrainingRandomSampler(range(16), 16, 2, 2, 0, 2, False)
    with pytest.raises(AssertionError):
        next(iter(sampler))


@pytest.mark.parametrize(
    "rank,expected",
    [(0, [[8, 9, 12, 13], [16, 17]]), (1, [[10, 11, 14, 15], [18]])],
)
def test_hybrid_cp_groups_microbatches_and_keeps_partial_tail(rank, expected):
    sampler = HybridCPMegatronPretrainingSampler(19, 8, 2, 8, rank, 2, drop_last=False)
    assert list(sampler) == expected
    regular = MegatronPretrainingSampler(19, 8, 2, rank, 2, drop_last=False)
    loader = torch.utils.data.DataLoader(range(19), batch_sampler=regular, num_workers=0)
    assert [batch.tolist() for batch in loader] == [expected[0][:2], expected[0][2:], expected[1]]
    assert list(HybridCPMegatronPretrainingSampler(19, 8, 2, 8, rank, 2)) == expected[:1]


@pytest.mark.parametrize("total,consumed,rank", [(0, 0, 0), (8, 8, 0), (8, 4, 2)])
def test_sequential_sampler_rejects_unusable_checkpoint_or_rank(total, consumed, rank):
    with pytest.raises(AssertionError):
        MegatronPretrainingSampler(total, consumed, 2, rank, 2)
