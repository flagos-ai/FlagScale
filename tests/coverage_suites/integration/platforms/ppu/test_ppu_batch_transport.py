# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Two-rank checks for the PPU image, using the common torchrun harness."""

import os
from types import SimpleNamespace

import pytest
import torch

from megatron.core import parallel_state as mpu
from megatron.training import extra_valid, global_vars, training
from megatron.training.utils import common_utils as common

pytestmark = pytest.mark.skipif(
    os.environ.get("FLAGSCALE_TEST_PLATFORM") != "ppu" or os.environ.get("WORLD_SIZE") != "2",
    reason="Validated with the PPU two-rank torchrun plan",
)


@pytest.fixture(scope="module", params=[1, 2], ids=["dp", "tp"])
def topology(request):
    from tests.unit_tests.test_utilities import Utils

    with pytest.MonkeyPatch.context() as env:
        for key in ("NVTE_FLASH_ATTN", "NVTE_FUSED_ATTN", "NVTE_UNFUSED_ATTN"):
            env.delenv(key, raising=False)
        Utils.initialize_model_parallel(tensor_model_parallel_size=request.param)
        try:
            yield request.param, Utils.accelerator_device()
        finally:
            Utils.destroy_model_parallel()


@pytest.fixture
def args(topology, monkeypatch):
    config = SimpleNamespace(
        micro_batch_size=1,
        global_batch_size=2,
        seq_length=8,
        pipeline_model_parallel_size=1,
        hybrid_context_parallel=False,
        sft=False,
        iteration=4,
        train_samples=None,
        consumed_train_samples=0,
        consumed_valid_samples=0,
        phase_transition_iterations=None,
        train_iters=8,
        eval_iters=1,
        eval_interval=2,
        start_eval_at_iter=2,
        full_validation=False,
        perform_rl_step=False,
        skip_train=False,
        multiple_validation_sets=False,
        dataloader_type="single",
        num_workers=0,
    )
    monkeypatch.setattr(global_vars, "_GLOBAL_ARGS", config)
    monkeypatch.setattr(global_vars, "_GLOBAL_EXTRA_VALID_DATASETS", None)
    return config


def test_restored_validation_cursor_is_independent_of_train_cursor(topology, args):
    def datasets(counts):
        return tuple(range(size) for size in counts)

    train, valid, test = training.build_train_valid_test_data_iterators(datasets)
    assert (args.consumed_train_samples, args.consumed_valid_samples) == (8, 2)
    assert args.do_train and args.do_valid and args.do_test
    if mpu.get_tensor_model_parallel_rank():
        assert train is valid is test is None
    else:
        rank = mpu.get_data_parallel_rank()
        assert [next(it).item() for it in (train, valid, test)] == [8 + rank, 2 + rank, rank]


def test_extra_validation_rounds_up_and_restarts_from_first_sample(topology, args):
    calls = []

    def dataset(paths, count):
        calls.append((paths, count))
        return range(count)

    args.extra_valid_data_path = ["17", "short", "48", "long"]
    for _ in range(2):
        streams = extra_valid.build_extra_valid_data_iterators(dataset)
        assert args.do_extra_valid
        if mpu.get_tensor_model_parallel_rank():
            assert streams == [None] and not calls
        else:
            assert args.extra_eval_iters_list == [2, 3]
            assert calls == [(["short"], 4), (["long"], 6)]
            assert [next(it).item() for it in streams] == [mpu.get_data_parallel_rank()] * 2


def test_optimizer_and_reporting_decisions_have_different_collective_scopes(topology):
    tp, device = topology
    rank = torch.distributed.get_rank()
    local = torch.tensor(2.0 + 4 * rank, device=device, requires_grad=True)
    mean = common.average_losses_across_data_parallel_group([local, local.square()])
    norm = common.reduce_max_stat_across_model_parallel_group(3.5 if rank else None)
    success = common.logical_and_across_model_parallel_group(rank == 0)
    assert common.reduce_max_stat_across_model_parallel_group(None) is None
    assert not mean.requires_grad
    assert mean.tolist() == ([4.0, 20.0] if tp == 1 else [local.item(), local.item() ** 2])
    assert norm == (3.5 if tp == 2 or rank else None)
    assert success == (tp == 1 and rank == 0)


@pytest.mark.parametrize("packed", [False, True])
def test_only_tp_source_reads_tokens_and_broadcasts_boundaries(topology, args, packed):
    args.sft = packed
    args.create_attention_mask_in_dataloader = not packed
    positions = torch.arange(8).view(1, 8)
    tokens = positions + 10 * mpu.get_data_parallel_rank()
    sample = dict(
        tokens=tokens, labels=tokens + 1, loss_mask=positions.ne(0).float(), position_ids=positions
    )
    if packed:
        sample.update(
            cu_seqlens=torch.tensor([[0, 3, 8]], dtype=torch.int32),
            max_seqlen=torch.tensor([5], dtype=torch.int32),
            position_ids=torch.tensor([[0, 1, 2, 0, 1, 2, 3, 4]]),
        )
    else:
        sample["attention_mask"] = torch.ones(1, 1, 8, 8, dtype=torch.bool).triu(1)
    source = iter([sample]) if mpu.get_tensor_model_parallel_rank() == 0 else None
    result = common.get_batch_on_this_tp_rank(source)
    for name, value in sample.items():
        assert result[name].device == topology[1]
        torch.testing.assert_close(result[name].cpu(), value)
    assert result["local_cp_size"] is None


def test_weighted_sft_broadcast_and_contiguous_context_partition(topology, args, monkeypatch):
    from pathlib import Path

    from flagscale.train.megatron import model_specific_batch as batches

    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[5] / "flagscale/train/megatron")
    )
    args.sft = True
    args.sft_data_backend = "swift"
    args.sft_loss_scale = "hermes+ignore_empty_think"
    rank = mpu.get_tensor_model_parallel_rank()
    group = mpu.get_tensor_model_parallel_group()
    source = mpu.get_tensor_model_parallel_src_rank()
    weights = torch.arange(8, device=topology[1]).view(1, 8).float() / 4
    sample = {"loss_mask": torch.ones_like(weights)}
    if not rank:
        sample["loss_scale"] = weights.clone()
    full = batches.broadcast_loss_scale_on_tp_rank(sample, args, rank, source, group, 8)
    torch.testing.assert_close(full["loss_scale"], weights)
    # Use the same two peers as a context group for the partition-only operation.
    sliced = batches.slice_loss_scale_on_cp_rank(full, group, use_contiguous_cp=True)
    torch.testing.assert_close(sliced["loss_scale"], weights.chunk(topology[0], dim=1)[rank])
    assert (
        batches.broadcast_loss_scale_on_tp_rank({}, args, rank, source, group, 8)["loss_scale"]
        is None
    )
    if topology[0] == 2:
        with pytest.raises(ValueError, match="divisible"):
            batches.slice_loss_scale_on_cp_rank(
                {"loss_scale": weights[:, :6]}, group, use_contiguous_cp=True
            )
        with pytest.raises(NotImplementedError, match="hybrid"):
            batches.slice_loss_scale_on_cp_rank({"loss_scale": weights}, group, is_hybrid_cp=True)
