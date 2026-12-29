# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
from itertools import combinations, product
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from megatron.training.arguments import _configure_vl_batch_size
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


def batch_args(**kwargs):
    values = dict(
        vl_padding_free=True,
        enable_vision=True,
        calculate_per_token_loss=True,
        rampup_batch_size=None,
        step_batch_size_schedule=None,
        global_batch_size=256,
        micro_batch_size=1,
        data_parallel_size=8,
        eval_micro_batch_size=None,
        eval_iters=0,
    )
    return SimpleNamespace(**{**values, **kwargs})


@pytest.mark.parametrize("mbs", [None, 1, 7, 32, 128])
@pytest.mark.parametrize("gbs,dp", [(256, 8), (1024, 8), (256, 4)])
def test_vl_overrides_logical_microbatch(mbs, gbs, dp):
    args = batch_args(global_batch_size=gbs, micro_batch_size=mbs, data_parallel_size=dp)
    _configure_vl_batch_size(args)
    assert args.micro_batch_size == gbs // dp
    assert args.global_batch_size == gbs
    assert args.eval_micro_batch_size is None


def test_vl_preserves_explicit_eval_mbs_and_leaves_other_runs_unchanged():
    args = batch_args(eval_micro_batch_size=2, eval_iters=4)
    _configure_vl_batch_size(args)
    assert args.eval_micro_batch_size == 2
    for args in (batch_args(vl_padding_free=False), SimpleNamespace(micro_batch_size=4)):
        original = vars(args).copy()
        _configure_vl_batch_size(args)
        assert vars(args) == original


@pytest.mark.parametrize(
    "invalid",
    [
        dict(global_batch_size=257),
        dict(global_batch_size=0),
        dict(global_batch_size=None),
        dict(rampup_batch_size=[8, 8, 1024]),
        dict(step_batch_size_schedule=[(10, 64)]),
        dict(enable_vision=False),
        dict(calculate_per_token_loss=False),
    ],
)
def test_vl_invalid_batch_config(invalid):
    with pytest.raises(ValueError, match="--vl-padding-free"):
        _configure_vl_batch_size(batch_args(**invalid))


@pytest.mark.parametrize("mbs,expected", [(None, 1), (1, 1), (4, 4)])
def test_vl_padded_validation_uses_original_batch_size(mbs, expected):
    args = batch_args(micro_batch_size=mbs, eval_iters=4)
    _configure_vl_batch_size(args)
    assert args.micro_batch_size == 32
    assert args.eval_micro_batch_size == expected


def test_validation_encoder_keeps_padding_when_training_is_packed():
    from tools.datasets.qwenvl.data import dataset_helpers as helpers

    args = SimpleNamespace(
        vl_padding_free=True,
        tensor_model_parallel_size=1,
        context_parallel_size=1,
        sequence_parallel=False,
        temporal_patch_size=2,
        spatial_merge_size=2,
        patch_size=16,
        max_padding_length=8,
        vision_root=".",
        enable_variable_seq_lengths=False,
    )
    sample = helpers.ImageTaskSample.derive_from(
        SimpleNamespace(
            __key__="first",
            __restore_key__=("shard", 3),
            __subflavor__=None,
            __subflavors__={},
            __sources__=None,
        ),
        imgs=[],
        videos=[],
        image_thw_grids=[],
        video_thw_grids=[],
        second_per_grid_ts=[],
        image_input_mask=None,
        video_input_mask=None,
        text=[1, 2, 3],
        target=[2, 3, -100],
    )
    second = replace(sample, __key__="second", __restore_key__=("shard", 9))
    with (
        patch.object(helpers, "get_args", return_value=args),
        patch.object(helpers, "get_tokenizer", return_value=SimpleNamespace(pad_token_id=0)),
    ):
        train = helpers.TaskEncoder(vl_padding_free=True)
        valid = helpers.TaskEncoder()
    for encoder, width, packed in ((train, 3, True), (valid, 8, False), (train, 3, True)):
        raw = encoder.batch([sample, second])
        if hasattr(helpers.Batch, "from_samples"):
            assert raw.__key__ == ["first", "second"]
            assert list(raw.__restore_key__) == [("shard", 3), ("shard", 9)]
        batch = encoder.encode_batch(raw)
        assert batch["__keys__"] == ["first", "second"]
        assert batch["text"].shape == (2, width)
        assert ("seq_lengths" in batch) == packed
        assert ("media_counts" in batch) == packed


def test_vl_padding_free_sequence_parallel_does_not_leak_truncated_tokens():
    from tools.datasets.qwenvl.data import dataset_helpers as helpers

    args = SimpleNamespace(
        vl_padding_free=True,
        tensor_model_parallel_size=4,
        context_parallel_size=1,
        sequence_parallel=True,
        temporal_patch_size=2,
        spatial_merge_size=2,
        patch_size=16,
        max_padding_length=5,
        vision_root=".",
        enable_variable_seq_lengths=False,
    )
    sample = helpers.ImageTaskSample.derive_from(
        SimpleNamespace(
            __key__="truncated",
            __restore_key__=("shard", 1),
            __subflavor__=None,
            __subflavors__={},
            __sources__=None,
        ),
        imgs=[],
        videos=[],
        image_thw_grids=[],
        video_thw_grids=[],
        second_per_grid_ts=[],
        image_input_mask=[False, False, False, False, False, True, True],
        video_input_mask=[False] * 7,
        text=[1, 2, 3, 4, 5, 6, 7],
        target=[-100, -100, -100, -100, -100, 42, 43],
    )
    with (
        patch.object(helpers, "get_args", return_value=args),
        patch.object(helpers, "get_tokenizer", return_value=SimpleNamespace(pad_token_id=0)),
    ):
        train = helpers.TaskEncoder(vl_padding_free=True)
        valid = helpers.TaskEncoder()
    packed_batch = train.encode_batch(train.batch([sample]))
    assert packed_batch["text"].shape == (1, 5)
    assert packed_batch["target"].shape == (1, 5)
    assert packed_batch["seq_lengths"].tolist() == [5]
    assert not packed_batch["image_input_mask"].any().item()
    with (
        patch.object(torch.distributed, "all_reduce", lambda plan, op: None),
        pytest.raises(ValueError, match="no supervised"),
    ):
        prepare_vl_microbatches(iter([packed_batch]), 1, 8, True, "cpu")
    # Non-packed validation encoder keeps TP*CP rounding for padded sequence-parallel batches.
    padded_batch = valid.encode_batch(valid.batch([sample]))
    assert padded_batch["text"].shape == (1, 8)


def test_prepare_vl_microbatches_checks_targets_within_seq_lengths():
    batch = example()
    # Sample 0 has seq_lengths[0] == 4: clear targets inside [:4], leave non--100 past 4.
    batch["target"][0, :4] = -100
    batch["target"][0, 4:] = 99
    with patch.object(torch.distributed, "all_reduce", lambda plan, op: None):
        with pytest.raises(ValueError, match="no supervised"):
            prepare_vl_microbatches(iter([batch]), 1, 8, True, "cpu")
        batch["target"][0, 3] = 7
        parts, count = prepare_vl_microbatches(iter([batch]), 1, 8, True, "cpu")
        assert count == 2
        assert len(list(parts)) == 2


@pytest.mark.parametrize(
    "kwargs,expected",
    [
        # Non-divisor training mbs with validation enabled falls back to 1.
        (dict(micro_batch_size=7, eval_iters=100), 1),
        # Explicit smaller eval_global_batch_size where previous mbs does not divide eval_gbs // dp.
        (dict(micro_batch_size=16, eval_global_batch_size=64, eval_iters=100), 1),
        # Explicit smaller eval_global_batch_size even with eval_iters=0 must not inherit gbs // dp.
        (dict(micro_batch_size=1, eval_global_batch_size=64, eval_iters=0), 1),
        # Compatible previous mbs is preserved for smaller eval_global_batch_size.
        (dict(micro_batch_size=4, eval_global_batch_size=64, eval_iters=100), 4),
    ],
)
def test_vl_eval_micro_batch_size_satisfies_divisibility(kwargs, expected):
    args = batch_args(**kwargs)
    _configure_vl_batch_size(args)
    assert args.eval_micro_batch_size == expected
    eval_gbs = getattr(args, "eval_global_batch_size", None) or args.global_batch_size
    assert eval_gbs % (args.eval_micro_batch_size * args.data_parallel_size) == 0


def test_training_log_scales_moe_mtp_and_indexer_by_vl_step_microbatches():
    from megatron.training import training as training_mod

    recorded = {}

    class DummyTracker:
        def report(self, *, loss_scale, **_kwargs):
            recorded["moe"] = loss_scale
            return ""

    class DummyMTP:
        @staticmethod
        def track_mtp_metrics(loss_scale, *_args, **_kwargs):
            recorded["mtp"] = loss_scale

    class DummyIndexer:
        @staticmethod
        def track_indexer_metrics(*, loss_scale, **_kwargs):
            recorded["indexer"] = loss_scale

    args = SimpleNamespace(
        timing_log_level=0,
        micro_batch_size=32,
        data_parallel_size=8,
        world_size=8,
        seq_length=1024,
        tensorboard_log_interval=10,
        log_interval=10,
        num_experts=8,
        moe_router_load_balancing_type="aux_loss",
        moe_z_loss_coeff=None,
        moe_per_layer_logging=False,
        num_layers=2,
        moe_layer_freq=1,
        mtp_num_layers=1,
        dsa_indexer_loss_coeff=0.1,
        cuda_graph_impl="none",
        calculate_per_token_loss=True,
        hybrid_layer_pattern=None,
        vl_step_microbatches=8,
    )
    with (
        patch.object(training_mod, "get_args", return_value=args),
        patch.object(training_mod, "get_timers", return_value=lambda _name: SimpleNamespace()),
        patch.object(training_mod, "get_tensorboard_writer", return_value=None),
        patch.object(training_mod, "get_wandb_writer", return_value=None),
        patch.object(training_mod, "get_one_logger", return_value=None),
        patch.object(training_mod, "get_energy_monitor", return_value=None),
        patch.object(training_mod, "get_num_microbatches", return_value=1),
        patch.object(training_mod, "is_last_rank", return_value=False),
        patch.object(
            training_mod,
            "reduce_max_stat_across_model_parallel_group",
            return_value=None,
        ),
        patch.object(training_mod, "is_hybrid_model", return_value=False),
        patch.object(training_mod, "get_moe_metrics_tracker", return_value=DummyTracker()),
        patch.object(training_mod, "MTPLossLoggingHelper", DummyMTP),
        patch.object(training_mod, "DSAIndexerLossLoggingHelper", DummyIndexer),
        patch.object(training_mod, "_get_indexer_logging_layer_counts", return_value=(2, 2)),
        patch.object(training_mod.one_logger_utils, "track_app_tag", lambda *a, **k: None),
    ):
        training_mod.training_log(
            loss_dict={},
            total_loss_dict={},
            learning_rate=1e-4,
            iteration=1,
            loss_scale=1.0,
            report_memory_flag=False,
            skipped_iter=0,
            grad_norm=None,
            params_norm=None,
            num_zeros_in_grad=None,
            max_attention_logit=None,
            pg_collection=object(),
        )
        assert recorded == {"moe": 1 / 8, "mtp": 1 / 8, "indexer": 1 / 8}

        for fallback_value in (None, "unset"):
            if fallback_value == "unset":
                del args.vl_step_microbatches
            else:
                args.vl_step_microbatches = fallback_value
            recorded.clear()
            with patch.object(training_mod, "get_num_microbatches", return_value=4):
                training_mod.training_log(
                    loss_dict={},
                    total_loss_dict={},
                    learning_rate=1e-4,
                    iteration=1,
                    loss_scale=1.0,
                    report_memory_flag=False,
                    skipped_iter=0,
                    grad_norm=None,
                    params_norm=None,
                    num_zeros_in_grad=None,
                    max_attention_logit=None,
                    pg_collection=object(),
                )
            assert recorded == {"moe": 1 / 4, "mtp": 1 / 4, "indexer": 1 / 4}
