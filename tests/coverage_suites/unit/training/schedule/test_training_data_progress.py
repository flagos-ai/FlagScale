# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Exercise dataset planning, sampler offsets and validation at rank boundaries."""

from types import SimpleNamespace

import pytest
import torch

from megatron.training import arguments, training
from megatron.training.datasets import data_samplers


@pytest.fixture
def run(monkeypatch):
    args = SimpleNamespace(
        iteration=6,
        train_samples=None,
        train_iters=10,
        global_batch_size=4,
        micro_batch_size=2,
        consumed_train_samples=0,
        consumed_valid_samples=0,
        start_eval_at_iter=2,
        eval_interval=2,
        eval_iters=2,
        eval_global_batch_size=2,
        skip_train=False,
        full_validation=False,
        multiple_validation_sets=False,
        phase_transition_iterations=None,
        perform_rl_step=False,
        dataloader_type="single",
        num_workers=0,
        hybrid_context_parallel=False,
    )
    groups = SimpleNamespace(
        get_tensor_model_parallel_rank=lambda: 0,
        get_data_parallel_rank=lambda: 0,
        get_data_parallel_world_size=lambda: 1,
        get_data_parallel_group=lambda with_context_parallel: (
            "dp_cp" if with_context_parallel else "dp"
        ),
    )
    for module in [training, data_samplers]:
        monkeypatch.setattr(module, "get_args", lambda: args)
        monkeypatch.setattr(module, "mpu", groups)
    monkeypatch.setattr(
        training, "cur_platform", SimpleNamespace(device=lambda: "cpu", device_name=lambda: "cpu")
    )
    monkeypatch.setattr(torch.distributed, "broadcast", lambda flags, source: None)
    return args


def test_resume_converts_iteration_to_distinct_train_and_validation_offsets(run):
    def provider(sizes):
        assert sizes == (40, 20, 4)
        return tuple(range(n) for n in sizes)

    train, (valid,), test = training.build_train_valid_test_data_loaders(provider)
    assert (run.consumed_train_samples, run.consumed_valid_samples) == (24, 8)
    assert next(iter(train.batch_sampler)) == [24, 25]
    assert next(iter(valid.batch_sampler)) == [8, 9]
    assert next(iter(test.batch_sampler)) == [0, 1]
    assert run.do_train and run.do_valid and run.do_test


def test_resume_in_second_phase_keeps_global_counter_but_restarts_sampler(run):
    run.train_samples = 40
    run.phase_transition_iterations = [5, 9]
    with pytest.raises(AssertionError, match="iteration-based training"):
        training.build_train_valid_test_data_loaders(lambda sizes: None)
    run.consumed_train_samples = 24
    run.consumed_valid_samples = 8
    train, _, _ = training.build_train_valid_test_data_loaders(
        lambda sizes: tuple(range(n) for n in sizes)
    )
    assert len(train.dataset) == 16
    assert next(iter(train.batch_sampler)) == [4, 5]
    assert run.consumed_train_samples == 24


@pytest.mark.parametrize("multiple", [True, False])
def test_full_validation_recycles_shorter_local_sets_to_match_longest_peer(
    run, monkeypatch, multiple
):
    run.full_validation = True
    run.multiple_validation_sets = multiple
    run.skip_train = True
    run.dataloader_type = "external"
    validation = [(0, 1), (2, 3, 4)] if multiple else (0, 1)

    def reduce(lengths, op, group):
        assert op == torch.distributed.ReduceOp.MAX and group == "dp_cp"
        assert lengths.tolist() == ([2, 3] if multiple else [2])
        lengths.copy_(torch.maximum(lengths, torch.tensor([4, 1] if multiple else [4])))

    monkeypatch.setattr(torch.distributed, "all_reduce", reduce)
    train, valid, test = training.build_train_valid_test_data_iterators(
        lambda sizes: (None, validation, iter([9]))
    )
    assert train is None and not run.do_train and run.do_valid and run.do_test
    assert run.eval_iters == ([4, 3] if multiple else 4)
    streams = valid if multiple else [valid]
    assert [next(streams[0].iterable) for _ in range(4)] == [0, 1, 0, 1]
    if multiple:
        assert [next(streams[1].iterable) for _ in range(3)] == [2, 3, 4]
    assert next(test.iterable) == 9


def test_multiple_partial_validation_sets_need_independent_cursors(run):
    run.multiple_validation_sets = True
    with pytest.raises(NotImplementedError, match="--full-validation"):
        training.build_train_valid_test_data_iterators(
            lambda sizes: (None, [range(20), range(12)], None)
        )


def test_rollout_training_does_not_consume_pretraining_data(run):
    run.perform_rl_step = True
    assert training.build_train_valid_test_data_iterators(
        lambda sizes: pytest.fail("unexpected dataset request")
    ) == (None, None, None)
    assert run.do_train and run.do_valid and run.do_test


def test_external_training_preserves_virtual_stage_streams_and_requires_online_packing(run):
    run.dataloader_type = "external"
    streams = [iter([2]), iter([3])]

    def provider(sizes):
        return streams, None, None

    train, valid, test = training.build_train_valid_test_data_iterators(provider)
    assert valid is test is None
    assert [next(stage.iterable) for stage in train] == [2, 3]
    run.sft_pack_order_costs = [1, 2]
    run.sft_online_packing = True
    with pytest.raises(ValueError, match="online packed SFT"):
        training.build_train_valid_test_data_iterators(provider)


def test_cyclic_validation_detects_exhausted_one_shot_iterators():
    stream = training.cyclic_iter(iter([1]))
    assert next(stream) == 1
    with pytest.raises(RuntimeError, match="produced no data"):
        next(stream)


@pytest.mark.parametrize(
    "parse", [arguments.no_rope_freq_type, arguments.moe_freq_type, arguments.la_freq_type]
)
def test_layer_frequency_patterns_accept_repetition_and_reject_unknown_names(parse):
    assert parse("2") == parse(2) == 2
    assert parse("([0]*2+[1])*2") == [0, 0, 1, 0, 0, 1]
    with pytest.raises(ValueError, match="Invalid pattern"):
        parse("[0]+[dense]")


def test_repeated_prediction_layer_uses_its_own_compression_ratio():
    ratios = arguments.dsv4_hybrid_attn_type("[0,128]+[4]*2+[128]")
    args = SimpleNamespace(
        num_layers=3,
        mtp_num_layers=2,
        csa_compress_ratios=ratios,
        hybrid_layer_pattern=None,
        csa_dense_mode=False,
        mtp_use_repeated_layer=False,
    )
    assert training._get_indexer_logging_layer_counts(args) == (5, 2)
    args.mtp_use_repeated_layer = True
    assert training._get_indexer_logging_layer_counts(args) == (5, 3)
    args.csa_dense_mode = True
    assert training._get_indexer_logging_layer_counts(args) == (5, 0)
    assert arguments.dsv4_hybrid_attn_type(ratios) == [0, 128, 4, 4, 128]
    with pytest.raises(ValueError, match="list of integers"):
        arguments.dsv4_hybrid_attn_type("128")
