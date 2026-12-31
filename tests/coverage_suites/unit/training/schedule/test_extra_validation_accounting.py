# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Extra validation uses per-source sample budgets and distinct metric names."""

import math
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from megatron.training import extra_valid, global_vars
from megatron.training.datasets import data_samplers
from tests.coverage_suites.unit.training.schedule.test_training_step_accounting import (
    forward,
    microbatches,
    step_fixture as step_fixture,
)


@pytest.fixture
def validation(step, monkeypatch):
    args = step.args
    args.global_batch_size = args.eval_global_batch_size
    args.extra_valid_data_path = ["16", "short", "17", "long"]
    args.consumed_train_samples = 128
    args.log_validation_ppl_to_tensorboard = True
    args.dataloader_type = "external"
    step.groups.get_tensor_model_parallel_rank = lambda: 0
    step.groups.is_pipeline_first_stage = lambda: True
    monkeypatch.setattr(global_vars, "_GLOBAL_EXTRA_VALID_DATASETS", None)
    monkeypatch.setattr(extra_valid, "mpu", step.groups)
    monkeypatch.setattr(extra_valid, "get_args", lambda: args)
    monkeypatch.setattr(data_samplers, "get_args", lambda: args)
    monkeypatch.setattr(extra_valid, "cur_platform", SimpleNamespace(device_name=lambda: "cpu"))
    monkeypatch.setattr(extra_valid, "is_last_rank", lambda: True)
    monkeypatch.setattr(extra_valid, "print_rank_last", Mock())
    return step


def test_token_budgets_round_up_to_global_batches_and_cache_sources(validation):
    requested = []

    def provider(paths, count):
        requested.append((paths, count))
        return iter(range(count))

    assert extra_valid.is_dataset_built_on_rank()
    assert extra_valid.build_extra_valid_data_iterators(None) is None
    streams = extra_valid.build_extra_valid_data_iterators(provider)
    assert requested == [(["short"], 8), (["long"], 16)]
    assert validation.args.extra_eval_iters_list == [1, 2]
    assert validation.args.do_extra_valid
    assert [next(stream.iterable) for stream in streams] == [0, 0]
    cached = extra_valid.build_extra_valid_data_iterators(provider)
    assert len(requested) == 2
    assert [next(stream.iterable) for stream in cached] == [1, 1]


@pytest.mark.parametrize(
    "source,error,message",
    [
        (["16"], AssertionError, "format"),
        (["x", "missing"], ValueError, "Number of tokens"),
        (["0", "empty"], AssertionError, "greater than 0"),
    ],
)
def test_invalid_budget_is_rejected_before_any_dataset_reads(validation, source, error, message):
    validation.args.extra_valid_data_path = source
    provider = Mock()
    with pytest.raises(error, match=message):
        extra_valid.build_extra_valid_datasets(provider)
    provider.assert_not_called()


def test_non_loader_rank_never_opens_the_source(validation, monkeypatch):
    validation.groups.get_tensor_model_parallel_rank = lambda: 1
    monkeypatch.setattr(torch.distributed, "broadcast", lambda flags, src: flags.fill_(1))
    assert not extra_valid.is_dataset_built_on_rank()
    assert extra_valid.build_extra_valid_data_iterators(
        lambda *args: pytest.fail("read on non-loader rank")
    ) == [None]
    assert validation.args.do_extra_valid


def test_metrics_keep_source_and_training_sample_counter_separate(validation, monkeypatch):
    writer, wandb, collect = Mock(), Mock(), Mock()
    monkeypatch.setattr(extra_valid, "get_tensorboard_writer", lambda: writer)
    monkeypatch.setattr(extra_valid, "get_wandb_writer", lambda: wandb)
    validation.args.extra_valid_data_path = ["17", "long", "16", "short"]
    extra_valid.build_extra_valid_datasets(lambda paths, count: range(count))
    extra_valid.extra_evaluate_and_print_results(
        1,
        "checkpoint",
        forward,
        iter(microbatches() * 2),
        [validation.model],
        16,
        collect,
        SimpleNamespace(),
        non_loss_data_func=lambda model: "sample",
    )
    assert validation.args.consumed_valid_samples == 24
    writer.add_scalar.assert_any_call("aux validation short", 10.0, 16)
    writer.add_scalar.assert_any_call("aux validation short vs samples", 10.0, 128)
    writer.add_scalar.assert_any_call("aux validation short ppl", pytest.approx(math.exp(10)), 16)
    wandb.log.assert_any_call({"validation loss/aux validation short": 10.0}, 16)
    collect.assert_called_once_with("sample", 16, writer)
    assert "consumed samples: 8" in extra_valid.print_rank_last.call_args_list[1].args[0]
