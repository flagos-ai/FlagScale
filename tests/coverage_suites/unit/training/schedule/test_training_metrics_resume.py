# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Verify restart accounting and out-of-order checkpoint completion with a local metric sink."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from megatron.training import one_logger_utils as metrics


@pytest.fixture
def session(monkeypatch):
    args = SimpleNamespace(
        app_tag_run_name="tiny",
        app_tag_run_version="v2",
        global_batch_size=8,
        micro_batch_size=2,
        world_size=2,
        seq_length=32,
        log_throughput=True,
        data_parallel_size=2,
        context_parallel_size=1,
        pipeline_model_parallel_size=1,
        tensor_model_parallel_size=1,
        expert_model_parallel_size=1,
    )
    base = dict(
        iteration=6,
        train_duration=4,
        eval_duration=2,
        eval_iterations=1,
        total_flops_since_current_train_start=40e12,
        num_floating_point_operations_so_far=100e12,
        consumed_train_samples=48,
        world_size=2,
        seq_length=32,
    )
    cache = {"get_e2e_base_metrics": lambda: base}
    rows = []
    sink = SimpleNamespace(
        get_context_manager=nullcontext,
        store_set=cache.__setitem__,
        store_get=cache.__getitem__,
        store_has_key=cache.__contains__,
        store_pop=cache.pop,
        log_metrics=rows.append,
        log_app_tag=Mock(),
        finish=Mock(),
    )
    clock = SimpleNamespace(now=10.0)
    monkeypatch.setattr(metrics, "get_args", lambda: args)
    monkeypatch.setattr(metrics, "get_one_logger", lambda: sink)
    monkeypatch.setattr(metrics, "time", SimpleNamespace(time=lambda: clock.now))
    metrics.on_pretrain_start()
    metrics.on_train_start(4, 32, None, 32, 20, "save", True, True, 60e12)
    return SimpleNamespace(base=base, rows=rows, sink=sink, clock=clock)


def test_resume_excludes_pre_checkpoint_work_from_throughput_and_updates_interval_minima(session):
    assert session.rows[0]["world_size"] == 2
    start = session.rows[1]
    assert start["train_samples_target"] == 160
    assert start["train_tokens_target"] == 5120
    assert start["train_tflop_start"] == 60
    metrics.track_app_tag(8, 2, 32)
    session.sink.log_app_tag.assert_called_once_with("tiny_v2_8_2_32")
    metrics.track_config_flags(20, True, True, True, False, "single")
    assert not session.rows[-1]["is_train_iterations_enabled"]
    assert session.rows[-1]["is_validation_iterations_enabled"]
    session.clock.now = 16
    metrics.track_e2e_metrics(True, 7)
    first = session.rows[-1]
    assert first["train_samples"] == 16 and first["train_iterations"] == 2
    assert first["train_tokens"] == 512
    assert first["train_throughput_per_gpu"] == 5
    assert first["train_iterations_time_msecs_avg"] == 2000
    assert first["validation_iterations_time_msecs_min"] == 2000
    session.clock.now = 19
    session.base.update(
        iteration=8,
        consumed_train_samples=64,
        train_duration=6,
        eval_duration=3,
        eval_iterations=3,
        total_flops_since_current_train_start=60e12,
        num_floating_point_operations_so_far=120e12,
    )
    metrics.track_e2e_metrics(True, 4)
    last = session.rows[-1]
    assert last["train_throughput_per_gpu_max"] == 7
    assert last["train_iterations_time_msecs_min"] == 1000
    assert last["validation_iterations_time_msecs_min"] == 500
    assert last["train_iterations_time_msecs_avg"] == 1500
    assert last["first_logged_train_iterations_finish_time"] == 16000
    assert last["last_logged_train_iterations_finish_time"] == 19000
    metrics.finish()
    session.sink.finish.assert_called_once_with()


def test_late_async_completion_cannot_roll_back_saved_training_progress(session):
    earlier = metrics.on_save_checkpoint_start(True)
    session.clock.now = 17
    metrics.on_save_checkpoint_end(1.5, 6, True)
    session.base.update(iteration=8, consumed_train_samples=64)
    later = metrics.on_save_checkpoint_start(True)
    session.clock.now = 20
    metrics.on_save_checkpoint_end(0.5, 8, True)
    assert session.rows[-1]["save_checkpoint_sync_time_min"] == 0.5
    assert session.rows[-1]["save_checkpoint_sync_time_max"] == 1.5
    metrics.on_save_checkpoint_success(later, True)
    metrics.on_save_checkpoint_success(earlier, True)
    commits = [r for r in session.rows if "train_iterations_productive_end" in r]
    assert len(commits) == 1 and commits[0]["train_iterations_productive_end"] == 8
    assert commits[0]["save_checkpoint_async_count"] == 2
    assert commits[0]["train_samples_productive_end"] == 64
    assert commits[0]["save_checkpoint_sync_time_total_productive"] == 2
    assert commits[0]["last_successful_save_checkpoint_sync_finish_time"] == 20000


def test_synchronous_save_reports_first_completion_once(session):
    for iteration in [6, 7]:
        session.base["iteration"] = iteration
        session.clock.now += 1
        snapshot = metrics.on_save_checkpoint_start(False)
        metrics.on_save_checkpoint_success(snapshot, False)
        metrics.on_save_checkpoint_end(0.25, iteration, False)
    assert session.rows[-1]["save_checkpoint_sync_time_total_productive"] == 0.5
    assert session.rows[-1]["save_checkpoint_sync_count"] == 2
    key = "first_successful_save_checkpoint_sync_finish_time"
    assert [r[key] for r in session.rows if key in r] == [11000]
