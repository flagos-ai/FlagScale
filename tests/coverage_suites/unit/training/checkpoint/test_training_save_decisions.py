# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Drive training stop decisions through synchronous checkpoint and progress files."""

from datetime import datetime
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from megatron.training import training
from megatron.training.utils import common_utils, log_utils
from tests.coverage_suites.unit.training.checkpoint.test_training_checkpoint_io import (
    Linear,
    local_checkpoint_fixture as local_checkpoint_fixture,
)


class Clock(datetime):
    @classmethod
    def now(cls, tz=None):
        return cls(2026, 1, 1, 0, 2, 0, tzinfo=tz)


@pytest.mark.parametrize(
    "iteration,signal,timeout,expected_save,expected_exit",
    [
        (1, False, False, False, False),
        (2, False, False, True, False),
        (3, False, False, True, True),  # phase boundary
        (4, False, False, True, True),  # regular save coincides with exit
        (5, True, False, True, True),
        (5, False, True, True, True),
        (6, False, True, True, True),
    ],
)
def test_exit_and_regular_save_share_one_durable_checkpoint(
    monkeypatch,
    tmp_path,
    local_checkpoint,
    iteration,
    signal,
    timeout,
    expected_save,
    expected_exit,
):
    args = local_checkpoint
    vars(args).update(
        exit_signal_handler=True,
        save_interval=2,
        non_persistent_save_interval=None,
        exit_interval=4,
        phase_transition_iterations=[3],
        exit_duration_in_mins=1 if timeout else 5,
        log_energy=True,
        log_progress=True,
        skip_train=False,
        perform_rl_step=False,
        fp8=False,
        use_megatron_fsdp=False,
        log_device_memory_used=True,
        world_size=2,
        seq_length=2048,
        num_floating_point_operations_so_far=120e12,
    )
    model = Linear(2, 1)
    timers, monitor, logger = Mock(), Mock(), Mock()
    timers.return_value.elapsed.return_value = 1.25
    platform = SimpleNamespace(
        device_name=lambda: "cpu",
        empty_cache=lambda: None,
        memory_allocated=lambda: 0,
        max_memory_allocated=lambda: 0,
        memory_reserved=lambda: 0,
        max_memory_reserved=lambda: 0,
        device_memory_used=lambda: 0,
    )
    for module in (training, common_utils):
        monkeypatch.setattr(module, "get_args", lambda: args)
        monkeypatch.setattr(module, "cur_platform", platform)
    monkeypatch.setattr(common_utils, "mpu", SimpleNamespace(get_data_parallel_rank=lambda: 0))
    monkeypatch.setattr(
        training, "get_signal_handler", lambda: SimpleNamespace(signals_received=lambda: [signal])
    )
    monkeypatch.setattr(training, "get_timers", lambda: timers)
    monkeypatch.setattr(training, "get_energy_monitor", lambda: monitor)
    monkeypatch.setattr(training, "one_logger_utils", logger)
    monkeypatch.setattr(training, "num_checkpoints_memory_reported", 0)
    monkeypatch.setattr(training, "_TRAIN_START_TIME", 0.0)
    monkeypatch.setattr(training, "time", SimpleNamespace(time=lambda: 90.0))
    monkeypatch.setattr(training, "datetime", Clock)
    monkeypatch.setattr(log_utils, "safe_get_rank", lambda: 0)
    monkeypatch.setattr(log_utils, "safe_get_world_size", lambda: 2)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(torch.distributed, "barrier", lambda: None)
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda tensor, op: None)
    progress = tmp_path / "progress.txt"
    progress.write_text("2026-01-01 00:00:40\tJob ID: 1\t# GPUs: 2\tStarting job\n")
    result = training.checkpoint_and_decide_exit([model], None, None, iteration, 480e12, {}, None)
    assert result is expected_exit
    assert training.num_checkpoints_memory_reported == int(expected_save)
    tracker = tmp_path / "latest_checkpointed_iteration.txt"
    if not expected_save:
        assert not tracker.exists()
        monitor.pause.assert_not_called()
        return
    assert tracker.read_text().strip() == str(iteration)
    path = tmp_path / f"iter_{iteration:07d}/mp_rank_00/model_optim_rng.pt"
    saved = torch.load(path, map_location="cpu", weights_only=False)
    torch.testing.assert_close(saved["model"], model.state_dict())
    assert saved["iteration"] == iteration
    assert saved["num_floating_point_operations_so_far"] == 480e12
    monitor.pause.assert_called_once_with()
    monitor.resume.assert_called_once_with()
    logger.on_save_checkpoint_end.assert_called_once_with(1.25, iteration, False)
    lines = progress.read_text().splitlines()
    assert len(lines) == 2
    assert f"Saved checkpoint\tIteration: {iteration}" in lines[1]
    assert "Job throughput: 2.0 TFLOP/s/GPU" in lines[1]
    assert "Cumulative throughput: 3.0 TFLOP/s/GPU" in lines[1]
