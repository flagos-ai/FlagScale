# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Monitor CLI lifecycles and per-rank communication measurements without a process group."""

import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from tools.perf_monitor import perf_smoke
from tools.straggler import straggler_smoke

from flagscale.runner.straggler import comm


@pytest.mark.parametrize("tool", [perf_smoke, straggler_smoke])
@pytest.mark.parametrize("accelerated", [False, True])
def test_rendezvous_and_shutdown(monkeypatch, tool, accelerated):
    for key, value in (("RANK", "5"), ("WORLD_SIZE", "8"), ("LOCAL_RANK", "1")):
        monkeypatch.setenv(key, value)
    dist, cuda = Mock(), Mock()
    cuda.is_available.return_value = accelerated
    monkeypatch.setattr(tool, "dist", dist)
    monkeypatch.setattr(tool, "torch", SimpleNamespace(cuda=cuda))
    assert tool.init_dist() == (5, 8, 1, accelerated)
    assert cuda.set_device.call_args_list == ([call(1)] if accelerated else [])
    dist.init_process_group.assert_called_once_with(
        backend="nccl" if accelerated else "gloo", init_method="env://"
    )
    tool.cleanup_dist()
    assert dist.method_calls[-2:] == [call.barrier(), call.destroy_process_group()]


@pytest.fixture
def standalone(monkeypatch, tmp_path):
    monkeypatch.delenv("RANK", raising=False)
    for tool in (perf_smoke, straggler_smoke):
        monkeypatch.setattr(tool, "dist", SimpleNamespace(is_available=lambda: False))
    return ["smoke", "--output-dir", str(tmp_path), "--steps", "3"]


def test_detector_reports_only_at_interval(monkeypatch, standalone, tmp_path):
    monkeypatch.setattr(
        sys, "argv", [*standalone, "--profiling-interval", "1", "--report-interval", "2"]
    )
    straggler_smoke.main()
    (report,) = tmp_path.glob("straggler_report_*.json")
    data = json.loads(report.read_text())
    assert data["step"] == 2
    assert set(data["section_scores"]) == {"forward_backward", "optimizer"}


@pytest.mark.parametrize("failure", [True, False])
def test_perf_callback_finalized_even_if_step_fails(monkeypatch, standalone, tmp_path, failure):
    monkeypatch.setattr(
        sys, "argv", [*standalone, "--hidden-size", "32", "--perf-breakdown", "--sleep-ms", "0"]
    )
    callbacks = Mock()
    for name in (
        "initialize_perf_monitor",
        "perf_monitor_start_iteration",
        "perf_monitor_end_iteration",
        "perf_monitor_end_training",
    ):
        monkeypatch.setattr(perf_smoke, name, getattr(callbacks, name))
    if failure:
        monkeypatch.setattr(perf_smoke, "run_step", Mock(side_effect=RuntimeError("step failed")))
        with pytest.raises(RuntimeError, match="step failed"):
            perf_smoke.main()
    else:
        perf_smoke.main()
    (config,) = callbacks.initialize_perf_monitor.call_args.args
    assert config.perf_log_dir == str(tmp_path.resolve())
    assert config.ffn_hidden_size == 128 and config.perf_breakdown
    assert callbacks.perf_monitor_end_iteration.call_args_list == (
        [] if failure else [call(i) for i in range(1, 4)]
    )
    assert callbacks.method_calls[-1] == call.perf_monitor_end_training()


@pytest.mark.parametrize(
    "backend,op", [("gloo", "all_reduce"), ("nccl", "all_reduce"), ("nccl", "broadcast")]
)
def test_collectives_preserve_handle_and_track_slowest_call(monkeypatch, backend, op):
    clock = iter([0, 1, 2, 3, 4, 8])
    monkeypatch.setattr(comm, "time", SimpleNamespace(perf_counter=lambda: next(clock)))
    profile = comm.CommProfiler(backend)
    profile.collector.set_backend_info(backend, 4, 2)
    operation = Mock()
    wrapped = profile.wrap_operation(op, operation)
    for i in range(3):
        assert wrapped(i, async_op=True) is operation.return_value
    assert operation.call_args_list == [call(i, async_op=True) for i in range(3)]
    assert profile.collector.get_operation_stats(op, "default")["rank_times"] == {2: [1, 1, 4]}
    assert profile.collector.get_straggler_operations(2) == [
        dict(operation=f"{op}_default", avg_time=2, max_time=4, slowdown_ratio=2, count=3)
    ]
    assert not profile.collector.get_straggler_operations(2.01)


def test_custom_operation_bytes_and_disabled_collection():
    profile = comm.CommProfiler()
    profile.record_custom_operation("p2p", "send", 0, 1, 16)
    profile.collector.record_operation("p2p", "send", 3, 5, 32, [3])
    profile.collector.enabled = False
    profile.record_custom_operation("p2p", "send", 6, 9, 128)
    stats = profile.collector.get_all_stats()["p2p_send"]
    assert (stats["count"], stats["total_data_size"], stats["target_ranks"]) == (2, 48, [3])
    assert profile.wrap_operation("unknown", len) is len
