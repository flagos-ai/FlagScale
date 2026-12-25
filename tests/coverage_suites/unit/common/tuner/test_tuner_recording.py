# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.
"""Check the training log -> strategy -> persisted history path used by the tuner."""

import math

import pytest
from omegaconf import OmegaConf

from flagscale.runner.auto_tuner.record.recorder import Recorder


@pytest.fixture
def task(tmp_path):
    (tmp_path / "auto_tuner").mkdir()
    return OmegaConf.create(
        {"experiment": {"exp_dir": str(tmp_path), "auto_tuner": {"platform": {}}}}
    )


def write_logs(root, times, error=""):
    logs = root / "logs"
    attempt = logs / "details/host_0_localhost/time/default_run/attempt_0"
    for rank in ("0", "1"):
        (attempt / rank).mkdir(parents=True)
        (attempt / rank / "stdout.log").write_text(
            "initializing\n"
            if rank == "0"
            else "".join(
                f"iteration {step} | elapsed time per iteration (ms): {ms} |\n"
                for step, ms in enumerate(times, 1)
            )
        )
    (logs / "host_0.output").write_text(f"max reserved: 150.5\n{error}")
    (logs / "host_1.output").write_text("max reserved: 201.25\n")


@pytest.mark.parametrize(
    "times, expected", [([], None), ([120.5], 120.5), ([999, 100, 121], 110.5)]
)
def test_record_excludes_warmup_and_uses_peak_across_hosts(task, tmp_path, times, expected):
    write_logs(tmp_path, times)
    strategy = {"idx": 1}
    Recorder(task).record(task, strategy)
    assert strategy == {"idx": 1, "performance": expected, "max_mem": 201.25, "error": None}


@pytest.mark.parametrize("stopped", [False, True])
def test_out_of_memory_invalidates_earlier_timings_even_on_tuner_stop(task, tmp_path, stopped):
    write_logs(tmp_path, [30, 40], "RuntimeError: out of memory\n")
    strategy = {"idx": 1, "stopped_by_tuner": stopped}
    Recorder(task).record(task, strategy)
    assert strategy["performance"] is None
    assert strategy["max_mem"] == "OOM"
    assert "out of memory" in strategy["error"]


@pytest.mark.parametrize("order, best", [("ascend", 1), ("descend", 2)])
def test_history_round_trip_preserves_strategy_and_filters_pruned_runs(task, order, best):
    task.experiment.auto_tuner.performance = {"order": order}
    recorder = Recorder(task)
    assert recorder.read() == []
    history = [
        {"idx": idx, "performance": value, "pruned": idx == 4, "recompute": [1, 0], "tp": 2}
        for idx, value in enumerate((10.25, 12.5, None, 1.0), 1)
    ]
    recorder.save(history)
    restored = Recorder(task).read()
    assert [entry["idx"] for entry in restored] == [best, 3 - best, 3]
    assert restored[0] == history[best - 1]
    # Pandas may normalize a missing numeric CSV field to NaN.
    failed = restored[-1]["performance"]
    assert failed is None or math.isnan(failed)
