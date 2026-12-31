# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Follow tuning trials through monitoring, persistence, and restart."""

import logging
from pathlib import Path
from unittest.mock import Mock

import pytest
from omegaconf import OmegaConf

from flagscale.runner.auto_tuner import tuner, tuner_train
from flagscale.runner.auto_tuner.tuner_train import TrainAutoTuner
from flagscale.runner.utils import JobStatus


class Clock:
    def __init__(self):
        self.now = 1700000000

    def time(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


@pytest.fixture
def config(tmp_path, monkeypatch):
    monkeypatch.delenv("AIRS_SWITCH", raising=False)
    clock = Clock()
    monkeypatch.setattr(tuner_train, "time", clock)
    monkeypatch.setattr(tuner, "time", clock)
    logger = logging.getLogger("FlagScale-AutoTuner")
    level = logger.level
    handlers = set(logger.handlers)
    try:
        yield OmegaConf.create(
            {
                "action": "auto_tune",
                "experiment": {
                    "exp_dir": str(tmp_path),
                    "runner": {"nproc_per_node": 1, "enable_monitoring": True},
                    "auto_tuner": {
                        "space": {"use_recompute": [False], "micro_batch_size": [1]},
                        "control": {"interval": 2, "max_time": 2, "max_time_per_task": 4},
                    },
                },
                "train": {
                    "system": {"logging": {"log_interval": 10}, "checkpoint": {"load": "resume"}},
                    "model": {
                        "num_layers": 4,
                        "num_attention_heads": 2,
                        "hidden_size": 32,
                        "seq_length": 128,
                        "global_batch_size": 2,
                        "train_samples": 100,
                        "optimizer": {"lr_scheduler": {"lr_warmup_samples": 10}},
                    },
                },
            }
        )
    finally:
        for handler in set(logger.handlers) - handlers:
            logger.removeHandler(handler)
            handler.close()
        logger.setLevel(level)


@pytest.mark.parametrize("oom", [False, True])
def test_tuning_budget_preserves_trial_and_only_relaunches_measured_strategy(
    config, monkeypatch, oom
):
    tuner_instance = TrainAutoTuner(config)
    trial = Mock()
    trial.launcher._query_status.return_value = JobStatus.COMPLETED_OR_IDLE
    final = Mock()
    launch = Mock(side_effect=[trial, final])
    monkeypatch.setattr(tuner_train, "FLAGSCALE_USE_V1", True)
    monkeypatch.setattr(tuner_train, "SSHTrainRunner", launch)
    logs = Path(config.experiment.exp_dir) / "auto_tuner/task_1/logs"
    attempt = logs / "details/host_0_worker/time/job/attempt_0/0"
    attempt.mkdir(parents=True)
    (attempt / "stdout.log").write_text("elapsed time per iteration (ms): 12.25\n")
    (logs / "host_0.output").write_text(
        "Error: out of memory\n" if oom else "max reserved: 234.5\n"
    )

    if oom:
        with pytest.raises(ValueError, match="No strategy can run"):
            tuner_instance.tune()
        assert tuner_instance.get_best() is None
        assert launch.call_count == 1
    else:
        tuner_instance.tune()
        assert tuner_instance.get_best()["performance"] == 12.25
        final.run.assert_called_once_with(monitor=True, interval=60, enable_monitoring=True)
        best = launch.call_args.args[0]
        assert best.action == "run"
        assert best.train.model.train_samples == 100 and best.train.model.micro_batch_size == 1
        assert best.train.system.checkpoint.load == "resume"

    trial.run.assert_called_once_with(enable_monitoring=True)
    trial_config = launch.call_args_list[0].args[0]
    assert trial_config.train.model.train_iters == 5
    assert "load" not in trial_config.train.system.checkpoint
    history = tuner_instance.recorder.read()
    assert len(history) == 1
    assert history[0]["elapsed_time"] == 3
    assert history[0]["max_mem"] == ("OOM" if oom else 234.5)


@pytest.mark.parametrize("v1", [True, False])
@pytest.mark.parametrize(
    "idx, states, children, elapsed, stopped",
    [
        (1, ["RUNNING", "COMPLETED_OR_IDLE"], [True], 5, False),
        (2, ["RUNNING"], [True], 5, True),
        (1, ["RUNNING", "RUNNING"], [True, False], 5, True),
        (1, ["TRANSITIONAL", "RUNNING", "COMPLETED_OR_IDLE"], [False, True], 7, False),
    ],
)
def test_monitor_distinguishes_warmup_from_timeout_and_worker_loss(
    config, monkeypatch, v1, idx, states, children, elapsed, stopped
):
    instance = TrainAutoTuner(config)
    runner = Mock()
    monkeypatch.setattr(tuner_train, "FLAGSCALE_USE_V1", v1)
    monkeypatch.setattr(tuner_train, "SSHTrainRunner", Mock(return_value=runner))
    status = runner.launcher if v1 else runner
    status._query_status.side_effect = [JobStatus[state] for state in states]
    status._query_sub_process_status.side_effect = children
    instance.gen()
    instance.idx = instance.cur_strategy["idx"] = idx
    instance.run()
    instance.monitor()
    assert status._query_status.call_count == len(states)
    assert instance.cur_strategy["elapsed_time"] == elapsed
    assert instance.cur_strategy.get("stopped_by_tuner", False) is stopped
    assert runner.stop.call_count == int(stopped)


def test_restart_keeps_finished_trials_and_rejects_configuration_drift(config, tmp_path):
    instance = TrainAutoTuner(config)
    instance.recorder.save([{"idx": 1, "performance": 18.5}])
    root = tmp_path / "auto_tuner"
    instance.logger.info("Searching 1 / 4 strategy, Pruned 0 strategy.")
    instance.logger.info("Searching 3 / 4 strategy, Pruned 1 strategy.")
    for index in (1, 2):
        path = root / f"task_{index}"
        path.mkdir()
        (path / "output").write_text("log")
    resumed = TrainAutoTuner(config)
    assert resumed.history == [{"idx": 1, "performance": 18.5}]
    assert resumed.idx == 1 and resumed.pruner.pruned_count == 1
    assert (root / "task_1/output").read_text() == "log"
    assert not (root / "task_2").exists()
    config.train.model.num_layers = 8
    with pytest.raises(AssertionError, match="configuration file has changed"):
        TrainAutoTuner(config)
    assert (root / "task_1/output").exists()
