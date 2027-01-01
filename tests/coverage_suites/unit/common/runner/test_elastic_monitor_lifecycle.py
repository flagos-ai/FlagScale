"""Exercise monitor status transitions and diagnostics with local files."""

import os
import time
from pathlib import Path
from unittest.mock import Mock

import pytest
from omegaconf import OmegaConf

from flagscale.runner.elastic import monitor_service
from flagscale.runner.elastic.monitor_service import MonitorService
from flagscale.runner.utils import JobStatus


@pytest.fixture(autouse=True)
def isolate_monitor_signals(monkeypatch):
    # MonitorService installs SIGINT/SIGTERM handlers that outlive the monitor thread.
    monkeypatch.setattr(monitor_service, "signal", Mock())


def _config(tmp_path, timeout=1800):
    return OmegaConf.create(
        {
            "experiment": {"runner": {"hang_detection_timeout": timeout}},
            "train": {
                "system": {
                    "logging": {
                        "log_dir": str(tmp_path / "logs"),
                        "pids_dir": str(tmp_path / "pids"),
                    }
                }
            },
        }
    )


class Runner:
    resources = None

    def __init__(self, status=JobStatus.RUNNING):
        self.status = status

    def _query_status(self):
        return self.status


def test_monitor_logs_status_and_stops_after_completed(tmp_path):
    runner = Runner(JobStatus.COMPLETED_OR_IDLE)
    service = MonitorService(_config(tmp_path, 1), runner, interval=0.01)
    service.start_monitoring()
    deadline = time.time() + 2
    while service.is_running and time.time() < deadline:
        time.sleep(0.01)
    service.stop()
    status = (tmp_path / "logs/monitor/status.log").read_text()
    assert "COMPLETED_OR_IDLE" in status
    assert service.is_running is False


def test_monitor_detects_manual_kill_and_writes_local_diagnostic(tmp_path):
    runner = Runner(JobStatus.RUNNING)
    service = MonitorService(_config(tmp_path), runner, interval=1)
    service._check_for_manual_kill(JobStatus.RUNNING)
    pids_dir = tmp_path / "pids"
    pids_dir.mkdir()
    (pids_dir / "host_0_localhost.pid").write_text("99999999")
    service.process_start_time -= 400
    service._check_for_manual_kill(JobStatus.COMPLETED_OR_IDLE)
    report = tmp_path / "logs/monitor/host_0_localhost_diagnostic.txt"
    assert report.exists() and "MANUAL KILL DETECTED" in report.read_text()


def test_monitor_hang_detection_and_diagnostic_use_shared_log(tmp_path):
    cfg = _config(tmp_path, timeout=1)
    runner = Runner()
    service = MonitorService(cfg, runner, interval=1)
    log = tmp_path / "logs/host_0_localhost.output"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text("stalled\n")
    old = time.time() - 10
    os.utime(log, (old, old))
    assert service._check_log_hang("localhost", 0)
    service._check_and_report_hang()
    report = tmp_path / "logs/monitor/host_0_localhost_diagnostic.txt"
    assert "HangError" in report.read_text() and "host_0_localhost.output" in report.read_text()


def test_worker_diagnostics_prefer_current_log_and_isolate_bad_hosts(tmp_path, monkeypatch):
    runner = Runner()
    runner.resources = {"head": {}, "worker": {}}
    config = _config(tmp_path)
    logs = tmp_path / "logs"
    monitor = MonitorService(config, runner)
    collected = Mock(side_effect=[OSError("head offline"), "worker.log"])
    report = Mock(return_value="done")
    monkeypatch.setattr(monitor_service, "collect_logs", collected)
    monkeypatch.setattr(monitor_service, "generate_diagnostic_report", report)
    monitor._collect_logs()
    assert [c.args[1:3] for c in collected.call_args_list] == [("head", 0), ("worker", 1)]

    source = logs / "host_1_worker.output"
    source.write_text("worker")
    monitor._generate_diagnostics()
    assert report.call_count == 1
    assert report.call_args.args[1:] == ("worker", 1, str(source))
    current = Path(monitor.monitor_log_dir) / "host_1_worker_current.log"
    current.write_text("latest")
    monitor._generate_diagnostics()
    assert report.call_args.args[3] == str(current)
    monitor._write_manual_kill_diagnostic()
    for rank, host in enumerate(runner.resources):
        path = logs / "monitor" / f"host_{rank}_{host}_diagnostic.txt"
        assert "MANUAL KILL DETECTED" in path.read_text()


def test_monitor_handles_node_local_and_unallocated_jobs(tmp_path, monkeypatch):
    config = _config(tmp_path)
    config.experiment.runner.no_shared_fs = True
    for host, rank in [("worker", 3), (None, None)]:
        service = MonitorService(config, Runner(), host=host, node_rank=rank)
        output = tmp_path / "logs" / "host.output"
        output.write_text("local")
        collect, report = Mock(), Mock()
        monkeypatch.setattr(monitor_service, "collect_logs", collect)
        monkeypatch.setattr(monitor_service, "generate_diagnostic_report", report)
        service._collect_logs()
        service._generate_diagnostics()
        expected = (host or "localhost", rank or 0)
        assert collect.call_args.args[1:3] == expected
        assert report.call_args.args[1:] == (*expected, str(output))
