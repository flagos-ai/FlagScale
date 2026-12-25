"""Exercise monitor status transitions and diagnostics with local files."""

import os
import time

from omegaconf import OmegaConf

from flagscale.runner.elastic.monitor_service import MonitorService
from flagscale.runner.utils import JobStatus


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
