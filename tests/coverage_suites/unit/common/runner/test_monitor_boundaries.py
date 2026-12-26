# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Bounded, filesystem-backed tests for local training watchdogs."""

import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from flagscale.runner.elastic import monitor_launcher as elastic
from flagscale.runner.heartbeat import monitor as heartbeat
from flagscale.runner.tracing import monitor as tracing


@pytest.mark.parametrize("module", [heartbeat, tracing])
def test_tailer_keeps_only_complete_objects_across_rotation(module, tmp_path):
    name = "rank_2_pid_30" + (".heartbeat" if module is heartbeat else "") + ".jsonl"
    path = tmp_path / name
    reader = module.JsonlTailer(tmp_path)
    path.write_text('{"rank":2}\n[]\n{"iteration":')
    assert reader.poll() == [{"rank": 2}]
    assert reader.poll() == []
    if module is tracing:
        assert "partial_json_record" in reader.source_issues()[2, 30]
    with path.open("a") as output:
        output.write('5}\nbroken\n{"lost":')
    assert reader.poll() == [{"iteration": 5}]
    path.write_text('{"rank":3}\n')
    assert reader.poll() == [{"rank": 3}]
    path.unlink()
    assert reader.poll() == []
    if module is tracing:
        issues = reader.source_issues()[2, 30]
        assert "trace_file_missing" in issues
        assert "malformed_json_record" in issues
        assert "partial_json_record" not in issues


@pytest.mark.parametrize("module", [heartbeat, tracing])
@pytest.mark.parametrize("exit_code", [0, 7])
def test_completion_marker_honors_failure_grace_period(module, exit_code, monkeypatch, tmp_path):
    done = tmp_path / "done"
    done.write_text("pending")
    events = tmp_path / "events"
    events.mkdir()
    status = tmp_path / "status.json"
    report = tmp_path / "report.jsonl"
    cli = [
        "watch",
        "--run-id",
        "job",
        "--completion-file",
        str(done),
        "--scan-interval",
        "1",
        "--report-file",
        str(report),
        "--failure-grace-period",
        "2",
        "--nice",
        "0",
    ]
    if module is heartbeat:
        cli += [
            "--heartbeat-dir",
            str(events),
            "--status-file",
            str(status),
            "--expected-world-size",
            "1",
            "--initial-process-timeout",
            "1",
        ]
        (events / "rank_0_pid_8.heartbeat.jsonl").write_text(
            json.dumps(dict(run_id="job", event="process_start", rank=0, pid=8)) + "\n"
        )
    else:
        cli += ["--trace-dir", str(events), "--heartbeat-dir", str(tmp_path / "heartbeat")]
    sleeps = []

    def advance(dt):
        assert len(sleeps) < 4, "monitor ignored completion marker"
        done.write_text(str(exit_code))
        sleeps.append(dt)

    monkeypatch.setattr(
        module,
        "time",
        SimpleNamespace(
            monotonic=lambda: float(len(sleeps)),
            sleep=advance,
            time_ns=lambda: 10**9 * (100 + len(sleeps)),
        ),
    )
    monkeypatch.setattr(module, "signal", Mock())
    monkeypatch.setattr(sys, "argv", cli)
    assert module.main() == 0
    assert sleeps == [1.0] * (3 if exit_code else 1)
    assert report.is_file()
    if module is heartbeat:
        snapshot = json.loads(status.read_text())
        assert snapshot["run_id"] == "job"
        assert [rank["rank"] for rank in snapshot["ranks"]] == [0]
        if exit_code:
            findings = [json.loads(line) for line in report.read_text().splitlines()]
            assert len(findings) == 1
            assert findings[0]["rank"] == 0


@pytest.mark.parametrize(
    "module,flag",
    [
        (tracing, "--collective-timeout"),
        (heartbeat, "--expected-world-size"),
        (heartbeat, "--expected-node-count"),
        (heartbeat, "--process-timeout"),
    ],
)
def test_monitor_rejects_invalid_limits(module, flag, monkeypatch):
    argv = ["probe", "--report-file", "unused", "--run-id", "run", flag, "-1"]
    argv += (
        ["--trace-dir", "unused"]
        if module is tracing
        else ["--heartbeat-dir", "unused", "--status-file", "unused"]
    )
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit, match=flag):
        module.main()


@pytest.mark.parametrize("pid,expected", [(None, False), ("incomplete", False), ("123", True)])
def test_elastic_pid_file_must_be_readable_and_live(monkeypatch, tmp_path, pid, expected):
    path = tmp_path / "train.pid"
    if pid is not None:
        path.write_text(pid)
    ps = Mock(return_value=SimpleNamespace(returncode=0))
    monkeypatch.setattr(elastic.subprocess, "run", ps)
    runner = elastic.MonitorRunner({}, path)
    assert (runner._query_status() == elastic.JobStatus.RUNNING) == expected
    if expected:
        ps.assert_called_once_with(["ps", "-p", "123"], capture_output=True)
    else:
        ps.assert_not_called()


@pytest.mark.parametrize("timeout", [False, True])
def test_elastic_startup_timeout_and_clean_shutdown(timeout, tmp_path, monkeypatch):
    path = tmp_path / "job.pid"
    service = Mock()
    monkeypatch.setattr(elastic, "MonitorService", service)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "watch",
            "--log-dir",
            str(tmp_path),
            "--pid-file",
            str(path),
            "--host",
            "worker",
            "--node-rank",
            "3",
            "--interval",
            "7",
            "--ssh-port",
            "2222",
            "--no-shared-fs",
        ],
    )
    times = iter([0, 1, 62])

    def tick(dt):
        if dt == 1 and not timeout:
            path.write_text("456")

    monkeypatch.setattr(elastic, "time", SimpleNamespace(time=lambda: next(times), sleep=tick))
    ps = Mock(side_effect=[SimpleNamespace(returncode=0), SimpleNamespace(returncode=1)])
    monkeypatch.setattr(elastic.subprocess, "run", ps)
    if timeout:
        with pytest.raises(SystemExit) as err:
            elastic.main()
        assert err.value.code == 1
        service.assert_not_called()
    else:
        elastic.main()
        cfg, runner = service.call_args.args
        assert cfg.experiment.runner.no_shared_fs and cfg.experiment.runner.ssh_port == 2222
        assert service.call_args.kwargs == dict(host="worker", node_rank=3, interval=7)
        assert runner.pid_file_path == str(path)
        assert service.return_value.method_calls == [call.start_monitoring(), call.stop()]
        assert ps.call_count == 2
