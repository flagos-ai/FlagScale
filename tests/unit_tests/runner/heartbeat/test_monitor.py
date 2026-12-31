# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from flagscale.runner.heartbeat.health_reader import HardwareHealthIndex
from flagscale.runner.heartbeat.monitor import HeartbeatAnalyzer


def _event(event, **overrides):
    payload = {
        "event": event,
        "run_id": "run",
        "rank": 1,
        "local_rank": 1,
        "world_size": 2,
        "pid": 42,
        "hostname": "host-a",
        "cuda_visible_devices": "0,1",
        "assigned_gpu": {"visible_ordinal": 1, "device_token": "1"},
        "progress_seq": 0,
        "iteration": None,
        "phase": "setup",
    }
    payload.update(overrides)
    return payload


def _analyzer(**overrides):
    values = {
        "run_id": "run",
        "initial_process_timeout_s": 2,
        "process_timeout_s": 3,
        "initial_progress_timeout_s": 10,
        "progress_timeout_s": 3,
        "checkpoint_timeout_s": 20,
    }
    values.update(overrides)
    return HeartbeatAnalyzer(**values)


def test_advancing_training_hook_is_exposed_as_gpu_progress():
    analyzer = _analyzer()
    analyzer.ingest(_event("process_start"), observed_s=1.0)
    analyzer.ingest(
        _event("heartbeat", progress_seq=1, iteration=7, phase="train"),
        observed_s=1.5,
    )

    assert analyzer.scan(now_s=2.0, now_unix_ns=2_000_000_000) == []
    snapshot = analyzer.snapshot(now_s=2.0, now_unix_ns=2_000_000_000)
    rank = snapshot["ranks"][0]
    assert snapshot["health_scope"] == "gpu_training_progress_and_optional_hardware"
    assert snapshot["gpu_device_health"] == "not_collected"
    assert rank["process_liveness"] == "alive"
    assert rank["gpu_progress"] == "progressing"
    assert rank["iteration"] == 7
    assert rank["assigned_gpu"] == {"visible_ordinal": 1, "device_token": "1"}


def test_progress_timeout_includes_correlated_hardware_evidence():
    analyzer = _analyzer()
    analyzer.ingest(_event("process_start"), observed_s=1.0)
    analyzer.ingest(
        _event("heartbeat", progress_seq=1, iteration=7, phase="train"),
        observed_s=1.5,
    )
    analyzer.ingest(
        _event("heartbeat", progress_seq=1, iteration=7, phase="train"),
        observed_s=5.0,
    )
    hardware = HardwareHealthIndex(
        enabled=True,
        now_unix_ns=5_000_000_000,
        stale_after_s=30,
        snapshots=(
            {
                "hostname": "host-a",
                "collected_at_unix_ns": 4_000_000_000,
                "status": "unhealthy",
                "source": "nvidia-smi_nvml",
                "gpus": [{"index": 1, "uuid": "GPU-1", "status": "unhealthy"}],
            },
        ),
    )

    finding = analyzer.scan(5.0, 5_000_000_000, hardware)[0]

    assert finding["gpu_device_health"] == "unhealthy"
    assert finding["gpu_hardware"]["uuid"] == "GPU-1"


def test_live_process_with_unchanged_progress_reports_gpu_stall_once():
    analyzer = _analyzer()
    analyzer.ingest(_event("process_start"), observed_s=1.0)
    analyzer.ingest(
        _event("heartbeat", progress_seq=1, iteration=7, phase="train"),
        observed_s=1.5,
    )
    # The CPU publisher remains alive, but the training hook sequence does not advance.
    analyzer.ingest(
        _event("heartbeat", progress_seq=1, iteration=7, phase="train"),
        observed_s=5.0,
    )

    findings = analyzer.scan(now_s=5.0, now_unix_ns=5_000_000_000)
    assert [finding["finding_type"] for finding in findings] == ["gpu_progress_timeout"]
    assert findings[0]["reason"] == "rank_alive_but_gpu_progress_not_advancing"
    assert findings[0]["process_liveness"] == "alive"
    assert findings[0]["gpu_device_health"] == "not_collected"
    assert analyzer.scan(now_s=6.0, now_unix_ns=6_000_000_000) == []


def test_process_heartbeat_timeout_is_reported_again_after_recovery():
    analyzer = _analyzer()
    analyzer.ingest(_event("process_start"), observed_s=1.0)
    analyzer.ingest(
        _event("heartbeat", progress_seq=1, iteration=1, phase="train"),
        observed_s=1.5,
    )

    first_findings = analyzer.scan(now_s=5.0, now_unix_ns=5_000_000_000)
    assert [finding["finding_type"] for finding in first_findings] == [
        "rank_process_heartbeat_timeout"
    ]
    assert first_findings[0]["pid"] == 42
    assert first_findings[0]["timeout_type"] == "subsequent_process_heartbeat"
    assert first_findings[0]["phase"] == "train"
    assert first_findings[0]["timeout_s"] == 3

    analyzer.ingest(
        _event("heartbeat", progress_seq=2, iteration=2, phase="train"),
        observed_s=5.5,
    )
    assert analyzer.scan(now_s=6.0, now_unix_ns=6_000_000_000) == []

    second_findings = analyzer.scan(now_s=9.0, now_unix_ns=9_000_000_000)
    assert [finding["finding_type"] for finding in second_findings] == [
        "rank_process_heartbeat_timeout"
    ]
    assert second_findings[0]["pid"] == 42
    assert second_findings[0]["timeout_type"] == "subsequent_process_heartbeat"


def test_gpu_progress_timeout_is_reported_again_after_recovery():
    analyzer = _analyzer()
    analyzer.ingest(_event("process_start"), observed_s=1.0)
    analyzer.ingest(
        _event("heartbeat", progress_seq=1, iteration=1, phase="train"),
        observed_s=1.5,
    )
    analyzer.ingest(
        _event("heartbeat", progress_seq=1, iteration=1, phase="train"),
        observed_s=5.0,
    )

    first_findings = analyzer.scan(now_s=5.0, now_unix_ns=5_000_000_000)
    assert [finding["finding_type"] for finding in first_findings] == ["gpu_progress_timeout"]
    assert first_findings[0]["pid"] == 42
    assert first_findings[0]["timeout_type"] == "subsequent_gpu_progress"

    analyzer.ingest(
        _event("heartbeat", progress_seq=2, iteration=2, phase="train"),
        observed_s=5.5,
    )
    assert analyzer.scan(now_s=6.0, now_unix_ns=6_000_000_000) == []
    analyzer.ingest(
        _event("heartbeat", progress_seq=2, iteration=2, phase="train"),
        observed_s=9.0,
    )

    second_findings = analyzer.scan(now_s=9.0, now_unix_ns=9_000_000_000)
    assert [finding["finding_type"] for finding in second_findings] == ["gpu_progress_timeout"]
    assert second_findings[0]["pid"] == 42
    assert second_findings[0]["timeout_type"] == "subsequent_gpu_progress"


def test_stale_process_suppresses_secondary_gpu_progress_finding():
    analyzer = _analyzer()
    analyzer.ingest(_event("process_start"), observed_s=1.0)
    analyzer.ingest(
        _event("heartbeat", progress_seq=1, iteration=1, phase="train"),
        observed_s=1.5,
    )

    findings = analyzer.scan(now_s=5.0, now_unix_ns=5_000_000_000)
    assert [finding["finding_type"] for finding in findings] == ["rank_process_heartbeat_timeout"]


def test_normal_process_end_suppresses_teardown_timeouts():
    analyzer = _analyzer()
    analyzer.ingest(_event("process_start"), observed_s=1.0)
    analyzer.ingest(
        _event("process_end", progress_seq=1, iteration=1, phase="train"),
        observed_s=1.5,
    )

    assert analyzer.scan(now_s=10.0, now_unix_ns=10_000_000_000) == []
    rank = analyzer.snapshot(10.0, 10_000_000_000)["ranks"][0]
    assert rank["process_liveness"] == "exited"
    assert rank["gpu_progress"] == "completed"


def test_checkpoint_phase_uses_longer_progress_timeout():
    analyzer = _analyzer()
    analyzer.ingest(_event("process_start"), observed_s=1.0)
    analyzer.ingest(_event("heartbeat", progress_seq=1, phase="checkpointing"), observed_s=1.5)
    analyzer.ingest(_event("heartbeat", progress_seq=1, phase="checkpointing"), observed_s=10.0)

    assert analyzer.scan(now_s=10.0, now_unix_ns=10_000_000_000) == []


def test_checkpoint_phase_uses_longer_process_timeout():
    analyzer = _analyzer()
    analyzer.ingest(_event("process_start"), observed_s=1.0)
    analyzer.ingest(
        _event("heartbeat", progress_seq=1, phase="checkpointing"),
        observed_s=1.5,
    )

    assert analyzer.scan(now_s=5.0, now_unix_ns=5_000_000_000) == []
    rank = analyzer.snapshot(5.0, 5_000_000_000)["ranks"][0]
    assert rank["phase"] == "checkpointing"
    assert rank["process_liveness"] == "alive"


def test_checkpoint_process_timeout_is_reported_after_checkpoint_threshold():
    analyzer = _analyzer()
    analyzer.ingest(_event("process_start"), observed_s=1.0)
    analyzer.ingest(
        _event("heartbeat", progress_seq=1, phase="checkpointing"),
        observed_s=1.5,
    )

    findings = analyzer.scan(now_s=22.0, now_unix_ns=22_000_000_000)

    assert [finding["finding_type"] for finding in findings] == ["rank_process_heartbeat_timeout"]
    assert findings[0]["phase"] == "checkpointing"
    assert findings[0]["timeout_s"] == 20
    assert findings[0]["heartbeat_age_s"] == 20.5
    rank = analyzer.snapshot(22.0, 22_000_000_000)["ranks"][0]
    assert rank["process_liveness"] == "stale"


def test_checkpoint_phase_does_not_extend_initial_process_timeout():
    analyzer = _analyzer()
    analyzer.ingest(_event("process_start", phase="checkpointing"), observed_s=1.0)

    findings = analyzer.scan(now_s=4.0, now_unix_ns=4_000_000_000)

    assert [finding["finding_type"] for finding in findings] == ["rank_process_heartbeat_timeout"]
    assert findings[0]["timeout_type"] == "initial_process_heartbeat"
    assert findings[0]["phase"] == "checkpointing"
    assert findings[0]["timeout_s"] == 2


def test_explicit_checkpoint_lifecycle_controls_monitor_phase():
    analyzer = _analyzer()
    analyzer.ingest(_event("process_start"), observed_s=1.0)
    analyzer.ingest(
        _event("heartbeat", progress_seq=1, iteration=17, phase="train"),
        observed_s=1.5,
    )
    analyzer.ingest(
        _event(
            "checkpoint_start",
            progress_seq=1,
            iteration=17,
            phase="checkpointing",
            checkpoint_active=True,
            checkpoint_id="iteration-17-1",
        ),
        observed_s=2.0,
    )

    assert analyzer.scan(now_s=5.5, now_unix_ns=5_500_000_000) == []
    active = analyzer.snapshot(5.5, 5_500_000_000)["ranks"][0]
    assert active["phase"] == "checkpointing"
    assert active["checkpoint_active"] is True
    assert active["checkpoint_id"] == "iteration-17-1"

    analyzer.ingest(
        _event(
            "checkpoint_end",
            progress_seq=2,
            iteration=17,
            phase="train",
            checkpoint_active=False,
            checkpoint_id="iteration-17-1",
        ),
        observed_s=6.0,
    )
    completed = analyzer.snapshot(6.0, 6_000_000_000)["ranks"][0]
    assert completed["phase"] == "train"
    assert completed["checkpoint_active"] is False
    assert completed["checkpoint_id"] == "iteration-17-1"


def test_stale_checkpoint_end_does_not_close_newer_checkpoint():
    analyzer = _analyzer()
    analyzer.ingest(_event("process_start"), observed_s=1.0)
    analyzer.ingest(
        _event(
            "checkpoint_start",
            phase="checkpointing",
            checkpoint_active=True,
            checkpoint_id="iteration-18-2",
        ),
        observed_s=2.0,
    )
    analyzer.ingest(
        _event(
            "checkpoint_end",
            phase="train",
            checkpoint_active=False,
            checkpoint_id="iteration-17-1",
        ),
        observed_s=2.5,
    )

    rank = analyzer.snapshot(2.5, 2_500_000_000)["ranks"][0]
    assert rank["phase"] == "checkpointing"
    assert rank["checkpoint_active"] is True
    assert rank["checkpoint_id"] == "iteration-18-2"


def test_rank_that_never_started_is_detected_from_expected_world_size():
    analyzer = _analyzer(expected_world_size=2, monitor_started_s=1)
    analyzer.ingest(_event("heartbeat", rank=0, local_rank=0), observed_s=1.5)

    findings = analyzer.scan(now_s=4, now_unix_ns=4_000_000_000)
    assert [finding["rank"] for finding in findings] == [1]
    assert findings[0]["reason"] == "rank_process_heartbeat_never_observed"


def test_interruptions_keep_real_timeout_without_attributing_a_cause(tmp_path, monkeypatch):
    import json
    import subprocess

    from flagscale.runner.heartbeat import monitor
    from flagscale.runner.tracing.stop_evidence import request_line

    monkeypatch.setattr(monitor.signal, "signal", lambda *_: None)
    for kind in ("requested", "stale", "natural", "fast", "failed", "cleanup"):
        directory = tmp_path / ("dir with spaces " + kind)
        directory.mkdir()
        findings = directory / "findings.jsonl"
        (directory / "done").write_text("1" if kind in ("failed", "cleanup") else "0")
        if kind not in ("natural", "failed"):
            for _ in range(2):
                subprocess.run(
                    ["bash", "-ec", request_line(directory, "old" if kind == "stale" else "run")],
                    check=True,
                )
        args = monitor.build_parser().parse_args(
            [
                "--heartbeat-dir",
                str(directory),
                "--status-file",
                str(directory / "status.json"),
                "--run-id",
                "run",
                "--nice",
                "0",
                "--report-file",
                str(findings),
                "--completion-file",
                str(directory / "done"),
                "--expected-world-size",
                "1",
                "--initial-process-timeout",
                "0" if kind in ("requested", "stale", "failed", "cleanup") else "120",
                "--failure-grace-period",
                "0",
            ]
        )
        assert monitor.run_monitor(args) == 0
        rows = [json.loads(line) for line in findings.read_text().splitlines()]
        interrupted = kind in ("requested", "fast", "failed", "cleanup")
        assert sum(row["finding_type"] == "training_interrupted" for row in rows) == int(
            interrupted
        )
        assert sum("timeout_type" in row for row in rows) == int(kind not in ("natural", "fast"))
        for field in ("manual_stop", "人为停止", "stop_reason", "stop_label", "planned_stop"):
            assert field not in findings.read_text()
