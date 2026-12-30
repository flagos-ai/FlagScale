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

import json

from flagscale.runner.tracing.monitor import JsonlTailer, _completion_exit_code


def test_jsonl_tailer_waits_for_a_complete_line(tmp_path):
    path = tmp_path / "rank_0_pid_10.jsonl"
    path.write_text('{"event":"heartbeat"', encoding="utf-8")
    tailer = JsonlTailer(tmp_path)

    assert tailer.poll() == []
    assert tailer.source_issues() == {(0, 10): ("partial_json_record",)}

    with path.open("a", encoding="utf-8") as file_obj:
        file_obj.write(',"run_id":"r"}\n')
    assert tailer.poll() == [{"event": "heartbeat", "run_id": "r"}]
    assert tailer.source_issues() == {(0, 10): ()}


def test_jsonl_tailer_records_malformed_source_data(tmp_path):
    path = tmp_path / "rank_1_pid_11.jsonl"
    path.write_text("not-json\n", encoding="utf-8")
    tailer = JsonlTailer(tmp_path)

    assert tailer.poll() == []
    assert tailer.source_issues() == {(1, 11): ("malformed_json_record",)}


def test_jsonl_tailer_ignores_reports_and_reads_only_new_events(tmp_path):
    trace = tmp_path / "rank_0_pid_10.jsonl"
    trace.write_text(json.dumps({"event": "process_start"}) + "\n", encoding="utf-8")
    (tmp_path / "findings.jsonl").write_text("{}\n", encoding="utf-8")
    tailer = JsonlTailer(tmp_path)

    assert tailer.poll() == [{"event": "process_start"}]
    assert tailer.poll() == []


def test_completion_exit_code_accepts_success_and_failure(tmp_path):
    completion = tmp_path / "training.exit_code"
    assert _completion_exit_code(completion) is None
    completion.write_text("0\n", encoding="utf-8")
    assert _completion_exit_code(completion) == 0
    completion.write_text("17\n", encoding="utf-8")
    assert _completion_exit_code(completion) == 17


def test_final_scan_respects_stop_identity_and_keeps_real_failures(tmp_path, monkeypatch):
    from flagscale.runner.tracing import monitor
    from flagscale.runner.tracing.stop_evidence import record_stop

    monkeypatch.setattr(monitor.signal, "signal", lambda *args: None)
    for marker in ("old", "job"):
        directory = tmp_path / marker
        record_stop(directory, marker, 0, "stop_requested")
        (directory / "done").write_text("1")
        for rank in (0, 1):
            row = dict(
                event="nccl_call",
                run_id="job",
                rank=rank,
                pid=10 + rank,
                comm_rank=rank,
                comm_nranks=2,
                comm_uid_hash="comm",
                comm_seq=1,
                call_seq=1,
                api="ncclAllReduce",
                phase="enter",
            )
            (directory / f"rank_{rank}_pid_{10 + rank}.jsonl").write_text(json.dumps(row) + "\n")
        report = directory / "report"
        args = monitor.build_parser().parse_args(
            [
                "--trace-dir",
                str(directory),
                "--run-id",
                "job",
                "--nice",
                "0",
                "--report-file",
                str(report),
                "--completion-file",
                str(directory / "done"),
                "--missing-exit-timeout",
                "0",
                "--failure-grace-period",
                "0",
            ]
        )
        assert monitor.run_monitor(args) == 0
        rows = [json.loads(s) for s in report.read_text().splitlines()]
        # A nonzero exit and a stop request may race. Report one interruption
        # in either order, preserving the independent collective diagnosis.
        assert [row["hang_type"] for row in rows] == [
            "collective_all_ranks_stuck",
            "training_interrupted",
        ]
        _assert_no_stop_attribution(report)


def _assert_no_stop_attribution(report):
    for field in ("manual_stop", "人为停止", "stop_reason", "stop_label", "planned_stop"):
        assert field not in report.read_text()


def test_sealed_collectors_do_not_cancel_failure_grace(tmp_path, monkeypatch):
    from flagscale.runner.tracing import monitor
    from flagscale.runner.tracing.retention_monitor import LiveNodes
    from flagscale.runner.tracing.stop_evidence import record_stop

    monkeypatch.setattr(monitor.signal, "signal", lambda *args: None)
    for reason in ("failed", "failed_peer", "planned"):
        directory = tmp_path / reason
        (directory / "retention").mkdir(parents=True)
        (directory / "done").write_text("0" if reason == "failed_peer" else "1")
        if reason == "planned":
            record_stop(directory, "job", 0, "stop_requested")
        triggers = []

        class Endpoint:
            def request(self, op, **payload):
                if op == "poll":
                    rows = [
                        dict(
                            event="nccl_call",
                            run_id="job",
                            rank=r,
                            pid=10 + r,
                            comm_rank=r,
                            comm_nranks=2,
                            comm_uid_hash="comm",
                            comm_seq=1,
                            call_seq=1,
                            api="ncclAllReduce",
                            phase="enter",
                        )
                        for r in (0, 1)
                    ]
                    rows.append(dict(rows[0], phase="exit"))
                    return dict(
                        status=dict(
                            sealed=True,
                            training_failed=reason == "failed_peer",
                            sources=[(0, 10, "h"), (1, 11, "h")],
                            bridge_sources=[("h", 10), ("h", 11)],
                            loss={},
                            last_sequence=3,
                        ),
                        first=1,
                        last=3,
                        events=rows[payload["cursor"] :],
                    )
                if op == "incident":
                    triggers.append(payload["trigger"]["kind"])
                    return {"generation": 1}
                if op == "incident_status":
                    return {"persisted": 1}
                return {}

        monkeypatch.setattr(LiveNodes, "_client", lambda self, n: Endpoint())
        report = directory / "report"
        args = monitor.build_parser().parse_args(
            [
                "--trace-dir",
                str(directory),
                "--run-id",
                "job",
                "--nice",
                "0",
                "--retention-nodes",
                "1",
                "--local-processes",
                "2",
                "--scan-interval",
                "0.01",
                "--report-file",
                str(report),
                "--completion-file",
                str(directory / "done"),
                "--missing-exit-timeout",
                "0.025",
                "--failure-grace-period",
                "0.05",
                "--shutdown-timeout",
                "0.25",
            ]
        )
        assert monitor.run_monitor(args) == 0
        found = [json.loads(s)["hang_type"] for s in report.read_text().splitlines()]
        assert found.count("training_interrupted") == 1
        if reason == "planned":
            assert set(found) <= {"training_interrupted", "collective_missing_exit"}
        else:
            assert found.count("collective_missing_exit") == 1
        assert set(triggers) == set(found) - {"training_interrupted"}
        _assert_no_stop_attribution(report)


def test_fast_stop_warns_once_without_inventing_a_hang(tmp_path, monkeypatch):
    from flagscale.runner.tracing import monitor
    from flagscale.runner.tracing.stop_evidence import record_stop

    monkeypatch.setattr(monitor.signal, "signal", lambda *_: None)
    (tmp_path / "done").write_text("0")
    report = tmp_path / "findings.jsonl"
    first = dict(run_id="job", hang_type="collective_missing_exit")
    report.write_text(json.dumps(first) + "\n")
    for node in (0, 1):
        record_stop(tmp_path, "job", node, "stop_requested")
    args = monitor.build_parser().parse_args(
        [
            "--trace-dir",
            str(tmp_path),
            "--run-id",
            "job",
            "--report-file",
            str(report),
            "--completion-file",
            str(tmp_path / "done"),
            "--nice",
            "0",
        ]
    )
    assert monitor.run_monitor(args) == 0
    before, stop = [json.loads(line) for line in report.read_text().splitlines()]
    assert before == first
    assert stop["hang_type"] == "training_interrupted"
    assert stop["comm_seq"] == -1 and "rank" not in stop["details"]
    _assert_no_stop_attribution(report)


def test_success_with_stale_stop_does_not_warn(tmp_path, monkeypatch):
    from flagscale.runner.tracing import monitor
    from flagscale.runner.tracing.stop_evidence import record_stop

    monkeypatch.setattr(monitor.signal, "signal", lambda *_: None)
    record_stop(tmp_path, "previous", 0, "stop_requested")
    (tmp_path / "done").write_text("0")
    report = tmp_path / "findings.jsonl"
    args = monitor.build_parser().parse_args(
        [
            "--trace-dir",
            str(tmp_path),
            "--run-id",
            "job",
            "--report-file",
            str(report),
            "--completion-file",
            str(tmp_path / "done"),
            "--nice",
            "0",
        ]
    )
    args.drain_timeout = 0
    assert monitor.run_monitor(args) == 0
    assert not report.read_text()
