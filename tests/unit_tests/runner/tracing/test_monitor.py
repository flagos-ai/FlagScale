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
        results = [json.loads(s)["hang_type"] for s in report.read_text().splitlines()]
        assert results == (["collective_all_ranks_stuck"] if marker == "old" else [])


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
        assert found == ([] if reason == "planned" else ["collective_missing_exit"])
        assert set(triggers) == set(found)
