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

from flagscale.runner.tracing.analyzer import TraceAnalyzer

RUN_ID = "run-1"
COMM = "0123456789abcdef"


def _event(event_type, **overrides):
    event = {
        "schema_version": 1,
        "event": event_type,
        "run_id": RUN_ID,
        "timestamp_unix_ns": 1_000_000_000,
        "timestamp_mono_ns": 1_000_000_000,
        "rank": 0,
        "pid": 10,
        "comm_uid_hash": COMM,
        "comm_rank": 0,
        "comm_nranks": 2,
        "comm_seq": 7,
        "api": "ncclAllReduce",
        "phase": "enter",
        "count": 1024,
        "datatype": 6,
        "op": 0,
        "root": -1,
        "result": 0,
        "call_seq": 1,
    }
    event.update(overrides)
    return event


def _ingest(analyzer, event, observed=1.0, unix_ns=1_000_000_000):
    return analyzer.ingest(
        event,
        observed_monotonic_s=observed,
        observed_unix_ns=unix_ns,
    )


def _ingest_probe_source(analyzer, rank, pid=10):
    _ingest(analyzer, _event("process_start", rank=rank, pid=pid))
    _ingest(analyzer, _event("probe_status", rank=rank, pid=pid, dropped_events=0))


def test_missing_enter_with_heartbeat_only_has_unknown_trace_coverage():
    analyzer = TraceAnalyzer(run_id=RUN_ID, collective_timeout_s=2)
    _ingest(analyzer, _event("comm_init", rank=1, comm_rank=1))
    _ingest(analyzer, _event("heartbeat", rank=1))
    _ingest(analyzer, _event("nccl_call", rank=0, comm_rank=0))
    (finding,) = analyzer.scan(now_monotonic_s=5, now_unix_ns=5_000_000_000)
    assert finding.details["reason"] == "trace_source_unavailable"
    assert finding.details["confidence"] == "unknown"


def test_missing_enter_reports_live_missing_rank_without_claiming_crash():
    analyzer = TraceAnalyzer(
        run_id=RUN_ID,
        heartbeat_timeout_s=10,
        collective_timeout_s=5,
    )
    _ingest(analyzer, _event("comm_init", rank=0, comm_rank=0))
    _ingest(analyzer, _event("comm_init", rank=1, comm_rank=1))
    _ingest_probe_source(analyzer, rank=1)
    _ingest(
        analyzer,
        _event(
            "heartbeat",
            rank=1,
            last_nccl_api="ncclAllReduce",
            last_nccl_phase="exit",
            last_nccl_seq=6,
            last_progress_mono_ns=900_000_000,
        ),
        observed=2.0,
        unix_ns=1_000_000_000,
    )
    _ingest(analyzer, _event("nccl_call", rank=0, comm_rank=0), observed=2.0)

    findings = analyzer.scan(now_monotonic_s=8.0, now_unix_ns=8_000_000_000)

    assert len(findings) == 1
    finding = findings[0]
    assert finding.hang_type == "collective_missing_enter"
    assert finding.details["missing_comm_ranks"] == [1]
    assert finding.details["reason"] == "rank_alive_but_not_entered"
    assert finding.details["trace_source_coverage"] == "sufficient"
    assert finding.details["missing_rank_status"][0]["heartbeat"] == "alive"
    assert finding.details["missing_rank_status"][0]["trace_source"]["status"] == "available"


def test_missing_enter_correlates_a_stale_heartbeat_as_suspected_crash():
    analyzer = TraceAnalyzer(
        run_id=RUN_ID,
        heartbeat_timeout_s=3,
        collective_timeout_s=2,
    )
    _ingest(analyzer, _event("comm_init", rank=1, comm_rank=1))
    _ingest_probe_source(analyzer, rank=1)
    _ingest(analyzer, _event("heartbeat", rank=1), observed=1.0)
    _ingest(analyzer, _event("nccl_call", rank=0, comm_rank=0), observed=1.0)

    findings = analyzer.scan(now_monotonic_s=5.0, now_unix_ns=5_000_000_000)

    assert findings[0].details["reason"] == "rank_exit_or_crash_suspected"
    assert findings[0].details["confidence"] == "suspected"


def test_api_mismatch_is_reported_without_missing_enter_when_all_ranks_enter():
    analyzer = TraceAnalyzer(run_id=RUN_ID, collective_timeout_s=1)
    _ingest(analyzer, _event("nccl_call", comm_rank=0, rank=0), observed=1.0)
    _ingest(
        analyzer,
        _event("nccl_call", comm_rank=1, rank=1, api="ncclBroadcast", root=0),
        observed=1.0,
    )

    findings = analyzer.scan(now_monotonic_s=3.0, now_unix_ns=3_000_000_000)
    assert [finding.hang_type for finding in findings] == ["collective_signature_mismatch"]
    assert findings[0].details["mismatch_type"] == "api_mismatch"

    assert analyzer.scan(now_monotonic_s=10.0, now_unix_ns=10_000_000_000) == []


def test_api_mismatch_does_not_hide_a_rank_that_never_enters():
    analyzer = TraceAnalyzer(run_id=RUN_ID, collective_timeout_s=1)
    _ingest(
        analyzer,
        _event("nccl_call", comm_rank=0, rank=0, comm_nranks=3),
        observed=1.0,
    )
    _ingest(
        analyzer,
        _event(
            "nccl_call",
            comm_rank=1,
            rank=1,
            comm_nranks=3,
            api="ncclBroadcast",
            root=0,
        ),
        observed=1.0,
    )

    findings = analyzer.scan(now_monotonic_s=3.0, now_unix_ns=3_000_000_000)

    assert [finding.hang_type for finding in findings] == [
        "collective_signature_mismatch",
        "collective_missing_enter",
    ]
    assert findings[1].details["entered_comm_ranks"] == [0, 1]
    assert findings[1].details["missing_comm_ranks"] == [2]


def test_parameter_and_root_mismatch_are_distinguished():
    parameter_analyzer = TraceAnalyzer(run_id=RUN_ID)
    _ingest(parameter_analyzer, _event("nccl_call", comm_rank=0, count=1024))
    _ingest(parameter_analyzer, _event("nccl_call", comm_rank=1, count=2048))
    parameter = parameter_analyzer.scan(now_monotonic_s=2.0, now_unix_ns=2_000_000_000)
    assert parameter[0].details["mismatch_type"] == "parameter_mismatch"

    root_analyzer = TraceAnalyzer(run_id=RUN_ID)
    _ingest(
        root_analyzer,
        _event("nccl_call", comm_rank=0, api="ncclBroadcast", op=-1, root=0),
    )
    _ingest(
        root_analyzer,
        _event("nccl_call", comm_rank=1, api="ncclBroadcast", op=-1, root=1),
    )
    root = root_analyzer.scan(now_monotonic_s=2.0, now_unix_ns=2_000_000_000)
    assert root[0].details["mismatch_type"] == "root_mismatch"


def test_delayed_enter_is_reported_after_every_rank_enters():
    analyzer = TraceAnalyzer(run_id=RUN_ID, delayed_enter_threshold_s=5)
    _ingest(
        analyzer,
        _event("nccl_call", comm_rank=0, timestamp_unix_ns=1_000_000_000),
    )
    _ingest(
        analyzer,
        _event("nccl_call", comm_rank=1, timestamp_unix_ns=8_000_000_000),
    )

    findings = analyzer.scan(now_monotonic_s=9.0, now_unix_ns=9_000_000_000)

    assert findings[0].hang_type == "delayed_collective_enter"
    assert findings[0].details["slow_comm_ranks"] == [1]
    assert findings[0].details["enter_spread_s"] == 7.0


def test_checkpoint_missing_enter_uses_checkpoint_timeout_and_still_reports_hang():
    analyzer = TraceAnalyzer(
        run_id=RUN_ID,
        collective_timeout_s=5,
        checkpoint_timeout_s=20,
    )
    _ingest(analyzer, _event("comm_init", rank=0, comm_rank=0))
    _ingest(analyzer, _event("comm_init", rank=1, comm_rank=1))
    _ingest(
        analyzer,
        _event("heartbeat", rank=1, phase="checkpointing"),
        observed=1.0,
    )
    _ingest(analyzer, _event("nccl_call", rank=0, comm_rank=0), observed=1.0)

    assert analyzer.scan(now_monotonic_s=8.0, now_unix_ns=8_000_000_000) == []

    findings = analyzer.scan(now_monotonic_s=22.0, now_unix_ns=22_000_000_000)
    assert [finding.hang_type for finding in findings] == ["collective_missing_enter"]
    assert findings[0].details["detection_phase"] == "checkpointing"
    assert findings[0].details["detection_threshold_s"] == 20
    assert findings[0].details["threshold_reason"] == "heartbeat_phase_checkpointing"


def test_training_missing_enter_keeps_normal_timeout():
    analyzer = TraceAnalyzer(
        run_id=RUN_ID,
        collective_timeout_s=5,
        checkpoint_timeout_s=20,
    )
    _ingest(analyzer, _event("comm_init", rank=1, comm_rank=1))
    _ingest(analyzer, _event("heartbeat", rank=1, phase="train"), observed=1.0)
    _ingest(analyzer, _event("nccl_call", rank=0, comm_rank=0), observed=1.0)

    findings = analyzer.scan(now_monotonic_s=8.0, now_unix_ns=8_000_000_000)
    assert [finding.hang_type for finding in findings] == ["collective_missing_enter"]
    assert findings[0].details["detection_phase"] == "train"
    assert findings[0].details["detection_threshold_s"] == 5
    assert findings[0].details["threshold_reason"] == "normal_collective_phase"


def test_checkpoint_delayed_enter_keeps_phase_after_heartbeat_returns_to_train():
    analyzer = TraceAnalyzer(
        run_id=RUN_ID,
        delayed_enter_threshold_s=5,
        checkpoint_timeout_s=20,
    )
    _ingest(
        analyzer,
        _event("heartbeat", rank=0, phase="checkpointing"),
        observed=1.0,
    )
    _ingest(
        analyzer,
        _event("nccl_call", rank=0, comm_rank=0, timestamp_unix_ns=1_000_000_000),
        observed=1.0,
    )
    assert analyzer.scan(now_monotonic_s=2.0, now_unix_ns=2_000_000_000) == []

    _ingest(
        analyzer,
        _event(
            "heartbeat",
            rank=0,
            phase="train",
            timestamp_unix_ns=3_000_000_000,
        ),
        observed=3.0,
    )
    _ingest(
        analyzer,
        _event("nccl_call", comm_rank=1, rank=1, timestamp_unix_ns=8_000_000_000),
        observed=8.0,
    )

    assert analyzer.scan(now_monotonic_s=9.0, now_unix_ns=9_000_000_000) == []


def test_events_from_other_runs_are_ignored():
    analyzer = TraceAnalyzer(run_id=RUN_ID)
    accepted = _ingest(analyzer, _event("nccl_call", run_id="other-run"))
    assert accepted is False
    assert analyzer.scan(now_monotonic_s=100.0, now_unix_ns=100_000_000_000) == []


def test_process_heartbeat_timeout_is_reported_as_suspected_liveness_failure():
    analyzer = TraceAnalyzer(
        run_id=RUN_ID,
        initial_heartbeat_timeout_s=2,
        heartbeat_timeout_s=3,
        detect_heartbeat_timeouts=True,
    )
    _ingest(analyzer, _event("process_start", rank=1, pid=42), observed=1.0)
    _ingest(analyzer, _event("heartbeat", rank=1, pid=42), observed=1.5)

    findings = analyzer.scan(now_monotonic_s=5.0, now_unix_ns=5_000_000_000)

    assert findings[0].hang_type == "rank_heartbeat_timeout"
    assert findings[0].details["timeout_type"] == "subsequent_heartbeat"
    assert findings[0].details["confidence"] == "suspected"


def test_unique_p2p_send_recv_pair_is_resolved_without_a_finding():
    analyzer = TraceAnalyzer(run_id=RUN_ID, p2p_timeout_s=5, p2p_match_window_s=2)
    _ingest(
        analyzer,
        _event("nccl_call", api="ncclSend", comm_rank=0, peer=1, call_seq=1),
    )
    _ingest(
        analyzer,
        _event(
            "nccl_call",
            api="ncclRecv",
            rank=1,
            pid=11,
            comm_rank=1,
            peer=0,
            call_seq=2,
        ),
    )

    assert analyzer.scan(now_monotonic_s=10, now_unix_ns=10_000_000_000) == []


def test_p2p_calls_to_different_destination_ranks_are_matched_independently():
    analyzer = TraceAnalyzer(run_id=RUN_ID, p2p_timeout_s=5, p2p_match_window_s=2)
    _ingest(
        analyzer,
        _event(
            "nccl_call",
            api="ncclSend",
            comm_nranks=3,
            comm_rank=0,
            peer=1,
            call_seq=1,
            p2p_op_index=0,
        ),
    )
    _ingest(
        analyzer,
        _event(
            "nccl_call",
            api="ncclSend",
            comm_nranks=3,
            comm_rank=0,
            peer=2,
            call_seq=2,
            p2p_op_index=1,
        ),
    )

    assert set(analyzer._p2p_calls) == {
        (RUN_ID, COMM, 0, 1),
        (RUN_ID, COMM, 0, 2),
    }

    _ingest(
        analyzer,
        _event(
            "nccl_call",
            api="ncclRecv",
            rank=1,
            pid=11,
            comm_nranks=3,
            comm_rank=1,
            peer=0,
            call_seq=1,
            p2p_op_index=0,
        ),
    )
    _ingest(
        analyzer,
        _event(
            "nccl_call",
            api="ncclRecv",
            rank=2,
            pid=12,
            comm_nranks=3,
            comm_rank=2,
            peer=0,
            call_seq=1,
            p2p_op_index=0,
        ),
    )

    assert analyzer.scan(now_monotonic_s=10, now_unix_ns=10_000_000_000) == []
    assert analyzer._p2p_calls == {}


def test_indexed_p2p_calls_do_not_accumulate_resolved_history():
    analyzer = TraceAnalyzer(run_id=RUN_ID, p2p_timeout_s=5, p2p_match_window_s=2)
    call_count = 200
    last_send = None
    for operation_index in range(call_count):
        last_send = _event(
            "nccl_call",
            api="ncclSend",
            comm_rank=0,
            peer=1,
            call_seq=operation_index + 1,
            p2p_op_index=operation_index,
            p2p_op_index_scope="peer_direction",
        )
        _ingest(
            analyzer,
            last_send,
        )

    direction = analyzer._p2p_calls[(RUN_ID, COMM, 0, 1)]
    assert len(direction.calls) == call_count
    assert len(direction.by_operation) == call_count

    for operation_index in reversed(range(call_count)):
        _ingest(
            analyzer,
            _event(
                "nccl_call",
                api="ncclRecv",
                rank=1,
                pid=11,
                comm_rank=1,
                peer=0,
                call_seq=call_count + operation_index + 1,
                p2p_op_index=operation_index,
                p2p_op_index_scope="peer_direction",
            ),
        )

    assert analyzer._p2p_calls == {}
    assert last_send is not None
    _ingest(analyzer, last_send)
    assert analyzer._p2p_calls == {}
    assert analyzer.scan(now_monotonic_s=10, now_unix_ns=10_000_000_000) == []


def test_unique_p2p_parameter_mismatch_is_confirmed():
    analyzer = TraceAnalyzer(
        run_id=RUN_ID,
        p2p_timeout_s=5,
        p2p_match_window_s=2,
        missing_exit_timeout_s=5,
    )
    _ingest(
        analyzer,
        _event("nccl_call", api="ncclSend", comm_rank=0, peer=1, call_seq=1),
    )
    _ingest(
        analyzer,
        _event(
            "nccl_call",
            api="ncclRecv",
            rank=1,
            pid=11,
            comm_rank=1,
            peer=0,
            count=2048,
            call_seq=2,
        ),
    )

    findings = analyzer.scan(now_monotonic_s=10, now_unix_ns=10_000_000_000)

    assert [finding.hang_type for finding in findings] == ["p2p_call_mismatch"]
    assert findings[0].details["confidence"] == "confirmed"


def test_missing_p2p_counterpart_is_only_suspected():
    analyzer = TraceAnalyzer(
        run_id=RUN_ID,
        p2p_timeout_s=5,
        p2p_match_window_s=2,
        missing_exit_timeout_s=5,
    )
    _ingest(
        analyzer,
        _event("nccl_call", api="ncclSend", comm_rank=0, peer=1, call_seq=1),
    )

    findings = analyzer.scan(now_monotonic_s=10, now_unix_ns=10_000_000_000)

    assert [finding.hang_type for finding in findings] == ["p2p_missing_counterpart"]
    assert findings[0].details["confidence"] == "suspected"


def test_late_p2p_counterpart_is_absorbed_without_reverse_missing_report():
    analyzer = TraceAnalyzer(
        run_id=RUN_ID,
        p2p_timeout_s=5,
        p2p_match_window_s=2,
    )
    _ingest(
        analyzer,
        _event("nccl_call", api="ncclSend", comm_rank=0, peer=1, call_seq=1),
    )

    first_findings = analyzer.scan(now_monotonic_s=10, now_unix_ns=10_000_000_000)
    assert [finding.hang_type for finding in first_findings] == ["p2p_missing_counterpart"]

    _ingest(
        analyzer,
        _event(
            "nccl_call",
            api="ncclRecv",
            rank=1,
            pid=11,
            comm_rank=1,
            peer=0,
            call_seq=2,
        ),
        observed=11,
        unix_ns=11_000_000_000,
    )

    assert analyzer.scan(now_monotonic_s=20, now_unix_ns=20_000_000_000) == []


def test_reported_missing_p2p_call_is_cleaned_after_grace_period():
    analyzer = TraceAnalyzer(run_id=RUN_ID, p2p_timeout_s=5, p2p_match_window_s=2)
    _ingest(
        analyzer,
        _event("nccl_call", api="ncclSend", comm_rank=0, peer=1, call_seq=1),
    )

    findings = analyzer.scan(now_monotonic_s=10, now_unix_ns=10_000_000_000)
    assert [finding.hang_type for finding in findings] == ["p2p_missing_counterpart"]
    assert analyzer._p2p_calls

    assert analyzer.scan(now_monotonic_s=14, now_unix_ns=14_000_000_000) == []
    assert analyzer._p2p_calls

    assert analyzer.scan(now_monotonic_s=15, now_unix_ns=15_000_000_000) == []
    assert analyzer._p2p_calls == {}
    assert analyzer._reported_missing_p2p_until == {}


def test_multiple_p2p_candidates_are_reported_as_ambiguous():
    analyzer = TraceAnalyzer(run_id=RUN_ID, p2p_timeout_s=5, p2p_match_window_s=2)
    for call_seq in (1, 2):
        _ingest(
            analyzer,
            _event(
                "nccl_call",
                api="ncclSend",
                comm_rank=0,
                peer=1,
                call_seq=call_seq,
            ),
        )
    _ingest(
        analyzer,
        _event(
            "nccl_call",
            api="ncclRecv",
            rank=1,
            pid=11,
            comm_rank=1,
            peer=0,
            call_seq=3,
        ),
    )

    findings = analyzer.scan(now_monotonic_s=10, now_unix_ns=10_000_000_000)

    assert [finding.hang_type for finding in findings] == ["ambiguous_p2p_match"]
    assert findings[0].details["confidence"] == "unknown"


def test_p2p_operation_index_resolves_completed_pair_before_missing_next_call():
    analyzer = TraceAnalyzer(
        run_id=RUN_ID,
        p2p_timeout_s=5,
        p2p_match_window_s=2,
    )
    _ingest(
        analyzer,
        _event(
            "nccl_call",
            api="ncclSend",
            comm_rank=0,
            peer=1,
            call_seq=1,
            p2p_op_index=0,
        ),
    )
    _ingest(
        analyzer,
        _event(
            "nccl_call",
            api="ncclSend",
            comm_rank=0,
            peer=1,
            call_seq=2,
            p2p_op_index=1,
        ),
    )
    _ingest(
        analyzer,
        _event(
            "nccl_call",
            api="ncclRecv",
            rank=1,
            pid=11,
            comm_rank=1,
            peer=0,
            call_seq=3,
            p2p_op_index=0,
        ),
    )

    findings = analyzer.scan(now_monotonic_s=10, now_unix_ns=10_000_000_000)

    assert [finding.hang_type for finding in findings] == ["p2p_missing_counterpart"]
    assert findings[0].details["local_p2p_op_index"] == 1


def test_missing_enter_is_downgraded_when_probe_dropped_events():
    analyzer = TraceAnalyzer(
        run_id=RUN_ID,
        heartbeat_timeout_s=10,
        collective_timeout_s=2,
    )
    _ingest_probe_source(analyzer, rank=1)
    _ingest(analyzer, _event("comm_init", rank=1, comm_rank=1))
    _ingest(analyzer, _event("process_start", rank=1))
    _ingest(
        analyzer,
        _event("heartbeat", rank=1),
        observed=1,
    )
    _ingest(analyzer, _event("probe_status", rank=1, dropped_events=4), observed=1)
    _ingest(analyzer, _event("nccl_call", rank=0, comm_rank=0), observed=1)

    findings = analyzer.scan(now_monotonic_s=5, now_unix_ns=5_000_000_000)

    assert findings[0].details["reason"] == "probe_event_loss_possible"
    assert findings[0].details["confidence"] == "suspected"
    assert findings[0].details["trace_source_coverage"] == "degraded"


def test_missing_enter_is_unknown_when_probe_source_was_not_observed():
    analyzer = TraceAnalyzer(
        run_id=RUN_ID,
        heartbeat_timeout_s=10,
        collective_timeout_s=2,
    )
    _ingest(analyzer, _event("comm_init", rank=1, comm_rank=1))
    _ingest(analyzer, _event("heartbeat", rank=1), observed=1)
    _ingest(analyzer, _event("nccl_call", rank=0, comm_rank=0), observed=1)

    findings = analyzer.scan(now_monotonic_s=5, now_unix_ns=5_000_000_000)

    assert findings[0].details["reason"] == "trace_source_unavailable"
    assert findings[0].details["confidence"] == "unknown"
    assert findings[0].details["trace_source_coverage"] == "insufficient"
    source = findings[0].details["missing_rank_status"][0]["trace_source"]
    assert source["status"] == "unavailable"
    assert source["issues"] == ["probe_status_not_observed", "process_start_not_observed"]


def test_missing_enter_is_unknown_when_trace_file_is_incomplete():
    analyzer = TraceAnalyzer(
        run_id=RUN_ID,
        heartbeat_timeout_s=10,
        collective_timeout_s=2,
    )
    _ingest(analyzer, _event("comm_init", rank=1, comm_rank=1))
    _ingest_probe_source(analyzer, rank=1)
    _ingest(analyzer, _event("heartbeat", rank=1), observed=1)
    _ingest(analyzer, _event("nccl_call", rank=0, comm_rank=0), observed=1)

    findings = analyzer.scan(
        now_monotonic_s=5,
        now_unix_ns=5_000_000_000,
        trace_source_issues={(1, 10): ("partial_json_record",)},
    )

    assert findings[0].details["reason"] == "trace_source_incomplete"
    assert findings[0].details["confidence"] == "unknown"
    assert findings[0].details["trace_source_coverage"] == "insufficient"
    source = findings[0].details["missing_rank_status"][0]["trace_source"]
    assert source == {
        "status": "incomplete",
        "pid": 10,
        "dropped_events": 0,
        "issues": ["partial_json_record"],
    }


def test_single_nccl_call_enter_without_exit_is_reported():
    analyzer = TraceAnalyzer(run_id=RUN_ID, missing_exit_timeout_s=2)
    _ingest(
        analyzer,
        _event(
            "nccl_call",
            api="ncclGroupEnd",
            comm_uid_hash="",
            comm_rank=-1,
            comm_nranks=0,
        ),
        observed=1,
    )

    findings = analyzer.scan(now_monotonic_s=4, now_unix_ns=4_000_000_000)

    assert [finding.hang_type for finding in findings] == ["nccl_missing_exit"]
    assert findings[0].details["evidence"] == "api_enter_without_exit"
    assert findings[0].details["kernel_execution_status"] == "unknown"
    assert findings[0].details["root_cause_status"] == "unknown"


def test_collective_missing_exit_is_aggregated_by_communicator_round():
    analyzer = TraceAnalyzer(run_id=RUN_ID, missing_exit_timeout_s=2)
    _ingest(analyzer, _event("nccl_call", rank=0, comm_rank=0), observed=1)
    _ingest(analyzer, _event("nccl_call", rank=1, pid=11, comm_rank=1), observed=1)
    _ingest(
        analyzer,
        _event(
            "nccl_call",
            phase="exit",
            rank=0,
            comm_rank=0,
            result_name="ncclSuccess",
        ),
        observed=1.1,
    )

    findings = analyzer.scan(now_monotonic_s=4, now_unix_ns=4_000_000_000)

    assert [finding.hang_type for finding in findings] == ["collective_missing_exit"]
    assert findings[0].details["entered_comm_ranks"] == [0, 1]
    assert findings[0].details["exited_comm_ranks"] == [0]
    assert findings[0].details["missing_exit_comm_ranks"] == [1]
    assert findings[0].details["stuck_scope"] == "partial_ranks"


def test_collective_all_ranks_stuck_is_distinguished():
    analyzer = TraceAnalyzer(run_id=RUN_ID, missing_exit_timeout_s=2)
    _ingest(analyzer, _event("nccl_call", rank=0, comm_rank=0), observed=1)
    _ingest(analyzer, _event("nccl_call", rank=1, pid=11, comm_rank=1), observed=1)

    findings = analyzer.scan(now_monotonic_s=4, now_unix_ns=4_000_000_000)

    assert [finding.hang_type for finding in findings] == ["collective_all_ranks_stuck"]
    assert findings[0].details["missing_exit_comm_ranks"] == [0, 1]
    assert findings[0].details["stuck_scope"] == "all_ranks"


def test_missing_enter_suppresses_downstream_missing_exit():
    analyzer = TraceAnalyzer(
        run_id=RUN_ID,
        collective_timeout_s=2,
        missing_exit_timeout_s=2,
    )
    _ingest(analyzer, _event("nccl_call", rank=0, comm_rank=0), observed=1)

    findings = analyzer.scan(now_monotonic_s=4, now_unix_ns=4_000_000_000)

    assert [finding.hang_type for finding in findings] == ["collective_missing_enter"]


def test_nccl_error_exit_is_categorized():
    analyzer = TraceAnalyzer(run_id=RUN_ID, missing_exit_timeout_s=2)
    _ingest(
        analyzer,
        _event(
            "nccl_call",
            api="ncclGroupEnd",
            comm_uid_hash="",
            comm_rank=-1,
            comm_nranks=0,
        ),
    )
    _ingest(
        analyzer,
        _event(
            "nccl_call",
            api="ncclGroupEnd",
            phase="exit",
            comm_uid_hash="",
            comm_rank=-1,
            comm_nranks=0,
            result=3,
            result_name="ncclInternalError",
        ),
    )

    findings = analyzer.scan(now_monotonic_s=2, now_unix_ns=2_000_000_000)

    assert [finding.hang_type for finding in findings] == ["nccl_error_exit"]
    assert findings[0].details["result_name"] == "ncclInternalError"
    assert findings[0].details["error_category"] == "nccl_internal_error"


def test_nccl_in_progress_is_not_reported_as_an_error():
    analyzer = TraceAnalyzer(run_id=RUN_ID)
    _ingest(
        analyzer,
        _event(
            "nccl_call",
            api="ncclGroupEnd",
            comm_uid_hash="",
            comm_rank=-1,
            comm_nranks=0,
        ),
    )
    _ingest(
        analyzer,
        _event(
            "nccl_call",
            api="ncclGroupEnd",
            phase="exit",
            comm_uid_hash="",
            comm_rank=-1,
            comm_nranks=0,
            result=7,
            result_name="ncclInProgress",
        ),
    )

    assert analyzer.scan(now_monotonic_s=100, now_unix_ns=100_000_000_000) == []


def test_correlated_gpu_health_is_supporting_hardware_evidence():
    class UnhealthyGpu:
        def for_rank(self, _event):
            return {
                "gpu_device_health": "unhealthy",
                "gpu_hardware": {"uuid": "GPU-1", "status": "unhealthy"},
            }

    analyzer = TraceAnalyzer(run_id=RUN_ID, missing_exit_timeout_s=2)
    _ingest(
        analyzer,
        _event(
            "nccl_call",
            api="ncclGroupEnd",
            comm_uid_hash="",
            comm_rank=-1,
            comm_nranks=0,
        ),
        observed=1,
    )

    findings = analyzer.scan(
        now_monotonic_s=4,
        now_unix_ns=4_000_000_000,
        hardware_health=UnhealthyGpu(),
    )

    assert [finding.hang_type for finding in findings] == [
        "nccl_missing_exit",
        "hardware_suspected",
    ]
    assert findings[0].details["gpu_device_health"] == "unhealthy"
    assert findings[1].details["evidence_strength"] == "supporting"
    assert findings[1].details["root_cause_status"] == "suspected"


def test_unique_inspector_completion_is_only_positive_completion_evidence():
    class CompletedInspector:
        def for_call(self, _event):
            return {
                "inspector_correlation": "unique",
                "inspector_kernel_status": "completed",
                "kernel_execution_status": "completed",
                "inspector_completion": {"timing_source": "kernel_gpu"},
            }

    analyzer = TraceAnalyzer(run_id=RUN_ID, missing_exit_timeout_s=2)
    _ingest(
        analyzer,
        _event(
            "nccl_call",
            api="ncclGroupEnd",
            comm_uid_hash="",
            comm_rank=-1,
            comm_nranks=0,
        ),
        observed=1,
    )

    findings = analyzer.scan(
        now_monotonic_s=4,
        now_unix_ns=4_000_000_000,
        inspector=CompletedInspector(),
    )

    assert findings[0].details["inspector_correlation"] == "unique"
    assert findings[0].details["kernel_execution_status"] == "completed"
    assert findings[0].details["root_cause_status"] == "unknown"


def test_missing_enter_does_not_blame_worker_when_writer_failed():
    for counter in ("write_errors", "sync_errors"):
        a = TraceAnalyzer(run_id=RUN_ID, collective_timeout_s=1)
        _ingest_probe_source(a, 1)
        _ingest(a, _event("comm_init", rank=1, comm_rank=1))
        _ingest(a, _event("heartbeat", rank=1))
        _ingest(a, _event("probe_status", rank=1, **{counter: 1}))
        _ingest(a, _event("nccl_call"))
        (finding,) = a.scan(now_monotonic_s=3, now_unix_ns=3_000_000_000)
        assert finding.details["confidence"] == "unknown"
        assert counter in finding.details["missing_rank_status"][0]["trace_source"]["issues"]


def test_incomplete_exit_evidence_is_scoped_to_affected_worker():
    for api in ("ncclAllReduce", "ncclGroupEnd"):
        for affected in (0, 1):
            a = TraceAnalyzer(run_id=RUN_ID, missing_exit_timeout_s=1)
            _ingest(a, _event("nccl_call", api=api, comm_nranks=1))
            (f,) = a.scan(
                now_monotonic_s=3,
                now_unix_ns=3_000_000_000,
                trace_source_issues={(0, 10): (), (affected, 10): ("retention_evidence_gap",)},
            )
            assert f.details["confidence"] == ("unknown" if affected == 0 else "observed")


def test_backlog_is_bounded_and_recovers_late_peer_without_reverse_alarms():
    a = TraceAnalyzer(run_id=RUN_ID, collective_timeout_s=1, max_active_rounds=4)

    def replay(rank):
        for seq in range(200):
            for phase in ("enter", "exit"):
                _ingest(
                    a,
                    _event(
                        "nccl_call",
                        phase=phase,
                        rank=rank,
                        pid=10 + rank,
                        comm_rank=rank,
                        comm_seq=seq,
                        call_seq=seq,
                    ),
                )

    replay(0)
    assert len(a.scan(now_monotonic_s=3, now_unix_ns=3_000_000_000)) == 200
    assert a.backlog()["active_rounds"] == 4
    assert a.backlog()["compressed_rounds"] == 196
    assert not a.scan(now_monotonic_s=86400, now_unix_ns=86400_000_000_000)
    replay(1)
    assert not a.scan(now_monotonic_s=86401, now_unix_ns=86401_000_000_000)
    assert not a._reported and not a._open_calls and not any(a.backlog().values())


def test_capacity_loss_is_explicit_and_cannot_blame_late_arrival():
    a = TraceAnalyzer(run_id=RUN_ID, max_active_rounds=1, late_round_bytes=1)
    for n in (1, 2):
        _ingest(a, _event("nccl_call", comm_seq=n, call_seq=n))
    findings = a.scan(now_monotonic_s=70, now_unix_ns=70_000_000_000)
    assert any(f.hang_type == "trace_backlog_limit" for f in findings)
    assert a.backlog()["discarded_rounds"] == 1
    _ingest(a, _event("nccl_call", comm_seq=1, rank=1, comm_rank=1))
    assert not a.scan(now_monotonic_s=140, now_unix_ns=140_000_000_000)


def test_overflow_before_timeout_preserves_late_data_and_original_deadlines():
    a = TraceAnalyzer(run_id=RUN_ID, collective_timeout_s=5, max_active_rounds=1)
    for seq in range(3):
        _ingest(a, _event("nccl_call", comm_seq=seq, call_seq=seq))
    assert not a.scan(now_monotonic_s=2, now_unix_ns=2_000_000_000)
    assert a.backlog()["compressed_rounds"] == 2
    _ingest(a, _event("nccl_call", rank=1, comm_rank=1, comm_seq=0), observed=3)
    results = a.scan(now_monotonic_s=6, now_unix_ns=6_000_000_000)
    assert {f.comm_seq for f in results} == {1, 2}
    assert not a.backlog()["discarded_rounds"]
