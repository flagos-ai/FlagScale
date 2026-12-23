# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
import io
import json
import threading
from types import SimpleNamespace

import pytest

from flagscale.runner.tracing.retention import NodeEvidence


def append(state, row):
    state.add(json.dumps(row).encode() + b"\n")


def cpu(i, phase):
    return dict(
        run_id="test",
        event="nccl_call",
        hostname="n",
        pid=2,
        rank=0,
        phase=phase,
        profiler_process_token=12,
        call_seq=i,
        api="ncclAllReduce",
        comm_inspector_id="ab",
        comm_rank=0,
        comm_nranks=2,
        count=3,
        datatype=7,
        profiler_bridge=True,
    )


def device(i, rev, end):
    return dict(
        record_type="flagscale_profiler_v5_v1",
        hostname="n",
        pid=2,
        process_token=12,
        call_seq=i,
        task_id=i,
        revision=rev,
        comm_id="ab",
        rank=0,
        nranks=2,
        api="AllReduce",
        count=3,
        datatype="ncclFloat32",
        peer=-1,
        invalid=False,
        graph_captured=False,
        expected_channels=1,
        channels=[dict(channel_id=0, begin=8, end=end)],
    )


def test_open_device_survives_two_independent_window_wraps():
    state = NodeEvidence("test", 2048)
    append(state, cpu(1, "enter"))
    append(state, device(1, 1, 0))
    append(state, cpu(1, "exit"))
    for i in range(2, 100):
        append(state, cpu(i, "enter"))
        append(state, device(i, 1, 9))
        append(state, cpu(i, "exit"))
    status = state.status()
    assert status["probe_bytes"] <= 2048 and status["bridge_bytes"] <= 2048
    assert not status["loss"]
    assert {r.get("event", r.get("record_type")) for r in state.snapshot(False)["pending"]} == {
        "nccl_call",
        "flagscale_profiler_v5_v1",
    }
    assert state.read(0)["first"] > 1
    evidence = state.lookup(cpu(1, "enter"))
    assert evidence["kernel_execution_status"] == "unknown"
    assert evidence["retained_device_progress"][0]["channels"] == [
        {"channel_id": 0, "begin": 8, "end": 0}
    ]
    append(state, device(1, 2, 10))
    assert state.status()["pending"] == 0


def test_confirmed_completion_is_visible_in_current_window():
    state = NodeEvidence("test", 4096)
    for row in (cpu(1, "enter"), device(1, 1, 0), device(1, 2, 9), cpu(1, "exit")):
        append(state, row)
    assert state.lookup(cpu(1, "enter"))["kernel_execution_status"] == "completed"
    assert state.status()["pin_bytes"] == 0


def test_conflicting_revision_and_capacity_are_reported():
    state = NodeEvidence("test", 2048)
    first = device(1, 1, 0)
    append(state, first)
    changed = device(1, 2, 9)
    changed["channels"][0]["begin"] = 5
    append(state, changed)
    assert state.status()["loss"]["device_revision_conflict"] == 1
    for i in range(50):
        append(state, cpu(50 + i, "enter"))
    status = state.status()
    assert status["loss"]["pending_capacity_exceeded"] > 0
    assert status["pin_bytes"] <= status["byte_budget"]
    assert state.lookup(cpu(1, "enter"))["kernel_execution_status"] == "unknown"


def test_api_exit_and_two_window_wraps_before_first_device_callback(tmp_path):
    from flagscale.runner.tracing.retention_node import IncidentFiles

    state = NodeEvidence("test", 2048)
    for rank in (0, 1):
        append(
            state, dict(run_id="test", event="process_start", hostname="n", rank=rank, pid=2 + rank)
        )
    append(state, cpu(1, "enter"))
    append(state, cpu(1, "exit"))
    for i in range(2, 55):
        for row in (cpu(i, "enter"), device(i, 1, 9), cpu(i, "exit")):
            append(state, row)
    assert [r["call_seq"] for r in state.snapshot(False)["pending"]] == [1]
    append(state, dict(cpu(120, "enter"), rank=1, pid=3))
    history = IncidentFiles(state, tmp_path, 0)
    trigger = dict(kind="collective_missing_enter", detected_at_unix_ns=101)
    history.request(0, trigger)
    append(state, device(1, 1, 0))
    append(state, device(1, 2, 12))
    history.publish()
    first_path = tmp_path / "node-0.rank-0.first-incident.json"
    first = first_path.read_bytes()
    snap = json.loads(first)
    assert [r["call_seq"] for r in snap["pending"]] == [1]
    assert {r["pid"] for r in snap["recent_probe"]} == {2}
    assert snap["trigger"] == trigger
    report = json.loads((tmp_path / "node-0.rank-0.first-progress.json").read_text())
    assert report["observations"][0]["channels"][0]["end"] == 12
    history.request(0, trigger)
    history.publish()
    assert first_path.read_bytes() == first
    assert not list(tmp_path.glob("*latest-incident*"))
    assert [r["pid"] for r in state.snapshot(False)["pending"]] == [3]


def test_p2p_uses_communicator_rank_mapping():
    from flagscale.runner.tracing.analyzer import Finding, TraceAnalyzer

    analyzer = TraceAnalyzer(run_id="test")
    for global_rank, local in [(4, 0), (6, 1), (7, 2)]:
        analyzer.ingest(
            dict(
                run_id="test",
                event="comm_init",
                result=0,
                rank=global_rank,
                comm_rank=local,
                comm_uid_hash="c",
            ),
            observed_monotonic_s=0,
            observed_unix_ns=0,
        )
    finding = Finding(
        "p2p_missing_counterpart", "test", "c", 1, 123, dict(src_comm_rank=1, dst_comm_rank=0)
    )
    assert analyzer.incident_ranks(finding) == {4, 6}
    finding.details["dst_comm_rank"] = 9
    assert analyzer.incident_ranks(finding) == {4, 6, 7}


def test_probe_loss_identifies_only_the_reporting_rank():
    state = NodeEvidence("test", 4096)
    for rank in (0, 1, 2):
        append(
            state, dict(run_id="test", event="process_start", hostname="h", rank=rank, pid=rank + 5)
        )
    append(
        state,
        dict(run_id="test", event="probe_status", hostname="h", rank=1, pid=6, dropped_events=3),
    )
    assert state.status()["loss"] == {"dropped_events": 3}
    assert state.status()["loss_ranks"] == [1]


def test_standard_launch_allocates_one_collector_per_worker(tmp_path):
    from flagscale.runner.tracing.config import TraceLaunchConfig

    config = TraceLaunchConfig(
        enabled=True,
        run_id="test",
        trace_dir=str(tmp_path),
        probe_library="probe.so",
        inspector_enabled=True,
        inspector_plugin_library="plugin.so",
        inspector_bridge_library="bridge.so",
        processes_per_node=(2, 3),
        retention_window_bytes=1001,
    )
    primary = "\n".join(config.shell_setup_lines(0))
    secondary = "\n".join(config.shell_setup_lines(1))
    assert "--workers 2 --first-collector 0" in primary
    assert "--workers 3 --first-collector 2" in secondary
    assert "export FLAGSCALE_TRACE_DRAIN_WORKERS=2" in primary
    assert "export FLAGSCALE_TRACE_DRAIN_WORKERS=3" in secondary
    assert "--retention-nodes 5 --worker-collectors" in primary
    # A separately constructed stop launcher has no cached worker counts.
    fresh = TraceLaunchConfig(
        enabled=True, trace_dir=str(tmp_path), run_id="test", retention_window_bytes=1001
    )
    assert str(tmp_path / "retention" / "seal-1") in fresh.stop_shell_lines(1)[-1]


def test_worker_collectors_validate_actual_global_ranks(tmp_path):
    from flagscale.runner.tracing.retention_monitor import LiveNodes

    live = LiveNodes(tmp_path, "test", 2, worker_collectors=True)
    for collector, rank in enumerate([1, 0]):
        live.statuses[collector] = dict(
            sealed=True,
            sources=[(rank, 10 + rank, "host")],
            bridge_sources=[("host", 10 + rank)],
            last_sequence=0,
            loss={},
        )
    assert live.final_status()["status"] == "complete"
    live.statuses[1] = live.statuses[0]
    assert live.final_status()["status"] == "incomplete"
    live.pool.shutdown()


def test_partial_graph_survives_eviction_and_only_its_own_completion_releases_it():
    state = NodeEvidence("test", 2048)

    def replay(launch, completed, graph=1):
        return dict(
            record_type="flagscale_graph_snapshot_v1",
            hostname="n",
            pid=2,
            process_token=12,
            call_seq=1,
            graph_id=graph,
            replay_id=launch,
            observed_nodes=[31, 32],
            completed_nodes=completed,
        )

    append(state, replay(1, []))
    append(state, replay(1, [31]))
    for i in range(2, 200):
        append(state, replay(i, []))
        append(state, replay(i, [31, 32]))
    evidence = state.lookup(cpu(1, "enter"))["graph_replays"]
    first = next(row for row in evidence if row["replay_id"] == 1)
    assert first["completed_nodes"] == [31] and first["kernel_execution_status"] == "unknown"
    assert 1 < len(evidence) < 199
    assert state.status()["counts"]["graph_calls_completed"] == 198
    assert state.status()["bridge_bytes"] <= 2048
    assert state.snapshot(False)["pending"] == [replay(1, [31])]
    append(state, replay(1, [31, 32]))
    assert not state.snapshot(False)["pending"]
    assert not state.graph_pending
    assert not state.status()["loss"]


def test_overflow_still_reports_the_graph_launch_that_fit():
    state = NodeEvidence("test", 300)
    row = dict(
        record_type="flagscale_graph_snapshot_v1",
        hostname="n",
        pid=2,
        process_token=12,
        call_seq=1,
        graph_id=1,
        replay_id=1,
        observed_nodes=[31],
        completed_nodes=[],
    )
    append(state, row)
    append(state, dict(row, replay_id=2))
    result = state.lookup(cpu(1, "enter"))
    assert result["inspector_correlation_reason"] == "node_collection_incomplete"
    assert [(r["replay_id"], r["kernel_execution_status"]) for r in result["graph_replays"]] == [
        (1, "unknown")
    ]


def test_invalid_graph_time_does_not_pin_finished_callbacks_or_forge_completion():
    state = NodeEvidence("test", 4096)
    for i in range(1, 201):
        row = device(i, 2, 4)
        row.update(graph_captured=True, timing_invalid=True)
        row["channels"][0]["timing_invalid"] = True
        append(state, row)
    assert state.counts["device_invalid_timing_records"] == 200
    assert not state.counts["device_complete_records"]
    assert state.timing_examples.size <= 4096
    assert not state.pins
    assert state.snapshot(False)["invalid_timing_examples"][-1]["task_id"] == 200
    partial = device(201, 1, 0)
    partial["graph_captured"] = True
    append(state, partial)
    assert state.status()["pending"] == 1
    assert state.lookup(cpu(201, "enter"))["kernel_execution_status"] == "unknown"


def test_missing_exit_marker_is_explicit_and_old_format_stays_compatible():
    state = NodeEvidence("test", 4096)
    row = dict(event="probe_status", run_id="test", hostname="n", rank=0, pid=2)
    append(state, row)
    assert not state.status()["unfinished_probes"]
    append(state, dict(row, producer_finished=False))
    assert state.status()["unfinished_probes"] == [(0, 2)]
    append(state, dict(row, producer_finished=True))
    assert not state.status()["unfinished_probes"]


def test_broken_http_stream_does_not_advance_cursor_or_stop_healthy_rank(tmp_path, monkeypatch):
    import http.client
    from unittest.mock import MagicMock

    from flagscale.runner.tracing.retention_monitor import LiveNodes
    from flagscale.runner.tracing.retention_node import NodeClient

    def response(rank, seq):
        return dict(
            first=seq,
            last=seq,
            events=[{"rank": rank}],
            status=dict(sources=[(rank, rank + 10, "h")], last_sequence=seq, loss={}),
        )

    client = object.__new__(NodeClient)
    client.address, client.port, client.credential, client.context = "host", 0, "token", None
    connection = MagicMock()
    res = connection.getresponse.return_value
    res.status = 200
    res.read.side_effect = [http.client.IncompleteRead(b"{", 42), json.dumps(response(0, 1))]
    monkeypatch.setattr(http.client, "HTTPSConnection", lambda *a, **kw: connection)
    live = LiveNodes(tmp_path, "job", 2)
    live.clients[0] = client
    other = live.clients[1] = MagicMock()
    other.request.side_effect = [response(1, 1), response(1, 2)]
    try:
        assert live.poll() == [{"rank": 1}]
        assert live.cursor == [0, 1] and "IncompleteRead" in live.read_errors[0]
        assert live.poll() == [{"rank": 0}, {"rank": 1}]
        assert live.cursor == [1, 2] and not live.read_errors
        assert connection.close.call_count == 2
    finally:
        live.pool.shutdown()


def test_final_report_distinguishes_sigterm_and_normal_exit(tmp_path):
    from flagscale.runner.tracing.retention_monitor import LiveNodes
    from flagscale.runner.tracing.retention_node import _consumed
    from flagscale.runner.tracing.stop_evidence import record_stop

    live = LiveNodes(tmp_path, "job", 1)
    live.statuses[0] = dict(
        sealed=True,
        sources=[(0, 10, "h")],
        bridge_sources=[("h", 10)],
        last_sequence=0,
        loss={},
        unfinished_probes=[[0, 10]],
    )
    assert live.source_issues()[(0, 10)] == ("retention_evidence_gap",)
    record_stop(tmp_path, "old", 0, "stop_requested")
    assert live.final_status()["status"] == "incomplete"
    record_stop(tmp_path, "job", 0, "stop_requested")
    result = live.final_status()
    assert result["status"] == "complete"
    assert result["unconfirmed_probe_exits"] == [[0, 10]]
    live.statuses[0]["loss"] = {"sync_errors": 1}
    assert live.final_status()["status"] == "incomplete"
    (tmp_path / "consumed").write_text(json.dumps(dict(run_id="old")))
    assert not _consumed(tmp_path, "job")
    live.pool.shutdown()


def test_live_collector_does_not_probe_unpublished_file(tmp_path, monkeypatch):
    from flagscale.runner.tracing.retention_monitor import LiveNodes

    live = LiveNodes(tmp_path, "job", 1)
    status = dict(
        sealed=False, sources=[(0, 10, "h")], bridge_sources=[("h", 10)], last_sequence=0, loss={}
    )
    live.statuses[0] = status
    try:

        def unexpected_lookup(node):
            raise AssertionError("early lookup may cache a negative directory entry")

        monkeypatch.setattr(live, "_saved_status", unexpected_lookup)
        assert not live.all_sealed()
        assert 0 in live.final_status()["missing_seals"]
        status["sealed"] = True
        assert live.all_sealed()
        assert live.final_status()["status"] == "complete"
    finally:
        live.pool.shutdown()


def test_unsealed_disk_fallback_on_disconnect_and_deadline(tmp_path):
    from unittest.mock import Mock

    from flagscale.runner.tracing.retention_monitor import LiveNodes

    live = LiveNodes(tmp_path, "job", 1)
    live.shared.mkdir()
    live.statuses[0] = {"sealed": False}
    saved = dict(
        run_id="job",
        node=0,
        status=dict(sources=[[0, 10, "h"]], bridge_sources=[["h", 10]], last_sequence=0, loss={}),
    )
    path = live.shared / "node-0.final.json"
    try:
        live.read_errors[0] = "disconnected"
        path.write_text(json.dumps(dict(saved, run_id="old")))
        assert not live.all_sealed()
        assert live.final_status()["status"] == "incomplete"
        path.write_text(json.dumps(saved))
        assert live.all_sealed()
        assert live.final_status()["status"] == "complete"
        live.read_errors.clear()
        live.poll = Mock(return_value=[])
        analyzer = Mock()
        analyzer.backlog.return_value = {"discarded_rounds": 0}
        assert live.finish(analyzer, timeout=0)["status"] == "complete"
        path.unlink()
        assert live.finish(analyzer, timeout=0)["status"] == "incomplete"
    finally:
        live.pool.shutdown()


@pytest.mark.parametrize(
    "fault", [None, "count", "pid", "truncated", "late", "probe_count", "no_marker", "loss"]
)
def test_drain_confirms_two_ordered_streams_only(tmp_path, fault):
    from flagscale.runner.tracing.retention_node import Ingest

    state = NodeEvidence("test", 65536)
    server = SimpleNamespace(
        condition=threading.Condition(),
        active=0,
        local_rank=0,
        server_address=str(tmp_path / "events"),
        evidence=state,
    )

    def ingest(records, truncate=False):
        data = b"".join(json.dumps(row).encode() + b"\n" for row in records)
        Ingest.handle(
            SimpleNamespace(server=server, rfile=io.BytesIO(data[:-1] if truncate else data))
        )

    base = dict(run_id="test", rank=0, pid=2, hostname="n")
    ingest(
        [
            dict(base, event="process_start", producer_finished=False),
            dict(
                base,
                event="probe_status",
                producer_finished=True,
                planned_cutoff=True,
                rows=2 if fault == "probe_count" else 1,
                dropped_events=int(fault == "loss"),
            ),
        ]
    )
    path = tmp_path / "drained.json"
    assert not path.exists() and state.drain_receipt() is None
    rows = [device(1, 1, 0)]
    if fault != "no_marker":
        rows.append(
            dict(
                record_type="flagscale_bridge_drain_v1",
                hostname="n",
                pid=3 if fault == "pid" else 2,
                rows=2 if fault == "count" else 1,
            )
        )
    if fault == "late":
        rows.append(device(1, 2, 10))
    ingest(rows, truncate=fault == "truncated")
    if fault:
        assert not path.exists() and state.status()["trace_drain"] is None
        if fault not in ("no_marker", "loss"):
            assert state.loss["invalid_input_stream"] == 1
    else:
        assert json.loads(path.read_text()) == dict(base, local_rank=0, probe_rows=1, bridge_rows=1)
        assert len(state.snapshot(False)["pending"]) == 1


def test_planned_stop_requires_each_collector_to_confirm_its_own_streams(tmp_path):
    from flagscale.runner.tracing.retention_monitor import LiveNodes
    from flagscale.runner.tracing.stop_evidence import record_stop

    live = LiveNodes(tmp_path, "job", 2, worker_collectors=True)
    try:
        for n in range(2):
            live.statuses[n] = dict(
                sealed=True,
                sources=[(n, 10 + n, "h")],
                bridge_sources=[("h", 10 + n)],
                last_sequence=0,
                loss={},
            )
        assert live.final_status()["status"] == "complete"
        record_stop(tmp_path, "job", 0, "stop_requested")
        assert live.final_status()["unconfirmed_drain_collectors"] == [0, 1]
        for n in range(2):
            live.statuses[n]["trace_drain"] = dict(
                run_id="job", rank=n, hostname="h", pid=10 + n, bridge_rows=4, probe_rows=2
            )
        assert live.final_status()["status"] == "complete"
        live.statuses[1]["trace_drain"]["pid"] = 10
        result = live.final_status()
        assert result["status"] == "incomplete" and result["unconfirmed_drain_collectors"] == [1]
    finally:
        live.pool.shutdown()
