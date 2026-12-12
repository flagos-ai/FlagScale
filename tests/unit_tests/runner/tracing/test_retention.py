# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
import json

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
