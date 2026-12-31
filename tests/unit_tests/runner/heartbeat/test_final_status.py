import json
from pathlib import Path

from flagscale.runner.heartbeat.final_status import finalize


def test_stop_uses_known_names_even_when_directory_listing_is_empty(tmp_path, monkeypatch):
    path = tmp_path / "status.json"
    original = dict(
        run_id="current",
        updated_at_unix_ns=5,
        exit_recorders=2,
        ranks=[
            dict(rank=0, pid=10, hostname="a", process_liveness="alive"),
            dict(rank=1, pid=20, hostname="b", process_liveness="alive"),
        ],
    )
    path.write_text(json.dumps(original))
    for i, row in enumerate(original["ranks"]):
        (tmp_path / f"node-{1 - i}.heartbeat-exit.json").write_text(
            json.dumps({"run_id": "current", "sources": [[i, row["pid"], row["hostname"]]]})
        )
    monkeypatch.setattr(Path, "glob", lambda *args: iter(()))
    assert finalize(path, "current", 0)
    assert [r["process_liveness"] for r in json.loads(path.read_text())["ranks"]] == ["exited"] * 2
    marker = tmp_path / "node-0.heartbeat-exit.json"
    for value in [
        None,
        "{",
        '{"run_id":"old","sources":[[1,20,"b"]]}',
        '{"run_id":"current","sources":[[1,99,"b"]]}',
    ]:
        if value is None:
            marker.unlink()
        else:
            marker.write_text(value)
        assert not finalize(path, "current", 0)
        result = json.loads(path.read_text())
        assert result["shutdown"]["unconfirmed_ranks"] == [1]
        assert result["ranks"][1]["process_liveness"] == "unknown"
        assert result["last_live_update_unix_ns"] == 5


def test_planned_stop_reconciles_from_monitor_without_racing_live_updates(tmp_path, monkeypatch):
    import subprocess

    from flagscale.runner.heartbeat import monitor
    from flagscale.runner.tracing.config import TraceLaunchConfig

    monkeypatch.setattr(monitor.signal, "signal", lambda *_: None)
    trace_dir = tmp_path / "traces with spaces" / "current"
    trace_dir.mkdir(parents=True)
    launch = TraceLaunchConfig(
        enabled=True, trace_dir=str(trace_dir), run_id="current", retention_window_bytes=1001
    )
    request = launch.before_worker_stop_lines(0)
    assert "seal-0" not in " ".join(request)
    assert "seal-0" in " ".join(launch.command_exit_actions(0))
    subprocess.run(["bash", "-ec", "\n".join(request)], check=True)
    path = tmp_path / "status.json"
    args = monitor.build_parser().parse_args(
        [
            "--heartbeat-dir",
            str(tmp_path),
            "--status-file",
            str(path),
            "--report-file",
            str(tmp_path / "report.jsonl"),
            "--run-id",
            "current",
            "--planned-stop-file",
            str(trace_dir / "stop.requested"),
            "--exit-recorders",
            "2",
            "--exit-timeout",
            "0",
            "--nice",
            "0",
            "--completion-file",
            str(tmp_path / "exit"),
        ]
    )
    (tmp_path / "exit").write_text("0")
    for i in range(2):
        (tmp_path / f"node-{i}.heartbeat-exit.json").write_text(
            json.dumps(dict(run_id="current", sources=[[i, 10 + i, "host"]]))
        )
        assert monitor.run_monitor(args) == (2 if i == 0 else 0)
        result = json.loads(path.read_text())
        assert result["ranks"][0]["process_liveness"] == "exited"
        assert result["ranks"][1]["process_liveness"] == ("unknown" if i == 0 else "exited")
        assert result["shutdown"]["missing_recorders"] == ([1] if i == 0 else [])


def test_natural_completion_checks_process_identity_and_ignores_stop_files(tmp_path):
    path = tmp_path / "status.json"
    original = dict(
        run_id="current",
        updated_at_unix_ns=5,
        exit_recorders=2,
        ranks=[
            dict(rank=0, pid=10, hostname="a", process_liveness="alive"),
            dict(rank=1, pid=20, hostname="b", process_liveness="alive"),
        ],
    )
    path.write_text(json.dumps(original))
    a, b = [0, 10, "a"], [1, 20, "b"]
    proof = dict(run_id="current", sources={"0": b, "1": a})
    assert finalize(path, "current", 0, 2, natural=proof)
    result = json.loads(path.read_text())
    assert result["shutdown"]["method"] == "natural_completion"
    assert all(
        r["process_liveness"] == "exited" and r["gpu_progress"] == "completed"
        for r in result["ranks"]
    )
    for i, source in enumerate((a, b)):
        (tmp_path / f"node-{i}.heartbeat-exit.json").write_text(
            json.dumps(dict(run_id="current", sources=[source]))
        )
    for invalid in (
        dict(proof, run_id="old"),
        {},
        dict(proof, sources={"0": a}),
        dict(proof, sources={"0": b, "1": b}),
        dict(proof, sources={"0": a, "1": [1, 22, "b"]}),
    ):
        assert not finalize(path, "current", 0, 2, natural=invalid)
        assert json.loads(path.read_text())["shutdown"]["status"] == "incomplete"
    assert finalize(path, "current", 0, 2)
    assert json.loads(path.read_text())["ranks"][0]["gpu_progress"] == "stopped"


def _report():
    node = dict(
        sealed=True,
        local_exit_verified=True,
        training_failed=False,
        loss={},
        unfinished_probes=[],
        sources=[[0, 42, "server"]],
    )
    return dict(
        run_id="job",
        planned_stop=False,
        status="complete",
        missing_seals={},
        unconfirmed_probe_exits=[],
        missed_probe_events=[0],
        read_errors={},
        node_status={"0": node},
    )


def test_natural_exit_requires_all_local_and_global_evidence():
    from flagscale.runner.heartbeat.final_status import natural_proof

    report = _report()
    assert natural_proof(report, "job", 1)["sources"] == {"0": [0, 42, "server"]}
    assert not natural_proof(report, "job", 2)
    for change in (
        {"run_id": "old"},
        {"status": "incomplete"},
        {"planned_stop": True},
        {"missed_probe_events": [3]},
        {"read_errors": {"0": "disconnected"}},
        {"missing_seals": {"0": "missing"}},
        {"unconfirmed_probe_exits": [[0, 42]]},
    ):
        assert not natural_proof(dict(report, **change), "job", 1)
    for change in (
        {"sealed": False},
        {"sources": []},
        {"local_exit_verified": False},
        {"training_failed": True},
        {"loss": {"missing": 1}},
        {"unfinished_probes": [[0, 42]]},
    ):
        report = _report()
        report["node_status"]["0"].update(change)
        assert not natural_proof(report, "job", 1)


def test_monitor_reconciles_only_verified_natural_completion(tmp_path, monkeypatch):
    from flagscale.runner.heartbeat import monitor

    monkeypatch.setattr(monitor.signal, "signal", lambda *_: None)
    path = tmp_path / "status.json"
    (tmp_path / "retention").mkdir()
    report = tmp_path / "retention/report.json"
    (tmp_path / "rank_0_pid_42.heartbeat.jsonl").write_text(
        json.dumps(
            dict(
                event="process_start", run_id="job", rank=0, world_size=1, pid=42, hostname="server"
            )
        )
        + "\n"
    )
    args = monitor.build_parser().parse_args(
        [
            "--heartbeat-dir",
            str(tmp_path),
            "--report-file",
            str(tmp_path / "findings.jsonl"),
            "--status-file",
            str(path),
            "--run-id",
            "job",
            "--planned-stop-file",
            str(tmp_path / "stop.requested"),
            "--exit-recorders",
            "1",
            "--exit-timeout",
            "0",
            "--nice",
            "0",
            "--completion-file",
            str(tmp_path / "exit"),
            "--failure-grace-period",
            "0",
        ]
    )
    (tmp_path / "exit").write_text("0")
    assert monitor.run_monitor(args) == 2
    assert json.loads(path.read_text())["ranks"][0]["process_liveness"] == "unknown"
    report.write_text(json.dumps(_report()))
    assert monitor.run_monitor(args) == 0
    row = json.loads(path.read_text())["ranks"][0]
    assert (row["process_liveness"], row["gpu_progress"]) == ("exited", "completed")
    (tmp_path / "exit").write_text("1")
    assert monitor.run_monitor(args) == 0
    assert "shutdown" not in json.loads(path.read_text())


def test_report_wait_is_bounded_and_planned_stop_wins(tmp_path, monkeypatch):
    from flagscale.runner.heartbeat import final_status

    (tmp_path / "retention").mkdir()
    path = tmp_path / "status.json"
    path.write_text(
        json.dumps(
            dict(
                run_id="job",
                updated_at_unix_ns=3,
                exit_recorders=1,
                ranks=[dict(rank=0, pid=42, hostname="server")],
            )
        )
    )

    def publish(_):
        (tmp_path / "retention/report.json").write_text(json.dumps(_report()))

    monkeypatch.setattr(final_status.time, "sleep", publish)
    assert final_status.finish_success(path, tmp_path, "job", 2, 1)
    (tmp_path / "stop.requested").write_text(json.dumps(dict(run_id="job")))
    (tmp_path / "node-0.heartbeat-exit.json").write_text(
        json.dumps(dict(run_id="job", sources=[[0, 42, "server"]]))
    )
    assert final_status.finish_success(path, tmp_path, "job", 0, 1)
    assert json.loads(path.read_text())["ranks"][0]["gpu_progress"] == "stopped"
