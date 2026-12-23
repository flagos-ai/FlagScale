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
