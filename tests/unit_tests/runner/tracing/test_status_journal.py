# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
import tempfile
import unittest
from pathlib import Path

from flagscale.runner.tracing.status_journal import StatusJournal


class JournalTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.case = Path(temporary.name)
        self.path = self.case / "node-0.summary.json"
        self.writer = StatusJournal(self.path, "run", 256)
        self.writer.reserve()

    def test_rotation_bounded_reuses_both_inodes_and_rejects_oversize(self):
        w = self.writer
        inodes = [p.stat().st_ino for p in w.paths]
        previous = {}
        for i in range(620):
            w.publish({"x": "X" * 128})
            path = w.paths[w.slot]
            self.assertEqual(w.latest(), (i + 1, False, {"x": "X" * 128}))
            self.assertLessEqual(path.stat().st_size, 256)
            self.assertNotEqual(previous.get(path), path.stat().st_size)
            previous[path] = path.stat().st_size
        self.assertEqual([p.stat().st_ino for p in w.paths], inodes)
        with self.assertRaises(ValueError):
            w.publish({"x": "X" * 300})
        self.assertEqual(w.latest()[0], 620)

    def test_stale_wrong_stream_torn_tail_and_bad_crc(self):
        w = self.writer
        w.publish({"n": 1})
        w.publish({"n": 2}, final=True)
        self.assertIsNone(StatusJournal(self.path, "old", 256).latest())
        with self.assertRaises(ValueError):
            w.publish({"n": 3})
        path = w.paths[0]
        data = path.read_bytes()
        for raw in (data[:-1], data.replace(b'"n":2', b'"n":4')):
            path.write_bytes(raw)
            self.assertEqual(StatusJournal(self.path, "run", 256).latest(), (1, False, {"n": 1}))
        other = StatusJournal(self.case / "node-1.summary.json", "run", 256)
        other.reserve()
        other.paths[0].write_bytes(data)
        self.assertIsNone(other.latest())

    def test_reader_never_moves_backwards_or_promotes_a_partial_record(self):
        w = self.writer
        w.publish({"x": "X" * 128})
        w.publish({"x": "Y" * 128})
        reader = StatusJournal(self.path, "run", 256)
        self.assertEqual(reader.latest()[0], 2)
        w.paths[1].unlink()
        self.assertIsNone(reader.latest())
        self.assertEqual((reader.open_errors, reader.regressions), (1, 1))
        self.assertEqual(StatusJournal(self.path, "run", 256).latest()[0], 1)


def test_offline_fallback_needs_a_terminal_sealed_snapshot(tmp_path):
    from flagscale.runner.tracing.retention_monitor import LiveNodes

    live = LiveNodes(tmp_path, "this-run", 1)
    live.shared.mkdir()
    journal = StatusJournal(live.shared / "node-0.summary.json", "this-run")
    journal.reserve()
    journal.publish({"sealed": True})
    assert not live.all_sealed()
    journal.publish({"sealed": True, "last_sequence": 7}, final=True)
    assert live.all_sealed()
    assert live._saved_status(0)["last_sequence"] == 7
    live.pool.shutdown()


def test_worker_success_marker_requires_local_zero_exit(tmp_path, monkeypatch):
    import subprocess

    from flagscale.runner.tracing import retention_node
    from flagscale.runner.tracing.config import TraceLaunchConfig

    marker = tmp_path / "private folder" / "worker"
    marker.parent.mkdir()
    monkeypatch.setattr(retention_node, "socket_path", lambda *_: marker)
    (tmp_path / "retention").mkdir()
    launch = TraceLaunchConfig(
        enabled=True, trace_dir=str(tmp_path), run_id="job", retention_window_bytes=100
    )
    for command in ("false", "true"):
        result = subprocess.run(
            ["bash", "-c", f'cmd={command}; bash -c "{launch.command_body(0)}"']
        )
        assert result.returncode == int(command == "false")
        assert marker.with_suffix(".success").exists() == (command == "true")
        assert not (tmp_path / "retention/success-0").exists()
        assert marker.with_suffix(".seal").exists()
        marker.with_suffix(".seal").unlink()


def test_local_exit_checks_host_pid_and_process_disappearance(monkeypatch):
    import os
    import socket

    from flagscale.runner.tracing.retention_node import local_exit_confirmed

    source = (0, os.getpid(), socket.gethostname())
    assert not local_exit_confirmed([source])
    assert not local_exit_confirmed([])
    assert not local_exit_confirmed([source, source])
    assert not local_exit_confirmed([(0, 0, source[2])])
    assert not local_exit_confirmed([(0, source[1], "elsewhere")])

    def missing(pid, sig):
        assert pid == source[1] and sig == 0
        raise ProcessLookupError

    monkeypatch.setattr(os, "kill", missing)
    assert local_exit_confirmed([source])
