import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from flagscale.runner import shared_log_dirs


class SharedLogDirsTests(unittest.TestCase):
    def test_each_node_publishes_before_verification_even_on_retry(self):
        with tempfile.TemporaryDirectory() as base:
            trace = SimpleNamespace(
                enabled=True,
                run_id="run",
                trace_dir=f"{base}/trace 'logs'",
                retention_window_bytes=1,
            )
            heartbeat = SimpleNamespace(enabled=True, heartbeat_dir=f"{base}/heartbeat")
            for _ in range(2):
                shared_log_dirs.prepare_shared_log_dirs(["localhost"] * 2, 22, trace, heartbeat)
            parents = [
                Path(trace.trace_dir),
                Path(trace.trace_dir, "retention"),
                Path(heartbeat.heartbeat_dir),
            ]
            for directory in parents:
                values = sorted(p.read_text() for p in directory.glob(".flagscale-ready-*"))
                self.assertEqual(values, ["run/0\n"] * 2 + ["run/1\n"] * 2)
            self.assertEqual(parents[1].stat().st_mode & 0o077, 0)

    def test_old_or_missing_marker_blocks_verification(self):
        with tempfile.TemporaryDirectory() as base:
            args = ["sh", "-s", "--", "marker", "new", "2", "0", base]
            for content in (None, "old/0\n", "new/0\n"):
                if content:
                    Path(base, "marker-0").write_text(content)
                result = subprocess.run(
                    args, input=shared_log_dirs._VERIFY, capture_output=True, text=True
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("marker-", result.stderr)

    def test_skip_single_node_and_disabled_diagnostics(self):
        with patch.object(shared_log_dirs, "_run") as run:
            shared_log_dirs.prepare_shared_log_dirs(
                ["localhost"], 22, None, SimpleNamespace(enabled=True, heartbeat_dir="unused")
            )
            shared_log_dirs.prepare_shared_log_dirs(["a", "b"], 22, None, None)
            run.assert_not_called()
