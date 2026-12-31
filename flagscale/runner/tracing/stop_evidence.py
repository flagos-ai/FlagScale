# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Record stop observations without interpreting them as device failures."""

import json
import shlex
from pathlib import Path

# A shutdown request can also originate from cleanup after a failed worker.
# Never infer who initiated the interruption or relabel other diagnostics.
TRAINING_INTERRUPTED = "training_interrupted"


def request_line(directory, run_id):
    marker = shlex.quote(str(Path(directory) / "stop.requested"))
    payload = shlex.quote(json.dumps({"run_id": run_id, "event": "stop_requested"}))
    return f"printf '%s\\n' {payload} >> {marker}"


def stop_requested(directory, run_id):
    """Match the stop request to the current run, including legacy per-run markers."""
    path = Path(directory) / "stop.requested"
    try:
        with path.open("rb") as marker:
            for line in marker:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if isinstance(row, dict) and row.get("run_id") == run_id:
                    return True
            # Older launchers touched an empty marker inside a per-run directory.
            return marker.tell() == 0 and path.parent.name == run_id
    except OSError:
        return False


def record_stop(directory, run_id, node_rank, event):
    """Append a run-scoped stop marker as the launcher does."""
    path = Path(directory) / "stop.requested"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as marker:
        marker.write(json.dumps(dict(run_id=run_id, node_rank=node_rank, event=event)) + "\n")
