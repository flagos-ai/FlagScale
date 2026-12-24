# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Record stop observations without interpreting them as device failures."""

import json
from pathlib import Path


def stop_requested(directory, run_id):
    """Do not silence a new run on account of another launch's stop marker."""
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
