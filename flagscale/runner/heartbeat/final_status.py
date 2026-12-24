# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Publish the heartbeat stop result after the last live update."""

import json
import os
import tempfile
import time
from pathlib import Path


def finalize(path, run_id, timeout, fallback_count=0):
    status = json.loads(path.read_text())
    if status["run_id"] != run_id:
        raise ValueError("heartbeat status belongs to another run")
    rows = {row["rank"]: row for row in status["ranks"]}
    count = status.get("exit_recorders") or fallback_count
    if not count:
        count = max((row.get("world_size", 0) or 0 for row in rows.values()), default=0)
    if count <= 0:
        raise ValueError("missing expected heartbeat recorder count")

    deadline = time.monotonic() + timeout
    pending = set(range(count))
    confirmed = {}
    conflicts = set()
    while pending:
        for index in sorted(pending):
            try:
                marker = json.loads((path.parent / f"node-{index}.heartbeat-exit.json").read_text())
                if marker["run_id"] != run_id:
                    continue
                ((rank, pid, host),) = marker["sources"]
                if type(rank) is not int or not 0 <= rank < count:
                    continue
                if type(pid) is not int or pid <= 0 or not isinstance(host, str) or not host:
                    continue
                row = rows.get(rank, {})
                if row.get("pid") not in (None, pid) or row.get("hostname") not in (None, host):
                    continue
            except (OSError, ValueError, TypeError, KeyError):
                continue
            if rank in confirmed:
                conflicts.add(rank)
            confirmed[rank] = (pid, host)
            pending.remove(index)
        if not pending or time.monotonic() >= deadline:
            break
        time.sleep(min(0.2, max(0, deadline - time.monotonic())))

    unknown = (set(range(count)) | set(rows)) - (confirmed.keys() - conflicts)
    for rank in sorted(set(range(count)) | set(rows)):
        row = rows.setdefault(rank, {"rank": rank})
        if rank in unknown:
            row.update(process_liveness="unknown", gpu_progress="unknown")
        else:
            pid, host = confirmed[rank]
            row.update(pid=pid, hostname=host, process_liveness="exited", gpu_progress="stopped")
    now = time.time_ns()
    status.setdefault("last_live_update_unix_ns", status["updated_at_unix_ns"])
    status.update(
        ranks=[rows[r] for r in sorted(rows)],
        updated_at_unix_ns=now,
        shutdown={
            "status": "incomplete" if unknown or pending else "complete",
            "missing_recorders": sorted(pending),
            "unconfirmed_ranks": sorted(unknown),
        },
    )
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        try:
            json.dump(status, f, sort_keys=True)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
            os.replace(f.name, path)
        finally:
            Path(f.name).unlink(missing_ok=True)
    return status["shutdown"]["status"] == "complete"
