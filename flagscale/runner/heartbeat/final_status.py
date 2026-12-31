# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Publish the heartbeat stop result after the live writer has exited."""

import json
import os
import tempfile
import time
from pathlib import Path


def natural_proof(report, run_id, count):
    """Only accept a complete Trace report with verified local exits on all hosts."""
    if (
        not isinstance(report, dict)
        or report.get("run_id") != run_id
        or report.get("status") != "complete"
        or report.get("planned_stop") is not False
        or report.get("missing_seals") != {}
        or report.get("unconfirmed_probe_exits") != []
        or report.get("read_errors") != {}
        or report.get("missed_probe_events") != [0] * count
    ):
        return {}
    nodes = report.get("node_status")
    if not isinstance(nodes, dict) or len(nodes) != count:
        return {}
    sources = {}
    for i in range(count):
        node = nodes.get(str(i))
        if (
            not isinstance(node, dict)
            or node.get("sealed") is not True
            or node.get("local_exit_verified") is not True
            or node.get("training_failed") is not False
            or node.get("loss") != {}
            or node.get("unfinished_probes") != []
            or not isinstance(node.get("sources"), list)
            or len(node["sources"]) != 1
        ):
            return {}
        sources[str(i)] = node["sources"][0]
    return dict(run_id=run_id, sources=sources)


def finish_success(path, trace_dir, run_id, timeout, count):
    """Wait within the shutdown budget. A planned stop always takes precedence."""
    from flagscale.runner.tracing.stop_evidence import stop_requested

    deadline = time.monotonic() + timeout
    report_path = trace_dir / "retention" / "report.json"
    while True:
        remaining = max(0, deadline - time.monotonic())
        if stop_requested(trace_dir, run_id):
            return finalize(path, run_id, remaining, count)
        try:
            # Avoid a negative lookup before the Trace analyzer publishes the report.
            if report_path.name in os.listdir(report_path.parent):
                report = json.loads(report_path.read_text())
                proof = natural_proof(report, run_id, count)
                if stop_requested(trace_dir, run_id):
                    return finalize(path, run_id, remaining, count)
                if proof or (isinstance(report, dict) and report.get("run_id") == run_id):
                    break
        except (OSError, ValueError):
            pass
        if not remaining:
            proof = {}
            break
        time.sleep(min(0.2, remaining))
    return finalize(path, run_id, 0, count, natural=proof)


def finalize(path, run_id, timeout, fallback_count=0, *, natural=None):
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
    if natural is not None:
        # The launcher has verified exit on each host and matched the Trace seals.
        # Natural completion has no planned-stop files. Fail closed on any mismatch.
        sources = natural.get("sources") if isinstance(natural, dict) else None
        if (
            isinstance(sources, dict)
            and natural.get("run_id") == run_id
            and len(status["ranks"]) == len(rows) == len(sources) == count
            and (not fallback_count or fallback_count == count)
        ):
            used = set()
            for index in range(count):
                source = sources.get(str(index))
                if not isinstance(source, list) or len(source) != 3:
                    break
                rank, pid, host = source
                if (
                    type(rank) is not int
                    or not 0 <= rank < count
                    or rank in confirmed
                    or type(pid) is not int
                    or pid <= 0
                    or not isinstance(host, str)
                    or not host
                    or (pid, host) in used
                    or rank not in rows
                    or (rows[rank].get("pid"), rows[rank].get("hostname")) != (pid, host)
                ):
                    break
                used.add((pid, host))
                confirmed[rank] = (pid, host)
            if len(confirmed) == count:
                pending.clear()
            else:
                confirmed.clear()
    while pending and natural is None:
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
            row.update(
                pid=pid,
                hostname=host,
                process_liveness="exited",
                gpu_progress="completed" if natural is not None else "stopped",
            )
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
    if natural is not None:
        status["shutdown"]["method"] = "natural_completion"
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
