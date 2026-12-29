# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Stream Probe events into the standard analyzer and fetch device evidence on demand."""

import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .retention_node import NodeClient, atomic
from .status_journal import StatusJournal
from .stop_evidence import MANUAL_STOP, stop_requested


class LiveNodes:
    enabled = True

    def __init__(self, directory, run_id, count, local_processes=0, *, worker_collectors=False):
        self.shared = Path(directory) / "retention"
        self.run_id, self.count, self.local_processes = run_id, count, local_processes
        self.clients = {}
        self.cursor = [0] * count
        self.gaps = [0] * count
        self.statuses = {}
        self.read_errors = {}
        self.owners = {}
        self.worker_collectors = worker_collectors
        self.rank_owners = {}
        self.pool = ThreadPoolExecutor(max_workers=max(1, min(count, 32)))
        self.max_read_rounds = 4
        self.pending_incidents = {}
        self.capture_errors = {}
        self.capture_generations = {}
        self.gap_seen = set()
        self.journal_offsets = {}

    def _client(self, node):
        if node not in self.clients:
            data = json.loads((self.shared / f"node-{node}.endpoint").read_text())
            if data["run_id"] != self.run_id or data["node"] != node:
                raise ValueError("mismatched recorder identity")
            self.clients[node] = NodeClient(data)
        return self.clients[node]

    def _read(self, node):
        return self._client(node).request(op="poll", cursor=self.cursor[node])

    def poll(self):
        events = []
        active = list(range(self.count))
        for _ in range(self.max_read_rounds):
            jobs = [(n, self.pool.submit(self._read, n)) for n in active]
            active = []
            for node, job in jobs:
                try:
                    data = job.result()
                    status = data["status"]
                    first, last = data["first"], data["last"]
                    previous = self.cursor[node]
                    rows = data["events"]
                    if not (previous <= last <= status["last_sequence"]):
                        raise ValueError("recorder sequence regressed")
                    if last - max(first - 1, previous) != len(rows) or not all(
                        isinstance(row, dict) for row in rows
                    ):
                        raise ValueError("inconsistent recorder response")
                    sources = [(r, p, h) for r, p, h in status["sources"]]
                    for rank, pid, host in sources:
                        self.owners[(host, pid)] = node
                        if self.worker_collectors:
                            self.rank_owners[rank] = node
                    self.gaps[node] += max(0, first - previous - 1)
                    self.cursor[node] = last
                    self.statuses[node] = status
                    self.read_errors.pop(node, None)
                    events.extend(rows)
                    if self.cursor[node] < status["last_sequence"]:
                        active.append(node)
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    self.read_errors[node] = str(exc)
            if not active:
                break
        return events

    def capture_gaps(self, analyzer):
        for node in range(self.count):
            status = self.statuses.get(node, {})
            if self.gaps[node] or (node in self.statuses and node in self.read_errors):
                affected = self._ranks(node)
            elif status.get("loss"):
                known = status.get("loss_ranks")
                affected = self._ranks(node) if known is None else set(known)
            else:
                continue
            new = {r for r in affected if (node, r) not in self.gap_seen}
            if new:
                related = set().union(*(analyzer.related_ranks(r) for r in new))
                self.incident(
                    related,
                    "retention_evidence_gap",
                    time.time_ns(),
                    source_node=node,
                    source_ranks=sorted(new),
                )
                self.gap_seen.update((node, r) for r in new)
        if self.pending_incidents:
            self.flush_incidents()

    def source_issues(self):
        sources = {}
        for node, status in self.statuses.items():
            issues = []
            affected = status.get("loss_ranks")
            unfinished = {tuple(source) for source in status.get("unfinished_probes", ())}
            if node in self.read_errors or self.cursor[node] < status["last_sequence"]:
                issues.append("retention_node_behind")
            for rank, pid, _ in status["sources"]:
                lost = (
                    (status.get("sealed") and (rank, pid) in unfinished)
                    or self.gaps[node]
                    or (status["loss"] and (affected is None or rank in affected))
                )
                sources[(rank, pid)] = tuple(issues) + (("retention_evidence_gap",) if lost else ())
        return sources

    def for_call(self, event):
        node = self.owners.get((event.get("hostname"), event.get("pid")))
        try:
            if node is None or self.gaps[node] or node in self.read_errors:
                raise ValueError("source unavailable")
            return self._client(node).request(op="lookup", event=event)
        except (OSError, KeyError, ValueError):
            return {
                "kernel_execution_status": "unknown",
                "inspector_kernel_status": "unknown",
                "inspector_correlation": "none",
                "inspector_correlation_reason": "retention_source_unavailable",
            }

    def _ranks(self, node):
        observed = {r for r, _, _ in self.statuses.get(node, {}).get("sources", [])}
        return observed | set(range(node * self.local_processes, (node + 1) * self.local_processes))

    def incident(self, ranks, kind, stamp, **details):
        trigger = dict(kind=kind, detected_at_unix_ns=stamp, **details)
        if self.worker_collectors:
            for rank in ranks:
                self.pending_incidents.setdefault((self.rank_owners.get(rank), rank), trigger)
            return
        for node in range(self.count):
            for rank in self._ranks(node) & ranks:
                self.pending_incidents.setdefault((node, rank), trigger)

    def flush_incidents(self):
        for node, rank in list(self.pending_incidents):
            if node is None and rank in self.rank_owners:
                trigger = self.pending_incidents.pop((None, rank))
                self.pending_incidents.setdefault((self.rank_owners[rank], rank), trigger)
        jobs = [
            (key, self.pool.submit(self._send_incident, *key, trigger))
            for key, trigger in self.pending_incidents.items()
            if key[0] is not None
        ]
        for key, job in jobs:
            try:
                generation = job.result()
                self.capture_generations[key[0]] = max(
                    generation, self.capture_generations.get(key[0], 0)
                )
            except (OSError, ValueError, KeyError) as exc:
                self.capture_errors[str(key)] = str(exc)
            else:
                self.capture_errors.pop(str(key), None)
                del self.pending_incidents[key]

    def _send_incident(self, node, rank, trigger):
        return self._client(node).request(op="incident", ranks=[rank], trigger=trigger)[
            "generation"
        ]

    def freeze_findings(self, findings, analyzer):
        for finding in findings:
            ranks = analyzer.incident_ranks(finding)
            for rank in ranks:
                self.incident(
                    {rank},
                    finding.hang_type,
                    finding.detected_at_unix_ns,
                    comm_uid_hash=finding.comm_uid_hash,
                    comm_seq=finding.comm_seq,
                    last_heartbeat_unix_ns=analyzer.last_heartbeat_ns(rank),
                    **(MANUAL_STOP if finding.details.get("planned_stop") else {}),
                )
        if self.pending_incidents:
            self.flush_incidents()

    def heartbeat_incidents(self, directory, analyzer):
        path = Path(directory) / "findings.jsonl"
        try:
            with path.open("rb") as f:
                offset = self.journal_offsets.get(path, 0)
                f.seek(offset if path.stat().st_size >= offset else 0)
                while line := f.readline():
                    if not line.endswith(b"\n"):
                        break
                    self.journal_offsets[path] = f.tell()
                    try:
                        row = json.loads(line)
                    except ValueError:
                        continue
                    if row.get("run_id") != self.run_id or type(row.get("rank")) is not int:
                        continue
                    self.incident(
                        analyzer.related_ranks(row["rank"]),
                        row.get("finding_type"),
                        row.get("detected_at_unix_ns"),
                        source_rank=row["rank"],
                        last_heartbeat_unix_ns=row.get("last_heartbeat_unix_ns"),
                        **(MANUAL_STOP if row.get("planned_stop") else {}),
                    )
        except FileNotFoundError:
            pass

    def _saved_status(self, node):
        journal = StatusJournal(self.shared / f"node-{node}.summary.json", self.run_id)
        last = journal.latest()
        if last and last[1] and last[2].get("sealed") is True:
            return last[2]
        saved = json.loads((self.shared / f"node-{node}.final.json").read_text())
        if not isinstance(saved, dict) or (saved.get("run_id"), saved.get("node")) != (
            self.run_id,
            node,
        ):
            raise ValueError("invalid seal identity")
        return saved["status"]

    def _seal_status(self, node, *, last_attempt=False):
        status = self.statuses.get(node)
        if status is not None:
            if status.get("sealed"):
                return status
            # A healthy collector publishes the file before reporting sealed.
            # Opening it while it is still being prepared can cache ENOENT on
            # NFS. Keep the disk fallback for lost contact and the deadline.
            if node not in self.read_errors and not last_attempt:
                return None
        return self._saved_status(node)

    def all_sealed(self):
        for node in range(self.count):
            try:
                if self._seal_status(node) is None:
                    return False
            except (OSError, KeyError, ValueError):
                return False
        return True

    def final_status(self, *, last_attempt=False):
        errors, finals = {}, {}
        for n in range(self.count):
            try:
                status = self._seal_status(n, last_attempt=last_attempt)
                if status is None:
                    errors[n] = "collector has not sealed yet"
                else:
                    finals[n] = status
            except (OSError, KeyError, ValueError) as exc:
                errors[n] = str(exc)
        complete = len(finals) == self.count and not self.pending_incidents
        planned = stop_requested(self.shared.parent, self.run_id)
        unconfirmed = []
        missing_drains = set(range(self.count)) if planned and self.worker_collectors else set()
        ranks_seen = set()
        for n, status in finals.items():
            ranks = {r for r, _, _ in status["sources"]}
            ranks_seen.update(ranks)
            unconfirmed.extend(status.get("unfinished_probes", []))
            expected = set(range(n * self.local_processes, (n + 1) * self.local_processes))
            sources = {(h, p) for _, p, h in status["sources"]}
            receipt = status.get("trace_drain")
            if (
                isinstance(receipt, dict)
                and receipt.get("run_id") == self.run_id
                and all(
                    type(receipt.get(k)) is int and receipt[k] > 0
                    for k in ("bridge_rows", "probe_rows")
                )
                and ranks == {receipt.get("rank")}
                and sources == {(receipt.get("hostname"), receipt.get("pid"))}
                and not status.get("unfinished_probes")
                and not status["loss"]
            ):
                missing_drains.discard(n)
            if (
                (self.worker_collectors and len(ranks) != 1)
                or (self.local_processes and ranks != expected)
                or not ranks
                or sources - {tuple(x) for x in status["bridge_sources"]}
                or self.cursor[n] != status["last_sequence"]
                or status["loss"]
                or (not planned and status.get("unfinished_probes"))
                or self.gaps[n]
            ):
                complete = False
        if missing_drains or (self.worker_collectors and ranks_seen != set(range(self.count))):
            complete = False
        return dict(
            run_id=self.run_id,
            status="complete" if complete else "incomplete",
            scope="received_probe_stream_and_retained_device_evidence",
            # SIGTERM can bypass atexit. Never attest to a producer's tail
            # just because the collector delivered its entire received stream.
            planned_stop=planned,
            unconfirmed_probe_exits=sorted(unconfirmed),
            unconfirmed_drain_collectors=sorted(missing_drains),
            missing_seals=errors,
            incident_capture_errors=dict(self.capture_errors),
            node_status=finals,
            probe_cursor=self.cursor,
            missed_probe_events=self.gaps,
            read_errors=self.read_errors,
        )

    def finish(self, analyzer, timeout, *, scan_before_report=None):
        end = time.monotonic() + timeout
        while True:
            for event in self.poll():
                analyzer.ingest(
                    event, observed_monotonic_s=time.monotonic(), observed_unix_ns=time.time_ns()
                )
            self.capture_gaps(analyzer)
            if scan_before_report is not None:
                scan_before_report()
            last_attempt = time.monotonic() >= end
            result = self.final_status(last_attempt=last_attempt)
            if not result["missing_seals"] and not self.pending_incidents:
                for node, generation in self.capture_generations.items():
                    try:
                        if (
                            self._client(node).request(op="incident_status")["persisted"]
                            < generation
                        ):
                            raise ValueError("incident window still being written")
                    except (OSError, KeyError, ValueError) as exc:
                        self.capture_errors[str(node)] = str(exc)
                    else:
                        self.capture_errors.pop(str(node), None)
            if (
                not result["missing_seals"]
                and not self.pending_incidents
                and not self.capture_errors
                and all(
                    self.cursor[n] >= s["last_sequence"] for n, s in result["node_status"].items()
                )
            ):
                break
            if last_attempt:
                break
            time.sleep(min(0.15, max(0, end - time.monotonic())))
        result["analysis_backlog"] = analyzer.backlog()
        if self.capture_errors or result["analysis_backlog"]["discarded_rounds"]:
            result["status"] = "incomplete"
        result["incident_capture_errors"] = dict(self.capture_errors)
        atomic(self.shared / "report.json", result)
        return result

    def acknowledge(self):
        for n in range(self.count):
            try:
                self._client(n).request(op="consumed")
            except (OSError, ValueError, KeyError):
                pass
        atomic(self.shared / "consumed", {"run_id": self.run_id})
        self.pool.shutdown()
