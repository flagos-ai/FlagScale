# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Per-node recent evidence and independently pinned operations. No per-call files."""

import json
import threading
from collections import Counter, OrderedDict

from .profiler_bridge import GRAPH_SNAPSHOT, graph_progress, graph_replay_evidence


def call_key(row):
    return (
        row.get("hostname"),
        row.get("pid"),
        row.get("profiler_process_token", row.get("process_token")),
        row.get("call_seq"),
    )


class ByteWindow:
    def __init__(self, budget):
        if budget < 1:
            raise ValueError("Empty trace window")
        self.budget = budget
        self.rows = OrderedDict()
        self.size = 0
        self.end = 0

    def append(self, raw, on_evict=None):
        self.end += 1
        self.rows[self.end] = raw
        self.size += len(raw)
        while self.size > self.budget:
            _, old = self.rows.popitem(last=False)
            self.size -= len(old)
            if on_evict:
                on_evict(old)

    def after(self, cursor, limit):
        first = next(iter(self.rows), self.end + 1)
        start = max(first, cursor + 1)
        size, records = 0, []
        for seq in range(start, self.end + 1):
            raw = self.rows[seq]
            records.append(raw)
            size += len(raw)
            if size >= limit:
                break
        return first, start + len(records) - 1, records


def _timing_only_failure(row):
    """Require an explicit stop callback. A zero in a partial snapshot isn't one."""
    channels = row.get("channels")
    if not (
        row.get("timing_invalid") is True
        and row.get("invalid") is False
        and isinstance(channels, list)
        and len(channels) == row.get("expected_channels")
    ):
        return False
    seen = set()
    invalid = False
    for channel in channels:
        if not isinstance(channel, dict):
            return False
        i, start, end = (channel.get(k) for k in ("channel_id", "begin", "end"))
        if not all(type(v) is int and v >= 0 for v in (i, start, end)) or i in seen:
            return False
        seen.add(i)
        if channel.get("timing_invalid") is True:
            invalid = True
        elif not 0 < start <= end:
            return False
    return invalid


def valid_channels(row):
    expected, channels = row.get("expected_channels"), row.get("channels")
    if type(expected) is not int or expected <= 0 or not isinstance(channels, list):
        return False
    seen = set()
    for item in channels:
        if not isinstance(item, dict):
            return False
        ch, begin, end = (item.get(k) for k in ("channel_id", "begin", "end"))
        if not all(type(x) is int for x in (ch, begin, end)):
            return False
        if ch < 0 or ch in seen or not 0 < begin <= end:
            return False
        seen.add(ch)
    return len(seen) == expected and row.get("invalid") is False and not row.get("timing_invalid")


class IncidentWatch:
    """Bound updates for the specific calls that were pending at first observation."""

    def __init__(self, keys, budget):
        self.calls = {key[1:5] for key in keys if key[0] != "graph"}
        self.replays = {key for key in keys if key[0] == "graph"}
        self.budget = budget
        self.rows = {}
        self.size = 0
        self.omitted = 0

    def observe(self, key, raw):
        if key[0] == "graph" and key not in self.replays:
            return
        if key[0] != "graph" and key[1:5] not in self.calls:
            return
        size = self.size + len(raw) - len(self.rows.get(key, b""))
        if size > self.budget:
            self.omitted += 1
            return
        self.rows[key] = raw
        self.size = size


class NodeEvidence:
    def __init__(self, run_id, budget):
        self.run_id = run_id
        self.lock = threading.RLock()
        self.probe = ByteWindow(budget)
        self.bridge = ByteWindow(budget)
        self.pin_budget = budget
        self.pins = {}
        self.pin_bytes = 0
        self.enter_rows = {}
        self.device_calls = Counter()
        self.known = set()
        self.unfinished_probes = set()
        self.probe_cutoffs = {}
        self.bridge_cutoffs = {}
        self.bridged = set()
        self.bridge_errors = set()
        self.bridge_index = {}
        self.graph_pending = {}
        self.timing_examples = ByteWindow(min(budget, 64 * 1024))
        self.sealed = False
        self.training_failed = False
        self.local_exit_verified = False
        self.forgotten = {}
        self.counts = Counter()
        self.loss = Counter()
        self.loss_sources = set()
        # Only calls present in a frozen incident are watched after it. Each
        # slot keeps at most the keys already present in the bounded pin set.
        self.watches = {}
        self.device_seen_while_open = set()

    def _pin(self, key, raw):
        old = self.pins.get(key, b"")
        if self.pin_bytes + len(raw) - len(old) > self.pin_budget:
            self.loss_sources.add(key[1:3])
            self.loss["pending_capacity_exceeded"] += 1
            return
        self.pin_bytes += len(raw) - len(old)
        self.pins[key] = raw

    def _release(self, key):
        self.pin_bytes -= len(self.pins.pop(key, b""))

    def _evicted_probe(self, raw):
        event = json.loads(raw)
        if event.get("event") == "nccl_call" and event.get("phase") == "enter":
            key = call_key(event)
            if self.enter_rows.get(key) is raw:
                self.enter_rows.pop(key)

    def _evicted_bridge(self, raw):
        row = json.loads(raw)
        key = call_key(row)
        group = self.bridge_index.get(key)
        if group:
            group.popitem(last=False)
            if not group:
                self.bridge_index.pop(key)
        if row.get("record_type") != GRAPH_SNAPSHOT and type(key[-1]) is int:
            self.forgotten[key[:3]] = max(key[-1], self.forgotten.get(key[:3], -1))

    def _append_bridge(self, call, raw):
        self.bridge_index.setdefault(call, OrderedDict())[self.bridge.end + 1] = raw
        self.bridge.append(raw, self._evicted_bridge)

    def _add_graph(self, row, raw):
        call = call_key(row)
        if (
            not isinstance(call[0], str)
            or not call[0]
            or any(type(i) is not int or i <= 0 for i in call[1:])
        ):
            raise ValueError("Invalid graph capture call")
        nodes, done = graph_progress(row)
        key = ("graph", *call, row["graph_id"], row["replay_id"])
        self.bridged.add(call[:2])
        previous = self.pins.get(key)
        if previous is not None:
            old_nodes, old_done = graph_progress(json.loads(previous))
            if nodes != old_nodes or not old_done <= done:
                raise ValueError("Graph progress regressed")
        elif done:
            self.loss["graph_launch_missing"] += 1
            self.loss_sources.add(call[:2])
            return
        else:
            self.counts["graph_calls_launched"] += 1
        for watch in self.watches.values():
            watch.observe(key, raw)
        if nodes == done:
            self.counts["graph_calls_completed"] += 1
            self._release(key)
            active = self.graph_pending[call]
            active.remove(key)
            if not active:
                del self.graph_pending[call]
            self._append_bridge(call, raw)
        else:
            self._pin(key, raw)
            if key in self.pins:
                self.graph_pending.setdefault(call, set()).add(key)

    def add(self, raw):
        row = json.loads(raw)
        if not isinstance(row, dict):
            raise ValueError("Trace record must be an object")
        with self.lock:
            kind = row.get("record_type")
            if kind == "flagscale_bridge_drain_v1":
                # Ingest validates the terminal marker only after EOF.
                return row
            if kind == GRAPH_SNAPSHOT:
                self._add_graph(row, raw)
            elif kind == "flagscale_profiler_v5_v1":
                key = ("device", *call_key(row), row["task_id"])
                self.bridged.add((row["hostname"], row["pid"]))
                self._append_bridge(call_key(row), raw)
                self.counts["device_records"] += 1
                call = call_key(row)
                waiting = self.pins.get(("await_device", *call))
                self._release(("await_device", *call))
                if ("cpu", *call) in self.pins:
                    self.device_seen_while_open.add(call)
                for watch in self.watches.values():
                    watch.observe(key, raw)
                previous = self.pins.get(key)
                if previous is not None:
                    earlier = json.loads(previous)
                    fields = (
                        "expected_channels",
                        "comm_id",
                        "api",
                        "count",
                        "datatype",
                        "rank",
                        "nranks",
                        "peer",
                    )
                    old = {v["channel_id"]: v for v in earlier["channels"]}
                    new = {v["channel_id"]: v for v in row["channels"]}
                    conflict = (
                        earlier["revision"] > row["revision"]
                        or (earlier["revision"] == row["revision"] and earlier != row)
                        or any(earlier.get(k) != row.get(k) for k in fields)
                        or any(
                            k not in new
                            or a["begin"] != new[k]["begin"]
                            or (a["end"] and a["end"] != new[k]["end"])
                            for k, a in old.items()
                        )
                    )
                    if conflict:
                        self.loss_sources.add(key[1:3])
                        self.loss["device_revision_conflict"] += 1
                        self._pin(("conflict", *key[1:]), raw)
                        return row
                timing_only = _timing_only_failure(row)
                if valid_channels(row) or timing_only:
                    if previous is not None:
                        self.device_calls[call] -= 1
                        if not self.device_calls[call]:
                            del self.device_calls[call]
                            self._release(("api_for_device", *call))
                    self._release(key)
                    if timing_only:
                        # All callbacks arrived, but unusable timestamps prove
                        # neither duration nor completion. Bound these separately
                        # so they cannot displace a truly pending graph replay.
                        self.counts["device_invalid_timing_records"] += 1
                        self.timing_examples.append(raw)
                    else:
                        self.counts["device_complete_records"] += 1
                else:
                    self._pin(key, raw)
                    if previous is None and key in self.pins:
                        self.device_calls[call] += 1
                        enter = (
                            waiting or self.enter_rows.get(call) or self.pins.get(("cpu", *call))
                        )
                        if enter:
                            self._pin(("api_for_device", *call), enter)
            elif kind == "flagscale_bridge_error_v1":
                self.bridge_errors.add((row.get("hostname"), row.get("pid")))
                self.loss_sources.add((row.get("hostname"), row.get("pid")))
                self.loss["bridge_error"] += 1
            elif kind == "flagscale_bridge_lifecycle_v1":
                self.counts["contexts_finalized"] += 1
            elif row.get("run_id") == self.run_id and "event" in row:
                self.probe.append(raw, self._evicted_probe)
                event = row["event"]
                if event == "process_start":
                    self.known.add((row["rank"], row["pid"], row["hostname"]))
                    if row.get("producer_finished") is False:
                        self.unfinished_probes.add((row["rank"], row["pid"]))
                elif event == "nccl_call":
                    phase = row.get("phase")
                    key = ("cpu", *call_key(row))
                    if phase == "enter":
                        call = call_key(row)
                        if len(raw) <= self.probe.budget:
                            self.enter_rows[call] = raw
                        self._pin(key, raw)
                        if self.device_calls.get(call):
                            self._pin(("api_for_device", *call), raw)
                        self.counts["api_enter"] += 1
                    elif phase == "exit":
                        previous = self.pins.get(key)
                        if previous:
                            begin = json.loads(previous).get("timestamp_mono_ns")
                            end = row.get("timestamp_mono_ns")
                            if type(begin) is int and type(end) is int and end >= begin:
                                self.counts["cpu_api_elapsed_ns"] += end - begin
                                self.counts["timed_api_exits"] += 1
                        self._release(key)
                        call = call_key(row)
                        # An asynchronous API return can precede the first profiler callback.
                        if (
                            previous
                            and row.get("profiler_bridge")
                            and row.get("result", 0) == 0
                            and row.get("comm_nranks", 0) > 1
                            and row.get("count", 0) > 0
                            and row.get("api")
                            in {
                                "ncclAllReduce",
                                "ncclAllGather",
                                "ncclReduceScatter",
                                "ncclReduce",
                                "ncclBroadcast",
                                "ncclSend",
                                "ncclRecv",
                            }
                            and call not in self.device_seen_while_open
                            and call not in self.bridge_index
                        ):
                            self._pin(("await_device", *call), previous)
                        self.device_seen_while_open.discard(call)
                        for watch in self.watches.values():
                            watch.observe(key, raw)
                        self.counts["api_exit"] += 1
                elif event == "probe_status":
                    source = (row["rank"], row["pid"])
                    if row.get("producer_finished") is True:
                        self.unfinished_probes.discard(source)
                    elif row.get("producer_finished") is False:
                        self.unfinished_probes.add(source)
                    for name in ("dropped_events", "write_errors", "sync_errors"):
                        if row.get(name, 0):
                            self.loss_sources.add((row.get("hostname"), row.get("pid")))
                            self.loss[name] = max(self.loss[name], row[name])
            else:
                raise ValueError("Unexpected run or record type")

        return row

    def confirm_cutoff(self, marker, rows):
        """Check the count on this connection, excluding the terminal marker."""
        with self.lock:
            host, pid = marker["hostname"], marker["pid"]
            if type(marker["rows"]) is not int or marker["rows"] != rows or rows < 1:
                raise ValueError("inconsistent drain count")
            if marker.get("record_type") == "flagscale_bridge_drain_v1":
                if (host, pid) not in self.bridged or self.bridge_cutoffs:
                    raise ValueError("inconsistent bridge drain identity")
                self.bridge_cutoffs[host, pid] = rows
            else:
                source = (marker["rank"], pid, host)
                if (
                    source not in self.known
                    or self.probe_cutoffs
                    or marker.get("producer_finished") is not True
                ):
                    raise ValueError("inconsistent probe drain identity")
                self.probe_cutoffs[source] = rows

    def drain_receipt(self):
        """Only the observed prefix of both streams, never a process-exit claim."""
        with self.lock:
            if self.loss or self.unfinished_probes or len(self.known) != 1:
                return None
            (source,) = self.known
            rank, pid, host = source
            key = (host, pid)
            if (
                source not in self.probe_cutoffs
                or self.bridged != {key}
                or key not in self.bridge_cutoffs
            ):
                return None
            return dict(
                run_id=self.run_id,
                rank=rank,
                pid=pid,
                hostname=host,
                bridge_rows=self.bridge_cutoffs[key],
                probe_rows=self.probe_cutoffs[source],
            )

    def _loss_ranks(self):
        if not self.loss:
            return []
        if any(
            k in self.loss
            for k in (
                "invalid_input_stream",
                "unclosed_producer_stream",
                "collector_terminated_before_seal",
            )
        ):
            return None
        owners = {(host, pid): rank for rank, pid, host in self.known}
        if not self.loss_sources or not self.loss_sources.issubset(owners):
            return None
        return sorted({owners[source] for source in self.loss_sources})

    def status(self):
        with self.lock:
            return dict(
                counts=dict(self.counts),
                loss=dict(self.loss),
                loss_ranks=self._loss_ranks(),
                sealed=self.sealed,
                training_failed=self.training_failed,
                local_exit_verified=self.local_exit_verified,
                unfinished_probes=sorted(self.unfinished_probes),
                trace_drain=self.drain_receipt(),
                probe_bytes=self.probe.size,
                bridge_bytes=self.bridge.size,
                pin_bytes=self.pin_bytes,
                byte_budget=self.probe.budget,
                pending=len(self.pins),
                last_sequence=self.probe.end,
                sources=sorted(self.known),
                bridge_sources=sorted(self.bridged),
            )

    def read(self, cursor, limit=2 * 1024 * 1024):
        with self.lock:
            first, last, rows = self.probe.after(cursor, limit)
            return dict(
                first=first, last=last, events=[json.loads(r) for r in rows], status=self.status()
            )

    def lookup(self, event):
        from .profiler_bridge import bridge_evidence

        key = call_key(event)
        with self.lock:
            if self.loss or (key[0], key[1]) in self.bridge_errors:
                reason = "node_collection_incomplete"
            else:
                rows = list(self.bridge_index.get(key, {}).values())
                rows.extend(self.pins[k] for k in self.graph_pending.get(key, ()))
                reason = None
                if self.forgotten.get(key[:3], -1) >= key[-1]:
                    # Graph snapshots are self-contained. Older ordinary task
                    # revisions can still make a legacy API lookup ambiguous.
                    rows = [
                        raw for raw in rows if json.loads(raw).get("record_type") == GRAPH_SNAPSHOT
                    ]
                    if not rows:
                        reason = "device_history_outside_window"
        if reason:
            with self.lock:
                pinned = [
                    json.loads(raw)
                    for k, raw in self.pins.items()
                    if k[0] == "device" and k[1:5] == key
                ]
                graph = [json.loads(self.pins[k]) for k in self.graph_pending.get(key, ())]
            result = {
                "inspector_correlation": "none",
                "kernel_execution_status": "unknown",
                "retained_device_progress": pinned,
                "inspector_kernel_status": "unknown",
                "inspector_correlation_reason": reason,
            }
            if graph:
                result["graph_replays"] = graph_replay_evidence(graph)
            return result
        return bridge_evidence(event, tuple(json.loads(raw) for raw in rows))

    def snapshot(self, include_recent):
        with self.lock:
            return dict(
                status=self.status(),
                pending=[json.loads(v) for v in self.pins.values()],
                invalid_timing_examples=[json.loads(v) for v in self.timing_examples.rows.values()],
                recent_probe=[json.loads(v) for v in self.probe.rows.values()]
                if include_recent
                else [],
                recent_bridge=[json.loads(v) for v in self.bridge.rows.values()]
                if include_recent
                else [],
            )

    def freeze_rank(self, rank, slot):
        """Capture references at detection time. Decode and persist off the ingest lock."""
        with self.lock:
            identities = {(h, p) for r, p, h in self.known if r == rank}
            pending = {k: raw for k, raw in self.pins.items() if k[1:3] in identities}
            self.watches[slot] = IncidentWatch(pending, self.pin_budget)
            return (
                identities,
                tuple(pending.values()),
                tuple(self.probe.rows.values()),
                tuple(self.bridge.rows.values()),
                self.status(),
            )

    def followup(self, slot):
        with self.lock:
            watch = self.watches[slot]
            return tuple(watch.rows.values()), watch.omitted


def incident_snapshot(rank, frozen):
    identities, pending, probe, bridge, status = frozen
    return dict(
        status=status,
        pending=[json.loads(raw) for raw in pending],
        recent_probe=[r for r in map(json.loads, probe) if r.get("rank") == rank],
        recent_bridge=[
            r for r in map(json.loads, bridge) if (r.get("hostname"), r.get("pid")) in identities
        ],
    )
