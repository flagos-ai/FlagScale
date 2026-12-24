# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""In-memory analysis for CPU-side NCCL probe events.

The analyzer deliberately reports observable facts. It does not classify a missing
collective entry as a GPU or NCCL failure without independent evidence.
"""

from __future__ import annotations

import json
import zlib
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from typing import Any

_COLLECTIVE_APIS = {
    "ncclAllReduce",
    "ncclAllGather",
    "ncclReduceScatter",
    "ncclBroadcast",
    "ncclReduce",
}
_NCCL_IN_PROGRESS_RESULT = 7


@dataclass(frozen=True)
class Finding:
    """A deduplicated hang or stall finding."""

    hang_type: str
    run_id: str
    comm_uid_hash: str
    comm_seq: int
    detected_at_unix_ns: int
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class _Heartbeat:
    event: dict[str, Any]
    effective_seen_monotonic_s: float


@dataclass
class _ProcessStart:
    event: dict[str, Any]
    effective_seen_monotonic_s: float


@dataclass
class _CollectiveRound:
    run_id: str
    comm_uid_hash: str
    comm_seq: int
    expected_nranks: int
    first_seen_monotonic_s: float
    enters: dict[int, dict[str, Any]] = field(default_factory=dict)
    exits: dict[int, dict[str, Any]] = field(default_factory=dict)
    detection_phase: str = "unknown"


@dataclass
class _CallState:
    enter: dict[str, Any]
    effective_seen_monotonic_s: float


@dataclass
class _P2PCall:
    event: dict[str, Any]
    effective_seen_monotonic_s: float


@dataclass
class _P2PDirection:
    calls: dict[tuple[Any, ...], _P2PCall] = field(default_factory=dict)
    by_operation: dict[tuple[str, int], set[tuple[Any, ...]]] = field(default_factory=dict)
    by_time_bucket: dict[tuple[str, int], set[tuple[Any, ...]]] = field(default_factory=dict)


class TraceAnalyzer:
    """Detect H1, H2, and CPU-observable H3 NCCL communication facts."""

    def __init__(
        self,
        *,
        run_id: str,
        initial_heartbeat_timeout_s: float | None = None,
        heartbeat_timeout_s: float = 30.0,
        collective_timeout_s: float = 60.0,
        delayed_enter_threshold_s: float = 30.0,
        checkpoint_timeout_s: float = 1800.0,
        p2p_timeout_s: float = 60.0,
        p2p_match_window_s: float = 30.0,
        missing_exit_timeout_s: float = 60.0,
        detect_heartbeat_timeouts: bool = False,
        max_active_rounds: int = 4096,
        late_round_bytes: int = 16 * 1024 * 1024,
    ) -> None:
        self.run_id = run_id
        self.heartbeat_timeout_s = float(heartbeat_timeout_s)
        self.initial_heartbeat_timeout_s = float(
            heartbeat_timeout_s
            if initial_heartbeat_timeout_s is None
            else initial_heartbeat_timeout_s
        )
        self.collective_timeout_s = float(collective_timeout_s)
        self.delayed_enter_threshold_s = float(delayed_enter_threshold_s)
        self.checkpoint_timeout_s = float(checkpoint_timeout_s)
        self.p2p_timeout_s = float(p2p_timeout_s)
        self.p2p_match_window_s = float(p2p_match_window_s)
        self.missing_exit_timeout_s = float(missing_exit_timeout_s)
        self.detect_heartbeat_timeouts = detect_heartbeat_timeouts

        self._processes: dict[int, _ProcessStart] = {}
        self._heartbeats: dict[int, _Heartbeat] = {}
        self._probe_status: dict[int, dict[str, Any]] = {}
        self.unfinished_probes = set()
        self._comm_members: dict[tuple[str, str], dict[int, int]] = {}
        self._rounds: dict[tuple[str, str, int], _CollectiveRound] = {}
        self._open_calls: dict[tuple[int, int, int], _CallState] = {}
        self._error_exits: dict[tuple[int, int, int], dict[str, Any]] = {}
        self._p2p_calls: dict[tuple[str, str, int, int], _P2PDirection] = {}
        self._seen_p2p_ids: set[tuple[Any, ...]] = set()
        self._resolved_p2p_ids: set[tuple[Any, ...]] = set()
        self._reported_missing_p2p_until: dict[tuple[Any, ...], float] = {}
        self._h2_suppressed_calls: set[tuple[int, int, int]] = set()
        # Timeout findings have already been persisted by the monitor. Keep
        # recent details for late peers without rescanning every expired round.
        self._reported = OrderedDict()
        self._max_active_rounds = max(1, max_active_rounds)
        self._late_budget = max(0, late_round_bytes)
        self._late = OrderedDict()
        self._late_bytes = 0
        self._late_due = {}
        self._retired_through = {}
        self._discarded_rounds = 0

    def _restore_round(self, key):
        current = self._rounds.get(key)
        if current is not None:
            return current
        packed = self._late.pop(key, None)
        if packed is None:
            return None
        self._late_bytes -= len(packed)
        self._late_due.pop(key, None)
        data, seen = json.loads(zlib.decompress(packed))
        for field_name in ("enters", "exits"):
            data[field_name] = {int(k): v for k, v in data[field_name].items()}
        restored = self._rounds[key] = _CollectiveRound(**data)
        for rank, timestamp in seen.items():
            event = restored.enters[int(rank)]
            self._open_calls.setdefault(_call_key(event), _CallState(event, timestamp))
        return restored

    def backlog(self):
        return dict(
            active_rounds=len(self._rounds),
            compressed_rounds=len(self._late),
            compressed_bytes=self._late_bytes,
            discarded_rounds=self._discarded_rounds,
        )

    def _limit_rounds(self, now_unix_ns, findings):
        before = self._discarded_rounds
        # Scan first so a fully delivered batch never consumes the late budget.
        excess = len(self._rounds) - self._max_active_rounds
        if excess <= 0:
            return
        for key in list(self._rounds)[:excess]:
            item = self._rounds.pop(key)
            seen = {
                rank: call.effective_seen_monotonic_s
                for rank, event in item.enters.items()
                if (call := self._open_calls.get(_call_key(event))) is not None
            }
            self._discard_round_open_calls(item)
            if len(item.enters) < item.expected_nranks:
                if ("collective_missing_enter", *key) not in self._reported:
                    delay = (
                        self.checkpoint_timeout_s
                        if item.detection_phase == "checkpointing"
                        else self.collective_timeout_s
                    )
                    self._late_due[key] = item.first_seen_monotonic_s + delay
            elif not any(
                (kind, *key) in self._reported
                for kind in ("collective_missing_exit", "collective_all_ranks_stuck")
            ):
                last = max(seen.values(), default=item.first_seen_monotonic_s)
                self._late_due[key] = last + self.missing_exit_timeout_s
            packed = zlib.compress(
                json.dumps((vars(item), seen), separators=(",", ":")).encode(), 1
            )
            self._late[key] = packed
            self._late_bytes += len(packed)
            while self._late_bytes > self._late_budget or len(self._late) > 16384:
                old, value = self._late.popitem(last=False)
                self._late_bytes -= len(value)
                self._late_due.pop(old, None)
                self._retire_round(old)
        if before != self._discarded_rounds:
            findings.append(
                Finding(
                    hang_type="trace_backlog_limit",
                    run_id=self.run_id,
                    comm_uid_hash="",
                    comm_seq=-1,
                    detected_at_unix_ns=now_unix_ns,
                    details=dict(
                        self.backlog(), confidence="unknown", reason="incomplete_rounds_evicted"
                    ),
                )
            )

    def _retire_round(self, key):
        _, comm, seq = key
        self._discarded_rounds += 1
        self._retired_through[comm] = max(seq, self._retired_through.get(comm, -1))
        self._forget_round_keys(key)

    def _forget_round_keys(self, key):
        for kind in (
            "collective_missing_enter",
            "collective_missing_exit",
            "collective_all_ranks_stuck",
            "delayed_collective_enter",
            "collective_signature_mismatch",
        ):
            self._reported.pop((kind, *key), None)

    def incident_ranks(self, finding):
        """Translate communicator-local ranks to the global ranks used by recorders."""
        members = self._comm_members.get((self.run_id, finding.comm_uid_hash), {})
        detail = finding.details
        ends = [detail.get(k) for k in ("src_comm_rank", "dst_comm_rank")]
        if all(i in members for i in ends):
            return {members[i] for i in ends}
        ranks = set(members.values())
        ranks.update(
            r for r in (detail.get("rank"), detail.get("root_rank")) if type(r) is int and r >= 0
        )
        return ranks

    def related_ranks(self, rank):
        """Peers in outstanding communication when a heartbeat or stream goes missing."""
        ranks = {rank}
        for run, comm in {(r, c) for r, c, _ in self._rounds}:
            group = self._comm_members.get((run, comm), {}).values()
            if rank in group:
                ranks.update(group)
        for run, comm, src, dst in self._p2p_calls:
            members = self._comm_members.get((run, comm), {})
            peers = {members[key] for key in (src, dst) if key in members}
            if rank in peers:
                ranks.update(peers if len(peers) == 2 else members.values())
        return ranks

    def last_heartbeat_ns(self, rank):
        sample = self._heartbeats.get(rank)
        return sample.event.get("timestamp_unix_ns") if sample else None

    def ingest(
        self,
        event: dict[str, Any],
        *,
        observed_monotonic_s: float,
        observed_unix_ns: int,
    ) -> bool:
        """Ingest one decoded JSON event.

        Returns ``True`` when the event belongs to this run and was accepted.
        """
        if event.get("run_id") != self.run_id:
            return False

        event_type = event.get("event")
        if event_type in ("process_start", "probe_status") and "producer_finished" in event:
            source = (_as_int(event.get("rank"), default=-1), _as_int(event.get("pid"), default=-1))
            if event["producer_finished"] is True:
                self.unfinished_probes.discard(source)
            else:
                self.unfinished_probes.add(source)
        if event_type == "process_start":
            rank = _as_int(event.get("rank"), default=-1)
            if rank < 0:
                return False
            timestamp_ns = _as_int(event.get("timestamp_unix_ns"), default=observed_unix_ns)
            # Liveness follows the monitor's local receipt clock, like NVIDIA's
            # rank-monitor design. It must not depend on wall-clock sync across hosts.
            effective_seen = observed_monotonic_s
            previous = self._processes.get(rank)
            if previous is None or timestamp_ns >= _as_int(
                previous.event.get("timestamp_unix_ns"), default=0
            ):
                self._processes[rank] = _ProcessStart(event, effective_seen)
            return True

        if event_type == "heartbeat":
            rank = _as_int(event.get("rank"), default=-1)
            if rank < 0:
                return False
            timestamp_ns = _as_int(event.get("timestamp_unix_ns"), default=observed_unix_ns)
            previous = self._heartbeats.get(rank)
            if previous is None or timestamp_ns >= _as_int(
                previous.event.get("timestamp_unix_ns"), default=0
            ):
                self._heartbeats[rank] = _Heartbeat(
                    event=event,
                    effective_seen_monotonic_s=observed_monotonic_s,
                )
            return True

        if event_type == "probe_status":
            rank = _as_int(event.get("rank"), default=-1)
            if rank < 0:
                return False
            previous = self._probe_status.get(rank)
            timestamp_ns = _as_int(event.get("timestamp_unix_ns"), default=observed_unix_ns)
            if previous is None or timestamp_ns >= _as_int(
                previous.get("timestamp_unix_ns"), default=0
            ):
                self._probe_status[rank] = event
            return True

        if event_type == "comm_init" and _as_int(event.get("result"), default=1) == 0:
            comm_hash = str(event.get("comm_uid_hash", ""))
            comm_rank = _as_int(event.get("comm_rank"), default=-1)
            global_rank = _as_int(event.get("rank"), default=-1)
            if comm_hash and comm_rank >= 0 and global_rank >= 0:
                self._comm_members.setdefault((self.run_id, comm_hash), {})[comm_rank] = global_rank
            return True

        if event_type != "nccl_call":
            return event_type in {"process_start", "comm_destroy"}

        phase = str(event.get("phase", ""))
        if phase == "exit":
            return self._ingest_exit(event)
        if phase != "enter":
            return False

        call_key = _call_key(event)
        self._open_calls.setdefault(
            call_key,
            _CallState(
                enter=event,
                # Missing-exit age uses the monitor's receipt clock. It must not
                # depend on wall-clock synchronization between hosts.
                effective_seen_monotonic_s=observed_monotonic_s,
            ),
        )

        api = str(event.get("api", ""))
        if api in {"ncclSend", "ncclRecv"}:
            return self._ingest_p2p(
                event,
                observed_monotonic_s=observed_monotonic_s,
                observed_unix_ns=observed_unix_ns,
            )
        if api not in _COLLECTIVE_APIS:
            return True

        comm_hash = str(event.get("comm_uid_hash", ""))
        comm_seq = _as_int(event.get("comm_seq"), default=-1)
        comm_rank = _as_int(event.get("comm_rank"), default=-1)
        comm_nranks = _as_int(event.get("comm_nranks"), default=0)
        if not comm_hash or comm_seq < 0 or comm_rank < 0 or comm_nranks <= 0:
            return False

        key = (self.run_id, comm_hash, comm_seq)
        collective = self._restore_round(key)
        if collective is None and comm_seq <= self._retired_through.get(comm_hash, -1):
            # A late peer alone must not become a new reverse missing-rank alarm.
            self._open_calls.pop(call_key, None)
            return True
        if collective is None:
            collective = _CollectiveRound(
                run_id=self.run_id,
                comm_uid_hash=comm_hash,
                comm_seq=comm_seq,
                expected_nranks=comm_nranks,
                first_seen_monotonic_s=observed_monotonic_s,
            )
            self._rounds[key] = collective
        else:
            collective.expected_nranks = max(collective.expected_nranks, comm_nranks)

        # Keep the first entry per communicator rank. Duplicate records can occur if a
        # monitor restarts and replays a partial file.
        collective.enters.setdefault(comm_rank, event)
        global_rank = _as_int(event.get("rank"), default=-1)
        if global_rank >= 0:
            self._comm_members.setdefault((self.run_id, comm_hash), {})[comm_rank] = global_rank
        return True

    def _ingest_exit(self, event: dict[str, Any]) -> bool:
        call_key = _call_key(event)
        self._open_calls.pop(call_key, None)
        self._h2_suppressed_calls.discard(call_key)

        result = _as_int(event.get("result"), default=0)
        if result != 0 and not _is_nccl_in_progress(event):
            self._error_exits.setdefault(call_key, event)

        api = str(event.get("api", ""))
        if api not in _COLLECTIVE_APIS:
            return True
        comm_hash = str(event.get("comm_uid_hash", ""))
        comm_seq = _as_int(event.get("comm_seq"), default=-1)
        comm_rank = _as_int(event.get("comm_rank"), default=-1)
        if not comm_hash or comm_seq < 0 or comm_rank < 0:
            return True
        collective = self._restore_round((self.run_id, comm_hash, comm_seq))
        if collective is not None:
            collective.exits.setdefault(comm_rank, event)
        return True

    def scan(
        self,
        *,
        now_monotonic_s: float,
        now_unix_ns: int,
        hardware_health: Any | None = None,
        inspector: Any | None = None,
        trace_source_issues: dict[tuple[int, int], tuple[str, ...]] | None = None,
    ) -> list[Finding]:
        findings: list[Finding] = []
        if self.detect_heartbeat_timeouts:
            self._scan_heartbeats(
                now_monotonic_s=now_monotonic_s,
                now_unix_ns=now_unix_ns,
                output=findings,
            )
        self._scan_error_exits(
            now_unix_ns=now_unix_ns,
            hardware_health=hardware_health,
            inspector=inspector,
            output=findings,
        )
        # A burst can overflow the active window before a timeout is due.
        # Recheck parked rounds at their original deadlines, or on any late event.
        for key, due in list(self._late_due.items()):
            if now_monotonic_s >= due:
                self._restore_round(key)
        completed_rounds: list[tuple[str, str, int]] = []
        for key, collective in list(self._rounds.items()):
            detection_phase = self._collective_detection_phase(collective)
            checkpointing = detection_phase == "checkpointing"
            mismatch = self._detect_signature_mismatch(collective, now_unix_ns)
            if mismatch is not None:
                self._emit_once(("collective_signature_mismatch", *key), mismatch, findings)
                if len(collective.enters) >= collective.expected_nranks:
                    # Every rank entered, so the signature mismatch fully explains
                    # this round and there is no missing-enter condition to report.
                    self._discard_round_open_calls(collective)
                    completed_rounds.append(key)
                    continue
                # A mismatch among the observed ranks does not explain ranks that
                # never entered. Keep evaluating the incomplete round for H1.

            if len(collective.enters) >= collective.expected_nranks:
                delayed = self._detect_delayed_enter(
                    collective,
                    now_unix_ns,
                    detection_phase=detection_phase,
                )
                self._emit_once(("delayed_collective_enter", *key), delayed, findings)
                missing_exit = self._detect_collective_missing_exit(
                    collective,
                    now_monotonic_s=now_monotonic_s,
                    now_unix_ns=now_unix_ns,
                    hardware_health=hardware_health,
                    inspector=inspector,
                    trace_source_issues=trace_source_issues,
                )
                emitted = self._emit_once(
                    (
                        missing_exit.hang_type if missing_exit is not None else "",
                        *key,
                    ),
                    missing_exit,
                    findings,
                )
                if emitted and missing_exit is not None:
                    self._emit_hardware_hypothesis(missing_exit, findings)
                if len(collective.exits) >= collective.expected_nranks:
                    completed_rounds.append(key)
                continue

            elapsed_s = now_monotonic_s - collective.first_seen_monotonic_s
            timeout_s = self.checkpoint_timeout_s if checkpointing else self.collective_timeout_s
            if elapsed_s < timeout_s:
                continue
            missing = self._detect_missing_enter(
                collective,
                now_monotonic_s=now_monotonic_s,
                now_unix_ns=now_unix_ns,
                elapsed_s=elapsed_s,
                detection_phase=detection_phase,
                timeout_s=timeout_s,
                trace_source_issues=trace_source_issues,
            )
            self._emit_once(("collective_missing_enter", *key), missing, findings)

        for key in completed_rounds:
            self._rounds.pop(key, None)
            self._forget_round_keys(key)
        self._limit_rounds(now_unix_ns, findings)

        p2p_findings: list[Finding] = []
        self._scan_p2p(
            now_monotonic_s=now_monotonic_s,
            now_unix_ns=now_unix_ns,
            output=p2p_findings,
        )
        findings.extend(self._coalesce_missing_p2p_findings(p2p_findings))
        self._scan_single_missing_exits(
            now_monotonic_s=now_monotonic_s,
            now_unix_ns=now_unix_ns,
            hardware_health=hardware_health,
            inspector=inspector,
            output=findings,
            trace_source_issues=trace_source_issues,
        )
        return findings

    def _scan_error_exits(
        self,
        *,
        now_unix_ns: int,
        hardware_health: Any | None,
        inspector: Any | None,
        output: list[Finding],
    ) -> None:
        for call_key, event in list(self._error_exits.items()):
            result = _as_int(event.get("result"), default=-1)
            result_name = _result_name(event)
            hardware = self._hardware_for_event(hardware_health, event)
            inspector_evidence = self._inspector_for_event(inspector, event)
            finding = Finding(
                hang_type="nccl_error_exit",
                run_id=self.run_id,
                comm_uid_hash=str(event.get("comm_uid_hash", "")),
                comm_seq=_as_int(event.get("comm_seq"), default=-1),
                detected_at_unix_ns=now_unix_ns,
                details={
                    "rank": _as_int(event.get("rank"), default=-1),
                    "pid": _as_int(event.get("pid"), default=-1),
                    "api": event.get("api"),
                    "call_seq": _as_int(event.get("call_seq"), default=-1),
                    "result": result,
                    "result_name": result_name,
                    "error_category": _categorize_nccl_error(result, result_name),
                    "reason": "nccl_api_returned_error",
                    "confidence": "observed",
                    **hardware,
                    **inspector_evidence,
                },
            )
            emitted = self._emit_once(("nccl_error_exit", *call_key), finding, output)
            if emitted:
                self._emit_hardware_hypothesis(finding, output)
            self._error_exits.pop(call_key, None)

    def _exit_coverage(self, events, trace_source_issues):
        """An enter is direct evidence. An absent exit depends on its own source."""
        gaps = {}
        for event in events:
            rank, pid, _ = _call_key(event)
            status = self._probe_status.get(rank, {})
            issues = []
            if status and _as_int(status.get("pid"), default=pid) != pid:
                issues.append("probe_status_pid_mismatch")
            for name in ("write_errors", "sync_errors", "dropped_events"):
                if _as_int(status.get(name), default=0) > 0:
                    issues.append(name)
            if trace_source_issues is not None:
                issues.extend(trace_source_issues.get((rank, pid), ("trace_file_not_observed",)))
            if issues:
                gaps[str(rank)] = sorted(set(issues))
        if not gaps:
            return {"reason": "nccl_api_entered_but_did_not_return", "confidence": "observed"}
        return {
            "trace_source_coverage": "insufficient",
            "trace_event_loss_possible": True,
            "trace_source_issues_by_rank": gaps,
            "reason": "exit_not_observed_incomplete_trace",
            "confidence": "unknown",
        }

    def _detect_collective_missing_exit(
        self,
        collective: _CollectiveRound,
        *,
        now_monotonic_s: float,
        now_unix_ns: int,
        hardware_health: Any | None,
        inspector: Any | None,
        trace_source_issues,
    ) -> Finding | None:
        missing_ranks = sorted(set(collective.enters) - set(collective.exits))
        if not missing_ranks:
            return None

        ages: dict[int, float] = {}
        for comm_rank in missing_ranks:
            event = collective.enters[comm_rank]
            call = self._open_calls.get(_call_key(event))
            seen_s = (
                call.effective_seen_monotonic_s
                if call is not None
                else collective.first_seen_monotonic_s
            )
            ages[comm_rank] = max(0.0, now_monotonic_s - seen_s)
        if min(ages.values()) < self.missing_exit_timeout_s:
            return None

        root_comm_rank = max(ages, key=ages.get)
        root_event = collective.enters[root_comm_rank]
        inspector_by_rank = {
            str(comm_rank): self._inspector_for_event(inspector, collective.enters[comm_rank])
            for comm_rank in missing_ranks
        }
        root_inspector = inspector_by_rank[str(root_comm_rank)]
        hardware_by_rank = {
            str(comm_rank): self._hardware_for_event(hardware_health, collective.enters[comm_rank])
            for comm_rank in missing_ranks
        }
        health = _worst_gpu_health(
            [
                str(evidence.get("gpu_device_health", "not_collected"))
                for evidence in hardware_by_rank.values()
            ]
        )
        all_stuck = len(missing_ranks) >= collective.expected_nranks and not collective.exits
        return Finding(
            hang_type=("collective_all_ranks_stuck" if all_stuck else "collective_missing_exit"),
            run_id=collective.run_id,
            comm_uid_hash=collective.comm_uid_hash,
            comm_seq=collective.comm_seq,
            detected_at_unix_ns=now_unix_ns,
            details={
                "evidence": "api_enter_without_exit",
                "api": root_event.get("api"),
                "expected_nranks": collective.expected_nranks,
                "entered_comm_ranks": sorted(collective.enters),
                "exited_comm_ranks": sorted(collective.exits),
                "missing_exit_comm_ranks": missing_ranks,
                "stuck_scope": "all_ranks" if all_stuck else "partial_ranks",
                "root_rank": _as_int(root_event.get("rank"), default=-1),
                "root_comm_rank": root_comm_rank,
                "root_api": root_event.get("api"),
                "root_seq": _as_int(root_event.get("call_seq"), default=-1),
                "enter_timestamp_unix_ns": _as_int(root_event.get("timestamp_unix_ns"), default=0),
                "stuck_duration_s": ages[root_comm_rank],
                "stuck_duration_by_comm_rank": {
                    str(rank): age for rank, age in sorted(ages.items())
                },
                "last_records_by_rank": {
                    str(rank): {
                        "enter": _call_summary(collective.enters[rank]),
                        "exit": (
                            _call_summary(collective.exits[rank])
                            if rank in collective.exits
                            else None
                        ),
                    }
                    for rank in sorted(collective.enters)
                },
                "process_liveness": self._process_liveness(root_event, now_monotonic_s),
                "gpu_device_health": health,
                "gpu_hardware_by_comm_rank": hardware_by_rank,
                "inspector_evidence_by_comm_rank": inspector_by_rank,
                **root_inspector,
                **self._exit_coverage(
                    (collective.enters[rank] for rank in missing_ranks), trace_source_issues
                ),
                "root_cause_status": "unknown",
            },
        )

    def _scan_single_missing_exits(
        self,
        *,
        now_monotonic_s: float,
        now_unix_ns: int,
        hardware_health: Any | None,
        inspector: Any | None,
        output: list[Finding],
        trace_source_issues,
    ) -> None:
        for call_key, call in list(self._open_calls.items()):
            event = call.enter
            if call_key in self._h2_suppressed_calls:
                continue
            api = str(event.get("api", ""))
            comm_hash = str(event.get("comm_uid_hash", ""))
            comm_seq = _as_int(event.get("comm_seq"), default=-1)
            if (
                api in _COLLECTIVE_APIS
                and comm_hash
                and (self.run_id, comm_hash, comm_seq) in self._rounds
            ):
                # Collective-level priority prevents a downstream missing-exit
                # finding from obscuring a stronger H1 or H2 fact.
                continue
            age_s = now_monotonic_s - call.effective_seen_monotonic_s
            if age_s < self.missing_exit_timeout_s:
                continue
            hardware = self._hardware_for_event(hardware_health, event)
            inspector_evidence = self._inspector_for_event(inspector, event)
            finding = Finding(
                hang_type="nccl_missing_exit",
                run_id=self.run_id,
                comm_uid_hash=comm_hash,
                comm_seq=comm_seq,
                detected_at_unix_ns=now_unix_ns,
                details={
                    "evidence": "api_enter_without_exit",
                    "rank": _as_int(event.get("rank"), default=-1),
                    "pid": _as_int(event.get("pid"), default=-1),
                    "api": api,
                    "call_seq": _as_int(event.get("call_seq"), default=-1),
                    "phase": event.get("phase"),
                    "enter_timestamp_unix_ns": _as_int(event.get("timestamp_unix_ns"), default=0),
                    "stuck_duration_s": max(0.0, age_s),
                    "last_record": _call_summary(event),
                    "process_liveness": self._process_liveness(event, now_monotonic_s),
                    **self._exit_coverage([event], trace_source_issues),
                    "root_cause_status": "unknown",
                    **hardware,
                    **inspector_evidence,
                },
            )
            emitted = self._emit_once(("nccl_missing_exit", *call_key), finding, output)
            if emitted:
                self._emit_hardware_hypothesis(finding, output)

    def _hardware_for_event(
        self, hardware_health: Any | None, event: dict[str, Any]
    ) -> dict[str, Any]:
        if hardware_health is None:
            return {"gpu_device_health": "not_collected"}
        rank = _as_int(event.get("rank"), default=-1)
        heartbeat = self._heartbeats.get(rank)
        rank_event = dict(event)
        if heartbeat is not None:
            rank_event.update(heartbeat.event)
            rank_event.setdefault("hostname", event.get("hostname"))
            rank_event.setdefault("local_rank", event.get("local_rank"))
        try:
            evidence = hardware_health.for_rank(rank_event)
        except (AttributeError, TypeError, ValueError):
            return {"gpu_device_health": "unavailable"}
        return (
            dict(evidence) if isinstance(evidence, dict) else {"gpu_device_health": "unavailable"}
        )

    def _inspector_for_event(self, inspector: Any | None, event: dict[str, Any]) -> dict[str, Any]:
        if inspector is None:
            return {
                "inspector_correlation": "not_collected",
                "inspector_kernel_status": "not_collected",
                "kernel_execution_status": "unknown",
            }
        try:
            evidence = inspector.for_call(event)
        except (AttributeError, TypeError, ValueError):
            return {
                "inspector_correlation": "none",
                "inspector_kernel_status": "unknown",
                "kernel_execution_status": "unknown",
            }
        return (
            dict(evidence)
            if isinstance(evidence, dict)
            else {
                "inspector_correlation": "none",
                "inspector_kernel_status": "unknown",
                "kernel_execution_status": "unknown",
            }
        )

    def _process_liveness(self, event: dict[str, Any], now_monotonic_s: float) -> str:
        rank = _as_int(event.get("rank"), default=-1)
        heartbeat = self._heartbeats.get(rank)
        if heartbeat is None:
            return "unknown"
        event_pid = _as_int(event.get("pid"), default=-1)
        heartbeat_pid = _as_int(heartbeat.event.get("pid"), default=-2)
        if event_pid >= 0 and event_pid != heartbeat_pid:
            return "unknown"
        age_s = now_monotonic_s - heartbeat.effective_seen_monotonic_s
        return "alive" if age_s <= self.heartbeat_timeout_s else "stale"

    def _emit_hardware_hypothesis(self, source: Finding, output: list[Finding]) -> None:
        health = str(source.details.get("gpu_device_health", "not_collected"))
        if source.details.get("confidence") == "unknown" or health not in {"warning", "unhealthy"}:
            return
        rank = _as_int(source.details.get("rank"), default=-1)
        if rank < 0:
            rank = _as_int(source.details.get("root_rank"), default=-1)
        finding = Finding(
            hang_type="hardware_suspected",
            run_id=source.run_id,
            comm_uid_hash=source.comm_uid_hash,
            comm_seq=source.comm_seq,
            detected_at_unix_ns=source.detected_at_unix_ns,
            details={
                "source_hang_type": source.hang_type,
                "rank": rank,
                "gpu_device_health": health,
                "gpu_hardware": source.details.get("gpu_hardware"),
                "gpu_hardware_by_comm_rank": source.details.get("gpu_hardware_by_comm_rank"),
                "reason": "nccl_anomaly_with_correlated_gpu_health_evidence",
                "evidence_strength": "supporting",
                "confidence": "medium",
                "root_cause_status": "suspected",
            },
        )
        self._emit_once(
            (
                "hardware_suspected",
                source.hang_type,
                source.comm_uid_hash,
                source.comm_seq,
                rank,
            ),
            finding,
            output,
        )

    def _discard_round_open_calls(self, collective: _CollectiveRound) -> None:
        for event in collective.enters.values():
            self._open_calls.pop(_call_key(event), None)

    def _ingest_p2p(
        self,
        event: dict[str, Any],
        *,
        observed_monotonic_s: float,
        observed_unix_ns: int,
    ) -> bool:
        comm_hash = str(event.get("comm_uid_hash", ""))
        comm_rank = _as_int(event.get("comm_rank"), default=-1)
        peer = _as_int(event.get("peer"), default=-1)
        if not comm_hash or comm_rank < 0 or peer < 0:
            return False

        event_id = _p2p_event_id(event)
        if event_id in self._seen_p2p_ids:
            return True
        self._seen_p2p_ids.add(event_id)

        api = str(event.get("api", ""))
        src_rank, dst_rank = (comm_rank, peer) if api == "ncclSend" else (peer, comm_rank)
        key = (self.run_id, comm_hash, src_rank, dst_rank)
        timestamp_ns = _as_int(event.get("timestamp_unix_ns"), default=observed_unix_ns)
        call = _P2PCall(
            event=event,
            effective_seen_monotonic_s=_effective_seen_monotonic(
                timestamp_ns=timestamp_ns,
                observed_monotonic_s=observed_monotonic_s,
                observed_unix_ns=observed_unix_ns,
            ),
        )
        direction = self._p2p_calls.setdefault(key, _P2PDirection())
        self._add_p2p_call(direction, call)

        opposite_api = "ncclRecv" if api == "ncclSend" else "ncclSend"
        exact_candidates = self._p2p_candidates(
            direction,
            event,
            expected_api=opposite_api,
            require_same_signature=True,
        )
        # Resolve only a unique exact counterpart. Multiple candidates remain for the
        # timeout path, which reports ambiguity instead of inventing an ordering.
        if len(exact_candidates) == 1:
            candidate = exact_candidates[0]
            reverse_candidates = self._p2p_candidates(
                direction,
                candidate.event,
                expected_api=api,
                require_same_signature=True,
            )
            if len(reverse_candidates) == 1:
                self._resolve_p2p_calls(key, call, candidate)
        return True

    def _scan_p2p(
        self,
        *,
        now_monotonic_s: float,
        now_unix_ns: int,
        output: list[Finding],
    ) -> None:
        directions = sorted(
            self._p2p_calls.items(),
            key=lambda item: min(
                (call.effective_seen_monotonic_s for call in item[1].calls.values()),
                default=now_monotonic_s,
            ),
        )
        for key, direction in directions:
            for call in list(direction.calls.values()):
                event = call.event
                event_id = _p2p_event_id(event)
                if event_id not in direction.calls:
                    continue
                age_s = now_monotonic_s - call.effective_seen_monotonic_s
                if age_s < self.p2p_timeout_s:
                    continue

                api = str(event.get("api", ""))
                opposite_api = "ncclRecv" if api == "ncclSend" else "ncclSend"
                candidates = self._p2p_candidates(
                    direction,
                    event,
                    expected_api=opposite_api,
                    require_same_signature=False,
                )
                exact_candidates = self._p2p_candidates(
                    direction,
                    event,
                    expected_api=opposite_api,
                    require_same_signature=True,
                )
                reverse_exact_candidates: list[_P2PCall] = []

                if len(exact_candidates) == 1:
                    reverse_exact_candidates = self._p2p_candidates(
                        direction,
                        exact_candidates[0].event,
                        expected_api=api,
                        require_same_signature=True,
                    )
                    if len(reverse_exact_candidates) == 1:
                        self._resolve_p2p_calls(key, call, exact_candidates[0])
                        continue

                src_rank, dst_rank = key[2], key[3]
                if not candidates:
                    retain_until = self._reported_missing_p2p_until.get(event_id)
                    if retain_until is not None:
                        if now_monotonic_s < retain_until:
                            continue
                        self._resolve_p2p_calls(key, call)
                        continue

                    finding = Finding(
                        hang_type="p2p_missing_counterpart",
                        run_id=self.run_id,
                        comm_uid_hash=key[1],
                        comm_seq=_as_int(event.get("comm_seq"), default=-1),
                        detected_at_unix_ns=now_unix_ns,
                        details={
                            "observed_api": api,
                            "expected_api": opposite_api,
                            "src_comm_rank": src_rank,
                            "dst_comm_rank": dst_rank,
                            "count": _as_int(event.get("count"), default=-1),
                            "datatype": _as_int(event.get("datatype"), default=-1),
                            "local_group_id": _as_int(event.get("group_id"), default=0),
                            "local_group_op_index": _as_int(event.get("group_op_index"), default=0),
                            "local_p2p_op_index": _as_int(event.get("p2p_op_index"), default=-1),
                            "_event_timestamp_unix_ns": _as_int(
                                event.get("timestamp_unix_ns"), default=0
                            ),
                            "waited_s": max(0.0, age_s),
                            "reason": "counterpart_not_observed_in_match_window",
                            "clock_assumption": "hosts have synchronized wall clocks",
                            "confidence": "suspected",
                        },
                    )
                    self._emit_once(("p2p_missing_counterpart", event_id), finding, output)
                    self._h2_suppressed_calls.add(_call_key(event))
                    # Keep the reported call for one bounded grace period. A peer's
                    # trace file may be polled later even though the counterpart was
                    # issued within the matching window.
                    self._reported_missing_p2p_until[event_id] = (
                        now_monotonic_s + self.p2p_timeout_s
                    )
                    continue

                reverse_candidates: list[_P2PCall] = []
                if len(candidates) == 1:
                    reverse_candidates = self._p2p_candidates(
                        direction,
                        candidates[0].event,
                        expected_api=api,
                        require_same_signature=False,
                    )
                if len(candidates) == 1 and not exact_candidates and len(reverse_candidates) == 1:
                    candidate = candidates[0]
                    send_event, recv_event = (
                        (event, candidate.event) if api == "ncclSend" else (candidate.event, event)
                    )
                    finding = Finding(
                        hang_type="p2p_call_mismatch",
                        run_id=self.run_id,
                        comm_uid_hash=key[1],
                        comm_seq=_as_int(send_event.get("comm_seq"), default=-1),
                        detected_at_unix_ns=now_unix_ns,
                        details={
                            "mismatch_type": "count_or_datatype_mismatch",
                            "src_comm_rank": src_rank,
                            "dst_comm_rank": dst_rank,
                            "send": _p2p_summary(send_event),
                            "recv": _p2p_summary(recv_event),
                            "clock_assumption": "hosts have synchronized wall clocks",
                            "confidence": "confirmed",
                        },
                    )
                    pair_ids = tuple(
                        sorted(
                            (event_id, _p2p_event_id(candidate.event)),
                            key=repr,
                        )
                    )
                    self._emit_once(("p2p_call_mismatch", *pair_ids), finding, output)
                    self._h2_suppressed_calls.update((_call_key(event), _call_key(candidate.event)))
                    self._resolve_p2p_calls(key, call, candidate)
                    continue

                ambiguous_by_id = {
                    _p2p_event_id(item.event): item
                    for item in [
                        call,
                        *candidates,
                        *reverse_candidates,
                        *reverse_exact_candidates,
                    ]
                }
                ambiguous_calls = list(ambiguous_by_id.values())
                ambiguous_ids = tuple(
                    sorted((_p2p_event_id(item.event) for item in ambiguous_calls), key=repr)
                )
                finding = Finding(
                    hang_type="ambiguous_p2p_match",
                    run_id=self.run_id,
                    comm_uid_hash=key[1],
                    comm_seq=_as_int(event.get("comm_seq"), default=-1),
                    detected_at_unix_ns=now_unix_ns,
                    details={
                        "src_comm_rank": src_rank,
                        "dst_comm_rank": dst_rank,
                        "candidate_calls": [_p2p_summary(item.event) for item in ambiguous_calls],
                        "reason": "multiple_time_window_candidates",
                        "clock_assumption": "hosts have synchronized wall clocks",
                        "confidence": "unknown",
                    },
                )
                self._emit_once(("ambiguous_p2p_match", *ambiguous_ids), finding, output)
                self._resolve_p2p_calls(key, *ambiguous_calls)

            if not direction.calls:
                self._p2p_calls.pop(key, None)

        # Keep resolved IDs until the next scan so a replayed record from the same
        # polling batch remains deduplicated, without retaining its call payload in
        # the candidate indexes.
        self._seen_p2p_ids.difference_update(self._resolved_p2p_ids)
        self._resolved_p2p_ids.clear()

    @staticmethod
    def _coalesce_missing_p2p_findings(findings: list[Finding]) -> list[Finding]:
        """Combine a burst of missing calls on one P2P link into one finding."""
        grouped: dict[tuple[str, str, int, int], list[Finding]] = {}
        output: list[Finding] = []

        for finding in findings:
            if finding.hang_type != "p2p_missing_counterpart":
                output.append(finding)
                continue
            src_rank = _as_int(finding.details.get("src_comm_rank"), default=-1)
            dst_rank = _as_int(finding.details.get("dst_comm_rank"), default=-1)
            low_rank, high_rank = sorted((src_rank, dst_rank))
            key = (finding.run_id, finding.comm_uid_hash, low_rank, high_rank)
            grouped.setdefault(key, []).append(finding)

        coalesced: list[tuple[int, Finding]] = []
        for group in grouped.values():
            primary = min(
                group,
                key=lambda finding: (
                    _as_int(
                        finding.details.get("_event_timestamp_unix_ns"),
                        default=0,
                    ),
                    finding.comm_seq,
                ),
            )
            details = dict(primary.details)
            primary_timestamp_ns = _as_int(
                details.pop("_event_timestamp_unix_ns", None),
                default=0,
            )

            if len(group) > 1:
                comm_seqs = sorted(finding.comm_seq for finding in group)
                operation_indexes = sorted(
                    index
                    for finding in group
                    if (
                        index := _as_int(
                            finding.details.get("local_p2p_op_index"),
                            default=-1,
                        )
                    )
                    >= 0
                )
                directions = sorted(
                    {
                        (
                            _as_int(finding.details.get("src_comm_rank"), default=-1),
                            _as_int(finding.details.get("dst_comm_rank"), default=-1),
                            str(finding.details.get("observed_api", "")),
                        )
                        for finding in group
                    }
                )
                details.update(
                    {
                        "aggregated_missing_call_count": len(group),
                        "comm_seq_range": [comm_seqs[0], comm_seqs[-1]],
                        "affected_directions": [
                            {
                                "src_comm_rank": src_rank,
                                "dst_comm_rank": dst_rank,
                                "observed_api": api,
                            }
                            for src_rank, dst_rank, api in directions
                        ],
                    }
                )
                if operation_indexes:
                    details["local_p2p_op_index_range"] = [
                        operation_indexes[0],
                        operation_indexes[-1],
                    ]

            coalesced.append(
                (
                    primary_timestamp_ns,
                    Finding(
                        hang_type=primary.hang_type,
                        run_id=primary.run_id,
                        comm_uid_hash=primary.comm_uid_hash,
                        comm_seq=primary.comm_seq,
                        detected_at_unix_ns=primary.detected_at_unix_ns,
                        details=details,
                    ),
                )
            )

        output.extend(finding for _, finding in sorted(coalesced, key=lambda item: item[0]))
        return output

    def _add_p2p_call(self, direction: _P2PDirection, call: _P2PCall) -> None:
        event = call.event
        event_id = _p2p_event_id(event)
        direction.calls[event_id] = call

        api = str(event.get("api", ""))
        operation_index = _as_int(event.get("p2p_op_index"), default=-1)
        if operation_index >= 0:
            direction.by_operation.setdefault((api, operation_index), set()).add(event_id)

        bucket = self._p2p_time_bucket(event)
        if bucket is not None:
            direction.by_time_bucket.setdefault((api, bucket), set()).add(event_id)

    def _resolve_p2p_calls(
        self,
        key: tuple[str, str, int, int],
        *calls: _P2PCall,
    ) -> None:
        direction = self._p2p_calls.get(key)
        if direction is None:
            return
        for call in calls:
            event = call.event
            event_id = _p2p_event_id(event)
            if direction.calls.pop(event_id, None) is None:
                continue
            self._reported_missing_p2p_until.pop(event_id, None)
            self._resolved_p2p_ids.add(event_id)

            api = str(event.get("api", ""))
            operation_index = _as_int(event.get("p2p_op_index"), default=-1)
            if operation_index >= 0:
                self._discard_p2p_index(
                    direction.by_operation,
                    (api, operation_index),
                    event_id,
                )

            bucket = self._p2p_time_bucket(event)
            if bucket is not None:
                self._discard_p2p_index(
                    direction.by_time_bucket,
                    (api, bucket),
                    event_id,
                )

        if not direction.calls:
            self._p2p_calls.pop(key, None)

    @staticmethod
    def _discard_p2p_index(
        index: dict[tuple[str, int], set[tuple[Any, ...]]],
        key: tuple[str, int],
        event_id: tuple[Any, ...],
    ) -> None:
        event_ids = index.get(key)
        if event_ids is None:
            return
        event_ids.discard(event_id)
        if not event_ids:
            index.pop(key, None)

    def _p2p_time_bucket(self, event: dict[str, Any]) -> int | None:
        timestamp_ns = _as_int(event.get("timestamp_unix_ns"), default=0)
        if timestamp_ns <= 0:
            return None
        bucket_width_ns = max(1, int(self.p2p_match_window_s * 1_000_000_000))
        return timestamp_ns // bucket_width_ns

    def _p2p_candidates(
        self,
        direction: _P2PDirection,
        event: dict[str, Any],
        *,
        expected_api: str,
        require_same_signature: bool,
    ) -> list[_P2PCall]:
        operation_index = _as_int(event.get("p2p_op_index"), default=-1)
        if operation_index >= 0:
            indexed_event_ids = direction.by_operation.get((expected_api, operation_index), set())
            indexed_candidates = self._p2p_calls_from_ids(
                direction,
                indexed_event_ids,
                event,
                require_same_signature=require_same_signature,
            )
            if indexed_candidates or event.get("p2p_op_index_scope") == "peer_direction":
                # New probe events use an authoritative per-peer/direction index.
                # An empty exact-signature result must reach the mismatch or missing
                # path rather than being replaced by a nearby operation.
                return indexed_candidates

        # Older traces use a communicator-wide P2P index, which can differ between
        # peers, and partial traces may not have a usable index. Search only the
        # neighboring time buckets instead of rescanning the full direction history.
        bucket = self._p2p_time_bucket(event)
        if bucket is None:
            return []
        event_ids: set[tuple[Any, ...]] = set()
        for candidate_bucket in (bucket - 1, bucket, bucket + 1):
            event_ids.update(direction.by_time_bucket.get((expected_api, candidate_bucket), set()))
        candidates = self._p2p_calls_from_ids(
            direction,
            event_ids,
            event,
            require_same_signature=require_same_signature,
        )

        # Preserve the old-trace sequence hint when it happens to align. New probe
        # events normally return from the direct operation-index lookup above.
        if operation_index >= 0:
            indexed_candidates = [
                candidate
                for candidate in candidates
                if _as_int(candidate.event.get("p2p_op_index"), default=-2) == operation_index
            ]
            if indexed_candidates:
                return indexed_candidates
        return candidates

    def _p2p_calls_from_ids(
        self,
        direction: _P2PDirection,
        event_ids: set[tuple[Any, ...]],
        event: dict[str, Any],
        *,
        require_same_signature: bool,
    ) -> list[_P2PCall]:
        candidates: list[_P2PCall] = []
        for event_id in sorted(event_ids, key=repr):
            candidate = direction.calls.get(event_id)
            if candidate is None:
                continue
            if require_same_signature and _p2p_signature(candidate.event) != _p2p_signature(event):
                continue
            if not _within_p2p_window(
                candidate.event,
                event,
                window_s=self.p2p_match_window_s,
            ):
                continue
            candidates.append(candidate)
        return candidates

    def _scan_heartbeats(
        self,
        *,
        now_monotonic_s: float,
        now_unix_ns: int,
        output: list[Finding],
    ) -> None:
        for rank, process in self._processes.items():
            pid = _as_int(process.event.get("pid"), default=-1)
            heartbeat = self._heartbeats.get(rank)
            if heartbeat is None or _as_int(heartbeat.event.get("pid"), default=-2) != pid:
                age_s = now_monotonic_s - process.effective_seen_monotonic_s
                if age_s <= self.initial_heartbeat_timeout_s:
                    continue
                finding = Finding(
                    hang_type="rank_heartbeat_timeout",
                    run_id=self.run_id,
                    comm_uid_hash="",
                    comm_seq=-1,
                    detected_at_unix_ns=now_unix_ns,
                    details={
                        "rank": rank,
                        "pid": pid,
                        "timeout_type": "initial_heartbeat",
                        "heartbeat_age_s": max(0.0, age_s),
                        "reason": "probe_heartbeat_not_observed",
                        "confidence": "suspected",
                    },
                )
                self._emit_once(("rank_heartbeat_timeout", rank, pid, "initial"), finding, output)
                continue

            age_s = now_monotonic_s - heartbeat.effective_seen_monotonic_s
            if age_s <= self.heartbeat_timeout_s:
                continue
            finding = Finding(
                hang_type="rank_heartbeat_timeout",
                run_id=self.run_id,
                comm_uid_hash="",
                comm_seq=-1,
                detected_at_unix_ns=now_unix_ns,
                details={
                    "rank": rank,
                    "pid": pid,
                    "timeout_type": "subsequent_heartbeat",
                    "heartbeat_age_s": max(0.0, age_s),
                    "last_nccl_api": heartbeat.event.get("last_nccl_api"),
                    "last_nccl_phase": heartbeat.event.get("last_nccl_phase"),
                    "last_nccl_seq": heartbeat.event.get("last_nccl_seq"),
                    "last_progress_mono_ns": heartbeat.event.get("last_progress_mono_ns"),
                    "dropped_events": _as_int(heartbeat.event.get("dropped_events"), default=0),
                    "reason": "rank_process_or_probe_thread_unresponsive",
                    "confidence": "suspected",
                },
            )
            self._emit_once(("rank_heartbeat_timeout", rank, pid, "subsequent"), finding, output)

    def _detect_signature_mismatch(
        self, collective: _CollectiveRound, now_unix_ns: int
    ) -> Finding | None:
        if len(collective.enters) < 2:
            return None

        by_api: dict[str, list[int]] = {}
        for comm_rank, event in collective.enters.items():
            by_api.setdefault(str(event.get("api", "")), []).append(comm_rank)
        if len(by_api) > 1:
            return Finding(
                hang_type="collective_signature_mismatch",
                run_id=collective.run_id,
                comm_uid_hash=collective.comm_uid_hash,
                comm_seq=collective.comm_seq,
                detected_at_unix_ns=now_unix_ns,
                details={
                    "mismatch_type": "api_mismatch",
                    "api_by_comm_rank": {
                        str(rank): str(event.get("api", ""))
                        for rank, event in sorted(collective.enters.items())
                    },
                    "entered_comm_ranks": sorted(collective.enters),
                    "expected_nranks": collective.expected_nranks,
                    "confidence": "confirmed",
                },
            )

        signatures: dict[tuple[Any, ...], list[int]] = {}
        for comm_rank, event in collective.enters.items():
            signatures.setdefault(_collective_signature(event), []).append(comm_rank)
        if len(signatures) <= 1:
            return None

        api = next(iter(by_api))
        roots = {_as_int(event.get("root"), default=-1) for event in collective.enters.values()}
        mismatch_type = (
            "root_mismatch"
            if api in {"ncclBroadcast", "ncclReduce"} and len(roots) > 1
            else "parameter_mismatch"
        )
        return Finding(
            hang_type="collective_signature_mismatch",
            run_id=collective.run_id,
            comm_uid_hash=collective.comm_uid_hash,
            comm_seq=collective.comm_seq,
            detected_at_unix_ns=now_unix_ns,
            details={
                "mismatch_type": mismatch_type,
                "signature_by_comm_rank": {
                    str(rank): _signature_dict(event)
                    for rank, event in sorted(collective.enters.items())
                },
                "entered_comm_ranks": sorted(collective.enters),
                "expected_nranks": collective.expected_nranks,
                "confidence": "confirmed",
            },
        )

    def _detect_delayed_enter(
        self,
        collective: _CollectiveRound,
        now_unix_ns: int,
        *,
        detection_phase: str,
    ) -> Finding | None:
        if not collective.enters:
            return None
        timestamps = {
            rank: _as_int(event.get("timestamp_unix_ns"), default=0)
            for rank, event in collective.enters.items()
        }
        if not timestamps or min(timestamps.values()) <= 0:
            return None
        earliest = min(timestamps.values())
        latest = max(timestamps.values())
        spread_s = (latest - earliest) / 1_000_000_000
        threshold_s = (
            self.checkpoint_timeout_s
            if detection_phase == "checkpointing"
            else self.delayed_enter_threshold_s
        )
        if spread_s <= threshold_s:
            return None
        slow_ranks = sorted(
            rank
            for rank, timestamp in timestamps.items()
            if (timestamp - earliest) / 1_000_000_000 > threshold_s
        )
        return Finding(
            hang_type="delayed_collective_enter",
            run_id=collective.run_id,
            comm_uid_hash=collective.comm_uid_hash,
            comm_seq=collective.comm_seq,
            detected_at_unix_ns=now_unix_ns,
            details={
                "slow_type": "pre_communication_slow",
                "api": next(iter(collective.enters.values())).get("api"),
                "enter_spread_s": spread_s,
                "slow_comm_ranks": slow_ranks,
                "detection_phase": detection_phase,
                "detection_threshold_s": threshold_s,
                "threshold_reason": self._threshold_reason(detection_phase),
                "reason": "collective_enter_spread_exceeded_threshold",
                "clock_assumption": "hosts have synchronized wall clocks",
                "confidence": "suspected",
            },
        )

    def _detect_missing_enter(
        self,
        collective: _CollectiveRound,
        *,
        now_monotonic_s: float,
        now_unix_ns: int,
        elapsed_s: float,
        detection_phase: str,
        timeout_s: float,
        trace_source_issues: dict[tuple[int, int], tuple[str, ...]] | None,
    ) -> Finding:
        entered = sorted(collective.enters)
        missing = sorted(set(range(collective.expected_nranks)) - set(entered))
        members = self._comm_members.get((collective.run_id, collective.comm_uid_hash), {})
        rank_status: list[dict[str, Any]] = []
        known_states: list[str] = []
        source_states: list[str] = []
        for comm_rank in missing:
            global_rank = members.get(comm_rank)
            status: dict[str, Any] = {"comm_rank": comm_rank, "rank": global_rank}
            heartbeat = self._heartbeats.get(global_rank) if global_rank is not None else None
            source = self._trace_source_status(
                global_rank,
                trace_source_issues=trace_source_issues,
            )
            source_states.append(str(source["status"]))
            if heartbeat is None:
                status["heartbeat"] = "unknown"
            else:
                age_s = now_monotonic_s - heartbeat.effective_seen_monotonic_s
                state = "stale" if age_s > self.heartbeat_timeout_s else "alive"
                status.update(
                    {
                        "heartbeat": state,
                        "heartbeat_age_s": max(0.0, age_s),
                        "phase": str(heartbeat.event.get("phase") or "unknown"),
                    }
                )
                known_states.append(state)
            status["probe_dropped_events"] = source["dropped_events"]
            status["trace_source"] = source
            rank_status.append(status)

        if "unavailable" in source_states:
            source_coverage = "insufficient"
            reason = "trace_source_unavailable"
            confidence = "unknown"
        elif "incomplete" in source_states:
            source_coverage = "insufficient"
            reason = "trace_source_incomplete"
            confidence = "unknown"
        elif "lossy" in source_states:
            source_coverage = "degraded"
            reason = "probe_event_loss_possible"
            confidence = "suspected"
        else:
            source_coverage = "sufficient"
            if "stale" in known_states:
                reason = "rank_exit_or_crash_suspected"
                confidence = "suspected"
            elif known_states and all(state == "alive" for state in known_states):
                reason = "rank_alive_but_not_entered"
                confidence = "observed"
            else:
                reason = "missing_rank_status_unknown"
                confidence = "observed"

        trace_event_loss_possible = source_coverage != "sufficient"

        first_event = next(iter(collective.enters.values()))
        return Finding(
            hang_type="collective_missing_enter",
            run_id=collective.run_id,
            comm_uid_hash=collective.comm_uid_hash,
            comm_seq=collective.comm_seq,
            detected_at_unix_ns=now_unix_ns,
            details={
                "api": first_event.get("api"),
                "expected_nranks": collective.expected_nranks,
                "entered_comm_ranks": entered,
                "missing_comm_ranks": missing,
                "missing_rank_status": rank_status,
                "waited_s": elapsed_s,
                "detection_phase": detection_phase,
                "detection_threshold_s": timeout_s,
                "threshold_reason": self._threshold_reason(detection_phase),
                "reason": reason,
                "confidence": confidence,
                "trace_source_coverage": source_coverage,
                "trace_event_loss_possible": trace_event_loss_possible,
            },
        )

    def _trace_source_status(
        self,
        global_rank: int | None,
        *,
        trace_source_issues: dict[tuple[int, int], tuple[str, ...]] | None,
    ) -> dict[str, Any]:
        """Describe whether absence of a trace event is usable evidence."""

        issues: list[str] = []
        if global_rank is None:
            return {
                "status": "unavailable",
                "pid": None,
                "dropped_events": 0,
                "issues": ["communicator_rank_not_mapped"],
            }

        process = self._processes.get(global_rank)
        probe_status = self._probe_status.get(global_rank)
        process_pid = _as_int(process.event.get("pid"), default=-1) if process is not None else -1
        status_pid = (
            _as_int(probe_status.get("pid"), default=-1) if probe_status is not None else -1
        )
        if process is None:
            issues.append("process_start_not_observed")
        if probe_status is None:
            issues.append("probe_status_not_observed")
        if process_pid >= 0 and status_pid >= 0 and process_pid != status_pid:
            issues.append("probe_status_pid_mismatch")

        pid = process_pid if process_pid >= 0 else status_pid
        if trace_source_issues is not None and pid >= 0:
            source_key = (global_rank, pid)
            if source_key not in trace_source_issues:
                issues.append("trace_file_not_observed")
            else:
                issues.extend(trace_source_issues[source_key])

        dropped_events = _as_int(
            probe_status.get("dropped_events") if probe_status else 0,
            default=0,
        )
        if probe_status:
            for name in ("write_errors", "sync_errors"):
                if _as_int(probe_status.get(name), default=0) > 0:
                    issues.append(name)
        unavailable_issues = {
            "process_start_not_observed",
            "probe_status_not_observed",
            "probe_status_pid_mismatch",
            "trace_file_not_observed",
        }
        if unavailable_issues.intersection(issues):
            source_status = "unavailable"
        elif issues:
            source_status = "incomplete"
        elif dropped_events > 0:
            source_status = "lossy"
        else:
            # This proves that the source was loaded and that the collector has
            # observed no concrete loss signal. It intentionally does not claim
            # continuous writer liveness.
            source_status = "available"
        return {
            "status": source_status,
            "pid": pid if pid >= 0 else None,
            "dropped_events": dropped_events,
            "issues": sorted(set(issues)),
        }

    def _collective_detection_phase(self, collective: _CollectiveRound) -> str:
        """Return a stable phase for one collective round.

        A checkpoint can block the heartbeat publisher, so a round that has once
        been correlated with ``checkpointing`` keeps that phase until it resolves.
        """
        if collective.detection_phase == "checkpointing":
            return collective.detection_phase

        global_ranks = {
            _as_int(event.get("rank"), default=-1) for event in collective.enters.values()
        }
        global_ranks.update(
            self._comm_members.get((collective.run_id, collective.comm_uid_hash), {}).values()
        )
        phases = {
            str(heartbeat.event.get("phase") or "unknown")
            for rank in global_ranks
            if rank >= 0 and (heartbeat := self._heartbeats.get(rank)) is not None
        }
        if "checkpointing" in phases:
            collective.detection_phase = "checkpointing"
        elif len(phases) == 1:
            collective.detection_phase = next(iter(phases))
        elif phases:
            collective.detection_phase = "mixed"
        return collective.detection_phase

    @staticmethod
    def _threshold_reason(detection_phase: str) -> str:
        if detection_phase == "checkpointing":
            return "heartbeat_phase_checkpointing"
        return "normal_collective_phase"

    def _emit_once(
        self,
        dedupe_key: tuple[Any, ...],
        finding: Finding | None,
        output: list[Finding],
    ) -> bool:
        if finding is None or dedupe_key in self._reported:
            return False
        self._reported[dedupe_key] = None
        if len(self._reported) > 65536:
            self._reported.popitem(last=False)
        output.append(finding)
        return True


def _call_key(event: dict[str, Any]) -> tuple[int, int, int]:
    return (
        _as_int(event.get("rank"), default=-1),
        _as_int(event.get("pid"), default=-1),
        _as_int(event.get("call_seq"), default=-1),
    )


def _result_name(event: dict[str, Any]) -> str:
    value = str(event.get("result_name") or "")
    if value:
        return value
    return {
        0: "ncclSuccess",
        1: "ncclUnhandledCudaError",
        2: "ncclSystemError",
        3: "ncclInternalError",
        4: "ncclInvalidArgument",
        5: "ncclInvalidUsage",
        6: "ncclRemoteError",
        7: "ncclInProgress",
    }.get(_as_int(event.get("result"), default=-1), "ncclUnknownError")


def _is_nccl_in_progress(event: dict[str, Any]) -> bool:
    result = _as_int(event.get("result"), default=0)
    normalized = "".join(
        character for character in _result_name(event).lower() if character.isalnum()
    )
    return result == _NCCL_IN_PROGRESS_RESULT or normalized == "ncclinprogress"


def _categorize_nccl_error(result: int, result_name: str) -> str:
    normalized = "".join(character for character in result_name.lower() if character.isalnum())
    by_name = {
        "ncclunhandledcudaerror": "cuda_error",
        "ncclsystemerror": "system_or_rdma_error",
        "ncclinternalerror": "nccl_internal_error",
        "ncclinvalidargument": "invalid_argument",
        "ncclinvalidusage": "invalid_usage",
        "ncclremoteerror": "remote_error",
        "ncclinprogress": "async_in_progress",
    }
    if normalized in by_name:
        return by_name[normalized]
    return {
        1: "cuda_error",
        2: "system_or_rdma_error",
        3: "nccl_internal_error",
        4: "invalid_argument",
        5: "invalid_usage",
        6: "remote_error",
        7: "async_in_progress",
    }.get(result, "unknown_error")


def _call_summary(event: dict[str, Any]) -> dict[str, Any]:
    return {
        "rank": _as_int(event.get("rank"), default=-1),
        "pid": _as_int(event.get("pid"), default=-1),
        "comm_rank": _as_int(event.get("comm_rank"), default=-1),
        "call_seq": _as_int(event.get("call_seq"), default=-1),
        "api": event.get("api"),
        "phase": event.get("phase"),
        "timestamp_unix_ns": _as_int(event.get("timestamp_unix_ns"), default=0),
        "result": _as_int(event.get("result"), default=0),
        "result_name": _result_name(event) if event.get("phase") == "exit" else None,
    }


def _worst_gpu_health(statuses: list[str]) -> str:
    priority = {
        "not_collected": 0,
        "healthy": 1,
        "unavailable": 2,
        "stale": 3,
        "warning": 4,
        "unhealthy": 5,
    }
    return max(statuses, key=lambda item: priority.get(item, -1), default="not_collected")


def _as_int(value: Any, *, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _effective_seen_monotonic(
    *, timestamp_ns: int, observed_monotonic_s: float, observed_unix_ns: int
) -> float:
    # Preserve event age across analyzer restarts. Future timestamps are clamped so
    # modest inter-node clock skew cannot make a heartbeat immortal.
    age_s = max(0.0, (observed_unix_ns - timestamp_ns) / 1_000_000_000)
    return observed_monotonic_s - age_s


def _p2p_event_id(event: dict[str, Any]) -> tuple[Any, ...]:
    return (
        _as_int(event.get("rank"), default=-1),
        _as_int(event.get("pid"), default=-1),
        _as_int(event.get("call_seq"), default=-1),
        str(event.get("api", "")),
        _as_int(event.get("timestamp_unix_ns"), default=0),
    )


def _p2p_signature(event: dict[str, Any]) -> tuple[int, int]:
    return (
        _as_int(event.get("count"), default=-1),
        _as_int(event.get("datatype"), default=-1),
    )


def _within_p2p_window(first: dict[str, Any], second: dict[str, Any], *, window_s: float) -> bool:
    first_ns = _as_int(first.get("timestamp_unix_ns"), default=0)
    second_ns = _as_int(second.get("timestamp_unix_ns"), default=0)
    if first_ns <= 0 or second_ns <= 0:
        return False
    return abs(first_ns - second_ns) <= int(window_s * 1_000_000_000)


def _p2p_summary(event: dict[str, Any]) -> dict[str, Any]:
    return {
        "rank": _as_int(event.get("rank"), default=-1),
        "comm_rank": _as_int(event.get("comm_rank"), default=-1),
        "api": str(event.get("api", "")),
        "peer": _as_int(event.get("peer"), default=-1),
        "count": _as_int(event.get("count"), default=-1),
        "datatype": _as_int(event.get("datatype"), default=-1),
        "timestamp_unix_ns": _as_int(event.get("timestamp_unix_ns"), default=0),
        "local_group_id": _as_int(event.get("group_id"), default=0),
        "local_group_op_index": _as_int(event.get("group_op_index"), default=0),
        "local_p2p_op_index": _as_int(event.get("p2p_op_index"), default=-1),
    }


def _collective_signature(event: dict[str, Any]) -> tuple[Any, ...]:
    api = str(event.get("api", ""))
    root = _as_int(event.get("root"), default=-1) if api in {"ncclBroadcast", "ncclReduce"} else -1
    op = (
        _as_int(event.get("op"), default=-1)
        if api in {"ncclAllReduce", "ncclReduceScatter", "ncclReduce"}
        else -1
    )
    return (
        api,
        _as_int(event.get("count"), default=-1),
        _as_int(event.get("datatype"), default=-1),
        op,
        root,
    )


def _signature_dict(event: dict[str, Any]) -> dict[str, Any]:
    api, count, datatype, op, root = _collective_signature(event)
    return {
        "api": api,
        "count": count,
        "datatype": datatype,
        "op": op,
        "root": root,
    }
