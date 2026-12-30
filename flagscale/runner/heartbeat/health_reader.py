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

"""Read node-local GPU health snapshots and correlate them with worker ranks."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pathlib import Path

_STATUS_PRIORITY = {
    "not_collected": 0,
    "healthy": 1,
    "unavailable": 2,
    "stale": 3,
    "warning": 4,
    "unhealthy": 5,
}


def _worst_status(statuses: list[str], default: str) -> str:
    return max(statuses, key=lambda value: _STATUS_PRIORITY.get(value, -1), default=default)


@dataclass(frozen=True)
class HardwareHealthIndex:
    enabled: bool
    now_unix_ns: int
    stale_after_s: float
    snapshots: tuple[dict[str, Any], ...] = ()
    missing_node_ranks: tuple[int, ...] = ()
    read_errors: tuple[dict[str, Any], ...] = ()
    read_events: tuple[dict[str, Any], ...] = ()

    @property
    def overall_status(self) -> str:
        if not self.enabled:
            return "not_collected"
        statuses = [self._snapshot_status(snapshot) for snapshot in self.snapshots]
        statuses.extend("unavailable" for _ in self.missing_node_ranks)
        return _worst_status(statuses, "unavailable")

    def _snapshot_age_s(self, snapshot: dict[str, Any]) -> float | None:
        try:
            collected_at = int(snapshot["collected_at_unix_ns"])
        except (KeyError, TypeError, ValueError):
            return None
        return max(0.0, (self.now_unix_ns - collected_at) / 1_000_000_000)

    def _snapshot_status(self, snapshot: dict[str, Any]) -> str:
        age_s = self._snapshot_age_s(snapshot)
        if age_s is None or age_s > self.stale_after_s:
            return "stale"
        return str(snapshot.get("status") or "unavailable")

    def _read_error(self, node_rank: int | None) -> dict[str, Any] | None:
        return next((e for e in self.read_errors if e["node_rank"] == node_rank), None)

    def summary(self) -> dict[str, Any]:
        if not self.enabled:
            return {"enabled": False, "status": "not_collected", "nodes": []}
        nodes = []
        for snapshot in self.snapshots:
            nodes.append(
                {
                    "node_rank": snapshot.get("node_rank"),
                    "hostname": snapshot.get("hostname"),
                    "status": self._snapshot_status(snapshot),
                    "sample_age_s": self._snapshot_age_s(snapshot),
                    "source": snapshot.get("source"),
                    "error": snapshot.get("error"),
                    "gpus": snapshot.get("gpus", []),
                    **(
                        {
                            "using_cached_snapshot": True,
                            "read_error": self._read_error(snapshot.get("node_rank")),
                        }
                        if self._read_error(snapshot.get("node_rank"))
                        else {}
                    ),
                }
            )
        for node_rank in self.missing_node_ranks:
            nodes.append(
                {
                    "node_rank": node_rank,
                    "hostname": None,
                    "status": "unavailable",
                    "sample_age_s": None,
                    "source": None,
                    "error": "gpu_health_snapshot_not_observed",
                    **(
                        {"read_error": self._read_error(node_rank)}
                        if self._read_error(node_rank)
                        else {}
                    ),
                    "gpus": [],
                }
            )
        return {"enabled": True, "status": self.overall_status, "nodes": nodes}

    def for_rank(self, rank_event: dict[str, Any]) -> dict[str, Any]:
        if not self.enabled:
            return {"gpu_device_health": "not_collected"}
        hostname = rank_event.get("hostname")
        snapshot = next((item for item in self.snapshots if item.get("hostname") == hostname), None)
        if snapshot is None:
            return {"gpu_device_health": "unavailable"}
        read_error = self._read_error(snapshot.get("node_rank"))
        read_details = (
            {"gpu_health_using_cached_snapshot": True, "gpu_health_read_error": read_error}
            if read_error
            else {}
        )
        snapshot_status = self._snapshot_status(snapshot)
        if snapshot_status in {"stale", "unavailable"}:
            return {
                "gpu_device_health": snapshot_status,
                "gpu_health_sample_age_s": self._snapshot_age_s(snapshot),
                "gpu_health_source": snapshot.get("source"),
                **read_details,
            }

        gpu = _match_rank_gpu(rank_event, snapshot.get("gpus", []))
        if gpu is None:
            return {
                "gpu_device_health": "unavailable",
                "gpu_health_sample_age_s": self._snapshot_age_s(snapshot),
                "gpu_health_source": snapshot.get("source"),
                "gpu_health_error": "could_not_map_rank_to_gpu",
                **read_details,
            }
        return {
            "gpu_device_health": str(gpu.get("status") or "unavailable"),
            "gpu_health_sample_age_s": self._snapshot_age_s(snapshot),
            "gpu_health_source": snapshot.get("source"),
            "assigned_gpu": {
                **dict(rank_event.get("assigned_gpu") or {}),
                "index": gpu.get("index"),
                "uuid": gpu.get("uuid"),
            },
            "gpu_hardware": gpu,
            **read_details,
        }


def _match_rank_gpu(
    rank_event: dict[str, Any], gpus: list[dict[str, Any]]
) -> dict[str, Any] | None:
    try:
        local_rank = int(rank_event.get("local_rank"))
    except (TypeError, ValueError):
        return None
    if local_rank < 0:
        return None
    assigned_gpu = rank_event.get("assigned_gpu")
    device_token = assigned_gpu.get("device_token") if isinstance(assigned_gpu, dict) else None
    if device_token is None:
        visible = str(rank_event.get("cuda_visible_devices") or "")
        tokens = [token.strip() for token in visible.split(",") if token.strip()]
        device_token = tokens[local_rank] if local_rank < len(tokens) else str(local_rank)
    device_token = str(device_token)
    if device_token.startswith("GPU-"):
        return next((gpu for gpu in gpus if gpu.get("uuid") == device_token), None)
    try:
        device_index = int(device_token)
    except ValueError:
        return None
    return next((gpu for gpu in gpus if gpu.get("index") == device_index), None)


class HardwareHealthReader:
    def __init__(
        self,
        heartbeat_dir: Path,
        run_id: str,
        enabled: bool,
        stale_after_s: float,
        expected_node_count: int = 0,
        monitor_started_unix_ns: int = 0,
        *,
        wait_for_ready: bool = False,
    ) -> None:
        self.heartbeat_dir = heartbeat_dir
        self.run_id = run_id
        self.enabled = enabled
        self.stale_after_s = stale_after_s
        self.expected_node_count = expected_node_count
        self.monitor_started_unix_ns = monitor_started_unix_ns
        self._waiting = set(range(expected_node_count)) if enabled and wait_for_ready else set()
        self._reported: set[tuple[str, str, tuple[str, ...]]] = set()
        self._reported_missing_nodes: set[int] = set()
        self._last_valid: dict[int, dict[str, Any]] = {}
        self._reported_read_failures: set[int] = set()
        self._read_episodes: dict[int, dict[str, Any]] = {}

    def _check_readiness(self, now_unix_ns: int) -> None:
        if not self._waiting:
            return
        # A lost marker or an older collector must never suppress a missing-node
        # finding. Try the actual snapshot on the same scan that expires grace.
        if self._startup_expired(now_unix_ns):
            self._waiting.clear()
            return
        # Never probe an absent name (including a marker) during startup. Some
        # shared filesystems cache a negative lookup even after a remote rename.
        try:
            listed = set(os.listdir(self.heartbeat_dir))
        except OSError:
            return
        for node in self._waiting.copy():
            name = f"gpu_health_node_{node}.ready"
            if name not in listed:
                continue
            try:
                marker = json.loads((self.heartbeat_dir / name).read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if (
                isinstance(marker, dict)
                and marker.get("run_id") == self.run_id
                and type(marker.get("node_rank")) is int
                and marker["node_rank"] == node
            ):
                self._waiting.remove(node)

    def _startup_expired(self, now_unix_ns: int) -> bool:
        return (now_unix_ns - self.monitor_started_unix_ns) / 1_000_000_000 > self.stale_after_s

    def poll(self, now_unix_ns: int) -> tuple[HardwareHealthIndex, list[dict[str, Any]]]:
        if not self.enabled:
            return HardwareHealthIndex(False, now_unix_ns, self.stale_after_s), []
        # Known nodes must not disappear merely because a shared directory listing
        # is stale. Discover additional nodes only when the topology is unknown.
        nodes = (
            set(range(self.expected_node_count))
            | self._last_valid.keys()
            | self._read_episodes.keys()
        )
        if self.expected_node_count <= 0:
            for path in self.heartbeat_dir.glob("gpu_health_node_*.json"):
                try:
                    nodes.add(int(path.stem.removeprefix("gpu_health_node_")))
                except ValueError:
                    continue
        self._check_readiness(now_unix_ns)
        errors: list[dict[str, Any]] = []
        for node in sorted(nodes - self._waiting):
            path = self.heartbeat_dir / f"gpu_health_node_{node}.json"
            stage = "read"
            try:
                text = path.read_text(encoding="utf-8")
                stage = "parse"
                payload = json.loads(text)
                stage = "validate"
                if (
                    not isinstance(payload, dict)
                    or payload.get("run_id") != self.run_id
                    or payload.get("node_rank") != node
                    or type(payload.get("collected_at_unix_ns")) is not int
                    or payload["collected_at_unix_ns"] <= 0
                ):
                    raise ValueError("invalid snapshot identity or timestamp")
            except (OSError, ValueError) as exc:
                errors.append(
                    {
                        "node_rank": node,
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                        "errno": getattr(exc, "errno", None),
                        "path": str(path),
                        "stage": stage,
                    }
                )
                continue
            # Never replace a newer sample with a stale shared-filesystem view.
            old = self._last_valid.get(node)
            if old is None or payload["collected_at_unix_ns"] >= old["collected_at_unix_ns"]:
                self._last_valid[node] = payload
        snapshots = list(self._last_valid.values())
        read_events = self._update_read_episodes(errors, now_unix_ns)
        missing_node_ranks = self._missing_node_ranks(snapshots, now_unix_ns)
        index = HardwareHealthIndex(
            True,
            now_unix_ns,
            self.stale_after_s,
            tuple(snapshots),
            missing_node_ranks,
            tuple(errors),
            tuple(read_events),
        )
        findings = self._new_findings(index, now_unix_ns)
        findings.extend(self._new_missing_findings(index, now_unix_ns))
        findings.extend(self._new_read_failure_findings(index, now_unix_ns))
        return index, findings

    def _update_read_episodes(
        self, errors: list[dict[str, Any]], now_unix_ns: int
    ) -> list[dict[str, Any]]:
        """Retain bounded episode state; the monitor persists transitions separately."""
        failures = {error["node_rank"]: error for error in errors}
        events = []
        for node in sorted(set(failures) | self._read_episodes.keys()):
            error = failures.get(node)
            episode = self._read_episodes.get(node)
            transition = None
            if error is not None:
                if episode is None:
                    episode = {
                        "first_failure_unix_ns": now_unix_ns,
                        "failure_count": 0,
                        "first_error": dict(error),
                        "last_report_unix_ns": now_unix_ns,
                    }
                    self._read_episodes[node] = episode
                    transition = "first_failure"
                elif any(
                    episode["last_error"].get(key) != error.get(key)
                    for key in ("stage", "error_type", "errno")
                ):
                    transition = "error_changed"
                elif now_unix_ns - episode["last_report_unix_ns"] >= 30_000_000_000:
                    transition = "ongoing"
                episode["failure_count"] += 1
                episode["last_failure_unix_ns"] = now_unix_ns
                episode["last_error"] = dict(error)
            elif episode is not None:
                transition = "read_recovered"
            if transition is None:
                continue
            snapshot = self._last_valid.get(node)
            sampled_at = snapshot.get("collected_at_unix_ns") if snapshot else None
            age_s = (
                max(0.0, (now_unix_ns - sampled_at) / 1_000_000_000)
                if sampled_at is not None
                else None
            )
            events.append(
                {
                    "event": "gpu_health_read_episode",
                    "run_id": self.run_id,
                    "node_rank": node,
                    "observed_at_unix_ns": now_unix_ns,
                    "transition": transition,
                    **{
                        key: value for key, value in episode.items() if key != "last_report_unix_ns"
                    },
                    "last_valid_sample_unix_ns": sampled_at,
                    "sample_age_s": age_s,
                    "snapshot_status": (
                        "unavailable"
                        if snapshot is None
                        else "stale"
                        if age_s > self.stale_after_s
                        else str(snapshot.get("status") or "unavailable")
                    ),
                    "recovered_at_unix_ns": now_unix_ns if error is None else None,
                }
            )
            if error is None:
                del self._read_episodes[node]
            else:
                episode["last_report_unix_ns"] = now_unix_ns
        return events

    def _missing_node_ranks(
        self, snapshots: list[dict[str, Any]], now_unix_ns: int
    ) -> tuple[int, ...]:
        if self.expected_node_count <= 0:
            return ()
        if not self._startup_expired(now_unix_ns):
            return ()
        observed_node_ranks: set[int] = set()
        for snapshot in snapshots:
            try:
                node_rank = int(snapshot.get("node_rank"))
            except (TypeError, ValueError):
                continue
            if 0 <= node_rank < self.expected_node_count:
                observed_node_ranks.add(node_rank)
        return tuple(
            node_rank
            for node_rank in range(self.expected_node_count)
            if node_rank not in observed_node_ranks
        )

    def _new_missing_findings(
        self, index: HardwareHealthIndex, now_unix_ns: int
    ) -> list[dict[str, Any]]:
        missing_node_ranks = set(index.missing_node_ranks)
        self._reported_missing_nodes.intersection_update(missing_node_ranks)
        findings: list[dict[str, Any]] = []
        for node_rank in index.missing_node_ranks:
            if node_rank in self._reported_missing_nodes:
                continue
            self._reported_missing_nodes.add(node_rank)
            findings.append(
                {
                    "finding_type": "gpu_health_snapshot_missing",
                    "run_id": self.run_id,
                    "detected_at_unix_ns": now_unix_ns,
                    "node_rank": node_rank,
                    "hostname": None,
                    "gpu_device_health": "unavailable",
                    "expected_file": f"gpu_health_node_{node_rank}.json",
                    "reason": "gpu_health_snapshot_not_observed",
                    "read_error": index._read_error(node_rank),
                    "confidence": "observed",
                }
            )
        return findings

    def _new_read_failure_findings(
        self, index: HardwareHealthIndex, now_unix_ns: int
    ) -> list[dict[str, Any]]:
        failures = {e["node_rank"]: e for e in index.read_errors}
        self._reported_read_failures.intersection_update(failures)
        findings = []
        for snapshot in index.snapshots:
            node = snapshot["node_rank"]
            if node not in failures or index._snapshot_status(snapshot) != "stale":
                continue
            if node in self._reported_read_failures:
                continue
            self._reported_read_failures.add(node)
            findings.append(
                {
                    "finding_type": "gpu_health_snapshot_read_failed",
                    "run_id": self.run_id,
                    "detected_at_unix_ns": now_unix_ns,
                    "node_rank": node,
                    "hostname": snapshot.get("hostname"),
                    "gpu_device_health": "stale",
                    "sample_age_s": index._snapshot_age_s(snapshot),
                    "reason": "last_valid_health_snapshot_expired",
                    "read_error": failures[node],
                    "confidence": "observed",
                }
            )
        return findings

    def _new_findings(self, index: HardwareHealthIndex, now_unix_ns: int) -> list[dict[str, Any]]:
        findings: list[dict[str, Any]] = []
        for snapshot in index.snapshots:
            if index._snapshot_status(snapshot) in {"stale", "unavailable"}:
                continue
            for gpu in snapshot.get("gpus", []):
                status = str(gpu.get("status") or "unavailable")
                if status not in {"warning", "unhealthy"}:
                    continue
                reasons = tuple(
                    sorted(
                        str(issue.get("reason"))
                        for issue in gpu.get("issues", [])
                        if issue.get("reason")
                    )
                )
                key = (str(snapshot.get("hostname")), str(gpu.get("uuid")), reasons)
                if key in self._reported:
                    continue
                self._reported.add(key)
                findings.append(
                    {
                        "finding_type": (
                            "gpu_hardware_health_failure"
                            if status == "unhealthy"
                            else "gpu_hardware_health_warning"
                        ),
                        "run_id": self.run_id,
                        "detected_at_unix_ns": now_unix_ns,
                        "node_rank": snapshot.get("node_rank"),
                        "hostname": snapshot.get("hostname"),
                        "gpu_index": gpu.get("index"),
                        "gpu_uuid": gpu.get("uuid"),
                        "gpu_device_health": status,
                        "issues": gpu.get("issues", []),
                        "gpu_hardware": gpu,
                        "reason": "gpu_hardware_health_evidence_observed",
                        "confidence": "observed",
                    }
                )
        return findings
