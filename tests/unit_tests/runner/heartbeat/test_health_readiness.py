# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from flagscale.runner.heartbeat import gpu_health
from flagscale.runner.heartbeat.health_reader import HardwareHealthReader

SECOND = 1_000_000_000


def _reader(dirpath, count=1):
    return HardwareHealthReader(
        dirpath, "current", True, 60, count, 10 * SECOND, wait_for_ready=True
    )


def _sample(node=0, timestamp=11, run="current"):
    return dict(
        run_id=run,
        node_rank=node,
        collected_at_unix_ns=timestamp * SECOND,
        status="healthy",
        hostname=f"host-{node}",
        gpus=[],
    )


def _write(dirpath, node=0, **kwargs):
    gpu_health._write_snapshot(dirpath / f"gpu_health_node_{node}.json", _sample(node, **kwargs))


def _mark(dirpath, node=0):
    gpu_health._write_snapshot(
        dirpath / f"gpu_health_node_{node}.ready", dict(run_id="current", node_rank=node)
    )


def test_never_opens_missing_names_and_nodes_start_independently(tmp_path, monkeypatch):
    reader = _reader(tmp_path, 2)
    real = Path.read_text
    opened = []

    def record(p, **kwargs):
        opened.append(p.name)
        return real(p, **kwargs)

    monkeypatch.setattr(Path, "read_text", record)
    idx, findings = reader.poll(10 * SECOND)
    assert not opened and not idx.read_events and not findings
    _write(tmp_path, 1)
    assert not reader.poll(11 * SECOND)[0].snapshots
    assert not opened
    _mark(tmp_path, 1)
    idx, findings = reader.poll(12 * SECOND)
    assert not idx.read_errors and not findings
    assert [row["node_rank"] for row in idx.snapshots] == [1]
    assert opened == ["gpu_health_node_1.ready", "gpu_health_node_1.json"]
    _write(tmp_path)
    _mark(tmp_path)
    assert len(reader.poll(13 * SECOND)[0].snapshots) == 2
    # No new marker reads/listing after both peers are ready.
    opened.clear()
    monkeypatch.setattr(os, "listdir", lambda *_: pytest.fail("steady state listed the directory"))
    assert len(reader.poll(14 * SECOND)[0].snapshots) == 2
    assert opened == ["gpu_health_node_0.json", "gpu_health_node_1.json"]


@pytest.mark.parametrize(
    "marker",
    [
        "{",
        "null",
        '{"run_id":"old","node_rank":0}',
        '{"run_id":"current","node_rank":1}',
        '{"run_id":"current","node_rank":false}',
        "[]",
    ],
)
def test_rejects_wrong_or_incomplete_markers_then_retries(tmp_path, marker):
    reader = _reader(tmp_path)
    _write(tmp_path)
    (tmp_path / "gpu_health_node_0.ready").write_text(marker)
    idx, findings = reader.poll(11 * SECOND)
    assert not idx.snapshots and not idx.read_errors and not findings
    _mark(tmp_path)
    assert reader.poll(12 * SECOND)[0].overall_status == "healthy"
    assert _reader(tmp_path).poll(13 * SECOND)[0].overall_status == "healthy"


def test_missing_marker_falls_back_before_alert_and_missing_node_recovers(tmp_path):
    reader = _reader(tmp_path, 2)
    _write(tmp_path, 0, timestamp=69)
    idx, findings = reader.poll(70 * SECOND)
    assert not idx.snapshots and not findings and not idx.read_events
    idx, findings = reader.poll(70 * SECOND + 1)
    assert [s["node_rank"] for s in idx.snapshots] == [0]
    assert [(f["node_rank"], f["finding_type"]) for f in findings] == [
        (1, "gpu_health_snapshot_missing")
    ]
    assert not reader.poll(71 * SECOND)[1]
    _write(tmp_path, 1, timestamp=72)
    idx, findings = reader.poll(72 * SECOND)
    assert idx.overall_status == "healthy" and not findings
    assert idx.read_events[0]["transition"] == "read_recovered"


def test_directory_and_marker_failure_do_not_block_recovery(tmp_path, monkeypatch):
    reader = _reader(tmp_path)
    _write(tmp_path)
    _mark(tmp_path)

    def fail(*args, **kwargs):
        raise PermissionError()

    for module, name in [(os, "listdir"), (Path, "read_text")]:
        with monkeypatch.context() as patch:
            patch.setattr(module, name, fail)
            assert not reader.poll(12 * SECOND)[0].snapshots
    assert reader.poll(13 * SECOND)[0].overall_status == "healthy"


def test_ready_does_not_override_snapshot_identity_cache_or_ecc(tmp_path):
    reader = _reader(tmp_path)
    _mark(tmp_path)
    _write(tmp_path, run="old")
    idx, findings = reader.poll(11 * SECOND)
    assert not idx.snapshots and idx.read_errors[0]["stage"] == "validate" and not findings
    path = tmp_path / "gpu_health_node_0.json"
    sample = _sample(timestamp=12)
    sample.update(
        status="warning",
        gpus=[
            dict(
                index=0,
                uuid="gpu",
                status="warning",
                issues=[{"reason": "new_volatile_corrected_ecc"}],
            )
        ],
    )
    gpu_health._write_snapshot(path, sample)
    assert reader.poll(12 * SECOND)[1][0]["finding_type"] == "gpu_hardware_health_warning"
    path.unlink()
    assert not reader.poll(14 * SECOND)[1]
    assert reader.poll(73 * SECOND)[1][0]["finding_type"] == "gpu_health_snapshot_read_failed"


def test_collector_retries_marker_only_after_snapshot_and_publishes_once(tmp_path, monkeypatch):
    path = tmp_path / "gpu_health_node_1.json"
    ready = path.with_suffix(".ready")
    args = SimpleNamespace(
        output_file=str(path), nice=0, command_timeout=1, run_id="current", node_rank=1, interval=15
    )
    calls = []
    writer = gpu_health._write_snapshot

    def write(p, value):
        calls.append(p.suffix)
        if p == ready:
            assert json.loads(path.read_text())["run_id"] == "current"
            if len(calls) == 2:
                raise OSError("temporary failure")
        writer(p, value)

    monkeypatch.setattr(gpu_health, "_write_snapshot", write)
    monkeypatch.setenv("PATH", "")
    monkeypatch.setattr(gpu_health.NvidiaSmiHealthSampler, "sample", lambda *_: _sample(1))
    monkeypatch.setattr(gpu_health.signal, "signal", lambda *_: None)
    monkeypatch.setattr(
        gpu_health,
        "Event",
        lambda: SimpleNamespace(is_set=lambda: calls.count(".json") >= 3, wait=lambda _: None),
    )
    assert gpu_health.run_collector(args) == 0
    assert calls == [".json", ".ready", ".json", ".ready", ".json"]
    assert json.loads(ready.read_text()) == {"run_id": "current", "node_rank": 1}


def test_disabled_and_dynamic_discovery_remain_compatible(tmp_path):
    _write(tmp_path)
    disabled = HardwareHealthReader(tmp_path, "current", False, 60, 1, wait_for_ready=True)
    assert not disabled.poll(11 * SECOND)[0].enabled
    assert _reader(tmp_path, count=0).poll(12 * SECOND)[0].overall_status == "healthy"


def test_no_premature_ready_when_first_snapshot_cannot_be_written(tmp_path, monkeypatch):
    path = tmp_path / "gpu_health_node_1.json"
    args = SimpleNamespace(
        output_file=str(path), nice=0, command_timeout=1, run_id="current", node_rank=1, interval=15
    )
    monkeypatch.setenv("PATH", "")
    monkeypatch.setattr(gpu_health.NvidiaSmiHealthSampler, "sample", lambda *_: _sample(1))
    monkeypatch.setattr(gpu_health.signal, "signal", lambda *_: None)

    def fail(src, dst):
        assert dst == path
        raise OSError("snapshot rename failed")

    monkeypatch.setattr(gpu_health.os, "replace", fail)
    with pytest.raises(OSError, match="snapshot rename failed"):
        gpu_health.run_collector(args)
    assert not path.with_suffix(".ready").exists()
