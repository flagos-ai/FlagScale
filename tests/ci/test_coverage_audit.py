# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.
"""Offline product projections and per-rank Unit evidence."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / ".github/scripts/ci"))
import product_coverage as product_scope


def record(executed, missing):
    return {
        "executed_lines": executed,
        "missing_lines": missing,
        "summary": {"covered_lines": len(executed), "num_statements": len(executed) + len(missing)},
    }


def test_unchanged_scope_counts_absent_files_and_filters_non_product():
    scope = {
        "flagscale/a.py": {1, 2, 3},
        "flagscale/never.py": {4, 6},
        "run.py": {5},
        "tools/b.py": {3},
    }
    old = product_scope.project(
        scope, {"flagscale/a.py": record([1, 2], [3]), "tests/a.py": record([1], [])}
    )
    new = product_scope.project(
        scope, {"flagscale/a.py": record([2, 3], [1]), "tools/b.py": record([3], [])}
    )
    product = product_scope.summarize(scope, {"unit": old, "train": new})
    assert product["core"]["statements"] == 6
    assert product["core"]["covered"] == 3
    assert product["core"]["percent"] == 50
    assert product["core"]["by_source"] == {"unit": 2, "train": 2}
    assert product["core"]["unique"] == {"unit": 1, "train": 1}
    assert product["tools"]["covered"] == 1
    assert product["extended"]["covered"] == 4
    assert product["missing"]["flagscale/never.py"] == [4, 6]


@pytest.mark.parametrize(
    "path,item",
    [
        ("/unmapped/flagscale/a.py", record([1], [2])),
        ("../flagscale/a.py", record([1], [2])),
        ("flagscale/a.py", record([1], [3])),
        ("flagscale/a.py", record([1, 2], [2])),
        ("flagscale/b.py", record([1], [])),
    ],
)
def test_reject_mixed_or_ambiguous_source(path, item):
    with pytest.raises(ValueError):
        product_scope.project({"flagscale/a.py": {1, 2}}, {path: item})


def test_rank_overlap_and_missing_worker():
    hits = {"unit-0": {("run.py", 1), ("run.py", 2)}, "unit-1": {("run.py", 2), ("run.py", 3)}}
    assert product_scope.rank_stats(hits, "unit") == {
        "rank0_only": 1,
        "rank1_only": 1,
        "shared": 1,
        "union": 3,
    }
    del hits["unit-1"]
    with pytest.raises(ValueError, match="unit-1"):
        product_scope.rank_stats(hits, "unit")


def test_trace_events_are_not_statements():
    row = record([1], [2])
    row["executed_lines"].extend([0, 15])
    assert product_scope.project({"run.py": {1, 2}}, {"run.py": row}) == {("run.py", 1)}


def test_rank_fragments_match_coverage_combine_and_reject_retry(tmp_path, monkeypatch):
    import os
    import shutil
    import subprocess

    pytest.importorskip("coverage")
    from coverage_worker import collect

    monkeypatch.chdir(tmp_path)
    src = tmp_path / "run.py"
    src.write_text('import os\nif os.environ["RANK"]=="0":\n    x=1\nelse:\n    x=2\n')
    cfg = tmp_path / ".coveragerc"
    cfg.write_text("[run]\nparallel = true\ncontext = unit-${RANK-merge}\n")
    for rank in ("0", "1"):
        subprocess.run(
            [sys.executable, "-m", "coverage", "run", "run.py"],
            env={**os.environ, "RANK": rank},
            check=True,
        )
    subprocess.run([sys.executable, "-m", "coverage", "combine", "--keep"], check=True)
    scope = {"run.py": {1, 2, 3, 5}}
    expected = {"unit-0", "unit-1"}
    with pytest.raises(ValueError, match="Missing fragments.*unit-2"):
        collect(tmp_path, expected | {"unit-2"}, scope, tmp_path)
    hits = collect(tmp_path, expected, scope, tmp_path)
    assert product_scope.rank_stats(hits, "unit") == {
        "rank0_only": 1,
        "rank1_only": 1,
        "shared": 2,
        "union": 4,
    }
    shutil.copy(next(tmp_path.glob(".coverage.*")), tmp_path / ".coverage.retry")
    with pytest.raises(ValueError, match="Duplicate"):
        collect(tmp_path, expected, scope, tmp_path)


def test_worker_does_not_accept_success_without_junit(tmp_path):
    import os

    from coverage_worker import run_stage

    spec = {"platform": "ppu", "kind": "unit", "id": "unit:ppu"}
    with pytest.raises(FileNotFoundError, match="result.json"):
        run_stage(tmp_path, [sys.executable, "-c", "print(42)"], os.environ.copy(), spec)
    assert (tmp_path / "command.log").read_text().strip() == "42"


def test_worker_retains_exit_code_and_failure_log(tmp_path):
    import json
    import os
    import subprocess

    from coverage_worker import run_stage

    with pytest.raises(subprocess.CalledProcessError):
        run_stage(tmp_path, [sys.executable, "-c", "print(42);exit(7)"], os.environ.copy(), {})
    assert json.loads((tmp_path / "execution.json").read_text())["exit_code"] == 7
    assert (tmp_path / "command.log").read_text().strip() == "42"


def test_offline_audit_reports_only_incremental_hits(tmp_path, monkeypatch):
    import json

    import coverage_audit as audit

    scope = {"run.py": {1, 2, 3}}
    monkeypatch.setattr(audit, "inventory", lambda: (scope, {"coverage_version": "7.6.10"}))
    monkeypatch.setattr(audit, "git", lambda cmd, *args: "abc" if cmd == "rev-parse" else "")
    out = tmp_path / "projection"
    for name, hits, missing in (("old", [1], [2, 3]), ("new", [1, 2], [3])):
        doc = dict(
            meta=dict(version="7.6.10", branch_coverage=False, timestamp="test"),
            totals={},
            files={"run.py": record(hits, missing)},
        )
        (tmp_path / name).write_text(json.dumps(doc))
    argv = [
        "--baseline",
        str(tmp_path / "old"),
        "--supplement",
        str(tmp_path / "new"),
        "--source-revision",
        "HEAD",
        "--out",
        str(out),
    ]
    audit.audit(argv)
    assert json.loads((out / "additional-lines.json").read_text()) == {"run.py": [2]}
    assert json.loads((out / "missing.json").read_text()) == {"run.py": [3]}
    assert (
        json.loads((out / "summary.json").read_text())["metadata"]["mode"] == "offline-projection"
    )
    assert not (out / "coverage-unit.json").exists()
    monkeypatch.setattr(audit, "git", lambda cmd, *args: "abc" if cmd == "rev-parse" else "run.py")
    with pytest.raises(ValueError, match="differs"):
        audit.audit(argv)


def test_inventory_uses_tracked_product_files_even_without_execution(tmp_path, monkeypatch):
    import subprocess

    pytest.importorskip("coverage")
    config = tmp_path / ".flagcicd/coverage_scope.yaml"
    config.parent.mkdir()
    config.write_bytes(product_scope.CONFIG.read_bytes())
    expected = {
        "flagscale/cli.py",
        "flagscale/models/megatron/qwen2_5_vl/language_module.py",
        "flagscale/train/megatron/training/datasets/qwenvl_packing.py",
        "tools/convert.py",
        "tools/datasets/qwenvl/data/energon/chatml.py",
        "run.py",
    }
    outside = {"tests/test_example.py", "flagscale/runner/tracing/native/nccl_probe.cpp"}
    for path in expected | outside | {"tools/untracked.py", "flagscale/train/untracked.py"}:
        source = tmp_path / path
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text("value = 1\n")
    (tmp_path / "run.py").write_text(
        "if TYPE_CHECKING:\n    import x\nvalue = 3  # pragma: no cover\n"
    )
    # Never inherit a parent job's index when exercising a throwaway repository.
    for key in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"):
        monkeypatch.delenv(key, raising=False)
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(
        ["git", "add", *sorted(expected | outside)], cwd=tmp_path, check=True
    )
    monkeypatch.setattr(product_scope, "ROOT", tmp_path)
    monkeypatch.setattr(product_scope, "CONFIG", config)
    git = product_scope.git
    monkeypatch.setattr(
        product_scope, "git", lambda *args: "fixture" if args[0] == "rev-parse" else git(*args)
    )
    scope, _ = product_scope.inventory()
    assert scope == {name: {1, 2} if name == "run.py" else {1} for name in expected}
