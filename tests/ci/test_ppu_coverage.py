# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.
"""Tests of the fixed source scope and PPU shadow evidence."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / ".github/scripts/ci"))
import ppu_coverage as ppu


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
    old = ppu.project(scope, {"flagscale/a.py": record([1, 2], [3]), "tests/a.py": record([1], [])})
    new = ppu.project(scope, {"flagscale/a.py": record([2, 3], [1]), "tools/b.py": record([3], [])})
    product = ppu.summarize(scope, {"unit": old, "train": new})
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
        ppu.project({"flagscale/a.py": {1, 2}}, {path: item})


def test_rank_overlap_and_missing_worker():
    hits = {"unit-0": {("run.py", 1), ("run.py", 2)}, "unit-1": {("run.py", 2), ("run.py", 3)}}
    assert ppu.rank_stats(hits, "unit") == {
        "rank0_only": 1,
        "rank1_only": 1,
        "shared": 1,
        "union": 3,
    }
    del hits["unit-1"]
    with pytest.raises(ValueError, match="unit-1"):
        ppu.rank_stats(hits, "unit")


def test_trace_events_are_not_statements():
    row = record([1], [2])
    row["executed_lines"].extend([0, 15])
    assert ppu.project({"run.py": {1, 2}}, {"run.py": row}) == {("run.py", 1)}


def test_training_fragment_needs_a_real_training_step(tmp_path):
    from ppu_shadow import validate_train

    source = tmp_path / "training.py"
    source.write_text("def train_step():\n    compute()\n")
    with pytest.raises(ValueError, match="train_step"):
        validate_train(source, {1})
    validate_train(source, {2})


def test_worker_capture_excludes_validator_and_keeps_rank_context(tmp_path):
    import os
    import shutil
    import subprocess

    coverage = pytest.importorskip("coverage")
    from ppu_shadow import collect

    hook = tmp_path / ".github/scripts"
    hook.mkdir(parents=True)
    shutil.copy(ROOT / ".github/scripts/sitecustomize.py", hook)
    env = {**os.environ, "PYTHONPATH": str(hook), "FLAGSCALE_PPU_FT_DIR": str(tmp_path)}
    # Run real child interpreters. The fixture name is what sitecustomize sees
    # when torchrun launches train_gpt.py. Only a tiny local module is executed.
    scripts = tmp_path / "flagscale"
    scripts.mkdir()
    for name in ["train_gpt.py", "check_results.py"]:
        worker = scripts / name
        worker.write_text("x = 1\nif x:\n    x += 1\n")
        subprocess.run(
            [sys.executable, str(worker)], env={**env, "RANK": "1", "WORLD_SIZE": "2"}, check=True
        )
    fragments = list(tmp_path.glob(".coverage.*"))
    assert len(fragments) == 1
    raw = coverage.CoverageData(basename=str(fragments[0]))
    raw.read()
    assert raw.measured_contexts() == {"train-1"}
    with pytest.raises(ValueError, match="Missing"):
        collect(tmp_path, {"train-0", "train-1"}, {}, tmp_path)


def test_rank_fragments_match_coverage_combine_and_reject_retry(tmp_path, monkeypatch):
    import os
    import shutil
    import subprocess

    pytest.importorskip("coverage")
    from ppu_shadow import collect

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
    hits = collect(tmp_path, expected, scope, tmp_path)
    assert ppu.rank_stats(hits, "unit") == {
        "rank0_only": 1,
        "rank1_only": 1,
        "shared": 2,
        "union": 4,
    }
    shutil.copy(next(tmp_path.glob(".coverage.*")), tmp_path / ".coverage.retry")
    with pytest.raises(ValueError, match="Duplicate"):
        collect(tmp_path, expected, scope, tmp_path)


def test_shadow_binds_full_ppu_plan_to_qwen3_not_benchmark(tmp_path):
    from ppu_shadow import prepare_plan

    unit, train = prepare_plan(tmp_path)
    assert unit["mode"] == "full" and unit["ranks"] == 2
    assert unit["plan_hash"] == train["plan_hash"]
    assert unit["source_sha"] == train["source_sha"]
    assert not any("coverage_suites/" in path for path in unit["expected_files"])
    assert "tests/unit_tests/test_cli.py" in unit["expected_files"]
    assert train["id"] == "functional:ppu:train:qwen3:0_6b_ppu"


def test_shadow_does_not_accept_success_without_junit(tmp_path):
    import os

    from ppu_shadow import run_stage

    spec = {"platform": "ppu", "kind": "unit", "id": "unit:ppu"}
    with pytest.raises(FileNotFoundError, match="result.json"):
        run_stage(tmp_path, [sys.executable, "-c", "print(42)"], os.environ.copy(), spec)
    assert (tmp_path / "command.log").read_text().strip() == "42"


def test_shadow_retains_exit_code_and_failure_log(tmp_path):
    import json
    import os
    import subprocess

    from ppu_shadow import run_stage

    with pytest.raises(subprocess.CalledProcessError):
        run_stage(tmp_path, [sys.executable, "-c", "print(42);exit(7)"], os.environ.copy(), {})
    assert json.loads((tmp_path / "execution.json").read_text())["exit_code"] == 7
    assert (tmp_path / "command.log").read_text().strip() == "42"


def test_ppu_workers_must_bind_distinct_local_devices(tmp_path):
    import json

    from ppu_shadow import training_devices

    for rank in (0, 1):
        (tmp_path / f"train-{rank}.device.json").write_text(
            json.dumps(
                {
                    "world_size": 2,
                    "local_rank": rank,
                    "device": 0,
                    "visible": "0,1",
                }
            )
        )
    with pytest.raises(ValueError, match="device"):
        training_devices(tmp_path)
    second = tmp_path / "train-1.device.json"
    row = json.loads(second.read_text())
    row["device"] = 1
    second.write_text(json.dumps(row))
    assert [row["device"] for row in training_devices(tmp_path)] == [0, 1]
    row["visible"] = "1,0"
    second.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="device"):
        training_devices(tmp_path)
