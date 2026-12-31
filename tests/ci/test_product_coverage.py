# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Product denominator, separate evidence sources and completeness checks."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / ".github/scripts/ci"))


def test_product_includes_unseen_tools_and_deduplicates_workers(tmp_path):
    from coverage_merge import publish
    from product_coverage import rank_stats, summarize

    scope = {"flagscale/a.py": {1, 2}, "tools/nested/b.py": {3}, "run.py": {4}}
    units = {f"unit-{i}": {("flagscale/a.py", 1)} for i in range(8)}
    assert rank_stats(units, "unit", 8)["union"] == 1
    with pytest.raises(ValueError):
        rank_stats(units, "unit", 2)
    assert summarize(scope, units)["product"]["statements"] == 4
    publish(tmp_path, scope, units, {"coverage_version": "7.6.10"})
    doc = json.loads((tmp_path / "coverage-unit.json").read_text())
    assert doc["totals"]["percent_covered"] == 25
    assert doc["files"]["tools/nested/b.py"]["missing_lines"] == [3]
    assert not (tmp_path / "coverage-combined.json").exists()
    (tmp_path / "coverage-combined.json").touch()
    with pytest.raises(ValueError, match="stale"):
        publish(tmp_path, scope, units, {"coverage_version": "7.6.10"})


def test_no_cross_checkout_or_unknown_hits(tmp_path):
    from coverage_merge import publish

    with pytest.raises(ValueError):
        publish(tmp_path, {"run.py": {4}}, {"unit": {("tests/test.py", 1)}}, {})


def test_full_product_unit_stages_match_planner_for_every_backend():
    import flagcicd_plan as planner
    from unit_product import stages

    plan = planner.build_plan(ROOT, profile="nightly", changed=None, labels=[])
    assert len(plan["slices"]) == 9
    for platform, data in plan["slices"].items():
        payload = json.loads(planner.outputs(plan, platform)["unit_selection"])
        for device in data["devices"]:
            developer, supplemental = stages(payload, platform, device)
            assert developer == planner.unit_spec(plan, platform, device)
            assert supplemental == planner.coverage_jobs(ROOT, plan, platform, device)["unit"]
            extra = supplemental["specs"][device]
            assert extra["ranks"] == developer["ranks"]
            assert any(f.endswith("test_checkpoint_layers.py") for f in extra["expected_files"])
            assert not any(
                "/integration/" in f or "/functional/" in f for f in extra["expected_files"]
            )
            assert not set(extra["expected_files"]) & set(developer["expected_files"])
            assert ("webdataset" in extra["requires"]) == any(
                "/unit/tools/" in path for path in extra["expected_files"]
            )


def test_affected_selection_cannot_be_relabelled_as_full():
    import flagcicd_plan as planner
    from unit_product import stages

    plan = planner.build_plan(
        ROOT, profile="pr", changed=["flagscale/train/megatron/training/training.py"], labels=[]
    )
    payload = json.loads(planner.outputs(plan, "ppu")["unit_selection"])
    spec, supplemental = stages(payload, "ppu", "ppu")
    assert spec["mode"] == "affected" and supplemental is None
    with pytest.raises(ValueError, match="Inconsistent"):
        stages(payload, "cuda", "ppu")
    payload.update(mode="full", targets={"ppu": []})
    with pytest.raises(ValueError, match="Inconsistent"):
        stages(payload, "ppu", "ppu")


def test_worker_rejects_previous_attempt_before_reading_raw_coverage(tmp_path):
    from coverage_worker import run_pytest_stage
    from flagcicd_evidence import evidence_directory

    spec = dict(kind="unit", id="unit:ppu:coverage:unit", platform="ppu", mode="coverage", ranks=2)
    evidence = evidence_directory(tmp_path / "evidence", spec)
    evidence.mkdir(parents=True)
    (evidence / "result.json").write_text(json.dumps({"run_attempt": 1}))
    with pytest.raises(ValueError, match="Stale"):
        run_pytest_stage(
            tmp_path / "out", None, spec, {"GITHUB_RUN_ATTEMPT": "2"}, {}, {}, reuse=tmp_path
        )
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("failure", ["missing_rank", "changed_scope", None])
def test_product_upload_requires_both_units_and_stable_sources(tmp_path, monkeypatch, failure):
    import unit_product

    plan = tmp_path / "selection.json"
    plan.write_text('{"profile":"requested"}')
    developer = {"mode": "full", "plan_hash": "a" * 64}
    job = {"specs": {"ppu": {"mode": "coverage"}}}
    monkeypatch.setattr(unit_product, "stages", lambda *_: (developer, job))
    scope = {"flagscale/model.py": {1, 2}, "tools/missing.py": {4}, "run.py": {3}}
    versions = iter(("a", "b" if failure == "changed_scope" else "a"))
    monkeypatch.setattr(
        unit_product,
        "inventory",
        lambda: (scope, {"product_digest": next(versions), "coverage_version": "7.6.10"}),
    )

    def worker(directory, file, spec, env, scope, metadata, *, reuse=None):
        if directory.name == "developer":
            assert reuse == tmp_path and spec == developer
            return {("flagscale/model.py", 1)}
        assert (
            directory.name == "supplemental"
            and reuse is None
            and json.loads(file.read_text()) == job
        )
        if failure == "missing_rank":
            raise ValueError("Missing fragments")
        return {("flagscale/model.py", 1), ("run.py", 3)}

    monkeypatch.setattr(unit_product, "run_pytest_stage", worker)
    path = tmp_path / "product/coverage-unit.json"
    if failure:
        with pytest.raises(ValueError, match="Missing fragments|Product changed"):
            unit_product.run(plan, "ppu", "ppu", tmp_path)
        assert not path.exists()
        return
    unit_product.run(plan, "ppu", "ppu", tmp_path)
    result = json.loads(path.read_text())
    assert result["totals"]["percent_covered"] == 50
    assert set(result["files"]) == set(scope)
    assert result["files"]["tools/missing.py"]["missing_lines"] == [4]
    assert not (tmp_path / "product/coverage-combined.json").exists()


def test_isolated_model_units_require_an_approved_full_plan():
    import flagcicd_plan as planner
    from unit_product import stages

    plan = planner.build_plan(ROOT, profile="nightly", changed=None, labels=[])

    def payload(platform):
        return json.loads(planner.outputs(plan, platform)["unit_selection"])

    dev, original = stages(payload("ppu"), "ppu", "ppu")
    same, expanded = stages(payload("ppu"), "ppu", "ppu", "extended")
    assert dev == same
    more = set(expanded["targets"]["ppu"]) - set(original["targets"]["ppu"])
    assert any("test_groot_training.py" in f for f in more)
    assert all("/unit/" in f for f in more)
    meta_dev, meta_base = stages(payload("metax"), "metax", "c550")
    meta_same, meta_ext = stages(payload("metax"), "metax", "c550", "extended")
    assert meta_same == meta_dev
    assert set(meta_ext["targets"]["c550"]) - set(meta_base["targets"]["c550"]) == more
    for platform, device in (("hygon", "bw1000"), ("enflame", "s60")):
        dev, base = stages(payload(platform), platform, device)
        same, extended = stages(payload(platform), platform, device, "extended")
        assert same == dev
        added = set(extended["targets"][device]) - set(base["targets"][device])
        assert added == more
        requirements = set(extended["specs"][device]["requires"])
        assert {"av", "diffusers", "draccus", "peft", "local_cache"} <= requirements
        assert "s3fs" not in requirements
    with pytest.raises(ValueError, match="full Unit"):
        stages(payload("cuda"), "cuda", "a100", "extended")
    plan = planner.build_plan(
        ROOT, profile="pr", changed=["flagscale/train/megatron/training/training.py"], labels=[]
    )
    with pytest.raises(ValueError, match="full Unit"):
        stages(payload("ppu"), "ppu", "ppu", "extended")


def test_overlay_checks_preserve_base_failures_but_reject_new_ones():
    from tests.coverage_suites.requirements.extended import check_delta

    old = {"onnx 1 has requirement protobuf>=4, but you have protobuf 3."}
    assert check_delta(old, old, {"datasets"}) == sorted(old)
    with pytest.raises(RuntimeError, match="s3fs"):
        check_delta(
            old, old | {"s3fs 1 has requirement fsspec==1, but you have fsspec 2."}, {"fsspec"}
        )
    with pytest.raises(RuntimeError, match="protobuf"):
        check_delta(old, old, {"protobuf"})


def test_overlay_distinguishes_package_extras_from_distribution_names():
    from tests.coverage_suites.requirements.extended import check_delta

    prior = {
        "pytest-cov 7.1.0 has requirement coverage[toml]>=7.10.6, but you have coverage 7.6.10."
    }
    assert check_delta(prior, prior, {"toml"}) == sorted(prior)
    for packages in ({"coverage"}, {"pytest-cov"}):
        with pytest.raises(RuntimeError, match="Incompatible overlay"):
            check_delta(prior, prior, packages)
    with pytest.raises(RuntimeError, match="Incompatible overlay"):
        check_delta(set(), prior, {"toml"})


def test_offline_overlay_is_scoped_and_cleans_up_on_worker_error(tmp_path, monkeypatch):
    import os

    from tests.coverage_suites.requirements import extended

    lock = ROOT / "tests/coverage_suites/requirements/ppu-cp312.lock"
    pins = extended.validate(lock)
    assert pins["s3fs"] == pins["fsspec"]
    assert "torch" not in pins and "transformers" not in pins
    base = {"PYTHONPATH": "/original"}
    previous = os.environ.get("PYTHONPATH")
    calls = []
    monkeypatch.setattr(extended, "pip_problems", lambda env: set())
    monkeypatch.setattr(extended.subprocess, "check_output", lambda *_a, **_kw: json.dumps(pins))
    monkeypatch.setattr(extended.subprocess, "run", lambda cmd, **kwargs: calls.append(cmd))
    with (
        pytest.raises(RuntimeError, match="worker failed"),
        extended.overlay(tmp_path, lock, base) as (env, audit),
    ):
        path, original = env["PYTHONPATH"].split(os.pathsep)
        assert Path(path).is_dir() and original == "/original"
        assert audit["pins"] == pins
        assert audit["preexisting_conflicts"] == []
        assert {"--require-hashes", "--no-index", "--no-deps", "--only-binary=:all:"} <= set(
            calls[0]
        )
        raise RuntimeError("worker failed")
    assert base["PYTHONPATH"] == "/original"
    assert os.environ.get("PYTHONPATH") == previous
    assert not Path(path).exists()


def test_unit_json_preserves_rank_files(tmp_path, monkeypatch):
    import subprocess

    coverage = pytest.importorskip("coverage")
    source = tmp_path / "worker.py"
    from coverage_worker import collect

    monkeypatch.chdir(tmp_path)
    source.write_text(
        "a = 1\nb = 2\nif TYPE_CHECKING:\n    import x\nvalue = 3  # pragma: no cover\n"
    )
    config = tmp_path / ".coveragerc"
    config.write_text(f"[run]\nparallel = true\ndata_file = {tmp_path}/.coverage\n")
    for rank in range(2):
        data = coverage.CoverageData(basename=str(tmp_path / f".coverage.{rank}"))
        data.set_context(f"unit-{rank}")
        data.add_lines({str(source): {rank + 1}})
        data.write()
    script = ROOT / "tests/test_utils/runners/unit_coverage_report.py"
    subprocess.run(
        [sys.executable, "-m", "coverage", "combine", "--keep", f"--rcfile={config}", tmp_path],
        cwd=tmp_path,
        check=True,
    )
    subprocess.run([sys.executable, script, config], cwd=tmp_path, check=True)
    assert len(list(tmp_path.glob(".coverage.*"))) == 2
    report = json.loads((tmp_path / "coverage.json").read_text())
    record = report["files"]["worker.py"]
    assert record["executed_lines"] == [1, 2]
    assert record["missing_lines"] == [3, 4]
    assert record["excluded_lines"] == [5]
    hits = collect(tmp_path, {"unit-0", "unit-1"}, {"worker.py": {1, 2, 3, 4}}, tmp_path)
    assert hits == {"unit-0": {("worker.py", 1)}, "unit-1": {("worker.py", 2)}}


def test_full_pr_keeps_developer_selection_only():
    import flagcicd_plan as planner
    from unit_product import stages

    plan = planner.build_plan(ROOT, profile="pr", changed=[".github/workflows/ci.yml"], labels=[])
    assert len(plan["slices"]) == 9
    for platform, data in plan["slices"].items():
        payload = json.loads(planner.outputs(plan, platform)["unit_selection"])
        for device in data["devices"]:
            assert payload["mode"] == "full"
            assert planner.coverage_jobs(ROOT, plan, platform, device) == {}
            assert stages(payload, platform, device) == (
                planner.unit_spec(plan, platform, device),
                None,
            )
            with pytest.raises(ValueError):
                stages(payload, platform, device, "extended")


def test_package_checks_do_not_disable_gcu_in_workers(tmp_path, monkeypatch):
    from tests.coverage_suites.requirements import extended

    lock = ROOT / "tests/coverage_suites/requirements/enflame-cp312.lock"
    pins = extended.validate(lock)
    assert pins == {
        "av": "16.0.1",
        "diffusers": "0.36.0",
        "draccus": "0.11.5",
        "mergedeep": "1.3.4",
        "mypy-extensions": "1.1.0",
        "pyyaml-include": "1.4.1",
        "toml": "0.10.2",
        "typing-inspect": "0.9.0",
    }
    before = {"ENFLAME_ENABLE_PATCHES": "1", "ENFLAME_ENABLE_AUTO_MIGRATION": "1"}
    checked = []

    def pip_check(env):
        checked.append(env.copy())
        return set()

    monkeypatch.setattr(extended, "pip_problems", pip_check)
    monkeypatch.setattr(extended.subprocess, "run", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        extended.subprocess, "check_output", lambda *args, **kwargs: json.dumps(pins)
    )
    with extended.overlay(tmp_path, lock, before) as (worker, audit):
        assert len(checked) == 2
        assert all(env[key] == "0" for env in checked for key in before)
        assert all(worker[key] == "1" for key in before)
        assert "PYTHONPATH" not in checked[0]
        assert checked[1]["PYTHONPATH"] == worker["PYTHONPATH"]
        assert audit["pins"] == pins
