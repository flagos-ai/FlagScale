# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Only registered supplemental Unit tests belong in full Product Unit jobs."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / ".github/scripts/ci"))
import flagcicd_plan as planner
from coverage_selection import select
from flagcicd_unit import targets


def test_nine_platforms_keep_developer_and_supplemental_unit_separate():
    plan = planner.build_plan(
        ROOT,
        profile="requested",
        changed=None,
        labels=[],
        requested_platforms=[
            "ppu",
            "cuda",
            "ascend",
            "kunlunxin",
            "musa",
            "metax",
            "enflame",
            "hygon",
            "iluvatar",
        ],
    )
    assert len(plan["slices"]) == 9
    for platform, data in plan["slices"].items():
        for device in data["devices"]:
            ordinary = data["unit_files"][device]
            assert not any(
                "coverage_suites/" in f or f.endswith("test_runner_topology.py") for f in ordinary
            )
            if platform != "ppu":
                shared = planner.coverage_jobs(ROOT, plan, platform, device)
                assert set(shared) == {"unit"}
                paths = targets(ROOT, shared["unit"], device)
                expected = {"common", "tools", "training", "models"}
                assert {path.split("/")[3] for path in paths} == expected
                assert any("/swift/" in path for path in paths)
                assert not any("/swift_json/" in path or "/vla/" in path for path in paths)
                assert any("/kerv/" in path for path in paths) == (
                    platform in {"ascend", "cuda", "hygon", "musa"}
                )
                assert not (platform == "musa" and any("/cuda_transport/" in p for p in paths))
                if platform in {"musa", "metax"}:
                    assert not any(
                        "/dcp/" in p or p.endswith("test_image_augmentation.py") for p in paths
                    )
                elif platform != "hygon":
                    assert any(p.endswith("test_image_augmentation.py") for p in paths)
                assert not (
                    platform in {"hygon", "enflame"} and any("/transformers4/" in p for p in paths)
                )
                assert not (platform == "enflame" and any("/tools/vision/" in p for p in paths))
                for profile in ("pr", "branch"):
                    default = select(
                        ROOT,
                        platform,
                        device,
                        shared["unit"]["specs"][device]["ranks"],
                        profile,
                        "base",
                    )
                    assert default == ({} if profile == "pr" else {"unit": paths})
                assert any("test_runner_topology.py" in path for path in paths)
    jobs = planner.coverage_jobs(ROOT, plan, "ppu", "ppu")
    assert set(jobs) == {"unit"}
    unit = jobs["unit"]
    assert any(f.endswith("test_runner_topology.py") for f in targets(ROOT, unit, "ppu"))
    assert not any("test_ppu_" in f or "vla/" in f for f in unit["targets"]["ppu"])
    bad = json.loads(json.dumps(unit))
    bad["targets"]["ppu"][0] = "tests/coverage_suites/../ci/test_product_coverage.py"
    with pytest.raises(ValueError):
        targets(ROOT, bad, "ppu")
    extended = planner.coverage_jobs(ROOT, plan, "ppu", "ppu", environment="extended")
    assert any("test_groot_training.py" in f for f in extended["unit"]["targets"]["ppu"])
    assert set(extended) == {"unit"}


def test_optional_collection_is_off_by_default():
    import subprocess

    result = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", "tests/coverage_suites"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=25,
    )
    assert result.returncode == 5, result.stdout[-700:]


def test_evidence_requires_every_pilot_file(tmp_path):
    import flagcicd_evidence as evidence

    data = dict(
        rank=0,
        world_size=1,
        args=["a", "b"],
        collected_nodeids=["a::one", "b::two"],
        nodeids=["a::one", "b::two"],
        deselected_nodeids=[],
        passed_nodeids=["a::one"],
        files=["a", "b"],
        collection_skips=[],
    )
    (tmp_path / "collection-rank-0.json").write_text(json.dumps(data))
    (tmp_path / "junit-rank-0.xml").write_text("<testsuite><testcase/><testcase/></testsuite>")
    spec = dict(
        mode="coverage",
        ranks=1,
        command_targets=["a", "b"],
        expected_files=["a", "b"],
        allowed_files=["a", "b"],
        deselect=[],
    )
    with pytest.raises(ValueError, match="without a pass"):
        evidence.validate_collection(tmp_path, spec)


def test_dependency_failures_are_actionable():
    from coverage_preflight import check

    with pytest.raises(RuntimeError, match="unavailable_ppu_library"):
        check(["unavailable_ppu_library"])


def test_nightly_registration_and_report_boundaries():
    import yaml

    plan = planner.build_plan(ROOT, profile="nightly", changed=None, labels=[])
    assert len(plan["slices"]) == 9
    for platform, data in plan["slices"].items():
        for device in data["devices"]:
            jobs = planner.coverage_jobs(ROOT, plan, platform, device)
            assert set(jobs) == {"unit"}
            assert jobs["unit"]["specs"][device]["profile"] == "nightly"
    workflows = ROOT / ".github/workflows"
    common = (workflows / "unit_tests_common.yml").read_text()
    caller = (workflows / "all_tests_common.yml").read_text()
    assert "coverage_plan" not in common + caller
    steps = yaml.safe_load(common)["jobs"]["unit_test"]["steps"]
    assert all("ppu" not in step.get("uses", "").lower() for step in steps)
    official = next(s for s in steps if s["name"] == "Upload coverage report to FlagCICD")
    assert official["with"]["report_path"].endswith("/product/coverage-unit.json")
    assert "full" in official["if"]
    assert '["branch","requested","nightly"]' in official["if"]
    assert "steps.unit_test.outputs.extended != 'true'" in official["if"]
    unit = next(s for s in steps if s.get("id") == "unit_test")
    assert "unit_product.py" in unit["run"] and '--wheelhouse "$UNIT_WHEELHOUSE"' in unit["run"]
    condition = unit["env"]["UNIT_WHEELHOUSE"]
    assert "profile == 'requested'" in condition and "mode == 'full'" in condition
    assert (
        next(s for s in steps if s.get("id") == "coverage_report")["env"]["REPORT_PATH"]
        == official["with"]["report_path"]
    )


def test_only_selected_paths_are_imported(tmp_path):
    import os
    import shutil
    import subprocess

    top = tmp_path / "tests/coverage_suites"
    (top / "unit").mkdir(parents=True)
    shutil.copy(ROOT / "tests/coverage_suites/conftest.py", top)
    selected = "tests/coverage_suites/unit/test_allowed.py"
    (tmp_path / selected).write_text("def test_planned():\n    assert True\n")
    (top / "unit/test_forbidden.py").write_text("raise ImportError('unselected platform')\n")
    env = {**os.environ, "FLAGSCALE_COVERAGE_TARGETS": selected}
    for target in ("tests/coverage_suites", selected):
        result = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", target],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            timeout=25,
        )
        assert result.returncode == 0 and "1 passed" in result.stdout, result.stdout


def test_invalid_overlay_is_rejected_before_install(tmp_path):
    from tests.coverage_suites.requirements.extended import overlay

    lock = tmp_path / "invalid.lock"
    for invalid in ("torch==1.2.3 --hash=sha256:" + "0" * 64, "datasets==4.8.5", "-r other.lock"):
        lock.write_text(invalid + "\n")
        with pytest.raises(ValueError, match="Invalid overlay entry"), overlay(tmp_path, lock, {}):
            pytest.fail("invalid wheel lock activated")


def test_optional_pr_and_policy_fail_closed(tmp_path):
    import shutil

    import yaml
    from coverage_selection import registry, select

    assert not select(ROOT, "ppu", "ppu", 2, "pr", "base")
    assert set(select(ROOT, "ppu", "ppu", 2, "branch", "base")) == {"unit"}
    shutil.copytree(ROOT / "tests/coverage_suites", tmp_path / "tests/coverage_suites")
    (tmp_path / ".flagcicd").mkdir()
    policy = ".flagcicd/coverage_suites.yaml"
    config = yaml.safe_load((ROOT / policy).read_text())
    for path in ("functional/platforms/ppu", "integration/runner", "unit/../integration"):
        config["suites"]["common"]["paths"] = [path]
        (tmp_path / policy).write_text(yaml.safe_dump(config))
        with pytest.raises(ValueError, match="Unsafe coverage path"):
            registry(tmp_path)
    config["suites"]["common"]["paths"] = ["unit/common"]
    config["suites"]["common"]["world_size"] = 2
    (tmp_path / policy).write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="world size"):
        select(tmp_path, "ppu", "ppu", 8, "requested", "base")
    config["pilots"]["ppu"]["devices"] = "ppu"
    (tmp_path / policy).write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="pilot"):
        registry(tmp_path)


def test_preflight_records_bounded_diagnostics(tmp_path):
    import subprocess

    spec = dict(platform="ppu", ranks=2, mode="coverage", requires=["missing_ppu_test_dep"])
    path = tmp_path / "unit-pilot.json"
    path.write_text(json.dumps({"specs": {"ppu": spec}}))
    report = tmp_path / "preflight.json"
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / ".github/scripts/ci/coverage_preflight.py"),
            str(path),
            "ppu",
            "ppu",
            "2",
            str(report),
        ],
        capture_output=True,
        timeout=10,
    )
    assert result.returncode
    assert json.loads(report.read_text()) == {
        "requirement": "missing_ppu_test_dep",
        "status": "failed",
    }


@pytest.mark.parametrize("platform", ["ppu", "metax"])
def test_memory_check_respects_matching_vendor_and_cuda_masks(platform):
    import subprocess

    script = r"""
source tests/test_utils/runners/utils.sh
PLATFORM=$1
sleep() { exit 77; }
if [[ $PLATFORM == ppu ]]; then
    nvidia-smi() {
        if [[ $1 == --query-gpu=name ]]; then
            printf 'PPU\nPPU\nPPU\n'
        else
            printf '0, 85, 100\n1, 1, 100\n2, 3, 100\n'
        fi
    }
else
    mx-smi() {
        if [[ $1 == --show-hwinfo ]]; then echo "Attached GPUs : 3"; return; fi
        for id in 0 1 2; do
            echo "GPU#$id MXC550"
            echo "vram total : 100 KB"
            echo "vram used : $((id == 0 ? 85 : 3)) KB"
        done
    }
fi
CUDA_VISIBLE_DEVICES=$2 MACA_VISIBLE_DEVICES=$2 PPU_VISIBLE_DEVICES=$2 wait_for_gpu
"""
    for mask, expected in (("1,2", 0), ("0,2", 77), ("1,1", 1), ("1,4", 1)):
        result = subprocess.run(
            ["bash", "-c", script, "test", platform, mask],
            cwd=ROOT,
            env={"PATH": "/usr/bin:/bin"},
            text=True,
            capture_output=True,
            timeout=5,
        )
        assert result.returncode == expected, result


@pytest.mark.parametrize("platform,abi", [("hygon", "cp310"), ("enflame", "cp312")])
def test_policy_models_are_offline_extensions_only(platform, abi):
    plan = planner.build_plan(ROOT, profile="nightly", changed=None, labels=[])
    device = plan["slices"][platform]["devices"][0]
    base = planner.coverage_jobs(ROOT, plan, platform, device)["unit"]
    extended = planner.coverage_jobs(ROOT, plan, platform, device, environment="extended")["unit"]
    models = ROOT / "tests/coverage_suites/unit/models"
    policies = {
        str(p.relative_to(ROOT))
        for group in ("vla", "diffusion")
        for p in (models / group).glob("test_*.py")
    }
    assert policies and policies.isdisjoint(base["targets"][device])
    assert policies <= set(extended["targets"][device])
    lock = ROOT / f"tests/coverage_suites/requirements/{platform}-{abi}.lock"
    pins = {line.split("==")[0] for line in lock.read_text().splitlines() if "==" in line}
    assert {"av", "draccus", "diffusers"} <= pins
    assert pins.isdisjoint({"datasets", "peft", "transformers", "torch"})
