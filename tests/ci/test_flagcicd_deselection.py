# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.
"""Exercise configured deselection with real pytest collection and JUnit evidence."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / ".github/scripts/ci"
sys.path.insert(0, str(SCRIPTS))
import flagcicd_evidence as evidence
import flagcicd_plan as planner

TEST_FILE = "tests/unit_tests/test_parallel_context.py"
EXCLUDED = TEST_FILE + "::test_parallel_config"


def run_pytest(root, spec, extra=()):
    directory = root / "reports"
    results = []
    for rank in range(spec["ranks"]):
        results.append(
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pytest",
                    "-p",
                    "flagcicd_pytest",
                    *spec["command_targets"],
                    *("--deselect=" + prefix for prefix in spec["deselect"]),
                    *extra,
                    "-q",
                ],
                cwd=root,
                env={
                    **os.environ,
                    "PYTHONPATH": str(SCRIPTS),
                    "PYTEST_ADDOPTS": "",
                    "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
                    "FLAGSCALE_CI_JUNIT_DIR": str(directory),
                    "LOCAL_RANK": str(rank),
                    "WORLD_SIZE": str(spec["ranks"]),
                },
                capture_output=True,
                text=True,
                timeout=20,
            )
        )
    return directory, results


@pytest.fixture(scope="module")
def nightly_plan():
    return planner.build_plan(ROOT, profile="nightly", changed=None, labels=[])


@pytest.mark.parametrize("override", [False, True])
def test_legacy_unit_config_respects_explicit_empty_ignore_test(policy_repo, override):
    config_path = policy_repo / "tests/test_utils/config/platforms/ascend.yaml"
    config = yaml.safe_load(config_path.read_text())
    unit = config["unit-910c"]["tests"]["unit"]
    ignored_file = "tests/unit_tests/test_spiky_loss_detector.py"
    del unit["ignore_test"]
    unit["exclude"] = [ignored_file, EXCLUDED]
    if override:
        unit["ignore_test"] = []
    config_path.write_text(yaml.safe_dump(config))

    plan = planner.build_plan(policy_repo, profile="nightly", changed=None, labels=[])
    spec = planner.unit_spec(plan, "ascend", "unit-910c")
    assert (ignored_file in spec["expected_files"]) == override
    assert spec["deselect"] == ([] if override else [EXCLUDED])

    runners = ROOT / "tests/test_utils/runners"
    parser = policy_repo / "tests/test_utils/runners/parse_config.py"
    parser.parent.mkdir(exist_ok=True)
    parser.write_bytes((runners / "parse_config.py").read_bytes())
    parsed = subprocess.check_output(
        [sys.executable, str(parser), "--platform", "ascend", "--type", "unit"], text=True
    )
    assert json.loads(parsed)["ignore_test"] == ([] if override else [ignored_file, EXCLUDED])


@pytest.mark.parametrize("platform", ["iluvatar", "cuda", "hygon", "metax", "ppu"])
def test_kerv_dynamic_prefix_exclusion_is_scoped_to_iluvatar(tmp_path, nightly_plan, platform):
    test_file = "tests/unit_tests/models/kerv/test_ops.py"
    excluded = test_file + "::test_static_tree_attention_fixed_prefix_gap_matches_reference"
    device = nightly_plan["slices"][platform]["devices"][0]
    spec = planner.unit_spec(nightly_plan, platform, device)
    assert test_file in spec["expected_files"]
    assert [p for p in spec["deselect"] if p.startswith(test_file)] == (
        [excluded] if platform == "iluvatar" else []
    )
    # Exercise the real plan, pytest launcher and evidence collector without GPUs.
    # A failing Iluvatar case must be deselected; another KERV case must still run.
    target = tmp_path / test_file
    target.parent.mkdir(parents=True)
    target.write_text(
        "def test_static_tree_attention_fixed_prefix_gap_matches_reference():\n"
        f"    assert {platform != 'iluvatar'!r}\n"
        "def test_static_tree_attention_cuda_matches_reference(): pass\n"
    )
    spec = {
        **spec,
        "command_targets": [test_file],
        "expected_files": [test_file],
        "allowed_files": [test_file],
    }
    directory, results = run_pytest(tmp_path, spec)
    for result in results:
        assert result.returncode == 0, result.stdout + result.stderr
    evidence.reports(directory, spec)
    evidence.validate_collection(directory, spec)
    for rank in range(spec["ranks"]):
        data = json.loads((directory / f"collection-rank-{rank}.json").read_text())
        assert data["deselected_nodeids"] == ([excluded] if platform == "iluvatar" else [])
        assert len(data["passed_nodeids"]) == (1 if platform == "iluvatar" else 2)


@pytest.mark.parametrize("platform", ["hygon", "kunlunxin", "metax", "musa", "ppu"])
def test_real_platform_plan_allows_configured_single_test_file_deselection(
    tmp_path, nightly_plan, platform
):
    device = nightly_plan["slices"][platform]["devices"][0]
    spec = planner.unit_spec(nightly_plan, platform, device)
    config = yaml.safe_load(
        (ROOT / f"tests/test_utils/config/platforms/{platform}.yaml").read_text()
    )
    ignored = config[device]["tests"]["unit"]["ignore_test"]
    assert spec["deselect"] == [p for p in ignored if "::" in p]
    assert EXCLUDED in spec["deselect"]
    assert TEST_FILE in spec["expected_files"]
    # Use real platform targets/topology, replacing hardware tests with trivial bodies.
    for source in (ROOT / "tests/unit_tests").rglob("__init__.py"):
        target = tmp_path / source.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.touch()
    for name in spec["expected_files"]:
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        function = "test_parallel_config" if name == TEST_FILE else "test_ok"
        target.write_text(f"def {function}(): pass\n")
    directory, results = run_pytest(tmp_path, spec)
    for result in results:
        assert result.returncode == 0, result.stdout + result.stderr
    evidence.reports(directory, spec)
    evidence.validate_collection(directory, spec)
    for rank in range(spec["ranks"]):
        data = json.loads((directory / f"collection-rank-{rank}.json").read_text())
        assert TEST_FILE not in data["files"]
        assert EXCLUDED in data["collected_nodeids"]
        assert data["deselected_nodeids"] == [EXCLUDED]


@pytest.fixture
def unit_case(tmp_path):
    target = tmp_path / TEST_FILE
    target.parent.mkdir(parents=True)
    target.write_text(
        "import pytest\n"
        "@pytest.mark.parametrize('value', [1, 2])\n"
        "def test_parallel_config(value): pass\n"
        "def test_remaining(): pass\n"
    )
    return {
        "kind": "unit",
        "ranks": 1,
        "command_targets": [TEST_FILE],
        "expected_files": [TEST_FILE],
        "allowed_files": [TEST_FILE],
        "deselect": [EXCLUDED],
    }


def test_partial_file_deselection_matches_parametrized_nodeid_prefix(tmp_path, unit_case):
    directory, results = run_pytest(tmp_path, unit_case)
    assert results[0].returncode == 0, results[0].stdout + results[0].stderr
    evidence.reports(directory, unit_case)
    evidence.validate_collection(directory, unit_case)
    data = json.loads((directory / "collection-rank-0.json").read_text())
    assert data["deselected_nodeids"] == [EXCLUDED + "[1]", EXCLUDED + "[2]"]
    assert data["nodeids"] == [TEST_FILE + "::test_remaining"]


@pytest.mark.parametrize("mutation", ["unauthorized", "omitted-node", "missing-file"])
def test_successful_pytest_cannot_hide_invalid_selection(tmp_path, unit_case, mutation):
    extra = []
    if mutation == "unauthorized":
        unit_case["deselect"] = []
        extra = ["--deselect=" + EXCLUDED]
        message = "without plan authorization"
    elif mutation == "omitted-node":
        unit_case["deselect"] = []
        (tmp_path / "conftest.py").write_text(
            "def pytest_collection_modifyitems(items):\n"
            "    items[:] = [i for i in items if 'test_remaining' not in i.nodeid]\n"
        )
        message = "not accounted for"
    else:
        unit_case["expected_files"].append("tests/unit_tests/test_missing.py")
        message = "Planned unit files"
    directory, results = run_pytest(tmp_path, unit_case, extra)
    assert results[0].returncode == 0, results[0].stdout + results[0].stderr
    evidence.reports(directory, unit_case)
    with pytest.raises(ValueError, match=message):
        evidence.validate_collection(directory, unit_case)


@pytest.mark.parametrize("mode", ["deselect", "skip"])
def test_no_executed_test_cannot_pass(tmp_path, unit_case, mode):
    if mode == "deselect":
        unit_case["deselect"].append(TEST_FILE + "::test_remaining")
    else:
        (tmp_path / TEST_FILE).write_text(
            "import pytest\n@pytest.mark.skip(reason='fixture')\ndef test_remaining(): pass\n"
        )
    directory, results = run_pytest(tmp_path, unit_case)
    assert results[0].returncode != 0
    with pytest.raises(ValueError, match="Empty or all-skipped"):
        evidence.reports(directory, unit_case)
