# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Launch or reuse planned workers and reconcile JUnit, per-rank and merged data."""

import ast
import json
import shutil
import subprocess
import time
from pathlib import Path

from flagcicd_evidence import evidence_directory, verify_result
from product_coverage import ROOT, project, rank_stats, read_report

RUNNERS = ROOT / "tests/test_utils/runners"
TRAINING = "flagscale/train/megatron/training/training.py"


def validate_train(source, lines):
    module = ast.parse(source.read_text())
    for node in module.body:
        if isinstance(node, ast.FunctionDef) and node.name == "train_step":
            if any(node.body[0].lineno <= line <= node.end_lineno for line in lines):
                return
    raise ValueError(f"No training evidence inside train_step in {source}")


def collect(directory, expected, scope, root):
    import coverage

    fragments = {}
    for path in sorted(directory.glob(".coverage.*")):
        cov = coverage.Coverage(data_file=str(path), config_file=False)
        cov.load()
        contexts = cov.get_data().measured_contexts()
        if len(contexts) != 1 or not contexts <= expected:
            raise ValueError(f"Unexpected rank or context: {path.name}: {contexts}")
        label = next(iter(contexts))
        if label in fragments:
            raise ValueError(f"Duplicate or retried worker: {label}")
        fragments[label] = cov
    if expected - fragments.keys():
        raise ValueError(f"Missing fragments: {sorted(expected - fragments.keys())}")
    hits = {}
    for label, cov in fragments.items():
        measured = {Path(name).resolve() for name in cov.get_data().measured_files()}
        files = [str(root / name) for name in scope if root / name in measured]
        if not files:
            raise ValueError(f"No checkout product files for {label}")
        report = directory / f"{label}.json"
        cov.json_report(morfs=files, outfile=str(report))
        hits[label] = project(scope, json.loads(report.read_text())["files"])
        if label.startswith("train-"):
            validate_train(root / TRAINING, {n for path, n in hits[label] if path == TRAINING})
        if label == "cli" and not any(path == "flagscale/cli.py" for path, _ in hits[label]):
            raise ValueError("CLI did not run from this checkout")
    return hits


def run_stage(directory, command, env, spec):
    print(f"Starting {directory.name}: see {directory / 'command.log'}", flush=True)
    start = time.monotonic()
    with (directory / "command.log").open("x") as log:
        proc = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env)
    info = {"exit_code": proc.returncode, "seconds": round(time.monotonic() - start, 3)}
    (directory / "execution.json").write_text(json.dumps(info, indent=2))
    proc.check_returncode()
    evidence = evidence_directory(directory / "evidence", spec) / "result.json"
    verify_result(
        evidence,
        spec,
        run_id=env.get("GITHUB_RUN_ID", "local"),
        attempt=int(env.get("GITHUB_RUN_ATTEMPT", "1")),
    )
    info["reports"] = json.loads(evidence.read_text())["reports"]
    return info


def run_pytest_stage(directory, selection, spec, env, scope, metadata, *, reuse=None):
    ranks = spec["ranks"]
    if reuse:
        base = reuse / "evidence" if spec["mode"] == "coverage" else ROOT / "test-results/evidence"
        evidence = evidence_directory(base, spec) / "result.json"
        if json.loads(evidence.read_text())["run_attempt"] != int(
            env.get("GITHUB_RUN_ATTEMPT", "1")
        ):
            raise ValueError("Stale coverage evidence from another attempt")
        verify_result(
            evidence,
            spec,
            run_id=env.get("GITHUB_RUN_ID", "local"),
            attempt=int(env.get("GITHUB_RUN_ATTEMPT", "1")),
        )
        directory.mkdir()
        for path in [reuse / "coverage.json", *reuse.glob(".coverage.*")]:
            shutil.copy2(path, directory / path.name)
        info = {"reused": True}
    else:
        directory.mkdir()
        command = [
            "bash",
            str(RUNNERS / "run_unit_tests.sh"),
            "--platform",
            spec["platform"],
            "--device",
            spec["device"],
            "--coverage-dir",
            str(directory),
            "--selection-file",
            str(selection),
        ]
        info = run_stage(directory, command, {**env, "FLAGSCALE_UNIT_SUPPLEMENT": "1"}, spec)
    fragments = collect(directory, {f"unit-{r}" for r in range(ranks)}, scope, ROOT)
    merged, info["coverage"] = read_report(
        directory / "coverage.json", scope, metadata["coverage_version"]
    )
    if merged != set().union(*fragments.values()):
        raise ValueError("Combined pytest report differs from rank union")
    info["ranks"] = rank_stats(fragments, "unit", ranks)
    metadata["stages"][directory.name] = info
    return merged
