# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Build the official Product Unit report from this job's verified worker evidence."""

import argparse
import json
import os
import sys
from pathlib import Path

from coverage_merge import publish
from coverage_selection import selection
from coverage_worker import run_pytest_stage
from flagcicd_unit import targets
from product_coverage import ROOT, inventory

MODEL_LOCKS = {
    ("enflame", "s60"): "enflame-cp312.lock",
    ("hygon", "bw1000"): "hygon-cp310.lock",
    ("ppu", "ppu"): "ppu-cp312.lock",
    ("metax", "c550"): "metax-cp312.lock",
}


def stages(plan, platform, device, environment="base"):
    paths = targets(ROOT, plan, device)
    spec = plan["specs"][device]
    if (
        plan["mode"] not in {"full", "affected"}
        or any(plan[key] != spec[key] for key in ("plan_hash", "source_sha", "mode"))
        or (spec["kind"], spec["id"], spec["platform"], spec["device"])
        != ("unit", f"unit:{device}", platform, device)
        or spec["targets"] != {device: paths}
    ):
        raise ValueError("Inconsistent developer Unit plan")
    if environment == "extended":
        if plan["mode"] != "full" or (platform, device) not in MODEL_LOCKS:
            raise ValueError(
                "Isolated model dependencies require full Unit on a registered platform"
            )
        if plan["profile"] not in {"nightly", "requested"}:
            raise ValueError("Use a full nightly or requested plan for model dependencies")
    if plan["mode"] == "affected" or plan["profile"] == "pr":
        return spec, None
    return spec, selection(ROOT, spec, "unit", plan["profile"], environment)


def run(selection_file, platform, device, directory, wheelhouse=None):
    plan = json.loads(selection_file.read_text())
    environment = "extended" if wheelhouse else "base"
    spec, extra = stages(plan, platform, device, environment)
    output = directory / "product"
    output.mkdir()
    scope, identity = inventory()
    metadata = dict(identity)
    env = {**os.environ, "CI_PYTHON_BIN": sys.executable}
    for key in (
        "GITHUB_ENV",
        "FLAGSCALE_PPU_FT_DIR",
        "COVERAGE_PROCESS_START",
        "FLAGSCALE_UNIT_SUPPLEMENT",
    ):
        env.pop(key, None)
    metadata.update(
        stages={},
        environment=environment,
        platform=platform,
        device=device,
        mode=spec["mode"],
        profile=plan["profile"],
        plan_hash=spec["plan_hash"],
        run=env.get("GITHUB_RUN_ID", "local"),
        attempt=env.get("GITHUB_RUN_ATTEMPT", "1"),
    )
    units = {
        "developer": run_pytest_stage(
            output / "developer", selection_file, spec, env, scope, metadata, reuse=directory
        )
    }
    if extra:
        file = output / "supplemental-selection.json"
        file.write_text(json.dumps(extra, indent=2))
        supplemental = output / "supplemental"

        def launch(worker_env):
            return run_pytest_stage(
                supplemental, file, extra["specs"][device], worker_env, scope, metadata
            )

        try:
            if wheelhouse:
                sys.path.insert(0, str(ROOT))
                try:
                    from tests.coverage_suites.requirements.extended import overlay
                finally:
                    sys.path.pop(0)
                lock = ROOT / "tests/coverage_suites/requirements" / MODEL_LOCKS[platform, device]
                with overlay(wheelhouse, lock, env) as (worker_env, audit):
                    metadata["overlay"] = audit
                    units["supplemental"] = launch(worker_env)
            else:
                units["supplemental"] = launch(env)
        except Exception:
            log = supplemental / "command.log"
            if log.is_file():
                print(log.read_text(errors="replace")[-4000:], file=sys.stderr)
            raise
    if inventory()[1] != identity:
        raise ValueError("Product changed during Unit execution")
    publish(output, scope, units, {}, metadata)
    stats = json.loads((output / "coverage-unit.json").read_text())["totals"]
    print(
        f"Product Unit ({plan['profile']}, {spec['mode']}, "
        f"{'developer + supplemental' if extra else 'developer only'}): {stats['covered_lines']}/{stats['num_statements']} ({stats['percent_covered_display']}%)"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection-file", required=True, type=Path)
    parser.add_argument("--platform", required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--coverage-dir", required=True, type=Path)
    parser.add_argument(
        "--wheelhouse",
        type=Path,
        help="Opt in to offline platform-specific supplemental Unit dependencies",
    )
    args = parser.parse_args()
    run(
        args.selection_file.resolve(),
        args.platform,
        args.device,
        args.coverage_dir.resolve(),
        args.wheelhouse,
    )
