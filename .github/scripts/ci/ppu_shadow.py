# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.
"""Run the existing PPU unit and Qwen3 train adapters in one prepared checkout.

Opt-in only, in the PPU training image. No benchmarks or platform uploads.
The output directory must not exist. Run from the repository root.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path

from coverage_merge import publish
from coverage_worker import collect, run_pytest_stage, run_stage, validate_train as validate_train
from flagcicd_plan import build_plan, coverage_jobs, outputs
from ppu_coverage import ROOT, inventory, rank_stats, write_report

RUNNERS = ROOT / "tests/test_utils/runners"


def training_devices(directory):
    devices = []
    for rank in (0, 1):
        info = json.loads((directory / f"train-{rank}.device.json").read_text())
        if (info["world_size"], info["local_rank"], info["device"], info["visible"]) != (
            2,
            rank,
            rank,
            "0,1",
        ):
            raise ValueError(f"Unexpected device mapping for Qwen3 rank {rank}: {info}")
        devices.append(info)
    return devices


def prepare_plan(output, *, profile="requested", environment="base", plan_path=None):
    if plan_path:
        plan = json.loads(plan_path.read_text())
        if plan["profile"] != profile:
            raise ValueError("Unexpected pilot profile")
    else:
        plan = build_plan(
            ROOT,
            profile=profile,
            changed=None,
            labels=[],
            requested_platforms=["ppu"] if profile == "requested" else None,
        )
    jobs = coverage_jobs(ROOT, plan, "ppu", "ppu", environment=environment)
    if set(jobs) != {"unit", "integration", "functional"}:
        raise ValueError("Missing PPU coverage suites")
    (output / "coverage-jobs.json").write_text(json.dumps(jobs, indent=2))
    selected = outputs(plan, "ppu")
    unit = json.loads(selected["unit_selection"])["specs"]["ppu"]
    if unit["mode"] != "full" or unit["ranks"] != 2:
        raise ValueError("Expected a full two-rank PPU plan")
    (case,) = [
        row
        for row in json.loads(selected["train_test_matrix"])
        if (row["device"], row["model"], row["case"]) == ("ppu", "qwen3", "0_6b_ppu")
    ]
    (output / "plan.json").write_text(json.dumps(plan, indent=2))
    (output / "unit-selection.json").write_text(selected["unit_selection"])
    (output / "train-spec.json").write_text(case["execution_spec"])
    return unit, json.loads(case["execution_spec"])


def scenarios(output, scripts, env, scope, metadata):
    """Only the registered, checked PPU programs may contribute to the union."""
    modules = {Path(p).stem: ".".join(Path(p).with_suffix("").parts) for p in scripts}
    if set(modules) != {"ppu_gradient_sync", "ppu_eval", "ppu_resume"}:
        raise ValueError("Incomplete functional selection")
    hits = {}
    pair = {"train-0", "train-1"}
    for stage in ("gradient", "resume", "dp", "tp", "pp"):
        directory = output / stage
        script = modules[
            "ppu_" + {"gradient": "gradient_sync", "resume": "resume"}.get(stage, "eval")
        ]
        if stage == "gradient":
            directory.mkdir()
            cfg = directory / "coverage.ini"
            cfg.write_text(
                f"[run]\nparallel = true\nsource = {ROOT}\ndata_file = {directory}/.coverage\ncontext = gradient-${{RANK}}\n"
            )
            command = [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--standalone",
                "--nproc-per-node=2",
                "-m",
                "coverage",
                "run",
                f"--rcfile={cfg}",
                "-m",
                script,
            ]
        else:
            command = [sys.executable, "-m", script, "--output-dir", str(directory), "--coverage"]
            if stage != "resume":
                command.extend(["--topology", stage])
        start = time.monotonic()
        with (output / f"{stage}.log").open("x") as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env, check=True)
        if stage == "gradient":
            pieces = collect(directory, {"gradient-0", "gradient-1"}, scope, ROOT)
            hits[stage] = set().union(*pieces.values())
        else:
            locations = [directory / "coverage"]
            if stage == "resume":
                locations = [locations[0] / p for p in ("baseline", "prefix", "resume")]
            hits[stage] = set()
            for location in locations:
                pieces = collect(location, pair, scope, ROOT)
                hits[stage].update(*pieces.values())
        metadata["stages"][stage] = {"exit_code": 0, "seconds": round(time.monotonic() - start, 3)}
    return hits


def run(output, *, environment="base", plan_path=None, reuse=None, unit_only=False):
    os.chdir(ROOT)
    if (
        os.environ.get("CI_TRAINING_OVERLAY_DIR")
        and Path(os.environ["CI_TRAINING_OVERLAY_DIR"]).resolve() != ROOT / "flagscale/train"
    ):
        raise ValueError("Use this checkout as the training overlay for shadow coverage")
    # The common runner clears exp_dir. Never overwrite a previous user experiment.
    results = ROOT / "tests/functional_tests/train/qwen3/test_results/0_6b_ppu"
    if not unit_only and (results.is_symlink() or (results.exists() and any(results.iterdir()))):
        raise FileExistsError(f"Use a fresh checkout or archive old results first: {results}")
    if not Path("/dev/alixpu").exists():
        raise RuntimeError("PPU shadow requires the prepared PPU image with /dev/alixpu")
    if output.resolve().is_relative_to(ROOT):
        raise ValueError("Choose an output directory outside the checkout")
    if environment == "extended":
        subprocess.run([sys.executable, "-m", "pip", "check"], check=True)
    output.mkdir(parents=True)
    if reuse and (not plan_path or environment != "base"):
        raise ValueError("Reusing CI Unit requires its original Nightly plan and image")
    unit_spec, train_spec = prepare_plan(
        output,
        profile="nightly" if plan_path else "requested",
        environment=environment,
        plan_path=plan_path,
    )
    jobs = json.loads((output / "coverage-jobs.json").read_text())
    scope, metadata = inventory()
    if metadata["coverage_version"] != "7.6.10":
        raise ValueError("Expected PPU image coverage==7.6.10")
    unit, train = output / "unit", output / "train"
    train.mkdir()
    env = {**os.environ, "CI_PYTHON_BIN": sys.executable}
    for key in (
        "FLAGSCALE_PPU_FT_DIR",
        "FLAGSCALE_UNIT_SUPPLEMENT",
        "COVERAGE_PROCESS_START",
        "GITHUB_ENV",
    ):
        env.pop(key, None)
    device = ["--platform", "ppu", "--device", "ppu"]
    metadata["plan_hash"] = unit_spec["plan_hash"]
    metadata["pytest"] = version("pytest")
    env["FLAGSCALE_PPU_PREFLIGHT"] = "1"
    metadata.update(
        stages={},
        platform="ppu",
        environment=environment,
        mode="ppu-shadow",
        python=sys.version.split()[0],
        case="train/qwen3/0_6b_ppu",
        run=env.get("GITHUB_RUN_ID", "local"),
        attempt=env.get("GITHUB_RUN_ATTEMPT", "1"),
    )
    units = {
        "developer": run_pytest_stage(
            unit, output / "unit-selection.json", unit_spec, env, scope, metadata, reuse=reuse
        )
    }
    for kind in ("unit", "integration"):
        job = jobs[kind]
        selection = output / f"{kind}-pilot.json"
        selection.write_text(json.dumps(job, indent=2))
        lines = run_pytest_stage(
            output / f"pilot-{kind}",
            selection,
            job["specs"]["ppu"],
            env,
            scope,
            metadata,
            reuse=reuse / "product/supplemental" if reuse and kind == "unit" else None,
        )
        if metadata["product_digest"] != inventory()[1]["product_digest"]:
            raise ValueError("Product changed during experiment")
        if kind == "unit":
            units["supplemental"] = lines
            publish(output, scope, units, {}, metadata)
            if unit_only:
                return
        else:
            # Keep integration evidence independent of the Unit and Unit+Functional metrics.
            write_report(output / "pilot-integration", scope, {"integration": lines}, metadata)
    command = [
        sys.executable,
        str(ROOT / ".github/scripts/ci/flagcicd_evidence.py"),
        "functional",
        "--spec-file",
        str(output / "train-spec.json"),
        "--output-root",
        str(train / "evidence"),
        "--",
        "bash",
        str(RUNNERS / "run_tests.sh"),
        *device,
        "--type",
        "functional",
        "--task",
        "train",
        "--model",
        "qwen3",
        "--list",
        "0_6b_ppu",
    ]
    stage_env = {**env, "FLAGSCALE_PPU_FT_DIR": str(train)}
    metadata["stages"]["train"] = run_stage(train, command, stage_env, train_spec)
    shutil.copytree(results / "logs", train / "logs")
    trained = collect(train, {"cli", "train-0", "train-1"}, scope, ROOT)
    metadata["train_ranks"] = rank_stats(trained, "train")
    metadata["train_devices"] = training_devices(train)
    functional = scenarios(output, jobs["functional"], env, scope, metadata)
    functional.update(cli=trained["cli"], train=trained["train-0"] | trained["train-1"])
    if metadata["product_digest"] != inventory()[1]["product_digest"]:
        raise ValueError("Product changed during experiment")
    write_report(output, scope, {**units, **functional}, metadata)
    publish(output, scope, units, functional, metadata)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--environment", choices=["base", "extended"], default="base")
    parser.add_argument("--plan-file", type=Path)
    parser.add_argument("--reuse-unit", type=Path)
    parser.add_argument("--unit-only", action="store_true")
    args = parser.parse_args()
    run(
        args.out.resolve(),
        environment=args.environment,
        plan_path=args.plan_file,
        reuse=args.reuse_unit,
        unit_only=args.unit_only,
    )
