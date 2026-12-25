# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.
"""Opt-in Qwen3 0.6B checkpoint experiment on the two-device PPU training image.

With the usual 0_6b_ppu data/tokenizer mounts, run from the repo root:
    python tests/coverage_suites/functional/platforms/ppu/ppu_resume.py --output-dir /tmp/ppu-resume-001

Add --coverage to measure both workers separately in each of the three runs.
Use a new directory with room for one full Adam checkpoint. Logs and checkpoint
are retained. The reference is a live run with dropout, not the smoke-test gold.
"""

import argparse
import math
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
HERE = ROOT / "tests/functional_tests/train/qwen3"
TOTAL, SPLIT = 10, 5


def train(directory, *overrides, coverage_dir=None):
    # Keep train_iters fixed: changing it for the prefix would change cosine decay.
    # The smoke test has no dropout, so turn it on to make RNG restoration observable.
    command = [
        sys.executable,
        "-m",
        "flagscale.run",
        f"--config-path={HERE / 'conf'}",
        "--config-name=0_6b_ppu",
        "action=test",
        f"experiment.exp_dir={directory}",
        f"train.model.train_iters={TOTAL}",
        "train.model.hidden_dropout=0.1",
        "train.system.checkpoint.no_save_optim=false",
        "train.system.checkpoint.no_save_rng=false",
        "train.system.checkpoint.no_load_optim=false",
        "train.system.checkpoint.no_load_rng=false",
        *overrides,
    ]
    print(f"Starting {directory}", flush=True)
    env = os.environ.copy()
    env.pop("FLAGSCALE_PPU_FT_DIR", None)
    if coverage_dir is not None:
        coverage_dir.mkdir(parents=True)
        env["FLAGSCALE_PPU_FT_DIR"] = str(coverage_dir)
        paths = [str(ROOT / ".github/scripts"), env.get("PYTHONPATH", "")]
        env["PYTHONPATH"] = os.pathsep.join(filter(None, paths))
    subprocess.run(command, cwd=ROOT, env=env, check=True)


def read_steps(directory, expected, *, loaded_from=None):
    # Megatron prints metrics on the last rank and checkpoint events on rank zero.
    attempts = list((directory / "logs/details").rglob("attempt_*"))
    if len(attempts) != 1:
        raise ValueError(f"{directory}: expected one torchrun attempt, got {attempts}")
    attempt = attempts[0]
    if loaded_from is not None:
        log = (attempt / "0/stdout.log").read_text()
        event = rf"successfully loaded checkpoint from {re.escape(str(loaded_from))} \[.*?\] at iteration {SPLIT}\b"
        if not re.search(event, log):
            raise ValueError(f"{directory}: no confirmed load from {loaded_from} at step {SPLIT}")

    steps = []
    for line in (attempt / "1/stdout.log").read_text().splitlines():
        match = re.search(r"\biteration\s+(\d+)/\s*(\d+)\s*\|", line)
        if not match:
            continue
        step, total = map(int, match.groups())
        fields = dict(re.findall(r"\|\s*([^:|]+):\s*([^\s|]+)", line))
        if (
            total != TOTAL
            or int(fields["consumed samples"]) != 2 * step
            or int(fields["number of skipped iterations"])
            or int(fields["number of nan iterations"])
        ):
            raise ValueError(f"{directory}: unexpected training progress: {line}")
        loss, lr = float(fields["lm loss"]), float(fields["learning rate"])
        # With log_interval=1, training_log skips its reset on the first step
        # of *each process*. The second log averages both losses (steps 6/7
        # after restart); subsequent logs are single-step values again.
        if len(steps) == 1:
            loss = 2 * loss - steps[0][1]
        if not (math.isfinite(loss) and math.isfinite(lr) and loss > 0 and lr > 0):
            raise ValueError(f"{directory}: invalid loss or learning rate: {line}")
        steps.append((step, loss, lr))
    actual = [step for step, _, _ in steps]
    if actual != list(expected):
        raise ValueError(f"{directory}: expected iterations {list(expected)}, got {actual}")
    return steps


def compare(reference, replay):
    for (step, loss, lr), (other_step, other_loss, other_lr) in zip(reference, replay, strict=True):
        # Same tolerance as 0_6b_ppu for loss; the logged LR schedule must match exactly.
        if (
            step != other_step
            or lr != other_lr
            or not math.isclose(loss, other_loss, rel_tol=1e-5, abs_tol=1e-8)
        ):
            raise ValueError(
                f"step {step}: uninterrupted loss={loss}, lr={lr}; "
                f"replay step {other_step}: loss={other_loss}, lr={other_lr}"
            )


def run(output, *, coverage=False):
    output = output.resolve()
    # The runner embeds experiment paths in generated shell scripts.
    if not re.fullmatch(r"[\w./-]+", str(output)):
        raise ValueError(f"Use a simple output path without spaces or shell characters: {output}")
    output.mkdir(parents=True)  # Never reuse old logs or implicitly resume a previous run.
    baseline, prefix, resume = output / "baseline", output / "prefix", output / "resume"
    no_save = "+experiment.disable_checkpoint_save=true"

    def launch(directory, *overrides):
        if coverage:
            train(directory, *overrides, coverage_dir=output / "coverage" / directory.name)
        else:
            train(directory, *overrides)

    launch(baseline, no_save)
    reference = read_steps(baseline, range(1, TOTAL + 1))

    launch(
        prefix,
        f"train.system.checkpoint.save_interval={SPLIT}",
        f"+train.system.exit_interval={SPLIT}",
    )
    compare(reference[:SPLIT], read_steps(prefix, range(1, SPLIT + 1)))
    checkpoint = prefix / "checkpoints"
    tracker = checkpoint / "latest_checkpointed_iteration.txt"
    payload = checkpoint / f"iter_{SPLIT:07d}/mp_rank_00/model_optim_rng.pt"
    if (
        tracker.read_text().strip() != str(SPLIT)
        or not payload.is_file()
        or not payload.stat().st_size
    ):
        raise ValueError(f"{checkpoint}: incomplete step {SPLIT} checkpoint")

    launch(
        resume,
        no_save,
        f"+train.system.checkpoint.load={checkpoint}",
        "+train.system.checkpoint.exit_on_missing_checkpoint=true",
    )
    replay = read_steps(resume, range(SPLIT + 1, TOTAL + 1), loaded_from=checkpoint)
    compare(reference[SPLIT:], replay)
    if coverage:
        # Only publish a separate report after the full correctness comparison.
        sys.path.insert(0, str(ROOT / ".github/scripts/ci"))
        from ppu_coverage import inventory, write_report
        from ppu_shadow import collect, training_devices

        scope, metadata = inventory()
        metadata.update(mode="ppu-resume", devices={})
        hits = {}
        for stage in ("baseline", "prefix", "resume"):
            directory = output / "coverage" / stage
            pair = collect(directory, {"train-0", "train-1"}, scope, ROOT)
            metadata["devices"][stage] = training_devices(directory)
            hits[stage] = pair["train-0"] | pair["train-1"]
        write_report(output / "coverage", scope, hits, metadata)
    print(f"Matched all {TOTAL} steps across checkpoint {SPLIT}. Results: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--output-dir", required=True, type=Path, help="New experiment directory")
    parser.add_argument("--coverage", action="store_true", help="Collect PPU training worker lines")
    args = parser.parse_args()
    run(args.output_dir, coverage=args.coverage)
