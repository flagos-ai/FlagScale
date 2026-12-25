# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.
"""Opt-in, two-PPU Qwen3 train/validation/test exercise, using real held-out data.

Run from the checkout root with the PPU training environment:
    python -m tests.coverage_suites.functional.platforms.ppu.ppu_eval --output-dir /tmp/new-eval --coverage
"""

import argparse
import json
import math
import re
import sys
from pathlib import Path

if __package__:
    from .ppu_resume import ROOT, TOTAL, read_steps, train
else:
    from ppu_resume import ROOT, TOTAL, read_steps, train

INTERVAL = 4
# Data, tensor and pipeline parallel sizes, with context parallelism fixed to one.
TOPOLOGIES = {"dp": (2, 1, 1), "tp": (1, 2, 1), "pp": (1, 1, 2)}


def validate_topology(log, topology):
    observed = re.findall(
        r"using world size: 2, data-parallel size: (\d+), context-parallel size: 1, .*?"
        r"tensor-model-parallel size: (\d+), pipeline-model-parallel size: (\d+)",
        log,
    )
    if len(observed) != 1 or tuple(map(int, observed[0])) != TOPOLOGIES[topology]:
        raise ValueError(f"Expected topology {topology}, observed {observed}")


def read_evaluations(lines):
    """Match Megatron's last-rank metrics to the preceding training step."""
    last_step = None
    events = []
    for line in lines:
        step = re.search(r"\biteration\s+(\d+)/\s*\d+\s*\|", line)
        if step:
            last_step = int(step[1])
        if "validation loss at iteration" not in line:
            continue
        metric = re.search(
            r"validation loss at iteration (\d+)(?: on (validation|test) set)?\s*\|"
            r"\s*lm loss value:\s*(\S+)\s*\|\s*lm loss PPL:\s*(\S+)",
            line,
        )
        if not metric or int(metric[1]) != last_step:
            raise ValueError(f"Invalid or misplaced evaluation: {line}")
        loss, ppl = float(metric[3]), float(metric[4])
        # Megatron caps the exponent at 20 and prints both fields to 7 significant digits.
        if not (
            math.isfinite(loss)
            and loss > 0
            and math.isclose(ppl, math.exp(min(20, loss)), rel_tol=1e-5)
        ):
            raise ValueError(f"Inconsistent loss and perplexity: {line}")
        events.append(dict(step=last_step, split=metric[2] or "interval", loss=loss, ppl=ppl))
    expected = [(s, "interval") for s in range(INTERVAL, TOTAL + 1, INTERVAL)]
    expected.extend([(TOTAL, "validation"), (TOTAL, "test")])
    if [(e["step"], e["split"]) for e in events] != expected:
        raise ValueError(f"Expected {expected}, got {events}")
    return events


def run(output, *, coverage=False, topology="dp"):
    output = output.resolve()
    if not re.fullmatch(r"[\w./-]+", str(output)):
        raise ValueError("Use a simple output path without spaces or shell characters")
    output.mkdir(parents=True)
    run_dir = output / "train"
    cov_dir = output / "coverage"
    _, tp, pp = TOPOLOGIES[topology]
    train(
        run_dir,
        "+experiment.disable_checkpoint_save=true",
        'train.data.split="80,10,10"',
        f"train.model.eval_interval={INTERVAL}",
        "train.model.eval_iters=2",
        f"train.system.tensor_model_parallel_size={tp}",
        f"train.system.pipeline_model_parallel_size={pp}",
        coverage_dir=cov_dir if coverage else None,
    )
    steps = read_steps(run_dir, range(1, TOTAL + 1))
    (last_rank,) = (run_dir / "logs/details").rglob("attempt_*/1/stdout.log")
    validate_topology((last_rank.parents[1] / "0/stdout.log").read_text(), topology)
    events = read_evaluations(last_rank.read_text().splitlines())
    if coverage:
        sys.path.insert(0, str(ROOT / ".github/scripts/ci"))
        from ppu_coverage import inventory, write_report
        from ppu_shadow import collect, training_devices

        scope, metadata = inventory()
        pair = collect(cov_dir, {"train-0", "train-1"}, scope, ROOT)
        metadata.update(
            mode="ppu-eval",
            topology=topology,
            devices=training_devices(cov_dir),
            evaluations=events,
        )
        write_report(cov_dir, scope, pair, metadata)
    (output / "metrics.json").write_text(
        json.dumps(dict(topology=topology, training=steps, evaluations=events), indent=2) + "\n"
    )
    print("Verified training and evaluation:", events)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--coverage", action="store_true")
    parser.add_argument("--topology", choices=TOPOLOGIES, default="dp")
    args = parser.parse_args()
    run(args.output_dir, coverage=args.coverage, topology=args.topology)
