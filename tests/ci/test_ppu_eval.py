# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.
"""Validate evaluation timing and metrics independently of the PPU image."""

import pytest

from tests.coverage_suites.functional.platforms.ppu.ppu_eval import read_evaluations


def trace():
    lines = []
    for step in range(1, 11):
        lines.append(f" iteration {step}/ 10 | consumed samples: {step * 2} |")
        for label in {4: [""], 8: [""], 10: [" on validation set", " on test set"]}.get(step, []):
            lines.append(
                f" validation loss at iteration {step}{label} | "
                "lm loss value: 1.100000E+01 | lm loss PPL: 5.987414E+04 |"
            )
    return lines


def test_evaluation_interleaved_with_training_and_final_splits():
    assert [row["step"] for row in read_evaluations(trace())] == [4, 8, 10, 10]


@pytest.mark.parametrize("bad", ["nan", "inf", "-0.01", "0", "10"])
def test_bad_loss_or_inconsistent_perplexity(bad):
    lines = trace()
    lines[4] = lines[4].replace("1.100000E+01", bad)
    with pytest.raises(ValueError):
        read_evaluations(lines)


def test_requires_actual_schedule_not_just_four_metrics():
    lines = trace()
    for invalid in (
        lines[:-1],
        lines + lines[-1:],
        lines[:4] + lines[5:6] + lines[4:5] + lines[6:],
        [*lines[:-1], lines[-2]],
    ):
        with pytest.raises(ValueError):
            read_evaluations(invalid)


@pytest.mark.parametrize("topology", ["dp", "tp", "pp"])
def test_topology_must_match_real_worker_log(topology):
    from tests.coverage_suites.functional.platforms.ppu.ppu_eval import validate_topology

    report = (
        "using world size: 2, data-parallel size: 2, context-parallel size: 1, "
        "hierarchical context-parallel sizes: None, tensor-model-parallel size: 1, "
        "pipeline-model-parallel size: 1"
    )
    if topology == "dp":
        validate_topology(report, topology)
    else:
        with pytest.raises(ValueError, match="topology"):
            validate_topology(report, topology)
    with pytest.raises(ValueError, match="topology"):
        validate_topology("", topology)
