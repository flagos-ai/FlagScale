# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.
"""History-only auto-tuning decisions, with the memory model disabled."""

from itertools import combinations

import pytest
from omegaconf import OmegaConf

from flagscale.runner.auto_tuner.prune.pruner import Pruner

# Keep world size (8) and global batch (32) constant while comparing strategies.
BASE = {
    "tensor_model_parallel_size": 4,
    "pipeline_model_parallel_size": 1,
    "data_parallel_size": 2,
    "context_parallel_size": 1,
    "expert_model_parallel_size": 1,
    "num_layers_per_virtual_pipeline_stage": None,
    "sequence_parallel": True,
    "use_distributed_optimizer": True,
    "micro_batch_size": 1,
    "acc_step": 16,
    "use_recompute": True,
    "recompute_method": "block",
    "recompute_granularity": "full",
    "recompute_num_layers": 4,
}
# The tuner's history heuristic treats these changes as increasing memory pressure.
# Combining them must give the same decision as any one change in isolation.
PRESSURE = {
    "batch": {"micro_batch_size": 2, "acc_step": 8},
    "topology": {"tensor_model_parallel_size": 2, "pipeline_model_parallel_size": 2},
    "no_sp": {"sequence_parallel": False},
    "no_distopt": {"use_distributed_optimizer": False},
    "no_recompute": {
        "use_recompute": False,
        "recompute_method": None,
        "recompute_granularity": None,
        "recompute_num_layers": None,
    },
}
OOM = {"performance": None, "max_mem": "OOM"}
SUCCESS = {"performance": 71.2, "max_mem": 19342}


def check_decision(strategy, records, expected):
    # Use the same ordered rule dispatch as the tuner, never a hand-picked rule.
    pruner = Pruner(OmegaConf.create({"experiment": {"auto_tuner": {}}}))
    history = [record.copy() for record in records]
    candidate = strategy.copy()
    assert pruner.prune(candidate, history) is (expected is not None)
    assert history[:-1] == records
    assert history[-1] is candidate
    if expected is None:
        assert candidate == strategy  # No inferred timing or memory on a task that must run.
    else:
        assert candidate == strategy | expected | {"pruned": True}


@pytest.mark.parametrize(
    "changes",
    [
        pytest.param(
            combo,
            id="+".join(combo),
            marks=(
                pytest.mark.xfail(
                    strict=True,
                    raises=AssertionError,
                    reason="prune_by_distopt_mbs_recompute_sp filters out changes in sequence_parallel before requiring SP to change",
                )
                if combo == ("batch", "no_sp", "no_distopt", "no_recompute")
                else ()
            ),
        )
        for size in range(1, len(PRESSURE) + 1)
        for combo in combinations(PRESSURE, size)
    ],
)
def test_oom_is_propagated_only_toward_higher_pressure(changes):
    heavier = BASE.copy()
    for change in changes:
        heavier.update(PRESSURE[change])
    check_decision(BASE, [heavier | OOM], None)
    check_decision(heavier, [BASE | OOM], OOM)


@pytest.mark.parametrize(
    "measured,candidate",
    [
        (PRESSURE["batch"], {}),
        ({}, PRESSURE["no_sp"]),
        (PRESSURE["no_recompute"], {}),
        ({"recompute_num_layers": 2}, {}),
    ],
)
def test_dominated_strategy_inherits_measured_performance_only_in_one_direction(
    measured, candidate
):
    faster, slower = BASE | measured, BASE | candidate
    check_decision(slower, [faster | SUCCESS], SUCCESS)
    check_decision(faster, [slower | SUCCESS], None)


@pytest.mark.parametrize("method,heavier_layers", [("block", 2), ("uniform", 8)])
def test_recompute_layer_count_has_opposite_memory_directions(method, heavier_layers):
    reference = BASE | {"recompute_method": method}
    heavier = reference | {"recompute_num_layers": heavier_layers}
    check_decision(heavier, [reference | OOM], OOM)
    check_decision(reference, [heavier | OOM], None)


def test_unrelated_oom_and_incomplete_run_do_not_hide_later_usable_measurement():
    candidate = BASE | PRESSURE["no_sp"]
    history = [
        BASE | {"context_parallel_size": 2} | OOM,
        BASE | {"performance": None, "max_mem": None},
    ]
    check_decision(candidate, history, None)
    check_decision(candidate, [*history, BASE | SUCCESS], SUCCESS)


def test_oom_does_not_generalize_across_different_model_parallel_sizes():
    # The same TP reduction may fit if more pipeline stages split the model.
    check_decision(
        BASE | PRESSURE["topology"] | {"pipeline_model_parallel_size": 4}, [BASE | OOM], None
    )


def test_larger_batch_with_more_recompute_is_a_tradeoff_that_requires_a_run():
    check_decision(BASE | PRESSURE["batch"], [BASE | PRESSURE["no_recompute"] | OOM], None)
