# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.
"""Resolve real training components under strict and lenient YAML policies."""

import pytest
import torch
from omegaconf import OmegaConf

from megatron.training.config.instantiate_utils import (
    InstantiationException,
    InstantiationMode,
    instantiate,
)


def test_interpolated_readonly_config_builds_independent_loss_and_activation():
    config = OmegaConf.create(
        {
            "dim": 1,
            "components": [
                {"_target_": "torch.nn.Softmax", "dim": "${dim}"},
                {"_target_": "torch.nn.MSELoss", "reduction": "sum"},
            ],
        }
    )
    OmegaConf.set_readonly(config, True)
    activation, loss = instantiate(config, mode=InstantiationMode.STRICT)["components"]
    x = torch.zeros(2, 3, requires_grad=True)
    probabilities = activation(x)
    torch.testing.assert_close(probabilities.sum(dim=1), torch.ones(2))
    torch.testing.assert_close(loss(probabilities, torch.zeros_like(x)), torch.tensor(2 / 3))
    assert OmegaConf.is_interpolation(config.components[0], "dim")
    assert OmegaConf.is_readonly(config)


def test_delayed_optimizer_factory_applies_overrides_to_real_step():
    config = {"_target_": torch.optim.SGD, "_partial_": True, "params": "???", "lr": 1.0}
    factory = instantiate(config, lr=0.25)
    weight = torch.nn.Parameter(torch.tensor([2.0]))
    optimizer = factory([weight])
    weight.square().sum().backward()
    optimizer.step()
    torch.testing.assert_close(weight, torch.tensor([1.0]))
    assert config["lr"] == 1.0 and config["_target_"] is torch.optim.SGD


def test_nested_unknown_keys_are_diagnosed_without_losing_positional_arguments(caplog):
    config = {"activation": {"_target_": "torch.nn.LeakyReLU", "_args_": [0.25], "slop": 0.5}}
    with pytest.raises(InstantiationException, match="slop") as error:
        instantiate(config, mode=InstantiationMode.STRICT)
    assert "full_key: activation" in str(error.value)
    activation = instantiate(config)["activation"]
    assert "Dropping unexpected config keys" in caplog.text and "slop" in caplog.text
    assert activation(torch.tensor(-4.0)).item() == -1.0


def test_reference_only_dtype_and_overridden_dimensions():
    dtype, activation = instantiate(
        [{"_target_": "torch.float32", "_call_": False}, {"_target_": "torch.nn.ReLU"}]
    )
    assert dtype is torch.float32
    assert activation(torch.tensor(-2.0)).item() == 0
    norm = instantiate({"_target_": "torch.nn.LayerNorm", "_args_": [10]}, 4)
    assert norm.normalized_shape == (4,)


@pytest.mark.parametrize(
    "spec,reason",
    [
        ({"_target_": "torch.nn.UnknownActivation"}, "Error locating target"),
        ({"_target_": "torch.float32"}, "Expected a callable"),
        ({"_target_": "torch.nn.ReLU", "_call_": False, "inplace": True}, "extra keys"),
        ({"_target_": "torch.nn.Dropout", "p": 1.1}, "Error in call"),
        ({"_target_": "torch.nn.LayerNorm", "_args_": 42}, "Unsupported _args_"),
        ({"_target_": "collections.Counter"}, "not in the allowlist"),
    ],
)
def test_invalid_component_config_fails_before_training(spec, reason):
    with pytest.raises(InstantiationException, match=reason):
        instantiate({"component": spec})


def test_invalid_partial_and_top_level_types_have_actionable_errors():
    with pytest.raises(TypeError, match="must be a bool"):
        instantiate({"model": {"_target_": "torch.nn.ReLU", "_partial_": "false"}})
    with pytest.raises(InstantiationException, match="top-level list"):
        instantiate([{"_target_": "torch.nn.ReLU"}], _partial_=True)
    with pytest.raises(InstantiationException, match="Cannot instantiate config"):
        instantiate(123)
