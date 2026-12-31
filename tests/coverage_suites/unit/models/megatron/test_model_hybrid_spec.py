# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.
"""Keep Qwen3.5's linear and full-attention layers consistent with the config."""

from dataclasses import replace

import pytest
import torch

pytest.importorskip("transformer_engine")

from megatron.core import parallel_state
from megatron.core.ssm.gated_delta_net import GatedDeltaNet, GatedDeltaNetSubmodules
from megatron.core.transformer.attention import SelfAttention

from flagscale.models.megatron.qwen35.attention import Qwen35SelfAttention
from flagscale.models.megatron.qwen35.layer_specs import get_qwen35_language_model_spec
from flagscale.models.megatron.qwen35.transformer_config import Qwen35TransformerConfig


def _config(**overrides):
    args = dict(
        num_layers=8,
        hidden_size=64,
        num_attention_heads=4,
        num_query_groups=4,
        kv_channels=16,
        ffn_hidden_size=128,
        gated_linear_unit=True,
        normalization="RMSNorm",
        transformer_impl="transformer_engine",
        experimental_attention_variant="gated_delta_net",
        linear_attention_freq=4,
        add_bias_linear=False,
        add_qkv_bias=False,
        seq_length=32,
        params_dtype=torch.float32,
    )
    args.update(overrides)
    return Qwen35TransformerConfig(**args)


def test_hybrid_spec_patches_full_attention_only_and_mtp_keeps_standard_spec(monkeypatch):
    # Resolve a single-stage pipeline without initializing a distributed process group.
    monkeypatch.setattr(parallel_state, "get_pipeline_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(parallel_state, "get_pipeline_model_parallel_world_size", lambda: 1)
    config = _config()
    spec = get_qwen35_language_model_spec(config, patch=True)
    unpatched = get_qwen35_language_model_spec(config, patch=False)
    assert len(spec.layer_specs) == config.num_layers == len(unpatched.layer_specs)

    # Megatron's freq=4 places GDN in 1,2,3,5,6,7 and SDPA in 4,8.
    for index, layer in enumerate(spec.layer_specs):
        attention = layer.submodules.self_attention
        if (index + 1) % 4:
            assert attention.module is GatedDeltaNet
            assert isinstance(attention.submodules, GatedDeltaNetSubmodules)
            assert layer.submodules.input_layernorm is not None
        else:
            assert attention.module is Qwen35SelfAttention
            assert attention.submodules.linear_qkv is not None
            assert layer.submodules.input_layernorm is not None
            assert unpatched.layer_specs[index].submodules.self_attention.module is SelfAttention

    args = type("Args", (), {"transformer_impl": "transformer_engine", "mtp_num_layers": 1})()
    mtp = __import__(
        "flagscale.models.megatron.qwen35.layer_specs", fromlist=["get_qwen35_mtp_block_spec"]
    ).get_qwen35_mtp_block_spec(args, replace(config, mtp_num_layers=1))
    assert mtp is not None
    mtp_attention = mtp.layer_specs[0].submodules.mtp_model_layer.submodules.self_attention
    assert mtp_attention.module is SelfAttention


@pytest.mark.parametrize(
    "freq,expected", [(2, [1, 0, 1, 0]), (4, [1, 1, 1, 0]), ([0, 1, 0, 1], [0, 1, 0, 1])]
)
def test_hybrid_spec_obeys_integer_and_explicit_layer_patterns(freq, expected, monkeypatch):
    monkeypatch.setattr(parallel_state, "get_pipeline_model_parallel_rank", lambda: 0)
    config = _config(num_layers=4, linear_attention_freq=freq)
    spec = get_qwen35_language_model_spec(config, patch=True)
    actual = [
        int(layer.submodules.self_attention.module is GatedDeltaNet) for layer in spec.layer_specs
    ]
    assert actual == expected


def test_hybrid_spec_rejects_a_pattern_for_a_different_number_of_layers():
    config = _config(num_layers=4, linear_attention_freq=[0, 1])
    with pytest.raises(AssertionError, match="expected 4"):
        get_qwen35_language_model_spec(config)
