# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.
"""Verify vision/language tower compatibility and the converted TP projection numerically."""

from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from flagscale.models.megatron.llava_onevision import config, mlp_converter


@pytest.mark.parametrize("language,width", [("qwen2.5_7b", 3584), ("qwen2.5_1.5b", 1536)])
@pytest.mark.parametrize("vision,layers,dim", [("clip", 24, 1024), ("siglip", 26, 1152)])
def test_projector_matches_tower_interfaces(language, width, vision, layers, dim):
    image = config.get_vision_model_config(SimpleNamespace(vision_model_type=vision), False)
    text = config.get_language_model_config(SimpleNamespace(language_model_type=language))
    bridge = config.get_vision_projection_config(
        SimpleNamespace(language_model_type=language), width
    )
    assert image.hidden_size == image.kv_channels * image.num_attention_heads == dim
    assert image.num_layers == layers and image.normalization == "LayerNorm"
    assert bridge.hidden_size == bridge.ffn_hidden_size == width
    assert bridge.language_model_type == text.language_model_type == language.replace("2.5_", "2_")
    assert text.gated_linear_unit and not bridge.gated_linear_unit
    assert text.add_qkv_bias and not text.add_bias_linear and bridge.add_bias_linear
    assert bridge.activation_func is F.gelu and text.activation_func is F.silu


@pytest.mark.parametrize("tp", [1, 2, 4])
def test_converted_shards_reproduce_unsharded_projection(tmp_path, tp):
    generator = torch.Generator().manual_seed(192)
    x, w1, b1, w2, b2 = [
        torch.randn(*shape, generator=generator, dtype=torch.float64)
        for shape in [(2, 3), (8, 3), (8,), (5, 8), (5,)]
    ]
    target = F.linear(F.gelu(F.linear(x, w1, b1)), w2, b2)
    path = tmp_path / "projector.bin"
    torch.save(
        {
            "model.mm_projector.0.weight": w1,
            "model.mm_projector.0.bias": b1,
            "model.mm_projector.2.weight": w2,
            "model.mm_projector.2.bias": b2,
        },
        path,
    )
    mlp_converter.convert(path, tmp_path, tp)
    actual = torch.zeros_like(target)
    for rank in range(tp):
        shard = torch.load(tmp_path / f"state_dict_tp_{rank}.pt", weights_only=True)["model"]
        hidden = F.gelu(
            F.linear(x, shard["encoder.linear_fc1.weight"], shard["encoder.linear_fc1.bias"])
        )
        assert hidden.shape == (2, 8 // tp)
        torch.testing.assert_close(shard["encoder.linear_fc2.bias"], b2)
        actual += F.linear(hidden, shard["encoder.linear_fc2.weight"])
    # Row-parallel outputs are summed; the replicated bias is added only once.
    torch.testing.assert_close(actual + b2, target)


def test_unmapped_weight_rejected_before_partial_shards_are_written(tmp_path):
    path = tmp_path / "invalid.bin"
    torch.save({"model.mm_projector.0.weight": torch.ones(4, 3), "other": torch.ones(4)}, path)
    with pytest.raises(AssertionError, match="unexpected name other"):
        mlp_converter.convert(path, tmp_path, 2)
    assert not list(tmp_path.glob("state_dict_tp_*.pt"))
