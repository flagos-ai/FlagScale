# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.
"""Qwen vision towers must not inherit the language decoder's parallel layout."""

from importlib import import_module
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F


@pytest.mark.parametrize(
    "family,layers,width,depth,embed,ffn,patch,deepstack",
    [
        ("qwen2_5_vl", 28, 3584, 32, 1280, 3420, 14, None),
        ("qwen2_5_vl", 64, 5120, 32, 1280, 3456, 14, None),
        ("qwen3_vl", 36, 2560, 24, 1024, 4096, 16, [5, 11, 17]),
        ("qwen3_vl", 36, 4096, 27, 1152, 4304, 16, [8, 16, 24]),
        ("qwen35", 32, 4096, 27, 1152, 4304, 16, []),
    ],
)
def test_vision_tower_and_patch_merger(family, layers, width, depth, embed, ffn, patch, deepstack):
    builder = import_module(f"flagscale.models.megatron.{family}.transformer_config")
    args = SimpleNamespace(
        num_layers=layers,
        hidden_size=width,
        seq_length=4096,
        vision_num_layers=27,
        vision_hidden_size=1152,
        vision_ffn_hidden_size=4304,
        vision_num_attention_heads=16,
        vision_recompute_layer_steps=8,
        vision_recompute_activations=True,
    )
    decoder = dict(
        num_layers=layers,
        hidden_size=width,
        normalization="RMSNorm",
        sequence_parallel=True,
        tp_comm_overlap=True,
        pipeline_model_parallel_size=2,
        num_layers_in_first_pipeline_stage=8,
        num_layers_in_last_pipeline_stage=8,
    )
    vision = builder.get_vision_model_config(args, SimpleNamespace(**decoder))
    assert (vision.num_layers, vision.ffn_hidden_size) == (depth, ffn)
    assert vision.num_query_groups == vision.num_attention_heads == 16
    assert vision.kv_channels * vision.num_attention_heads == vision.hidden_size == embed
    assert (vision.patch_size, vision.temporal_patch_size, vision.in_channels) == (patch, 2, 3)
    assert vision.pipeline_model_parallel_size == 1
    assert vision.num_layers_in_first_pipeline_stage is None
    assert vision.num_layers_in_last_pipeline_stage is None
    assert not vision.sequence_parallel and not vision.tp_comm_overlap
    assert (vision.recompute_granularity, vision.recompute_method) == ("full", "uniform")
    assert vision.recompute_num_layers == (8 if family == "qwen2_5_vl" else 1)
    if family == "qwen2_5_vl":
        assert vision.fullatt_block_indexes == [7, 15, 23, 31]
        assert vision.normalization == "RMSNorm"
    else:
        assert vision.deepstack_visual_indexes == deepstack
        assert vision.normalization == "LayerNorm"
    merger = builder.get_vision_projection_config(
        SimpleNamespace(**decoder), vision.hidden_size, vision.spatial_merge_size
    )
    # Four adjacent image patches must fit one merger input and yield one decoder token.
    assert merger.ffn_hidden_size == 4 * embed
    assert merger.hidden_size == width and not merger.gated_linear_unit
    assert not merger.sequence_parallel and not merger.tp_comm_overlap
    values = torch.tensor([-3.0, -0.5, 0.0, 1.0, 2.5])
    approximation = "tanh" if family == "qwen35" else "none"
    torch.testing.assert_close(
        merger.activation_func(values), F.gelu(values, approximate=approximation)
    )
