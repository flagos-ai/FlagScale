# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Round-trip small Hugging Face checkpoints through the Megatron VL weight layouts."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn
from transformers import Qwen2_5_VLForConditionalGeneration, Qwen3VLForConditionalGeneration

from tests.coverage_suites.unit.tools.vision.test_vision_shards import (
    converter_fixture as converter_fixture,
)


def tiny_hf(qwen3):
    vision = dict(
        depth=1,
        hidden_size=8,
        num_heads=2,
        intermediate_size=12,
        patch_size=2,
        temporal_patch_size=2,
        spatial_merge_size=2,
        out_hidden_size=8,
    )
    text = dict(
        vocab_size=16,
        hidden_size=8,
        intermediate_size=12,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    if qwen3:
        vision.update(num_position_embeddings=16, deepstack_visual_indexes=[0])
        text.update(head_dim=4, rope_scaling={"rope_type": "default", "mrope_section": [1, 1, 0]})
        model_class = Qwen3VLForConditionalGeneration
    else:
        model_class = Qwen2_5_VLForConditionalGeneration
    config = model_class.config_class(
        vision_config=vision, text_config=text, attn_implementation="eager"
    )
    return model_class(config)


def fused_linear(rows, *, bias, norm_bias=False):
    linear = nn.Linear(8, rows, bias=bias)
    linear.layer_norm_weight = nn.Parameter(torch.empty(8))
    if norm_bias:
        linear.layer_norm_bias = nn.Parameter(torch.empty(8))
    return linear


def block(**children):
    return nn.ModuleDict(children)


def projector():
    return block(encoder=block(linear_fc1=nn.Linear(32, 32), linear_fc2=nn.Linear(32, 8)))


def megatron_weights(qwen3, linear_patch):
    """One vision block and one grouped-query decoder block, with real registered parameters."""
    vision_layer = block(
        self_attention=block(
            linear_qkv=fused_linear(24, bias=True, norm_bias=qwen3),
            linear_proj=nn.Linear(8, 8),
        ),
        mlp=block(
            linear_fc1=fused_linear(12 if qwen3 else 24, bias=True, norm_bias=qwen3),
            linear_fc2=nn.Linear(12, 8),
        ),
    )
    patch = nn.Linear(24, 8) if linear_patch else nn.Conv3d(3, 8, 2, bias=qwen3)
    vision = block(
        patch_embed=block(proj=patch),
        rotary_pos_emb=nn.Module(),
        decoder=block(
            layers=nn.ModuleList([vision_layer]),
            final_layernorm=nn.LayerNorm(8, bias=qwen3),
        ),
        projection=projector(),
    )
    vision.config = SimpleNamespace(hidden_size=8, num_attention_heads=2, num_query_groups=2)
    vision.rotary_pos_emb.register_buffer("inv_freq", torch.zeros(1), persistent=False)
    if qwen3:
        vision.pos_embed = nn.Embedding(16, 8)
        vision.decoder.deepstack_merger_list = nn.ModuleList([projector()])
        vision.decoder.deepstack_norm_list = nn.ModuleList([nn.LayerNorm(32)])

    # Qwen3 has an explicit head dimension independent of hidden_size / num_heads.
    head_dim = 4 if qwen3 else 2
    attention = block(
        linear_qkv=fused_linear(8 * head_dim, bias=not qwen3),
        linear_proj=nn.Linear(4 * head_dim, 8, bias=False),
    )
    if qwen3:
        attention.q_layernorm = nn.LayerNorm(head_dim, bias=False)
        attention.k_layernorm = nn.LayerNorm(head_dim, bias=False)
    layer = block(
        self_attention=attention,
        mlp=block(linear_fc1=fused_linear(24, bias=False), linear_fc2=nn.Linear(12, 8, bias=False)),
    )
    language = block(
        embedding=block(word_embeddings=nn.Embedding(16, 8)),
        decoder=block(layers=nn.ModuleList([layer]), final_layernorm=nn.LayerNorm(8, bias=False)),
        output_layer=nn.Linear(8, 16, bias=False),
    )
    return block(vision_model=vision, language_model=language)


def assert_attention_layout(hf, mg, qwen3):
    source = hf.visual.blocks[0].attn.qkv
    fused = mg.vision_model.decoder.layers[0].self_attention.linear_qkv
    for name in ("weight", "bias"):
        # HF stores Q0 Q1 K0 K1 V0 V1. Megatron stores Q0 K0 V0 Q1 K1 V1.
        chunks = getattr(source, name).chunk(6)
        expected = torch.cat([chunks[i] for i in (0, 2, 4, 1, 3, 5)])
        torch.testing.assert_close(getattr(fused, name), expected)

    layer = hf.language_model.layers[0]
    target = mg.language_model.decoder.layers[0]
    for name in ("weight",) if qwen3 else ("weight", "bias"):
        # Each group contains two query heads and one shared key/value pair.
        q, k, v = [
            getattr(projection, name).chunk(2)
            for projection in (
                layer.self_attn.q_proj,
                layer.self_attn.k_proj,
                layer.self_attn.v_proj,
            )
        ]
        expected = torch.cat([q[0], k[0], v[0], q[1], k[1], v[1]])
        torch.testing.assert_close(getattr(target.self_attention.linear_qkv, name), expected)
    torch.testing.assert_close(
        target.mlp.linear_fc1.weight,
        torch.cat([layer.mlp.gate_proj.weight, layer.mlp.up_proj.weight]),
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@torch.inference_mode()
def test_hf_megatron_roundtrip(converter, dtype):
    qwen3 = "Qwen3VLForConditionalGeneration" in converter
    linear_patch = qwen3 and dtype == torch.float32
    args = SimpleNamespace(
        hidden_size=8,
        num_attention_heads=4,
        num_query_groups=2,
        kv_channels=4 if qwen3 else 2,
        ffn_hidden_size=12,
        untie_embeddings_and_output_weights=True,
        fp16=False,
        bf16=dtype == torch.bfloat16,
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(21)
        hf = tiny_hf(qwen3).to(dtype)
        mg = megatron_weights(qwen3, linear_patch)
        # Distinguish biases and norms that Hugging Face normally initializes identically.
        for param in hf.parameters():
            param.normal_()
    expected = {name: value.clone() for name, value in hf.state_dict().items()}
    body = hf.model if qwen3 else hf
    extra = {"hf_pretrained_model": hf} if qwen3 else {}
    converter["convert_checkpoint_from_transformers_to_megatron"](body, mg, args, **extra)
    assert_attention_layout(hf, mg, qwen3)
    patch = hf.visual.patch_embed.proj.weight
    torch.testing.assert_close(
        mg.vision_model.patch_embed.proj.weight, patch.flatten(1) if linear_patch else patch
    )
    torch.testing.assert_close(
        mg.vision_model.rotary_pos_emb.inv_freq, hf.visual.rotary_pos_emb.inv_freq
    )
    if qwen3:
        torch.testing.assert_close(
            mg.vision_model.decoder.deepstack_norm_list[0].weight,
            hf.visual.deepstack_merger_list[0].norm.weight,
        )

    for param in hf.parameters():
        param.zero_()
    hf.visual.rotary_pos_emb.inv_freq.zero_()
    converter["convert_checkpoint_from_megatron_to_transformers"](mg, body, args, **extra)
    torch.testing.assert_close(hf.state_dict(), expected, rtol=0, atol=0)
    torch.testing.assert_close(hf.visual.rotary_pos_emb.inv_freq, torch.ones(1, dtype=dtype))
