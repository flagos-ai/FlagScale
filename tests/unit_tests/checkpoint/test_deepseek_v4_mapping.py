# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.
"""CPU/meta regression tests for DSv4 mapping and explicit DSpark opt-out.

No model construction or accelerator is required. Set
FLAGSCALE_DSV4_HF_HEADER_DIR to an official DSv4 HF directory to additionally
validate its index/headers; even that integration test forbids payload reads.
"""

import json
import os
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from tools.checkpoint.deepseek_v4 import adapter
from tools.checkpoint.hf_mcore_dcp import MappingError
from tools.checkpoint.hf_mcore_dcp.layout.compiler import (
    compile_mapping,
    compile_regions,
)
from tools.checkpoint.hf_mcore_dcp.schema.config import translate_config
from tools.checkpoint.hf_mcore_dcp.schema.mapping import expand_rules, load_mapping
from tools.checkpoint.hf_mcore_dcp.storage.hf import SafetensorReader
from tools.checkpoint.hf_mcore_dcp.storage.precision import PrecisionSource, TensorSpec

PROFILE = Path(__file__).resolve().parents[3] / "tools/checkpoint/deepseek_v4"
DSPARK_SHAPES = {
    "mtp.0.main_proj.weight": (8, 24),
    "mtp.0.main_norm.weight": (8,),
    "mtp.2.markov_head.markov_w1.weight": (16, 4),
    "mtp.2.markov_head.markov_w2.weight": (16, 4),
    "mtp.2.confidence_head.proj.weight": (1, 12),
}
NORM_NAMES = [
    "norm.weight",
    "layers.0.attn_norm.weight",
    "layers.0.ffn_norm.weight",
    "layers.0.attn.q_norm.weight",
    "layers.0.attn.kv_norm.weight",
    "layers.0.attn.compressor.norm.weight",
    "layers.0.attn.indexer.compressor.norm.weight",
    "mtp.0.enorm.weight",
    "mtp.0.hnorm.weight",
    "mtp.0.norm.weight",
    "mtp.0.main_norm.weight",
]
NON_NORM_NAMES = [
    "hc_head_scale",
    "layers.0.hc_attn_scale",
    "layers.0.hc_ffn_scale",
    "mtp.0.hc_head_scale",
    "layers.0.ffn.gate.weight",
    "layers.0.attn.wkv.weight",
    "head.weight",
    "embed.weight",
]


def _mapping(no_mtp=False):
    overrides = [PROFILE / "no_mtp.yaml"] if no_mtp else []
    return load_mapping(PROFILE / "mapping.yaml", overrides)


def _hf_config(**patch):
    return {
        "num_hidden_layers": 1,
        "hidden_size": 8,
        "vocab_size": 16,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 4,
        "q_lora_rank": 4,
        "qk_rope_head_dim": 2,
        "o_groups": 2,
        "o_lora_rank": 3,
        "n_routed_experts": 2,
        "n_shared_experts": 1,
        "moe_intermediate_size": 4,
        "num_experts_per_tok": 1,
        "num_hash_layers": 0,
        "num_nextn_predict_layers": 1,
        "compress_ratios": [4, 0, 0, 0],
        "hc_mult": 2,
        "hc_sinkhorn_iters": 2,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000,
        "rope_scaling": None,
        "moe_router_enable_expert_bias": False,
        **patch,
    }


def _configs(mapping=None, **patch):
    mapping = mapping if mapping is not None else _mapping()
    hf = adapter.normalize_config(_hf_config(**patch), True, [])
    mc = adapter.finish_config(translate_config(mapping, hf, True), True)
    return {"hf": hf, "mcore": mc}


def _meta_specs(shapes):
    # Exercise the compiler with genuine meta tensors, never real model weights.
    state = {name: torch.empty(shape, device="meta") for name, shape in shapes.items()}
    return {name: TensorSpec(name, tuple(value.shape), "F32") for name, value in state.items()}


@pytest.mark.parametrize("name", DSPARK_SHAPES)
@pytest.mark.parametrize("forward", [True, False])
def test_each_dspark_parameter_is_strict_even_without_config_flag(name, forward):
    configs = _configs(dspark_block_size=0)
    before = deepcopy(configs)
    with pytest.raises(MappingError, match="Official DSv4 MTP/DSpark") as error:
        adapter.prepare_mapping(
            _mapping(), configs, _meta_specs({name: DSPARK_SHAPES[name]}), forward
        )
    assert name in str(error.value)
    assert "--mapping-override tools/checkpoint/deepseek_v4/no_mtp.yaml" in str(error.value)
    assert "lossy" in str(error.value)
    assert configs == before


@pytest.mark.parametrize("forward", [True, False])
def test_dspark_config_alone_is_strict(forward):
    with pytest.raises(MappingError, match="dspark_block_size is enabled"):
        adapter.prepare_mapping(_mapping(), _configs(dspark_block_size=5), {}, forward)


@pytest.mark.parametrize("layer_ids", [[0], [0, 1, 2], [2, 0, 1]])
def test_actual_contiguous_mtp_ids_override_stale_config(layer_ids):
    raw = _hf_config(compress_ratios=[4])
    before = deepcopy(raw)
    keys = [f"mtp.{layer}.attn_norm.weight" for layer in layer_ids]
    result = adapter.normalize_config(raw, True, keys)
    assert result["num_nextn_predict_layers"] == len(layer_ids)
    assert result["compress_ratios"] == [4] + [0] * len(layer_ids)
    assert raw == before


@pytest.mark.parametrize("layer_ids", [[1], [0, 2], [2, 3]])
def test_noncontiguous_mtp_ids_are_rejected(layer_ids):
    keys = [f"mtp.{layer}.attn_norm.weight" for layer in layer_ids]
    with pytest.raises(MappingError, match="contiguous from zero"):
        adapter.normalize_config(_hf_config(), True, keys)


def test_absent_mtp_keys_do_not_erase_configured_count():
    assert (
        adapter.normalize_config(_hf_config(), True, ["layers.0.attn_norm.weight"])[
            "num_nextn_predict_layers"
        ]
        == 1
    )


@pytest.mark.parametrize("forward", [True, False])
def test_no_mtp_override_cleans_both_configs_and_scopes(forward):
    mapping = _mapping(no_mtp=True)
    original = deepcopy(mapping)
    configs = _configs(
        dspark_block_size=5,
        dspark_noise_token_id=15,
        dspark_target_layer_ids=[0],
        dspark_markov_rank=4,
        num_nextn_predict_layers=3,
    )
    effective = adapter.prepare_mapping(mapping, configs, _meta_specs(DSPARK_SHAPES), forward)
    assert mapping == original
    assert effective["scopes"]["layer"] == [
        {"hf": "layers.{layer}.", "mcore": "decoder.layers.{layer}."}
    ]
    assert effective["scopes"]["mtp"] == []
    assert effective["ignore"] == {"hf": ["mtp.*"], "mcore": ["mtp.layers.*"]}
    assert configs["hf"]["num_nextn_predict_layers"] == configs["mcore"]["mtp_num_layers"] == 0
    assert configs["hf"]["compress_ratios"] == configs["mcore"]["csa_compress_ratios"] == [4]
    for field in ["dspark_block_size", "dspark_noise_token_id", "dspark_markov_rank"]:
        assert configs["hf"][field] == 0
    assert configs["hf"]["dspark_target_layer_ids"] == []
    assert all(
        not name.startswith("mtp.") for name in effective.get("zero_checks", {}).get("hf", [])
    )
    exported = adapter.export_config(configs["hf"])
    assert exported["dspark_block_size"] == 0
    assert exported is not configs["hf"]


@pytest.mark.parametrize(
    "section,field",
    [
        ("ignore", "hf"),
        ("ignore", "mcore"),
        ("mcore_args", "mtp_num_layers"),
        ("hf_config", "num_nextn_predict_layers"),
    ],
)
def test_partial_no_mtp_optout_does_not_bypass_strict_check(section, field):
    mapping = _mapping(no_mtp=True)
    mapping[section].pop(field)
    with pytest.raises(MappingError, match="Official DSv4 MTP/DSpark"):
        adapter.prepare_mapping(mapping, _configs(dspark_block_size=5), {}, True)


@pytest.mark.parametrize("forward", [True, False])
def test_ordinary_gamma_has_no_value_transforms(forward):
    configs = _configs()
    assert configs["mcore"]["layernorm_zero_centered_gamma"] is False
    shapes = dict.fromkeys(NORM_NAMES + NON_NORM_NAMES, (4,))
    assert adapter.tensor_transforms(configs, shapes, forward) == {}
    configs["mcore"].pop("layernorm_zero_centered_gamma")
    assert adapter.tensor_transforms(configs, shapes, forward) == {}


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_zero_centered_norm_roundtrip_is_nonmutating_and_leaves_hc_scales_alone(dtype):
    configs = _configs()
    configs["mcore"]["layernorm_zero_centered_gamma"] = True
    shapes = dict.fromkeys(NORM_NAMES + NON_NORM_NAMES, (4,))
    to_mcore = adapter.tensor_transforms(configs, shapes, True)
    to_hf = adapter.tensor_transforms(configs, shapes, False)
    assert set(to_mcore) == set(to_hf) == set(NORM_NAMES)
    value = torch.tensor([0.5, 1, 1.5, 2], dtype=dtype)
    original = value.clone()
    for name in NORM_NAMES:
        centered = to_mcore[name](value)
        torch.testing.assert_close(centered, original - 1, rtol=0, atol=0)
        centered_before = centered.clone()
        torch.testing.assert_close(to_hf[name](centered), original, rtol=0, atol=0)
        assert torch.equal(centered, centered_before)
        assert torch.equal(value, original)
        assert centered.data_ptr() != value.data_ptr()
    assert not set(NON_NORM_NAMES) & set(to_mcore)


def _synthetic_shapes(with_mtp=False):
    # Independently declared small DSv4 shapes: h=8, head=4, 2 experts,
    # 2 residual streams. Bare MCore grouped/head parameters have no '.weight'.
    layer = {
        "attn_norm.weight": (8,),
        "ffn_norm.weight": (8,),
        "attn.wq_a.weight": (4, 8),
        "attn.q_norm.weight": (4,),
        "attn.wq_b.weight": (8, 4),
        "attn.wkv.weight": (4, 8),
        "attn.kv_norm.weight": (4,),
        "attn.wo_a.weight": (6, 4),
        "attn.wo_b.weight": (8, 6),
        "attn.attn_sink": (2,),
        "attn.compressor.wkv.weight": (4, 8),
        "attn.compressor.wgate.weight": (4, 8),
        "attn.compressor.ape": (4, 4),
        "attn.compressor.norm.weight": (4,),
        "attn.indexer.wq_b.weight": (4, 4),
        "attn.indexer.weights_proj.weight": (2, 8),
        "attn.indexer.compressor.wkv.weight": (2, 8),
        "attn.indexer.compressor.wgate.weight": (2, 8),
        "attn.indexer.compressor.ape": (4, 2),
        "attn.indexer.compressor.norm.weight": (2,),
        "ffn.gate.weight": (2, 8),
        "hc_attn_fn": (8, 16),
        "hc_attn_base": (8,),
        "hc_attn_scale": (3,),
        "hc_ffn_fn": (8, 16),
        "hc_ffn_base": (8,),
        "hc_ffn_scale": (3,),
    }
    for expert in ["experts.0", "experts.1", "shared_experts"]:
        layer.update(
            {
                f"ffn.{expert}.w1.weight": (4, 8),
                f"ffn.{expert}.w3.weight": (4, 8),
                f"ffn.{expert}.w2.weight": (8, 4),
            }
        )
    shapes = {
        "embed.weight": (16, 8),
        "head.weight": (16, 8),
        "norm.weight": (8,),
        "hc_head_fn": (2, 16),
        "hc_head_base": (2,),
        "hc_head_scale": (1,),
        **{f"layers.0.{name}": shape for name, shape in layer.items()},
    }
    if with_mtp:
        shapes.update({f"mtp.0.{name}": shape for name, shape in layer.items()})
        shapes.update(
            {
                "mtp.0.enorm.weight": (8,),
                "mtp.0.hnorm.weight": (8,),
                "mtp.0.norm.weight": (8,),
                "mtp.0.e_proj.weight": (8, 8),
                "mtp.0.h_proj.weight": (8, 8),
                "mtp.0.hc_head_fn": (2, 16),
                "mtp.0.hc_head_base": (2,),
                "mtp.0.hc_head_scale": (1,),
            }
        )
    return shapes


@pytest.mark.parametrize("no_mtp", [False, True])
def test_synthetic_meta_mapping_matches_mcore_shapes_and_bare_head_parameters(no_mtp):
    mapping = _mapping(no_mtp)
    configs = _configs(mapping, dspark_block_size=5 if no_mtp else 0)
    shapes = _synthetic_shapes(with_mtp=True)
    if no_mtp:
        shapes.update(DSPARK_SHAPES)
    specs = _meta_specs(shapes)
    effective = adapter.prepare_mapping(mapping, configs, specs, True)
    plan = compile_mapping(effective, specs, configs, forward=True, dtype="auto")
    profile = compile_regions(plan, "deepseek_v4")
    expected = {
        "embedding.word_embeddings.weight": (16, 8),
        "output_layer.weight": (16, 8),
        "decoder.hc_head_fn": (2, 16),
        "decoder.hc_head_base": (2,),
        "decoder.hc_head_scale": (1,),
        "decoder.final_layernorm.weight": (8,),
        "decoder.layers.0.self_attention.linear_o_group_proj": (6, 4),
        "decoder.layers.0.self_attention.linear_q_down_proj.weight": (4, 8),
        "decoder.layers.0.self_attention.linear_q_up_proj.weight": (8, 4),
        "decoder.layers.0.mlp.experts.experts.linear_fc1.weight": (2, 8, 8),
        "decoder.layers.0.mlp.experts.experts.linear_fc2.weight": (2, 8, 4),
        "decoder.layers.0.mlp.shared_experts.linear_fc1.weight": (8, 8),
    }
    if not no_mtp:
        expected.update(
            {
                "mtp.layers.0.e_proj.weight": (8, 8),
                "mtp.layers.0.h_proj.weight": (8, 8),
                "mtp.layers.0.hc_head_fn": (2, 16),
                "mtp.layers.0.final_layernorm.weight": (8,),
            }
        )
    for name, shape in expected.items():
        assert plan["outputs"][name].shape == shape, name
    assert not any(
        name.endswith(("hc_head_fn.weight", "hc_head_base.weight", "hc_head_scale.weight"))
        for name in plan["outputs"]
    )
    assert "decoder.layers.0.self_attention.linear_o_group_proj.weight" not in plan["outputs"]
    if no_mtp:
        assert not any(name.startswith("mtp.") for name in profile.shapes)
        assert set(plan["ignored"]) == {name for name in specs if name.startswith("mtp.")}
    reverse_mapping = adapter.prepare_mapping(mapping, configs, plan["outputs"], False)
    reverse = compile_mapping(
        reverse_mapping, plan["outputs"], configs, forward=False, dtype="auto"
    )
    compile_regions(reverse, "deepseek_v4")
    # The disabled-router-bias convention intentionally regenerates F32 zeros
    # on HF export, although the synthetic source had no bias parameters.
    generated = {"layers.0.ffn.gate.bias"}
    if not no_mtp:
        generated.add("mtp.0.ffn.gate.bias")
    assert set(reverse["outputs"]) == set(profile.shapes) | generated
    for name, spec in reverse["outputs"].items():
        assert spec.shape == ((2,) if name in generated else specs[name].shape)
    for node in reverse["nodes"]:
        if node.get("generate"):
            assert node["generate"] == {
                "side": "hf",
                "shape": [2],
                "dtype": "F32",
                "value": 0,
            }


@pytest.mark.skipif(
    not os.environ.get("FLAGSCALE_DSV4_HF_HEADER_DIR"),
    reason="Set FLAGSCALE_DSV4_HF_HEADER_DIR for read-only official header integration",
)
def test_official_header_inventory_and_base_only_bidirectional_mapping(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Official integration must never read tensor payloads")

    monkeypatch.setattr(SafetensorReader, "get_tensor", forbidden)
    monkeypatch.setattr(SafetensorReader, "get_bytes", forbidden)
    root = Path(os.environ["FLAGSCALE_DSV4_HF_HEADER_DIR"])
    raw = json.loads((root / "config.json").read_text())
    mapping = _mapping()
    source = PrecisionSource(
        SafetensorReader(root), raw, mxfp4=lambda name: ".ffn.experts." in name
    )
    hf = adapter.normalize_config(raw, True, source.keys)
    configs = {
        "hf": hf,
        "mcore": adapter.finish_config(translate_config(mapping, hf, True), True),
    }
    used = {
        name for rule in expand_rules(mapping, source.keys, configs, True) for name in rule["hf"]
    }
    assert source.keys - used == set(DSPARK_SHAPES)
    with pytest.raises(MappingError, match="Official DSv4 MTP/DSpark"):
        adapter.prepare_mapping(mapping, deepcopy(configs), source.specs, True)
    optout = _mapping(no_mtp=True)
    configs["mcore"] = adapter.finish_config(translate_config(optout, hf, True), True)
    effective = adapter.prepare_mapping(optout, configs, source.specs, True)
    specs = {
        name: (
            replace(spec, dtype="F32", kind="dense", scale=None, scale_dtype=None)
            if spec.kind != "dense"
            else spec
        )
        for name, spec in source.specs.items()
    }
    plan = compile_mapping(effective, specs, configs, forward=True, dtype="auto")
    profile = compile_regions(plan, "deepseek_v4")
    assert not any(name.startswith("mtp.") for name in profile.shapes)
    reverse_mapping = adapter.prepare_mapping(optout, configs, plan["outputs"], False)
    reverse = compile_mapping(
        reverse_mapping, plan["outputs"], configs, forward=False, dtype="auto"
    )
    compile_regions(reverse, "deepseek_v4")
    assert set(reverse["outputs"]) == set(profile.shapes)
