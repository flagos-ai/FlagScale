# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compare streaming checkpoint regions with tensor operations and explicit row orders."""

from pathlib import Path

import pytest
import torch

from tools.checkpoint.deepseek_v4 import adapter
from tools.checkpoint.hf_mcore_dcp import MappingError
from tools.checkpoint.hf_mcore_dcp.layout.compiler import (
    compile_mapping,
    compile_regions,
    plan_report,
)
from tools.checkpoint.hf_mcore_dcp.layout.operators import transform
from tools.checkpoint.hf_mcore_dcp.schema.config import translate_config
from tools.checkpoint.hf_mcore_dcp.schema.mapping import compose_mapping, load_mapping
from tools.checkpoint.hf_mcore_dcp.storage import dcp
from tools.checkpoint.hf_mcore_dcp.storage.precision import TensorSpec


def compare_regions(mapping, configs, inputs):
    specs = {k: TensorSpec(k, tuple(v.shape), "F32") for k, v in inputs.items()}
    plan = compile_mapping(mapping, specs, configs, forward=True)
    profile = compile_regions(plan)
    reverse = compile_mapping(mapping, plan["outputs"], configs, forward=False)
    assert reverse["outputs"] == specs
    assert compile_regions(reverse) == profile
    fused = {}
    for name, pieces in dcp._groups(profile).items():
        tensor = torch.full(pieces[0].global_shape, float("nan"))
        for piece in pieces:
            dest = tuple(slice(start, start + n) for start, n in zip(piece.offset, piece.shape))
            tensor[dest] = dcp._piece_tensor(inputs[piece.hf], piece)
        fused[name] = tensor
    for node in plan["nodes"]:
        sources = [inputs[name] for name in node["inputs"]]
        targets = [fused[name] for name in node["outputs"]]
        torch.testing.assert_close(targets, transform(sources, node["op"], node["params"]))
        torch.testing.assert_close(sources, transform(targets, node["op"], node["params"], False))
    return fused, profile


@pytest.mark.parametrize(
    "op,params,rows,order",
    [
        ("packed_qkv", dict(heads=2), [6], [0, 2, 4, 1, 3, 5]),
        (
            "qkv",
            dict(heads=4, groups=2, order=["v", "q", "k"]),
            [4, 2, 2],
            [6, 0, 1, 4, 7, 2, 3, 5],
        ),
        (
            "qkv",
            dict(heads=4, groups=2, output_gate=True),
            [8, 2, 2],
            [0, 2, 1, 3, 8, 10, 4, 6, 5, 7, 9, 11],
        ),
        ("concat", dict(axis=0, sizes=[1, 3]), [1, 3], [0, 1, 2, 3]),
        ("swiglu", {}, [2, 2], [0, 1, 2, 3]),
        ("stack", dict(axis=1), [2, 2], [0, 2, 1, 3]),
        ("permute", dict(dims=[1, 0]), [3], [0, 1, 2, 0, 1, 2]),
        ("reshape", dict(hf_shape=[3, 2], mcore_shape=[2, 3]), [3], [0, 0, 1, 1, 2, 2]),
    ],
)
def test_projection_rows(op, params, rows, order):
    values = torch.arange(sum(rows), dtype=torch.float).unsqueeze(1).repeat(1, 2)
    inputs = {f"w{i}": x for i, x in enumerate(values.split(rows))}
    mapping = {"rules": [dict(id="proj", hf=list(inputs), mcore=["result"], op=op, params=params)]}
    fused, _ = compare_regions(mapping, {}, inputs)
    result = fused["result"]
    actual = result if op in ("permute", "reshape") else result[..., 0]
    assert actual.flatten().tolist() == order


def test_split_columns_preserves_noncontiguous_chunks():
    rule = dict(
        id="split", hf=["in"], mcore=["a", "b"], op="split", params=dict(axis=1, sizes=[1, 2])
    )
    x = torch.arange(15, dtype=torch.float).reshape(5, 3)
    result, _ = compare_regions({"rules": [rule]}, {}, {"in": x})
    torch.testing.assert_close(result, {"a": x[:, :1], "b": x[:, 1:]})


def test_expert_collection_uses_numeric_ids_and_pairs_gate_with_up():
    mapping = compose_mapping(
        dict(
            schema_version=2,
            parameters=["moe", "embedding"],
            scopes={"layer": [{"hf": "layers.{layer}.", "mcore": "decoder.layers.{layer}."}]},
        )
    )
    inputs = {"embed.weight": torch.ones(8, 2)}
    for i in reversed(range(11)):
        for proj in (1, 2, 3):
            inputs[f"layers.2.ffn.experts.{i}.w{proj}.weight"] = torch.full(
                (2, 2), float(10 * i + proj)
            )
    configs = {"hf": {"n_routed_experts": 11}, "mcore": {}}
    result, profile = compare_regions(mapping, configs, inputs)
    assert configs["mcore"]["padded_vocab_size"] == 8
    fc1 = result["decoder.layers.2.mlp.experts.experts.linear_fc1.weight"]
    assert fc1[10, :, 0].tolist() == [101, 101, 103, 103]
    assert any(k.endswith("shard_10_11") for k in profile.extra_keys)
    del inputs["layers.2.ffn.experts.4.w1.weight"]
    with pytest.raises(MappingError, match="missing inputs"):
        compare_regions(mapping, configs, inputs)


def test_cropped_embedding_keeps_physical_storage_shape():
    rule = dict(
        id="embed", hf=["embed"], mcore=["words"], export_slice=dict(axis=0, size="$hf.vocab_size")
    )
    specs = {"words": TensorSpec("words", (8, 4), "BF16")}
    plan = compile_mapping(
        {"rules": [rule]}, specs, {"hf": {"vocab_size": 7}}, forward=False, dtype="fp32"
    )
    assert plan_report(plan)["outputs"]["embed"]["dtype"] == "F32"
    profile = compile_regions(plan)
    assert profile.physical_shapes == {"words": (8, 4)}
    assert profile.shapes == {"embed": (7, 4)}


def test_deepseek_compression_and_router_bias_policy():
    directory = Path(adapter.__file__).parent
    mapping = load_mapping(directory / "mapping.yaml")
    source = dict(
        layer_types=[
            "sliding_attention",
            "compressed_sparse_attention",
            "heavily_compressed_attention",
        ],
        mlp_layer_types=["hash_moe", "moe", "moe"],
        num_hidden_layers=3,
        head_dim=8,
        qk_rope_head_dim=2,
        moe_intermediate_size=4,
        n_shared_experts=2,
        n_routed_experts=4,
        num_nextn_predict_layers=5,
        rope_scaling={"type": "yarn"},
    )
    keys = ["mtp.0.attn_norm.weight", "mtp.1.ffn_norm.weight"]
    hf = adapter.normalize_config(source, True, keys)
    assert hf["compress_ratios"] == [0, 4, 128, 0, 0]
    assert hf["num_nextn_predict_layers"] == 2 and source["num_nextn_predict_layers"] == 5
    mc = adapter.finish_config(translate_config(mapping, hf, True), True)
    assert mc["moe_shared_expert_intermediate_size"] == 8
    assert mc["qk_head_dim"] == 6
    restored = adapter.finish_config(
        translate_config(mapping, adapter.normalize_config(mc, False, ()), False), False
    )
    assert restored["layer_types"] == source["layer_types"]
    assert restored["mlp_layer_types"] == source["mlp_layer_types"]
    assert restored["rope_scaling"]["beta_fast"] == 32
    configs = {"hf": hf, "mcore": mc}
    checked = adapter.prepare_mapping(mapping, configs, keys, True)
    assert checked["zero_checks"]["hf"] == [
        f"{prefix}.{i}.ffn.gate.bias"
        for prefix, indices in [("layers", [1, 2]), ("mtp", [0, 1])]
        for i in indices
    ]
    exported = adapter.prepare_mapping(mapping, configs, keys, False)
    generated = [r for r in exported["rules"] if "generate" in r]
    assert [r["hf"][0] for r in generated] == checked["zero_checks"]["hf"]
    assert all(r["generate"]["shape"] == [4] for r in generated)
    with pytest.raises(MappingError, match="contiguous"):
        adapter.normalize_config(source, True, keys[1:])
    dspark = ["mtp.0.main_proj.weight"]
    with pytest.raises(MappingError, match="DSpark"):
        adapter.prepare_mapping(mapping, configs, dspark, True)
    base = load_mapping(directory / "mapping.yaml", [directory / "no_mtp.yaml"])
    trimmed = adapter.prepare_mapping(base, configs, dspark, True)
    assert not trimmed["scopes"]["mtp"]
    assert mc["mtp_num_layers"] == 0 and mc["csa_compress_ratios"] == [0, 4, 128]
    assert adapter.export_config(hf)["dspark_block_size"] == 0


def test_zero_centered_norm_excludes_projection_and_hyperconnection_weights():
    configs = {"mcore": {"layernorm_zero_centered_gamma": True}}
    names = [
        "layers.1.attn.q_norm.weight",
        "norm.weight",
        "layers.1.attn.wo_b.weight",
        "hc_head_scale",
    ]
    encode = adapter.tensor_transforms(configs, names, True)
    decode = adapter.tensor_transforms(configs, names, False)
    assert set(encode) == set(decode) == set(names[:2])
    weight = torch.tensor([1.0, 1.5, 0.0])
    for name in encode:
        centered = encode[name](weight)
        torch.testing.assert_close(centered, torch.tensor([0.0, 0.5, -1.0]))
        torch.testing.assert_close(decode[name](centered), weight)
