# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Check local checkpoint plugins with tiny CPU weights and two tensor shards."""

import importlib
import sys
from pathlib import Path
from types import SimpleNamespace as Layer

import pytest
import torch


@pytest.fixture(name="plugin")
def plugin_fixture(monkeypatch):
    # The converter CLI imports siblings (including "utils") by their short names.
    # Keep those names and the plugins' own sys.path changes local to the test.
    root = Path(__file__).resolve().parents[5] / "tools/checkpoint"
    monkeypatch.syspath_prepend(str(root))
    names = {"utils", "mixtral", "mistral", "llama", "aquila", "qwen3", "glm5", "deepseek_v3"}
    saved = {name: mod for name, mod in sys.modules.items() if name.split(".")[0] in names}
    for name in saved:
        del sys.modules[name]
    try:
        yield lambda family: importlib.import_module(f"{family}.ckpt")
    finally:
        for name in list(sys.modules):
            if name.split(".")[0] in names:
                del sys.modules[name]
        sys.modules.update(saved)


@pytest.fixture
def args():
    return Layer(
        tensor_model_parallel_size=2,
        pipeline_model_parallel_size=1,
        virtual_pipeline_model_parallel_size=None,
        expert_model_parallel_size=1,
        num_attention_heads=4,
        num_query_groups=2,
        hidden_size=8,
        group_query_attention=True,
        kv_channels=None,
        swiglu=True,
        norm_has_bias=False,
        add_bias_linear=True,
        add_qkv_bias=True,
        qk_layernorm=False,
        num_experts=4,
        previous_num_experts=4,
    )


def linear(rows, cols):
    return Layer(
        weight=torch.zeros(rows, cols),
        bias=torch.zeros(rows),
        layer_norm_weight=torch.zeros(cols),
        layer_norm_bias=torch.zeros(cols),
    )


def norm(size=8):
    return Layer(weight=torch.zeros(size), bias=torch.zeros(size))


def dense_shard(gated=True):
    return Layer(linear_fc1=linear(6 if gated else 3, 8), linear_fc2=linear(8, 3))


def hf_dense():
    return Layer(gate_proj=linear(6, 8), up_proj=linear(6, 8), down_proj=linear(8, 6))


def decoder(layer):
    return Layer(decoder=Layer(layers=[layer]))


def hf_model(layer, index=0):
    return Layer(model=Layer(layers=[None] * index + [layer]))


def weights(shapes):
    # Distinct rows and offsets make a shard reorder or a gate/up swap observable.
    return {
        key: torch.arange(torch.Size(shape).numel(), dtype=torch.float).reshape(shape) + 1000 * i
        for i, (key, shape) in enumerate(shapes.items(), 1)
    }


DENSE = ["llama", "aquila", "mistral", "qwen3"]


@pytest.mark.parametrize("family", [*DENSE, "mixtral"])
def test_grouped_query_layout(plugin, args, family):
    ckpt = plugin(family)
    args.qk_layernorm = family in ("qwen3", "mistral", "mixtral")
    args.norm_has_bias = family == "mixtral"
    shapes = {
        "qkv weight": (16, 8),
        "qkv bias": (16,),
        "proj weight": (8, 8),
        "proj bias": (8,),
        "input norm weight": (8,),
        "post norm weight": (8,),
    }
    if args.norm_has_bias:
        shapes.update({"input norm bias": (8,), "post norm bias": (8,)})
    if args.qk_layernorm:
        shapes.update({"q norm weight": (2,), "k norm weight": (2,)})
    original = weights(shapes)
    shards = [
        decoder(
            Layer(
                self_attention=Layer(
                    linear_qkv=linear(8, 8),
                    linear_proj=linear(8, 4),
                    q_layernorm=norm(2),
                    k_layernorm=norm(2),
                ),
                mlp=dense_shard(),
                pre_mlp_layernorm=norm(),
            )
        )
        for _ in range(2)
    ]
    ckpt.set_attn_ckpt(original.copy(), shards, 0, args, args)
    second = shards[1].decoder.layers[0].self_attention
    torch.testing.assert_close(second.linear_qkv.weight, original["qkv weight"][8:])
    torch.testing.assert_close(second.linear_proj.weight, original["proj weight"][:, 4:])
    gathered = {}
    ckpt.get_attn_ckpt(gathered, shards, 0, args)
    torch.testing.assert_close(gathered, original)
    attn = Layer(
        q_proj=linear(8, 8),
        k_proj=linear(4, 8),
        v_proj=linear(4, 8),
        o_proj=linear(8, 8),
        q_norm=norm(2),
        k_norm=norm(2),
    )
    hf = hf_model(Layer(self_attn=attn, input_layernorm=norm(), post_attention_layernorm=norm()))
    ckpt.set_hf_attn_ckpt(gathered, hf, 0, args, args)
    assert gathered == {}
    torch.testing.assert_close(attn.k_proj.weight, original["qkv weight"][[4, 5, 12, 13]])
    torch.testing.assert_close(attn.v_proj.bias, original["qkv bias"][[6, 7, 14, 15]])
    ckpt.get_hf_attn_ckpt(gathered, hf, 0, args)
    torch.testing.assert_close(gathered, original)


def mlp_shapes(prefix, gated):
    names = [" W", " V"] if gated else [""]
    shapes = {f"{prefix} l1 weight": (8, 6), f"{prefix} l1 bias": (8,)}
    for suffix in names:
        shapes[f"{prefix} l0 weight{suffix}"] = (6, 8)
        shapes[f"{prefix} l0 bias{suffix}"] = (6,)
    return shapes


@pytest.mark.parametrize("family", DENSE)
@pytest.mark.parametrize("gated", [False, True])
def test_dense_mlp_shards(plugin, args, family, gated):
    ckpt = plugin(family)
    args.swiglu = gated
    original = weights(mlp_shapes("mlp", gated))
    shards = [decoder(Layer(mlp=dense_shard(gated))) for _ in range(2)]
    ckpt.set_mlp_ckpt(original.copy(), shards, 0, args, args)
    second = shards[1].decoder.layers[0].mlp
    torch.testing.assert_close(second.linear_fc2.weight, original["mlp l1 weight"][:, 3:])
    gathered = {}
    ckpt.get_mlp_ckpt(gathered, shards, 0, args)
    torch.testing.assert_close(gathered, original)
    if gated:
        hf = hf_model(Layer(mlp=hf_dense()))
        ckpt.set_hf_mlp_ckpt(gathered, hf, 0, args, args)
        assert not gathered
        torch.testing.assert_close(
            hf.model.layers[0].mlp.gate_proj.weight, original["mlp l0 weight W"]
        )
        ckpt.get_hf_mlp_ckpt(gathered, hf, 0, args)
        torch.testing.assert_close(gathered, original)


@pytest.mark.parametrize("gated", [False, True])
@pytest.mark.parametrize("upcycle", [False, True])
def test_mixtral_experts(plugin, args, gated, upcycle):
    ckpt = plugin("mixtral")
    args.expert_model_parallel_size = 2
    args.swiglu = gated
    shapes = {"router weight": (4, 8)}
    for i in range(4):
        shapes.update(mlp_shapes(f"expert{i}", gated))
    original = weights(shapes)
    if upcycle:
        args.previous_num_experts = None
        source = weights(mlp_shapes("mlp", gated))
        original = {"router weight": torch.zeros(4, 8)}
        for i in range(4):
            original.update({key.replace("mlp", f"expert{i}"): v for key, v in source.items()})
    else:
        source = original
    shards = [
        decoder(
            Layer(
                mlp=Layer(
                    router=linear(4, 8),
                    experts=Layer(local_experts=[dense_shard(gated), dense_shard(gated)]),
                )
            )
        )
        for _ in range(4)
    ]
    ckpt.set_mlp_ckpt(source.copy(), shards, 0, args, args)
    local = shards[3].decoder.layers[0].mlp.experts.local_experts[0]
    torch.testing.assert_close(local.linear_fc2.weight, original["expert2 l1 weight"][:, 3:])
    gathered = {}
    ckpt.get_mlp_ckpt(gathered, shards, 0, args)
    torch.testing.assert_close(gathered, original)
    if gated:
        experts = [Layer(w1=linear(6, 8), w2=linear(8, 6), w3=linear(6, 8)) for _ in range(4)]
        hf = hf_model(Layer(block_sparse_moe=Layer(gate=linear(4, 8), experts=experts)))
        ckpt.set_hf_mlp_ckpt(source.copy(), hf, 0, args, args)
        restored = {}
        ckpt.get_hf_mlp_ckpt(restored, hf, 0, args)
        torch.testing.assert_close(restored, original)


@pytest.mark.parametrize("family", ["mixtral", "glm5", "deepseek_v3"])
def test_padded_vocab(plugin, args, family):
    ckpt = plugin(family)
    args.vocab_size = args.true_vocab_size = 7
    args.padded_vocab_size = 8
    args.position_embedding_type = "rope"
    args.norm_has_bias = family == "mixtral"
    shards = [
        Layer(
            embedding=Layer(word_embeddings=linear(4, 8)),
            output_layer=linear(4, 8),
            decoder=Layer(final_layernorm=norm()),
        )
        for _ in range(2)
    ]
    hf = Layer(model=Layer(embed_tokens=linear(7, 8), norm=norm()), lm_head=linear(7, 8))
    embedding = torch.arange(56, dtype=torch.float).reshape(7, 8)
    output = embedding + 100
    final = {"weight": torch.arange(8, dtype=torch.float)}
    if args.norm_has_bias:
        final["bias"] = torch.full((8,), 3.0)
    ckpt.set_embedding_ckpt({"word embeddings": embedding}, shards, args, args)
    ckpt.set_output_layer_ckpt({"weight": output}, shards, args, args)
    ckpt.set_final_norm_ckpt(final.copy(), shards, args, args)
    torch.testing.assert_close(shards[1].embedding.word_embeddings.weight[-1], embedding[-1])
    emb_msg, out_msg, norm_msg = {}, {}, {}
    ckpt.get_embedding_ckpt(emb_msg, shards, args)
    ckpt.get_output_layer_ckpt(out_msg, shards, args)
    ckpt.get_final_norm_ckpt(norm_msg, shards, args)
    torch.testing.assert_close(norm_msg, final)
    ckpt.set_hf_embedding_ckpt(emb_msg, hf, args, args)
    ckpt.set_hf_output_layer_ckpt(out_msg, hf, args, args)
    ckpt.set_hf_final_norm_ckpt(norm_msg, hf, args, args)
    torch.testing.assert_close(hf.model.embed_tokens.weight, embedding)
    torch.testing.assert_close(hf.lm_head.weight, output)
    torch.testing.assert_close(hf.model.norm.weight, final["weight"])


def mla_weights(moe, mtp, indexed):
    shapes = {
        "kv a weight": (6, 8),
        "kv a norm weight": (4,),
        "kv b weight": (16, 4),
        "o weight": (8, 8),
        "input norm weight": (8,),
        "post norm weight": (8,),
    }
    if moe:
        shapes.update(
            {
                "q a weight": (4, 8),
                "q a norm weight": (4,),
                "q b weight": (8, 4),
                "router weight": (4, 8),
                "router expert bias": (4,),
            }
        )
        prefixes = ["shared expert ", *(f"expert{i} " for i in range(4))]
    else:
        shapes["q weight"] = (8, 8)
        prefixes = [""]
    for prefix in prefixes:
        shapes[f"{prefix}gate weight"] = (6, 8)
        shapes[f"{prefix}up weight"] = (6, 8)
        shapes[f"{prefix}down weight"] = (8, 6)
    if indexed:
        shapes.update(
            {
                "indexer wq_b weight": (8, 4),
                "indexer wk weight": (4, 8),
                "indexer k_norm weight": (4,),
                "indexer k_norm bias": (4,),
                "indexer weights_proj weight": (2, 8),
            }
        )
    if mtp:
        shapes.update(
            {
                "mtp enorm weight": (8,),
                "mtp hnorm weight": (8,),
                "mtp eh weight": (8, 16),
                "mtp shared head norm weight": (8,),
            }
        )
    return weights(shapes)


def mla_shard(moe, mtp, grouped, indexed):
    indexer = None
    if indexed:
        indexer = Layer(
            linear_wq_b=linear(8, 4),
            linear_wk=linear(4, 8),
            k_norm=norm(4),
            linear_weights_proj=linear(2, 8),
        )
    attn = Layer(
        linear_q_down_proj=linear(4, 8),
        linear_q_up_proj=linear(4, 4),
        linear_q_proj=linear(4, 8),
        linear_kv_down_proj=linear(6, 8),
        linear_kv_up_proj=linear(8, 4),
        linear_proj=linear(8, 4),
        core_attention=Layer(indexer=indexer),
    )
    mlp = dense_shard()
    if moe:
        experts = Layer(local_experts=[dense_shard(), dense_shard()])
        if grouped:
            experts = Layer(
                linear_fc1=Layer(weight0=torch.zeros(6, 8), weight1=torch.zeros(6, 8)),
                linear_fc2=Layer(weight0=torch.zeros(8, 3), weight1=torch.zeros(8, 3)),
            )
        mlp = Layer(
            router=Layer(weight=torch.zeros(4, 8), expert_bias=torch.zeros(4)),
            shared_experts=dense_shard(),
            experts=experts,
        )
    layer = Layer(self_attention=attn, mlp=mlp, input_layernorm=norm(), pre_mlp_layernorm=norm())
    if mtp:
        prediction = Layer(
            transformer_layer=layer,
            enorm=norm(),
            hnorm=norm(),
            eh_proj=linear(4, 16),
            final_layernorm=norm(),
        )
        return Layer(mtp=Layer(layers=[prediction]))
    return decoder(layer)


def mla_hf_layer(family, moe):
    attn = Layer(
        q_a_proj=linear(4, 8),
        q_b_proj=linear(8, 4),
        q_a_layernorm=norm(4),
        q_proj=linear(8, 8),
        kv_a_proj_with_mqa=linear(6, 8),
        kv_a_layernorm=norm(4),
        kv_b_proj=linear(16, 4),
        o_proj=linear(8, 8),
        indexer=Layer(
            wq_b=linear(8, 4), wk=linear(4, 8), k_norm=norm(4), weights_proj=linear(2, 8)
        ),
    )
    mlp = hf_dense()
    if moe:
        experts = [hf_dense() for _ in range(4)]
        if family == "glm5":
            experts = Layer(
                intermediate_dim=6,
                gate_up_proj=torch.zeros(4, 12, 8),
                down_proj=torch.zeros(4, 8, 6),
            )
        mlp = Layer(
            gate=Layer(weight=torch.zeros(4, 8), e_score_correction_bias=torch.zeros(4)),
            shared_experts=hf_dense(),
            experts=experts,
        )
    return Layer(
        self_attn=attn,
        mlp=mlp,
        input_layernorm=norm(),
        post_attention_layernorm=norm(),
        enorm=norm(),
        hnorm=norm(),
        eh_proj=linear(8, 16),
        shared_head=Layer(norm=norm()),
    )


@pytest.mark.parametrize("family", ["deepseek_v3", "glm5"])
@pytest.mark.parametrize(
    "layer_id,grouped", [(0, False), (1, False), (1, True), (2, False), (2, True)]
)
def test_latent_attention_and_expert_layout(plugin, args, family, layer_id, grouped):
    # One dense layer, one MoE layer, and an appended multi-token predictor.
    ckpt = plugin(family)
    args.num_layers = 2
    args.moe_layer_freq = [0, 1]
    args.indexer_types = ["shared", "full"]
    args.total_layer_num = layer_id
    args.expert_model_parallel_size = 2
    args.moe_grouped_gemm = grouped
    moe = layer_id > 0
    args.q_lora_rank = 4 if moe else None
    mtp = layer_id == args.num_layers
    indexed = family == "glm5" and moe
    original = mla_weights(moe, mtp, indexed)
    shards = [mla_shard(moe, mtp, grouped, indexed) for _ in range(4)]
    message = original.copy()
    gathered = {}
    if mtp:
        ckpt.set_mtp_ckpt(message, shards, args, 0, args)
        ckpt.get_mtp_ckpt(gathered, shards, 0, args)
        layer = shards[3].mtp.layers[0].transformer_layer
        torch.testing.assert_close(
            shards[3].mtp.layers[0].eh_proj.weight, original["mtp eh weight"][4:]
        )
    else:
        ckpt.set_attn_ckpt(message, shards, 0, args, args)
        ckpt.set_mlp_ckpt(message, shards, 0, args, args)
        ckpt.get_attn_ckpt(gathered, shards, 0, args)
        ckpt.get_mlp_ckpt(gathered, shards, 0, args)
        layer = shards[3].decoder.layers[0]
    assert not message
    torch.testing.assert_close(gathered, original)
    torch.testing.assert_close(
        layer.self_attention.linear_kv_up_proj.weight, original["kv b weight"][8:]
    )
    if moe:
        experts = layer.mlp.experts
        fc1 = experts.linear_fc1.weight0 if grouped else experts.local_experts[0].linear_fc1.weight
        torch.testing.assert_close(fc1[:3], original["expert2 gate weight"][3:])
        torch.testing.assert_close(fc1[3:], original["expert2 up weight"][3:])
    else:
        torch.testing.assert_close(
            layer.mlp.linear_fc1.layer_norm_weight, original["post norm weight"]
        )
    target = mla_hf_layer(family, moe)
    hf = hf_model(target, layer_id)
    restored = {}
    if mtp:
        ckpt.set_hf_mtp_ckpt(gathered, hf, 0, args, args)
        ckpt.get_hf_mtp_ckpt(restored, hf, 0, args)
    else:
        ckpt.set_hf_attn_ckpt(gathered, hf, layer_id, args, args)
        ckpt.set_hf_mlp_ckpt(gathered, hf, layer_id, args, args)
        ckpt.get_hf_attn_ckpt(restored, hf, layer_id, args)
        ckpt.get_hf_mlp_ckpt(restored, hf, layer_id, args)
    assert not gathered
    if indexed:
        torch.testing.assert_close(
            target.mlp.experts.gate_up_proj[2, 6:], original["expert2 up weight"]
        )
        torch.testing.assert_close(
            target.self_attn.indexer.k_norm.bias, original["indexer k_norm bias"]
        )
    torch.testing.assert_close(restored, original)
