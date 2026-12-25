# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Check model metadata which changes tensor layout or initialization at export."""

import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from tools.checkpoint import utils


@pytest.fixture
def config():
    return dict(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=24,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
        hidden_act="silu",
        max_position_embeddings=128,
        initializer_range=0.02,
        attention_dropout=0.1,
        rms_norm_eps=1e-5,
        rope_theta=10000.0,
        rope_scaling=None,
        tie_word_embeddings=False,
        torch_dtype="bfloat16",
        attention_bias=False,
    )


def load_args(tmp_path, family, config):
    (tmp_path / "config.json").write_text(json.dumps(dict(config, model_type=family)))
    args = SimpleNamespace(load=tmp_path, save=tmp_path / "export", params_dtype=torch.bfloat16)
    adapter = importlib.import_module(f"tools.checkpoint.{family}.args")
    adapter.load_args_hf2mg(args)
    assert (args.num_layers, args.num_query_groups, args.ffn_hidden_size) == (3, 2, 24)
    assert args.bf16 and not args.fp16
    assert args.swiglu and args.untie_embeddings_and_output_weights
    assert args.rotary_base == 10000
    args.encoder_num_layers = args.num_layers
    return adapter, args


def export(adapter, args, config):
    adapter.save_args_mg2hf(args)
    saved = json.loads((args.save / "config.json").read_text())
    for key in (
        "vocab_size",
        "num_hidden_layers",
        "num_key_value_heads",
        "hidden_size",
        "intermediate_size",
    ):
        assert saved[key] == config[key]
    return saved


@pytest.mark.parametrize(
    "family", ["aquila", "llama", "mistral", "qwen3", "qwen3_engram", "mixtral"]
)
def test_decoder_config_round_trip(tmp_path, family, config):
    if family == "mixtral":
        config.update(num_experts_per_tok=2, num_local_experts=4, router_aux_loss_coef=0.02)
    if family == "qwen3_engram":
        config.update(
            engram_vocab_size=[160, 160],
            max_ngram_size=3,
            emb_size_enngram=8,
            num_engram_heads=2,
            engram_layer_ids=[1],
            pad_id=0,
            seed=7,
            kernel_size=3,
            hc_mult=1,
        )
    adapter, args = load_args(tmp_path, family, config)
    assert args.padded_vocab_size == 32
    if family == "aquila":
        # Aquila's export depends on a separate llama_model package.
        assert args.rotary_seq_len_interpolation_factor is None
        return
    if family == "llama":
        vars(args).update(
            bias_dropout_fusion=False,
            end_weight_decay=0.1,
            lr=0.001,
            lr_decay_style="cosine",
            masked_softmax_fusion=True,
            min_lr=0.0001,
            norm_init_weight=1.0,
            perform_initialization=True,
            reset_attention_mask=False,
            reset_position_ids=False,
            seed=7,
            split="98,1,1",
            start_weight_decay=0.1,
            use_flash_attn=False,
            weight_decay_incr_style="constant",
        )
    saved = export(adapter, args, config)
    if family.startswith("qwen3"):
        assert args.qk_layernorm and saved["head_dim"] == 4
        assert saved["auto_map"]["AutoModelForCausalLM"].endswith(saved["architectures"][0])
    if family == "qwen3_engram":
        assert (args.n_embed_per_ngram, args.n_head_per_ngram) == (8, 2)
        assert saved["engram_layer_ids"] == [1]
    if family == "mixtral":
        assert (args.num_experts, args.moe_router_topk) == (4, 2)
        assert saved["router_aux_loss_coef"] == 0.02


def test_deepseek_config(tmp_path, config, monkeypatch):
    root = Path(__file__).resolve().parents[5]
    monkeypatch.syspath_prepend(str(root / "tools/checkpoint/deepseek_v3"))
    config.update(
        moe_intermediate_size=8,
        n_shared_experts=2,
        n_routed_experts=4,
        routed_scaling_factor=1.5,
        n_group=2,
        topk_group=1,
        num_experts_per_tok=2,
        moe_layer_freq=1,
        first_k_dense_replace=1,
        scoring_func="sigmoid",
        seq_aux=True,
        q_lora_rank=4,
        kv_lora_rank=4,
        qk_nope_head_dim=2,
        qk_rope_head_dim=2,
        v_head_dim=4,
        num_nextn_predict_layers=1,
    )
    adapter, args = load_args(tmp_path, "deepseek_v3", config)
    assert args.moe_layer_freq == [0, 1, 1]
    assert args.moe_shared_expert_intermediate_size == 16
    assert args.moe_router_enable_expert_bias and args.multi_latent_attention
    assert args.moe_router_load_balancing_type == "seq_aux_loss"
    saved = export(adapter, args, config)
    for key in (
        "n_shared_experts",
        "num_nextn_predict_layers",
        "kv_lora_rank",
        "first_k_dense_replace",
    ):
        assert saved[key] == config[key]


def test_rank_mapping_for_interleaved_experts():
    args = SimpleNamespace(
        tensor_model_parallel_size=2, expert_model_parallel_size=2, order="ep-tp-dp"
    )
    assert utils.get_mcore_model_parallel_size(args) == 4
    # For this order physical ranks 0,2 collide on (tp=0, ep=0).
    with pytest.raises(ValueError, match="multiple physical ranks"):
        utils.validate_mcore_parallel_size(args)
    assert utils.get_expert_tensor_parallel_models(list(range(4)), args, 1) == [1, 3]
    args.order = "tp-ep-dp"
    utils.validate_mcore_parallel_size(args)
    assert utils.get_expert_tensor_parallel_models(list(range(4)), args, 1) == [2, 3]
    with pytest.raises(RuntimeError, match="ep rank 1: 1"):
        utils.get_expert_tensor_parallel_models(list(range(3)), args, 1)
    with pytest.raises(RuntimeError, match="model ranks: 1"):
        utils.get_tensor_parallel_models([0], args)
    args.order = "tp-dp"
    with pytest.raises(ValueError, match="does not include ep"):
        utils.validate_mcore_parallel_size(args)


@pytest.mark.parametrize("tp,ep,missing", [(2, 3, "tp"), (3, 2, "ep")])
def test_reject_incompatible_dense_and_expert_mesh(tp, ep, missing):
    args = SimpleNamespace(
        tensor_model_parallel_size=tp, expert_model_parallel_size=ep, expert_tensor_parallel_size=1
    )
    with pytest.raises(ValueError, match=f"not divisible by {missing}"):
        utils.validate_mcore_parallel_size(args)


def test_failed_load_restores_initializers():
    init = torch.nn.init
    before = (init.kaiming_uniform_, init.uniform_, init.normal_, init.xavier_uniform_)
    weight = torch.ones(2, 4)
    with pytest.raises(RuntimeError, match="interrupted"), utils.suspend_nn_inits():
        init.uniform_(weight, 2, 3)
        torch.testing.assert_close(weight, torch.ones_like(weight))
        raise RuntimeError("interrupted")
    assert (init.kaiming_uniform_, init.uniform_, init.normal_, init.xavier_uniform_) == before
