# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Qwen3.5 conversion of tiny dense and expert checkpoints, without downloads."""

import math
import sys
from pathlib import Path

import pytest
import torch
import yaml
from safetensors.torch import load_file, save_file


@pytest.fixture
def converters(monkeypatch):
    package = Path(__file__).resolve().parents[5] / "tools/checkpoint/qwen35"
    monkeypatch.syspath_prepend(str(package))
    before = set(sys.modules)
    try:
        # The CLI mutates AttnBackend on import for legacy pickled checkpoints.
        # These fresh, tensor-only files need no patch to the training runtime.
        with monkeypatch.context() as isolated:
            isolated.setitem(sys.modules, "megatron.core.transformer.enums", None)
            from qwen35 import converter

        yield converter
    finally:
        for key in set(sys.modules) - before:
            if key.split(".")[0] == "qwen35":
                del sys.modules[key]


def synthetic_weights(experts, gated):
    weights = {}

    def add(key, *shape):
        n = math.prod(shape)
        weights[key] = torch.arange(n, dtype=torch.float32).view(shape) + 1000 * len(weights)

    add("model.language_model.embed_tokens.weight", 16, 8)
    add("model.language_model.norm.weight", 8)
    add("lm_head.weight", 16, 8)
    for i in range(2):
        layer = f"model.language_model.layers.{i}."
        add(layer + "input_layernorm.weight", 8)
        add(layer + "post_attention_layernorm.weight", 8)
        if i == 0:
            prefix = layer + "linear_attn."
            for proj, rows in [("qkv", 16), ("z", 8), ("b", 4), ("a", 4)]:
                add(prefix + f"in_proj_{proj}.weight", rows, 8)
            add(prefix + "conv1d.weight", 16, 1, 4)
            add(prefix + "norm.weight", 2)
            add(prefix + "A_log", 4)
            add(prefix + "dt_bias", 4)
            add(prefix + "out_proj.weight", 8, 8)
        else:
            prefix = layer + "self_attn."
            for proj, rows in [("q", 16 if gated else 8), ("k", 4), ("v", 4), ("o", 8)]:
                add(prefix + f"{proj}_proj.weight", rows, 8)
            add(prefix + "q_norm.weight", 2)
            add(prefix + "k_norm.weight", 2)
        mlp = layer + "mlp."
        if experts:
            add(mlp + "experts.gate_up_proj", 4, 12, 8)
            add(mlp + "experts.down_proj", 4, 8, 6)
            add(mlp + "gate.weight", 4, 8)
            add(mlp + "shared_expert_gate.weight", 1, 8)
            mlp += "shared_expert."
        add(mlp + "gate_proj.weight", 6, 8)
        add(mlp + "up_proj.weight", 6, 8)
        add(mlp + "down_proj.weight", 8, 6)
    return weights


@pytest.mark.parametrize("experts,gated", [(False, True), (False, False), (True, True)])
def test_hybrid_layers_survive_parallel_conversion(converters, tmp_path, experts, gated):
    path = tmp_path / "train.yaml"
    path.write_text(
        yaml.safe_dump(
            dict(
                system=dict(
                    tensor_model_parallel_size=2,
                    pipeline_model_parallel_size=2,
                    expert_model_parallel_size=2 if experts else 1,
                ),
                model=dict(
                    num_layers=2,
                    hidden_size=8,
                    num_attention_heads=4,
                    num_query_groups=2,
                    kv_channels=2,
                    attention_output_gate=gated,
                    untie_embeddings_and_output_weights=True,
                    ffn_hidden_size=6,
                    linear_attention_freq=2,
                    linear_key_head_dim=2,
                    linear_value_head_dim=2,
                    linear_num_key_heads=2,
                    linear_num_value_heads=4,
                    no_enable_vision=True,
                    num_experts=4 if experts else 0,
                    moe_ffn_hidden_size=6,
                    moe_shared_expert_intermediate_size=6,
                ),
            )
        )
    )
    cfg = converters.Config(path)
    adapter = (converters.MoEConverter if experts else converters.DenseConverter)(cfg)
    original = synthetic_weights(experts, gated)
    source, release, target = (tmp_path / x for x in ("input", "release_ckpt", "output"))
    source.mkdir()
    save_file(original, source / "model.safetensors")
    assert adapter.run_hf2meg(source, release)
    assert (release / "latest_checkpointed_iteration.txt").read_text().strip() == "release"
    assert len(list(release.rglob("model_optim_rng.pt"))) == cfg.pp * cfg.tp * cfg.ep
    assert adapter.run_meg2hf(release, target, ref_dir=source)
    restored = load_file(target / "model.safetensors")
    torch.testing.assert_close(restored, original, rtol=0, atol=0)
    (tmp_path / "unavailable").mkdir()
    with pytest.raises(FileNotFoundError, match="TP=0"):
        adapter.run_meg2hf(tmp_path / "unavailable", target)
