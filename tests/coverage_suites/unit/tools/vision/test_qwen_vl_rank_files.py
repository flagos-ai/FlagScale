# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Verify Qwen VL tensor, pipeline and virtual pipeline checkpoint files."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from tests.coverage_suites.unit.tools.vision.test_vision_shards import (
    converter_fixture as converter_fixture,
)


def tiny_model():
    def decoder_layer():
        return nn.ModuleDict(
            {
                "self_attention": nn.ModuleDict(
                    {
                        "linear_qkv": nn.Linear(8, 16),
                        "linear_proj": nn.Linear(8, 8, bias=False),
                    }
                ),
                "mlp": nn.ModuleDict(
                    {
                        "linear_fc1": nn.Linear(8, 12, bias=False),
                        "linear_fc2": nn.Linear(6, 8, bias=False),
                    }
                ),
                "input_layernorm": nn.LayerNorm(8),
            }
        )

    vision = nn.ModuleDict(
        {
            "patch_embed": nn.Linear(4, 16),
            "decoder": nn.ModuleDict({"linear_qkv": nn.Linear(16, 48)}),
        }
    )
    vision.config = SimpleNamespace(hidden_size=16, ffn_hidden_size=32, num_query_groups=16)
    vision.state_dict_for_save_checkpoint = vision.state_dict
    language = nn.ModuleDict(
        {
            "embedding": nn.ModuleDict({"word_embeddings": nn.Embedding(12, 8)}),
            "decoder": nn.ModuleDict(
                {
                    "layers": nn.ModuleList([decoder_layer() for _ in range(4)]),
                    "final_layernorm": nn.LayerNorm(8),
                }
            ),
            "output_layer": nn.Linear(8, 12, bias=False),
        }
    )
    model = nn.ModuleDict({"vision_model": vision, "language_model": language})
    model.state_dict_for_save_checkpoint = model.state_dict
    return model


def rank_file(root, iteration, release, pipeline=None, tp=None, pp=None, *_):
    assert release
    return Path(root) / f"tp{tp or 0}-pp{pp or 0}" / "model.pt"


@pytest.mark.parametrize(("tp", "pp", "virtual"), [(1, 1, None), (2, 1, None), (2, 2, 1)])
def test_save_and_reassemble_pipeline_files(converter, monkeypatch, tmp_path, tp, pp, virtual):
    args = SimpleNamespace(
        save=tmp_path,
        load=tmp_path,
        target_tensor_model_parallel_size=tp,
        target_pipeline_model_parallel_size=pp,
        target_num_layers_per_virtual_pipeline_stage=virtual,
        target_decoder_first_pipeline_num_layers=None,
        virtual_pipeline_model_parallel_size=None,
        num_layers=4,
        hidden_size=8,
        num_attention_heads=4,
        num_query_groups=2,
        ffn_hidden_size=6,
        kv_channels=2,
    )
    save, load = converter["save_mgmodel"], converter["load_megatron_model"]
    # The CLI consults a global Megatron runtime for rank filenames and model
    # construction. Keep the real shard writer, disk reads and weight loading.
    env = save.__globals__
    monkeypatch.setitem(env, "get_checkpoint_name", rank_file)
    monkeypatch.setitem(
        env,
        "get_checkpoint_tracker_filename",
        lambda root: Path(root) / "latest_checkpointed_iteration.txt",
    )
    monkeypatch.setitem(env, "read_metadata", lambda path: (0, path.read_text() == "release"))
    monkeypatch.setitem(env, "model_provider", tiny_model)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(19)
        original = tiny_model()
        save(original, args)
        restored = load(args)
    torch.testing.assert_close(restored.state_dict(), original.state_dict(), rtol=0, atol=0)
    assert len(list(tmp_path.glob("*/model.pt"))) == tp * pp
    for pipeline in range(pp):
        for rank in range(tp):
            path = rank_file(tmp_path, 0, True, pp > 1, rank, pipeline)
            checkpoint = torch.load(path, map_location="cpu", weights_only=False)
            for stage in range(2 if virtual else 1):
                part = checkpoint[f"model{stage}" if virtual else "model"]
                first = stage == pipeline == 0
                last = stage == (1 if virtual else 0) and pipeline == pp - 1
                assert ("vision_model.patch_embed.weight" in part) == first
                assert ("language_model.embedding.word_embeddings.weight" in part) == first
                assert ("language_model.output_layer.weight" in part) == last
                assert ("language_model.decoder.final_layernorm.weight" in part) == last
                if first:
                    torch.testing.assert_close(
                        part["vision_model.patch_embed.weight"],
                        original.vision_model.patch_embed.weight,
                    )
                layer = original.language_model.decoder.layers[stage * pp + pipeline]
                local = "language_model.decoder.layers.0."
                torch.testing.assert_close(
                    part[local + "self_attention.linear_qkv.weight"],
                    layer.self_attention.linear_qkv.weight.chunk(tp)[rank],
                )
                torch.testing.assert_close(
                    part[local + "self_attention.linear_proj.weight"],
                    layer.self_attention.linear_proj.weight.chunk(tp, 1)[rank],
                )
                gate, up = layer.mlp.linear_fc1.weight.chunk(2)
                torch.testing.assert_close(
                    part[local + "mlp.linear_fc1.weight"],
                    torch.cat([gate.chunk(tp)[rank], up.chunk(tp)[rank]]),
                )
