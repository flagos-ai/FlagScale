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


def write_training_config(tmp_path, experts, gated):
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
    return path


@pytest.mark.parametrize("experts,gated", [(False, True), (False, False), (True, True)])
def test_hybrid_layers_survive_parallel_conversion(converters, tmp_path, experts, gated):
    path = write_training_config(tmp_path, experts, gated)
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


@pytest.mark.parametrize("linear", [False, True])
def test_vision_qkv_layout_and_patch_projection(converters, linear):
    from types import SimpleNamespace

    from qwen35.vision import convert_vision_hf2meg, convert_vision_meg2hf

    cfg = SimpleNamespace(
        vision_hidden_size=4,
        vision_num_attention_heads=2,
        vision_num_layers=1,
        use_linear_proj=linear,
        temporal_patch_size=2,
        patch_size=2,
    )
    original = {"model.visual.pos_embed.weight": torch.arange(32).reshape(8, 4)}
    for index, (name, shape) in enumerate(
        {
            "patch_embed.proj": (4, 3, 2, 2, 2),
            "blocks.0.norm1": (4,),
            "blocks.0.norm2": (4,),
            "blocks.0.attn.qkv": (12, 4),
            "blocks.0.attn.proj": (4, 4),
            "blocks.0.mlp.linear_fc1": (8, 4),
            "blocks.0.mlp.linear_fc2": (4, 8),
            "merger.norm": (4,),
            "merger.linear_fc1": (8, 4),
            "merger.linear_fc2": (4, 8),
        }.items()
    ):
        original[f"model.visual.{name}.weight"] = (
            torch.arange(math.prod(shape)).view(shape) + 1000 * index
        )
        original[f"model.visual.{name}.bias"] = torch.arange(shape[0]) + 1000 * index

    meg, restored = {}, {}
    convert_vision_hf2meg(original, meg, cfg)
    assert meg["vision_model.patch_embed.proj.weight"].shape == (
        (4, 24) if linear else (4, 3, 2, 2, 2)
    )
    # Q0, K0, V0, Q1, K1, V1. Check the intermediate layout independently.
    for kind in ("weight", "bias"):
        src = original[f"model.visual.blocks.0.attn.qkv.{kind}"]
        expected = src[[0, 1, 4, 5, 8, 9, 2, 3, 6, 7, 10, 11]]
        actual = meg[f"vision_model.decoder.layers.0.self_attention.linear_qkv.{kind}"]
        torch.testing.assert_close(actual, expected)
    convert_vision_meg2hf(meg, restored, cfg)
    torch.testing.assert_close(restored, original, rtol=0, atol=0)


@pytest.mark.parametrize("expert", [False, True])
def test_reference_validation_rejects_lost_shards_and_corrupted_tensors(
    converters, tmp_path, expert
):
    from types import SimpleNamespace

    from qwen35.validation import validate_hf2meg_against_ref, validate_meg2hf_against_ref

    cfg = SimpleNamespace(pp=1, ep=2 if expert else 1, untie=True, num_layers=1)
    expected = {"layer.weight": torch.arange(4, dtype=torch.float32)}
    save_file(expected, tmp_path / "model.safetensors")
    shards = {}
    for rank in range(2):
        name = f"mp_rank_00_{rank:03d}" if expert else f"mp_rank_{rank:02d}"
        folder = tmp_path / "iter_0000001" / "release" / name
        folder.mkdir(parents=True)
        shards[(0, 0, rank) if expert else (0, rank)] = expected
        torch.save({"model": expected}, folder / "model_optim_rng.pt")
    assert validate_hf2meg_against_ref(shards, cfg, tmp_path)
    assert validate_meg2hf_against_ref(expected, cfg, tmp_path)
    first, last = shards
    assert not validate_hf2meg_against_ref({first: expected}, cfg, tmp_path)
    for broken in (
        {"other": torch.ones(4)},
        {"layer.weight": torch.zeros(3)},
        {"layer.weight": torch.ones(4)},
    ):
        assert not validate_hf2meg_against_ref({first: expected, last: broken}, cfg, tmp_path)
        assert not validate_meg2hf_against_ref(broken, cfg, tmp_path)


@pytest.mark.parametrize(
    "rank_layout",
    [
        (None, None, [2, 2, 3, 3]),
        (1, None, [1, 3, 3, 3]),
        (None, 1, [3, 3, 3, 1]),
        (1, 2, [1, 3, 4, 2]),
        (4, 6, [4, 6]),
    ],
)
def test_pipeline_layer_assignment_respects_boundaries(converters, tmp_path, rank_layout):
    first, last, expected = rank_layout
    path = write_training_config(tmp_path, False, True)
    config = yaml.safe_load(path.read_text())
    config["system"].update(
        pipeline_model_parallel_size=len(expected),
        decoder_first_pipeline_num_layers=first,
        decoder_last_pipeline_num_layers=last,
    )
    config["model"]["num_layers"] = sum(expected)
    path.write_text(yaml.safe_dump(config))
    assert converters.Config(path).pp_layer_counts == expected


def test_explicit_dense_config_takes_priority_over_expert_weights(converters, tmp_path):
    from qwen35.config import detect_model_type

    config = tmp_path / "train.yaml"
    release = tmp_path / "release"
    release.mkdir()
    origin = {"hf_dir": tmp_path, "meg_dir": tmp_path, "yaml_path": config}
    assert detect_model_type(**origin) == "dense"
    torch.save({"model": {"mlp.router.weight": torch.ones(1)}}, release / "rank.pt")
    assert detect_model_type(**origin) == "moe"
    (release / "rank.pt").unlink()
    (tmp_path / "config.json").write_text('{"text_config": {"num_experts": 4}}')
    assert detect_model_type(**origin) == "moe"
    config.write_text("model:\n  num_experts: 0\n")
    assert detect_model_type(**origin) == "dense"


@pytest.mark.parametrize("direction", ["hf2meg", "meg2hf"])
def test_cli_validation_only_cleans_temporary_conversion(
    converters, tmp_path, monkeypatch, direction
):
    import runpy
    import tempfile

    config = write_training_config(tmp_path, False, True)
    source = tmp_path / "input"
    source.mkdir()
    save_file(synthetic_weights(False, True), source / "model.safetensors")
    reference = tmp_path / "reference"
    assert converters.DenseConverter(converters.Config(config)).run_hf2meg(source, reference)
    script = Path(converters.__file__).resolve().parent.parent / "convert_qwen35.py"
    inputs = (
        ["--hf-path", str(source), "--ref-path", str(reference)]
        if direction == "hf2meg"
        else ["--meg-path", str(reference), "--ref-path", str(source)]
    )
    monkeypatch.setattr(
        sys, "argv", [str(script), "--direction", direction, "--yaml", str(config), *inputs]
    )
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    with pytest.raises(SystemExit) as result:
        runpy.run_path(str(script), run_name="__main__")
    assert result.value.code == 0
    assert not list(tmp_path.glob("qwen35_*"))
    assert (source / "model.safetensors").is_file()
    assert (reference / "release").is_dir()


def test_vision_tensor_parallel_axes_and_disabled_branches(converters):
    from types import SimpleNamespace

    cfg = SimpleNamespace(
        tp=2,
        enable_vision=True,
        vision_hidden_size=4,
        vision_num_attention_heads=2,
        mtp_num_layers=0,
    )
    adapter = converters.DenseConverter(cfg)
    # Verify each rank independently. Mirrored mistakes in split and merge can round-trip.
    layout = {
        "patch_embed.proj.weight": ((4, 3, 2, 2), None),
        "final_layernorm.weight": ((4,), None),
        "decoder.layers.0.layer_norm.weight": ((4,), None),
        "decoder.layers.0.self_attention.linear_qkv.weight": ((12, 4), 0),
        "decoder.layers.0.self_attention.linear_qkv.bias": ((12,), 0),
        "decoder.layers.0.self_attention.linear_proj.weight": ((4, 4), 1),
        "decoder.layers.0.self_attention.linear_proj.bias": ((4,), None),
        "decoder.layers.0.mlp.linear_fc1.weight": ((8, 4), 0),
        "decoder.layers.0.mlp.linear_fc1.bias": ((8,), 0),
        "decoder.layers.0.mlp.linear_fc2.weight": ((4, 8), 1),
        "projection.encoder.linear_fc1.weight": ((8, 4), 0),
        "projection.encoder.norm.weight": ((4,), None),
    }
    state = {
        "vision_model." + name: torch.arange(math.prod(shape)).reshape(shape)
        for name, (shape, _) in layout.items()
    }
    disabled = {"mtp.layers.0.weight": torch.ones(4), "metadata": "example"}
    shards = adapter._split_tp({**state, **disabled})
    for rank, shard in enumerate(shards):
        assert shard["metadata"] == "example" and "mtp.layers.0.weight" not in shard
        for name, (_, axis) in layout.items():
            key = "vision_model." + name
            value = state[key]
            expected = value if axis is None else value.chunk(2, dim=axis)[rank]
            assert torch.equal(shard[key], expected), key
    torch.testing.assert_close(adapter._merge_tp(shards), state)
    cfg.enable_vision = False
    assert adapter._split_tp(state) == [{}, {}]
    assert adapter._merge_tp([{**shard, **disabled} for shard in shards]) == {}


@pytest.mark.parametrize("vocab", [6, 8, 10])
def test_embedding_adjustment_uses_reference_rows_per_rank(converters, tmp_path, vocab):
    from types import SimpleNamespace

    adapter = converters.DenseConverter(SimpleNamespace(tp=2), adjust_embedding=True)
    key = "language_model.embedding.word_embeddings.weight"
    weights = torch.arange(vocab * 4, dtype=torch.float16).view(vocab, 4)
    folder = tmp_path / "release" / "mp_rank_00"
    folder.mkdir(parents=True)
    assert adapter._adjust_embedding({key: weights}, tmp_path)[key] is weights
    torch.save({"model": {key: torch.ones(4, 4)}}, folder / "model_optim_rng.pt")
    actual = adapter._adjust_embedding({key: weights}, tmp_path)[key]
    expected = torch.zeros(8, 4, dtype=weights.dtype)
    expected[:vocab] = weights[:8]
    torch.testing.assert_close(actual, expected)
