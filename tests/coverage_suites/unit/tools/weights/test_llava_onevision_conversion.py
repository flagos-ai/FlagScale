# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Check LLaVA-OneVision conversion using real safetensors and rank checkpoint files."""

import json
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file

from tools.checkpoint.llava_onevision import combine, convert_mlp

ROOT = Path(combine.__file__).parent
VISION = "model.vision_tower.vision_tower.vision_model"
LANG_LAYER = "model.layers.2"
VISION_LAYER = f"{VISION}.encoder.layers.3"
ITERATION = "iter_0000001"


def converter(script):
    # Several CLI filenames contain dots. Load each in isolation and direct
    # their hardcoded CUDA safetensor reads to CPU, keeping real file I/O.
    spec = spec_from_file_location("onevision_converter", ROOT / f"{script}.py")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    module.load_file = lambda path, device: load_file(path, device="cpu")
    return module.convert


def small_checkpoint(args):
    # Retain the real projection row counts used by each script's permutations.
    # Two input columns are enough to distinguish row and column partitioning.
    weights = {}

    def add(name, *shape):
        size = torch.Size(shape).numel()
        weights[name] = (
            torch.arange(1, size + 1, dtype=torch.float32).reshape(shape) + len(weights) * 100000
        )

    add("model.embed_tokens.weight", 8, 2)
    if args.num_query_groups == 4:
        add("lm_head.weight", 8, 2)
    add("model.norm.weight", 2)
    add("model.image_newline", 2)
    for base, query_rows, kv_rows in [
        (LANG_LAYER, args.hidden_size, args.num_query_groups * args.kv_channels),
        (VISION_LAYER, 1152, 1152),
    ]:
        for name, rows in [("q", query_rows), ("k", kv_rows), ("v", kv_rows)]:
            add(f"{base}.self_attn.{name}_proj.weight", rows, 2)
            add(f"{base}.self_attn.{name}_proj.bias", rows)
    add(f"{LANG_LAYER}.self_attn.o_proj.weight", 2, 4)
    add(f"{LANG_LAYER}.input_layernorm.weight", 2)
    add(f"{LANG_LAYER}.post_attention_layernorm.weight", 2)
    for name in ("gate", "up"):
        add(f"{LANG_LAYER}.mlp.{name}_proj.weight", args.ffn_hidden_size, 2)
    add(f"{LANG_LAYER}.mlp.down_proj.weight", 2, 4)
    add(f"{VISION}.embeddings.position_embedding.weight", 4, 2)
    add(f"{VISION}.embeddings.patch_embedding.weight", 2, 2)
    add(f"{VISION}.embeddings.patch_embedding.bias", 2)
    add(f"{VISION}.post_layernorm.weight", 2)
    add(f"{VISION}.post_layernorm.bias", 2)
    for norm in ("layer_norm1", "layer_norm2"):
        add(f"{VISION_LAYER}.{norm}.weight", 2)
        add(f"{VISION_LAYER}.{norm}.bias", 2)
    for name, rows, columns in [
        (f"{VISION_LAYER}.self_attn.out_proj", 2, 4),
        (f"{VISION_LAYER}.mlp.fc1", 4, 2),
        (f"{VISION_LAYER}.mlp.fc2", 2, 4),
        ("model.mm_projector.0", 4, 2),
        ("model.mm_projector.2", 2, 4),
    ]:
        add(f"{name}.weight", rows, columns)
        add(f"{name}.bias", rows)
    return weights


def write_hf(directory, weights, size, *, split_qkv=False):
    directory.mkdir()
    if size == "1.5b":
        save_file(weights, directory / "model.safetensors")
        return
    # The input can spread a QKV group across shards. The export template
    # keeps each group together so that it can be updated in place.
    index = {
        key: "layers.safetensors"
        if ".layers." in key and not (split_qkv and ".k_proj." in key)
        else "other.safetensors"
        for key in weights
    }
    for filename in set(index.values()):
        save_file({k: v for k, v in weights.items() if index[k] == filename}, directory / filename)
    (directory / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))


def convert_components(root, weights, size, use_te):
    text = {
        k: v
        for k, v in weights.items()
        if not k.startswith((VISION, "model.mm_projector", "model.image_newline"))
    }
    vision = {
        k.removeprefix("model.vision_tower.vision_tower."): v
        for k, v in weights.items()
        if k.startswith(VISION)
    }
    projector = {k: v for k, v in weights.items() if k.startswith("model.mm_projector")}
    write_hf(root / "text", text, size)
    save_file(vision, root / "vision.safetensors")
    torch.save(projector, root / "projector.pt")
    converter(f"convert_qwen2.5_{size}")(root / "text", root / "llm", 2, use_te)
    converter("convert_siglip")(root / "vision.safetensors", root / "vision", 2, use_te)
    convert_mlp.convert(root / "projector.pt", root / "mlp", 2)
    combine.combine(
        root / "vision" / ITERATION,
        root / "llm" / ITERATION,
        root / "combined",
        root / "mlp" / ITERATION,
    )


def assert_rank_layout(model, weights, args, rank, use_te):
    prefix = "language_model.decoder.layers.2"
    groups = args.num_query_groups
    # Each rank holds complete groups of Q heads followed by their shared K/V.
    packed = []
    for group in range(rank * groups // 2, (rank + 1) * groups // 2):
        for projection in ("q", "k", "v"):
            tensor = weights[f"{LANG_LAYER}.self_attn.{projection}_proj.weight"]
            packed.append(tensor.chunk(groups)[group])
    torch.testing.assert_close(
        model[f"{prefix}.self_attention.linear_qkv.weight"], torch.cat(packed)
    )
    gate_up = [
        weights[f"{LANG_LAYER}.mlp.{name}_proj.weight"].chunk(2)[rank] for name in ("gate", "up")
    ]
    torch.testing.assert_close(model[f"{prefix}.mlp.linear_fc1.weight"], torch.cat(gate_up))
    torch.testing.assert_close(
        model["vision_projection.encoder.linear_fc2.weight"],
        weights["model.mm_projector.2.weight"].chunk(2, dim=1)[rank],
    )
    extra = f"{prefix}.self_attention.linear_qkv._extra_state"
    assert (extra in model) == use_te
    if use_te:
        assert model[extra] is None


@pytest.mark.parametrize(
    ("size", "heads", "groups", "ffn"), [("1.5b", 12, 2, 8960), ("7b", 28, 4, 18944)]
)
@pytest.mark.parametrize("use_te", [False, True])
def test_onevision_rank_files_and_hf_reconstruction(
    tmp_path, monkeypatch, size, heads, groups, ffn, use_te
):
    args = SimpleNamespace(
        hidden_size=heads * 128,
        num_attention_heads=heads,
        num_query_groups=groups,
        kv_channels=128,
        ffn_hidden_size=ffn,
    )
    weights = small_checkpoint(args)
    source, output, template = tmp_path / "source", tmp_path / "fs", tmp_path / "template"
    write_hf(source, weights, size, split_qkv=True)
    converter(f"convert_to_fs_qwen2.5_{size}")(source, output, 2, use_te)
    convert_components(tmp_path, weights, size, use_te)
    assert (output / "latest_checkpointed_iteration.txt").read_text() == "1"
    for rank in range(2):
        relative = Path(ITERATION) / f"mp_rank_{rank:02d}" / "model_optim_rng.pt"
        saved = torch.load(output / relative, weights_only=True)
        combined = torch.load(tmp_path / "combined" / relative, weights_only=True)
        # Image newline is a multimodal parameter absent from all three components.
        assert "image_newline" not in combined["model"]
        combined["model"]["image_newline"] = weights["model.image_newline"]
        torch.testing.assert_close(saved, combined, rtol=0, atol=0)
        assert_rank_layout(saved["model"], weights, args, rank, use_te)
        # The reverse converter reads the model dimensions from a training checkpoint.
        torch.save({**saved, "args": args}, output / relative)

    write_hf(template, {k: torch.zeros_like(v) for k, v in weights.items()}, size)
    restore = converter(f"convert_to_hf_qwen2.5_{size}")
    with monkeypatch.context() as patch:
        if size == "1.5b":
            # The 1.5B export explicitly maps torch checkpoints to cuda:0.
            read = torch.load

            def cpu_load(path, *, map_location, weights_only):
                return read(path, map_location="cpu", weights_only=weights_only)

            patch.setattr(torch, "load", cpu_load)
        restore(output / ITERATION, str(template), use_te, tensor_parallel_size=2)
    if size == "1.5b":
        restored = load_file(template / "model_new.safetensors")
    else:
        index = json.loads((template / "model.safetensors.index.json").read_text())["weight_map"]
        restored = {}
        for filename in set(index.values()):
            shard = load_file(template / filename)
            assert set(shard) == {key for key, owner in index.items() if owner == filename}
            restored.update(shard)
    torch.testing.assert_close(restored, weights, rtol=0, atol=0)
