# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.
"""Numerical checks on the visual front end, before any distributed decoder layers."""

from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from flagscale.models.megatron.qwen2_5_vl.vit_model import (
    PatchEmbed,
    Qwen2_5VisionModel,
    VisionRotaryEmbedding,
)
from flagscale.models.megatron.qwen3_vl.vision_model import (
    Qwen3VisionModel,
    Qwen3VLVisionRotaryEmbedding,
)


@pytest.mark.parametrize("bias", [True, False])
def test_video_patch_projection_and_gradients_match_per_tile_dot_products(bias):
    with torch.random.fork_rng(devices=[]):
        layer = PatchEmbed(
            patch_size=2, temporal_patch_size=2, in_channels=3, embed_dim=5, bias=bias
        )
    tiles = torch.linspace(-1, 1, 72, dtype=torch.float64).reshape(3, 24).requires_grad_()
    output = layer(tiles)
    weight = layer.proj.weight.flatten(1)
    expected = tiles.float() @ weight.T
    if bias:
        expected = expected + layer.proj.bias
    torch.testing.assert_close(output, expected)
    inputs = [tiles, layer.proj.weight]
    actual_grads = torch.autograd.grad(output.square().sum(), inputs)
    ref_grads = torch.autograd.grad(expected.square().sum(), inputs)
    for actual, ref in zip(actual_grads, ref_grads):
        torch.testing.assert_close(actual, ref, rtol=1e-5, atol=1e-6)
    with pytest.raises(AssertionError):
        layer(tiles.view(3, 3, 2, 2, 2))


# Use just the geometry and actual embedding modules consumed by the grid methods. No
# process group or weights for the language model are needed for these transformations.
@pytest.mark.parametrize(
    "tower,rotary",
    [(Qwen2_5VisionModel, VisionRotaryEmbedding), (Qwen3VisionModel, Qwen3VLVisionRotaryEmbedding)],
)
def test_video_frames_and_images_have_separate_attention_and_same_patch_order(tower, rotary):
    grid = torch.tensor([[2, 2, 4], [1, 2, 2]])
    geometry = SimpleNamespace(spatial_merge_size=2, rotary_pos_emb=rotary(dim=2))
    params = tower.build_packed_seq_params(geometry, grid)
    assert params.qkv_format == "thd"
    assert params.cu_seqlens_q.tolist() == params.cu_seqlens_kv.tolist() == [0, 8, 16, 20]
    assert params.max_seqlen_q == params.max_seqlen_kv == 8
    actual = tower.rot_pos_emb(geometry, grid)
    frame = torch.tensor([[0, 0], [0, 1], [1, 0], [1, 1], [0, 2], [0, 3], [1, 2], [1, 3]])
    torch.testing.assert_close(actual, torch.cat([frame, frame, frame[:4]]).to(actual.dtype))


def test_interpolated_grid_preserves_corners_and_accumulates_gradients_across_frames():
    table = torch.nn.Embedding.from_pretrained(torch.eye(4), freeze=False)
    geometry = SimpleNamespace(
        pos_embed=table, num_grid_per_side=2, config=SimpleNamespace(spatial_merge_size=2)
    )
    grid = torch.tensor([[2, 2, 4], [1, 2, 2]])
    actual = Qwen3VisionModel.fast_pos_embed_interpolate(geometry, grid)
    base = table.weight.T.reshape(1, 4, 2, 2)
    dense = F.interpolate(base, size=(2, 4), mode="bilinear", align_corners=True)
    frame = dense.flatten(2)[0].T[[0, 1, 4, 5, 2, 3, 6, 7]]
    expected = torch.cat((frame, frame, table.weight))
    torch.testing.assert_close(actual, expected)
    (actual_grad,) = torch.autograd.grad(actual.sum(), table.weight, retain_graph=True)
    (reference_grad,) = torch.autograd.grad(expected.sum(), table.weight)
    torch.testing.assert_close(actual_grad, reference_grad)


def test_ragged_windows_remove_padding_and_do_not_cross_frames():
    geometry = SimpleNamespace(
        window_size=56, spatial_merge_size=2, spatial_merge_unit=4, patch_size=14
    )
    grid = torch.tensor([[1, 6, 6], [2, 2, 2]])
    indices, offsets = Qwen2_5VisionModel.get_window_index(geometry, grid)
    # A 3x3 merged grid has four 2x2 windows of sizes 4, 2, 2, 1. The two
    # subsequent video frames contribute one merged token each.
    assert indices.tolist() == [0, 1, 3, 4, 2, 5, 6, 7, 8, 9, 10]
    assert offsets == [0, 16, 24, 32, 36, 40, 44]
    params = Qwen2_5VisionModel.build_packed_seq_params(
        geometry, None, torch.tensor(offsets, dtype=torch.int32)
    )
    assert params.max_seqlen_q == params.max_seqlen_kv == 16
    assert params.cu_seqlens_q[-1] == grid.prod(dim=-1).sum()
