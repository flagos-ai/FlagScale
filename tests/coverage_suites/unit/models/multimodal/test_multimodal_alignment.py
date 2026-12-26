# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Check image alignment at the language decoder input using small trainable projections."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from megatron.training import global_vars

from flagscale.models.megatron.llava_onevision.llava_onevision_model import LLaVAOneVisionModel
from flagscale.models.megatron.qwen3_vl.model import Qwen3VLModel
from flagscale.models.megatron.qwen3_vl.transformer_config import Qwen3VLTransformerConfig


class PatchTable(nn.Module):
    def forward(self, images):
        return images.flatten(2).transpose(1, 2)


class TileEncoder(nn.Module):
    encode_images = LLaVAOneVisionModel.encode_images
    get_2dPool = LLaVAOneVisionModel.get_2dPool
    add_token_per_grid = LLaVAOneVisionModel.add_token_per_grid
    add_token_per_frame = LLaVAOneVisionModel.add_token_per_frame

    def __init__(self):
        super().__init__()
        self.vision_model = PatchTable()
        self.vision_projection = nn.Linear(2, 2, bias=False)
        nn.init.eye_(self.vision_projection.weight)
        self.embed_tokens = nn.Embedding.from_pretrained(torch.eye(2), freeze=False)
        self.image_newline = nn.Parameter(torch.tensor([-1.0, -1.0]))
        self.args = SimpleNamespace(
            mm_patch_merge_type="flat",
            image_aspect_ratio="square",
            mm_newline_position="grid",
            max_position_embeddings=8,
            use_pos_skipping=False,
            img_h=2,
            patch_dim=1,
            mm_spatial_pool_mode="average",
            add_faster_video=False,
        )


@pytest.fixture
def encoder():
    with torch.random.fork_rng(devices=[]):
        return TileEncoder()


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("limit", [5, 8])
def test_insert_patches_before_truncation_and_pad_mixed_batch(monkeypatch, encoder, side, limit):
    monkeypatch.setattr(global_vars, "_GLOBAL_TOKENIZER", SimpleNamespace(padding_side=side))
    encoder.args.max_position_embeddings = limit
    ids = torch.tensor([[0, -200, 1], [0, 1, 0]])
    pixels = torch.arange(16.0).reshape(2, 2, 2, 2).requires_grad_()
    embeds, pos, valid, labels, loss = LLaVAOneVisionModel.prepare_inputs_labels_for_multimodal(
        encoder,
        ids,
        torch.arange(3).expand(2, -1),
        torch.tensor([[1, 1, 1], [1, 1, 0]]),
        ids.clone(),
        list(pixels.unbind()),
        modalities=["image", "text"],
    )
    expected = torch.tensor(
        [[1.0, 0.0], [0.0, 4.0], [1.0, 5.0], [2.0, 6.0], [3.0, 7.0], [0.0, 1.0]]
    )[:limit]
    torch.testing.assert_close(embeds[0], expected)
    assert labels[0].tolist() == [0, -100, -100, -100, -100, 1][:limit]
    assert pos[0].tolist() == list(range(len(expected)))
    assert valid[1].nonzero().flatten().tolist() == (
        [len(expected) - 2, len(expected) - 1] if side == "left" else [0, 1]
    )
    torch.testing.assert_close(embeds[1, valid[1].bool()], torch.eye(2))
    torch.testing.assert_close(loss.bool(), labels != -100)
    embeds.sum().backward()
    assert pixels.grad[0].eq(1).all() and pixels.grad[1].eq(0).all()
    torch.testing.assert_close(
        encoder.vision_projection.weight.grad, torch.tensor([[6.0, 22.0], [6.0, 22.0]])
    )


@pytest.mark.parametrize("mode,first", [("average", 1.5), ("max", 3.0), ("bilinear", 1.5)])
def test_video_pooling_keeps_frame_order_and_separators(encoder, mode, first):
    encoder.args.mm_spatial_pool_mode = mode
    values = torch.arange(8.0).view(2, 4, 1).expand(-1, -1, 2)
    pooled = encoder.get_2dPool(values)
    assert pooled[:, 0, 0].tolist() == [first, first + 4]
    assert encoder.add_token_per_grid(pooled)[:, 0].tolist() == [first, -1, first + 4, -1]
    assert encoder.add_token_per_frame(pooled)[:, :, 0].tolist() == [[first, -1], [first + 4, -1]]


def test_qwen3_timestamped_frames_do_not_share_coordinates_or_mutate_video_grid():
    cfg = Qwen3VLTransformerConfig(num_layers=1, hidden_size=16, num_attention_heads=2)
    model = SimpleNamespace(config=cfg)
    s, i, v = cfg.vision_start_token_id, cfg.image_token_id, cfg.video_token_id
    ids = torch.tensor([[s, i, i, i, i, 7, s, v, 8, s, v, 9]])
    grid = torch.tensor([[2, 2, 2]])
    pos, delta = Qwen3VLModel.get_rope_index(model, ids, torch.tensor([[1, 4, 4]]), grid)
    torch.testing.assert_close(
        pos[:, 0, 1:5], torch.tensor([[1, 1, 1, 1], [1, 1, 2, 2], [1, 2, 1, 2]])
    )
    torch.testing.assert_close(pos[:, 0, 5:], torch.arange(3, 10).expand(3, -1))
    assert delta.item() == -2 and grid.tolist() == [[2, 2, 2]]
    text = torch.tensor([[0, 4, 5]])
    for mask in (None, text.ne(0)):
        pos, delta = Qwen3VLModel.get_rope_index(model, text, attention_mask=mask)
        offset = int(mask is not None)
        assert delta.item() == -offset
        torch.testing.assert_close(pos[:, 0, offset:], torch.arange(3 - offset).expand(3, -1))
