# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.
"""Check text, image and video positions and mixed-precision rotary attention."""

from types import SimpleNamespace

import pytest
import torch

from megatron.core.packed_seq_params import PackedSeqParams

from flagscale.models.megatron.qwen3_vl import vision_rope_utils
from flagscale.models.megatron.qwen35.rope import apply_rotary_pos_emb_absolute, get_rope_index

START, IMAGE, VIDEO = 248053, 248056, 248057


def _positions(input_ids, **kwargs):
    return get_rope_index(2, IMAGE, VIDEO, START, input_ids, **kwargs)


@pytest.mark.parametrize("mask_format", ["padding", "causal", "packed"])
def test_text_positions_restart_for_each_sample(mask_format):
    ids = torch.tensor([[10, 11, 12, 13], [20, 21, 0, 0]])
    valid = ids.ne(0)
    if mask_format == "packed":
        ends = torch.tensor([0, 4, 6], dtype=torch.int32)
        options = {"packed_seq_params": PackedSeqParams(cu_seqlens_q=ends, cu_seqlens_kv=ends)}
    elif mask_format == "causal":
        options = {"attention_mask": (valid[:, None, :, None] & valid[:, None, None, :]).tril()}
    else:
        options = {"attention_mask": valid}
    pos, delta = _positions(ids, **options)
    expected = torch.tensor([[0, 1, 2, 3], [0, 1, 1, 1]])
    torch.testing.assert_close(pos, expected.expand(3, -1, -1))
    torch.testing.assert_close(delta, torch.tensor([[0], [-2]]))
    full, full_delta = _positions(ids[:1])
    torch.testing.assert_close(full, pos[:, :1])
    torch.testing.assert_close(full_delta, delta[:1])


@pytest.mark.parametrize("padding", [False, True])
def test_mixed_image_and_video_continue_text_after_last_spatial_coordinate(padding):
    # One merged image, two separately marked video frames, then two text tokens.
    ids = torch.tensor(
        [[14, START, IMAGE, IMAGE, IMAGE, IMAGE, START, VIDEO, START, VIDEO, 16, 15]]
    )
    mask = None
    if padding:
        ids = torch.nn.functional.pad(ids, (1, 1))
        mask = ids.ne(0)[:, None, :, None] & ids.ne(0)[:, None, None, :]
    video = torch.tensor([[2, 2, 2]])
    pos, delta = _positions(
        ids,
        image_grid_thw=torch.tensor([[1, 4, 4]]),
        video_grid_thw=video,
        attention_mask=mask,
    )
    expected = torch.tensor(
        [
            [0, 1, 2, 2, 2, 2, 4, 5, 6, 7, 8, 9],  # temporal
            [0, 1, 2, 2, 3, 3, 4, 5, 6, 7, 8, 9],  # height
            [0, 1, 2, 3, 2, 3, 4, 5, 6, 7, 8, 9],  # width
        ]
    )
    torch.testing.assert_close(pos[:, 0, ids[0].ne(0)], expected)
    assert ids.shape[1] + delta.item() == 10  # first available position during decoding
    assert video.tolist() == [[2, 2, 2]]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("packed", [True, False])
def test_absolute_rotary_mixes_only_the_rotated_pairs(dtype, packed):
    # A quarter turn maps (x, y) to (-y, x). The tail outside rotary_percent is untouched.
    x = torch.tensor([[1, 2, 3, 4, 5, 6], [-1, -2, -3, -4, 7, 8]], dtype=dtype)
    angles = torch.tensor([0.0, torch.pi / 2]).view(2, 1, 1, 1).expand(-1, 1, 1, 4)
    cfg = SimpleNamespace(
        apply_rope_fusion=False, apply_rotary_pos_emb_in_fp32=True, rotary_interleaved=False
    )
    boundaries = torch.tensor([0, 1, 2], dtype=torch.int32) if packed else None
    inputs = x[:, None] if packed else x[:, None, None]
    actual = apply_rotary_pos_emb_absolute(inputs, angles, cfg, boundaries)
    expected = torch.tensor([[1, 2, 3, 4, 5, 6], [3, 4, -1, -2, 7, 8]], dtype=dtype)
    torch.testing.assert_close(actual, expected.reshape_as(inputs))


@pytest.mark.parametrize("interleaved", [False, True])
def test_vision_rotation_is_orthogonal_and_differentiable(interleaved):
    x = torch.linspace(-1, 1, 48).reshape(3, 2, 1, 8).requires_grad_()
    angles = torch.tensor([[0.0, 0.0], [0.3, 0.7], [0.9, 1.7]])[:, None, None]
    freqs = angles.repeat_interleave(2, -1) if interleaved else angles.repeat(1, 1, 1, 2)
    y = vision_rope_utils._apply_rotary_pos_emb_bshd(x, freqs, rotary_interleaved=interleaved)
    torch.testing.assert_close(y[..., 4:], x[..., 4:])
    torch.testing.assert_close(y[0], x[0])
    torch.testing.assert_close(y.norm(dim=-1), x.norm(dim=-1))
    assert not torch.allclose(y[1], x[1])
    (grad,) = torch.autograd.grad(y.square().sum(), x)
    torch.testing.assert_close(grad, 2 * x)


def test_context_parallel_frequency_slices_reconstruct_a_packed_sample():
    freqs = torch.arange(8)
    chunk = torch.empty(4, 1, 8)
    shards = [
        vision_rope_utils._get_thd_freqs_on_this_cp_rank(rank, 2, chunk, freqs) for rank in range(2)
    ]
    assert [part.tolist() for part in shards] == [[0, 1, 6, 7], [2, 3, 4, 5]]
    with pytest.raises(ValueError, match="cp_group"):
        vision_rope_utils._apply_rotary_pos_emb_thd(chunk, torch.tensor([0, 4]), freqs)
