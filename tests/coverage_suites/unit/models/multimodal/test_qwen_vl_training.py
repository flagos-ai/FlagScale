# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Exercise the Qwen2.5-VL training entry point without downloading a checkpoint."""

import argparse
import warnings
from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer, models
from transformers import PreTrainedTokenizerFast

from megatron.core import rerun_state_machine
from megatron.training import global_vars


@pytest.fixture
def vl(monkeypatch):
    pytest.importorskip("megatron.energon")
    # The entry point changes Dynamo's process-wide error policy on import.
    with torch._dynamo.config.patch(suppress_errors=False):
        from flagscale.train.megatron import train_qwen2_5_vl as entry

    parser = entry.add_multimodal_extra_args(argparse.ArgumentParser())
    args = parser.parse_args(["--freeze-ViT", "--enable-variable-seq-lengths"])
    assert args.freeze_ViT and not args.freeze_LM
    assert args.enable_variable_seq_lengths and args.spatial_merge_size == 2
    args.check_for_nan_in_loss_and_grad = False
    args.check_for_spiky_loss = False
    vocab = {"<pad>": 0, "<vision>": 1, "<image>": 2, "<video>": 3, "a": 4, "b": 5}
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel(vocab)), pad_token="<pad>"
    )
    tokenizer.vision_start_token_id = 1
    tokenizer.image_token_id = 2
    tokenizer.video_token_id = 3
    monkeypatch.setattr(global_vars, "_GLOBAL_ARGS", args)
    monkeypatch.setattr(global_vars, "_GLOBAL_TOKENIZER", tokenizer)
    monkeypatch.setattr(rerun_state_machine, "_GLOBAL_RERUN_STATE_MACHINE", None)
    return entry


@pytest.fixture
def text_entries(monkeypatch):
    pytest.importorskip("megatron.energon")
    # Match the entry scripts' sibling imports, then restore sys.path and warning filters.
    root = Path(__file__).resolve().parents[5]
    monkeypatch.syspath_prepend(str(root / "flagscale/train/megatron"))
    with warnings.catch_warnings(), torch._dynamo.config.patch(suppress_errors=False):
        from flagscale.train.megatron import train_gpt, train_qwen35

    parser = train_qwen35.add_qwen35_extra_args(argparse.ArgumentParser())
    args = parser.parse_args(["--no-enable-vision", "--no-use-system-prompt"])
    assert not args.enable_vision and not args.use_system_prompt
    args.check_for_nan_in_loss_and_grad = False
    args.check_for_spiky_loss = False
    monkeypatch.setattr(global_vars, "_GLOBAL_ARGS", args)
    monkeypatch.setattr(rerun_state_machine, "_GLOBAL_RERUN_STATE_MACHINE", None)
    return train_gpt, train_qwen35


def test_text_only_qwen35_agrees_with_gpt_on_masked_loss(text_entries):
    gpt, qwen = text_entries
    ids = torch.tensor([[4, 5, 4, 0], [5, 5, 4, 5]])
    target = torch.tensor([[-100, 4, 5, 0], [-100, -100, 4, 5]])
    _, mask, pos = qwen.get_ltor_masks_and_position_ids(ids, None, None, target, 0, None, -100)
    torch.testing.assert_close(pos, torch.arange(4).expand(3, 2, -1))
    values = torch.arange(8).view_as(ids).float().requires_grad_()
    for module in (gpt, qwen):
        loss, count, report = module.loss_func(mask, values)
        assert loss.item() == 16 and count.item() == 4
        assert report["lm loss"].tolist() == [16, 4]
        (grad,) = torch.autograd.grad(loss / count, values)
        torch.testing.assert_close(grad, (target > 0).float() / 4)


def test_fractional_sft_weights_change_gradient_but_not_token_denominator(text_entries):
    gpt, _ = text_entries
    values = torch.tensor([[1.0, 2.0, 3.0, 4.0]], requires_grad=True)
    weights = torch.tensor([[1.0, 0.25, 0.0, 1.5]])
    loss, count, report = gpt.loss_func(torch.tensor([[0, 1, 1, 1]]), values, loss_scale=weights)
    assert count.item() == 3
    assert report["lm loss"].tolist() == [6.5, 3]
    (loss / count).backward()
    torch.testing.assert_close(values.grad, torch.tensor([[0, 0.25, 0, 1.5]]) / 3)


@pytest.mark.parametrize("seconds,step", [(None, 2), (0.5, 1), (2.0, 4)])
def test_video_time_stride_and_merged_image_grid_continue_into_text(vl, seconds, step):
    ids = torch.tensor([[4, 1, 2, 2, 2, 2, 1, 3, 3, 5]])
    positions, delta = vl.get_rope_index(
        ids,
        torch.tensor([[1, 4, 4]]),
        torch.tensor([[2, 2, 2]]),
        None if seconds is None else torch.tensor([seconds]),
    )
    expected = torch.tensor(
        [
            [0, 1, 2, 2, 2, 2, 4, 5, 5 + step, 6 + step],
            [0, 1, 2, 2, 3, 3, 4, 5, 5, 6 + step],
            [0, 1, 2, 3, 2, 3, 4, 5, 5, 6 + step],
        ]
    )
    torch.testing.assert_close(positions[:, 0], expected)
    assert ids.size(1) + delta.item() == 7 + step


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_padding_and_ignored_prompts_contribute_no_gradient(vl, dtype):
    ids = torch.tensor([[4, 5, 4, 0], [0, 4, 5, 4]])
    targets = torch.tensor([[-100, 4, 5, 0], [0, -100, -100, 4]])
    _, mask, positions = vl.get_ltor_masks_and_position_ids(ids, None, None, targets, 0, None, -100)
    for row in range(2):
        torch.testing.assert_close(positions[:, row, ids[row] != 0], torch.arange(3).expand(3, -1))
    values = torch.arange(1, 9, dtype=dtype).view_as(ids).requires_grad_()
    loss, count, metrics = vl.loss_func(mask, values)
    assert count.item() == 3 and loss.item() == 13
    assert metrics["lm loss"].tolist() == [13, 3]
    assert not metrics["lm loss"].requires_grad
    loss.backward()
    torch.testing.assert_close(values.grad, (targets > 0).to(dtype))


def test_text_batches_cycle_without_dropping_a_short_last_batch(vl):
    rows = [torch.tensor([[4, 5], [5, 4]]), torch.tensor([[5, 5]])]
    loader = vl.EnergonDataloader(rows)
    for batch in (rows[0], rows[1], rows[0]):
        ids = next(loader)
        torch.testing.assert_close(ids, batch)
        pos, delta = vl.get_rope_index(ids)
        torch.testing.assert_close(pos, torch.arange(2).expand(3, len(batch), -1))
        assert not delta.any()
