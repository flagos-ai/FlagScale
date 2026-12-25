# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Verify multimodal data assembly and masked gradients on small CPU tensors."""

import argparse
import sys
import warnings
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
import torch
from torch.nn import functional as F

from megatron.training.utils import common_utils


def broadcast(keys, data, dtype):
    for key in keys:
        assert data[key].dtype == dtype
    return {key: data[key].clone() for key in keys}


@pytest.fixture
def qwen(monkeypatch):
    with warnings.catch_warnings(), torch._dynamo.config.patch(suppress_errors=False):
        from flagscale.train.megatron import train_qwen3_vl as entry

    parser = entry.add_multimodal_extra_args(argparse.ArgumentParser())
    args = parser.parse_args(
        ["--freeze-ViT", "--max-padding-length", "8", "--no-use-system-prompt"]
    )
    assert args.freeze_ViT and not args.freeze_LM and not args.use_system_prompt
    args.check_for_nan_in_loss_and_grad = args.check_for_spiky_loss = True
    monkeypatch.setattr(entry, "get_args", lambda: args)
    monkeypatch.setattr(entry, "get_tokenizer", lambda: SimpleNamespace(pad_token_id=0))
    monkeypatch.setattr(entry, "get_timers", Mock())
    monkeypatch.setattr(entry, "get_rerun_state_machine", Mock())
    monkeypatch.setattr(entry, "stimer", MagicMock())
    monkeypatch.setattr(entry, "cur_platform", Mock())
    monkeypatch.setattr(entry, "broadcast_data", broadcast)
    monkeypatch.setattr(entry, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(entry, "get_pipeline_model_parallel_rank", lambda: 0)
    return entry


def test_qwen_skips_unsupervised_row_and_aligns_image_video_and_target_masks(qwen):
    class Decoder(torch.nn.Module):
        get_rope_index = qwen.Qwen3VLModel.get_rope_index
        config = SimpleNamespace(
            spatial_merge_size=2, vision_start_token_id=1, image_token_id=2, video_token_id=3
        )

        def forward(
            self,
            input_ids,
            position_ids,
            vision_data,
            vision_grid_thw,
            video_start_index,
            image_input_mask,
            video_input_mask,
            attention_mask,
            labels,
        ):
            assert attention_mask is None
            assert video_start_index == 1
            torch.testing.assert_close(vision_data, torch.arange(16.0).reshape(8, 2))
            assert vision_grid_thw.tolist() == [[1, 2, 2], [1, 2, 2]]
            torch.testing.assert_close(position_ids[:, 0, :7], torch.arange(7).expand(3, -1))
            torch.testing.assert_close(image_input_mask, input_ids.eq(2))
            torch.testing.assert_close(video_input_mask, input_ids.eq(3))
            assert labels.tolist() == [[-100, -100, 5, -100, -100, 7, 8, 0]]
            return input_ids.float().requires_grad_()

    ids = torch.tensor([[1, 2, 4, 1, 3, 6, 7, 0]])
    data = dict(
        text=ids,
        target=torch.tensor([[-100, -100, 5, -100, -100, 7, 8, 0]]),
        imgs=torch.arange(8.0).reshape(4, 2),
        videos=torch.arange(8.0, 16.0).reshape(4, 2),
        image_thw_grids=torch.tensor([[1, 2, 2]]),
        video_thw_grids=torch.tensor([[1, 2, 2]]),
        second_per_grid_ts=torch.tensor([1.0]),
        image_input_mask=ids.eq(2),
        video_input_mask=ids.eq(3),
    )
    output, reduce_loss = qwen.forward_step(
        iter([{"target": torch.full_like(ids, -100)}, data]), Decoder()
    )
    loss, count, report = reduce_loss(output)
    assert count.item() == 3 and report["lm loss"].tolist() == [17, 3]
    assert not report["lm loss"].requires_grad
    loss.backward()
    torch.testing.assert_close(output.grad, data["target"].gt(0).float())
    checks = qwen.get_rerun_state_machine.return_value.validate_result.call_args_list
    assert [item.kwargs["fatal"] for item in checks] == [True, True, False]
    assert checks[0].kwargs["rejection_func"](torch.tensor(float("nan")))
    assert checks[1].kwargs["rejection_func"](torch.tensor(float("inf")))
    qwen.cur_platform.empty_cache.assert_called_once_with()


def test_vision_pipeline_boundaries_and_metric_names(qwen, monkeypatch):
    for encoder_size, expected in [(0, [0, 3]), (1, [0, 1, 3])]:
        actual = []
        for rank in range(4):
            monkeypatch.setattr(qwen, "get_pipeline_model_parallel_rank", lambda rank=rank: rank)
            if qwen.is_first_or_last_stage(4, encoder_size):
                actual.append(rank)
        assert actual == expected
    with pytest.raises(NotImplementedError, match="encoder-pipeline"):
        qwen.is_first_or_last_stage(4, 2)
    assert qwen.is_dataloader_rank(1)
    monkeypatch.setattr(qwen, "get_tensor_model_parallel_rank", lambda: 1)
    assert not qwen.is_dataloader_rank(1)
    writer = Mock()
    qwen.write_online_eval_to_tensorboard([{"ocr": 0.8}, {"caption": 0.7}], 5, writer)
    writer.add_scalar.assert_any_call("ocr", 0.8, 5)
    writer.add_scalar.assert_any_call("caption", 0.7, 5)


@pytest.fixture
def onevision(monkeypatch):
    # The entry script appends its ancestor to sys.path during import.
    monkeypatch.setattr(sys, "path", sys.path.copy())
    with warnings.catch_warnings():
        from flagscale.train.megatron import train_llava_onevision as entry

    parser = entry.add_multimodal_extra_args(argparse.ArgumentParser())
    args = parser.parse_args(["--language-model-type", "qwen2_7b", "--interleaved-dataset"])
    args.img_h, args.img_w, args.patch_dim = 4, 6, 2
    args.encoder_pipeline_model_parallel_size = 1
    tokenizer = SimpleNamespace(pad_id=0)
    monkeypatch.setattr(entry, "get_args", lambda: args)
    monkeypatch.setattr(entry, "get_tokenizer", lambda: tokenizer)
    monkeypatch.setattr(entry, "get_timers", Mock())
    monkeypatch.setattr(entry, "cur_platform", Mock())

    def cross_entropy(logits, targets):
        return F.cross_entropy(logits.flatten(0, 1), targets.flatten(), reduction="none").view_as(
            targets
        )

    monkeypatch.setattr(
        entry,
        "tensor_parallel",
        SimpleNamespace(broadcast_data=broadcast, vocab_parallel_cross_entropy=cross_entropy),
    )
    monkeypatch.setattr(
        common_utils,
        "mpu",
        SimpleNamespace(get_data_parallel_group=lambda: SimpleNamespace(size=lambda: 1)),
    )
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda tensor, group: None)
    return entry


@pytest.fixture
def visual_pair():
    return dict(
        input_ids=torch.tensor([1, 2, 3, 1, 2]),
        input_ids_shape=torch.tensor([[3], [2]]),
        labels=torch.tensor([-100, 2, 3, -100, 2]),
        labels_shape=torch.tensor([[3], [2]]),
        images=torch.arange(9.0),
        split_image_sizes=torch.tensor([[1, 3, 1, 1], [2, 3, 1, 1]]),
        image_sizes=torch.tensor([[1, 1], [1, 2]]),
        modalities=torch.tensor([[0], [1]]),
    )


@pytest.mark.parametrize("left", [True, False])
def test_onevision_reassembles_tiles_and_shifts_only_supervised_targets(
    onevision, visual_pair, left
):
    if left:
        onevision.get_tokenizer().padding_side = "left"

    def decoder(ids, labels, mask, images, sizes, modalities):
        assert ids.tolist() == [[1, 2, 3], [0, 1, 2] if left else [1, 2, 0]]
        assert labels.tolist() == [[-100, 2, 3], [-100, -100, 2] if left else [-100, 2, -100]]
        torch.testing.assert_close(mask, ids.ne(0))
        assert sizes == [[1, 1], [1, 2]] and modalities == ["image", "video"]
        assert [x.shape[0] for x in images] == [1, 2]
        torch.testing.assert_close(torch.cat(images).flatten(), torch.arange(9.0))
        logits = F.one_hot(ids, 4).float().requires_grad_()
        return logits, labels, labels.ne(-100)

    logits, reduce_loss = onevision.forward_step(iter([visual_pair]), decoder)
    loss, report = reduce_loss(logits)
    targets = torch.tensor([2, 3, 2])
    selected = torch.stack((logits[0, 0], logits[0, 1], logits[1, int(left)]))
    expected = F.cross_entropy(selected, targets)
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(report["lm loss"], expected.detach())
    assert not report["lm loss"].requires_grad
    torch.testing.assert_close(
        torch.autograd.grad(loss, logits)[0], torch.autograd.grad(expected, logits)[0]
    )


def test_onevision_rejects_unknown_and_mixed_text_modalities(onevision, visual_pair):
    visual_pair["modalities"][1] = 3
    with pytest.raises(ValueError, match="Unknown modality"):
        onevision.get_batch(iter([visual_pair]))
    visual_pair["modalities"][1] = 2
    with pytest.raises(ValueError, match="Both text"):
        onevision.forward_step(iter([visual_pair]), None)


def test_onevision_vision_stage_is_excluded_from_decoder_embeddings(onevision):
    assert onevision.get_image_token_count() == 7
    onevision.get_args().disable_vision_class_token = True
    assert onevision.get_image_token_count() == 6
    assert onevision.llava_embedding_ranks([1, 4, 6]) == [4, 6]
    assert onevision.llava_position_embedding_ranks([1, 4, 6]) == [4]
    for ranks in ([1, 4], [4]):
        assert onevision.llava_embedding_ranks(ranks) == [4]
        assert onevision.llava_position_embedding_ranks(ranks) == [4]
