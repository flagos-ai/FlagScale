# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.
"""Check document isolation, dataset splits, and state shared by training ranks."""

import json
from types import SimpleNamespace

import pytest
import torch

from megatron.training import training
from megatron.training.utils.common_utils import (
    get_blend_and_blend_per_split,
    get_ltor_masks_and_position_ids,
    to_empty_if_meta_device,
)


@pytest.mark.parametrize("reset_attention", [False, True])
@pytest.mark.parametrize("reset_positions", [False, True])
def test_packed_documents_have_independent_positions_and_causal_visibility(
    reset_attention, reset_positions
):
    # This tokenizer intentionally uses the same ID for padding and end-of-document.
    tokens = torch.tensor([[1, 0, 2, 3, 0, 4], [5, 6, 0, 7, 8, 9]])
    mask, loss, positions = get_ltor_masks_and_position_ids(
        tokens, 0, 0, reset_positions, reset_attention, True, True
    )
    assert mask.shape == (2 if reset_attention else 1, 1, 6, 6)
    torch.testing.assert_close(loss, tokens.ne(0).float())
    for b, row in enumerate(tokens.tolist()):
        start = 0
        for i, t in enumerate(row):
            assert positions[b, i].item() == (i - start if reset_positions else i)
            visible = (~mask[b if reset_attention else 0, 0, i]).nonzero().flatten().tolist()
            assert visible == list(range(start if reset_attention else 0, i + 1))
            if t == 0:
                start = i + 1


@pytest.mark.parametrize("mask_eod,mask_pad", [(True, False), (False, True), (True, True)])
def test_separate_special_tokens_have_independent_loss_policies(mask_eod, mask_pad):
    data = torch.tensor([[1, 2, 99, 0]])
    _, loss, _ = get_ltor_masks_and_position_ids(data, 99, 0, False, False, mask_eod, mask_pad)
    assert loss.tolist() == [[1, 1, int(not mask_eod), int(not mask_pad)]]


def test_weighted_split_file_matches_cli_and_preserves_split_order(tmp_path):
    args = SimpleNamespace(
        data_path=None,
        data_args_path=None,
        per_split_data_args_path=None,
        train_data_path=None,
        valid_data_path=None,
        test_data_path=None,
    )
    assert get_blend_and_blend_per_split(args) == (None, None)
    train = ["0.75", "a", "0.25", "b"]
    args.train_data_path = train
    args.valid_data_path = ["val"]
    args.test_data_path = ["heldout"]
    cli = get_blend_and_blend_per_split(args)
    assert cli == (None, [(["a", "b"], [0.75, 0.25]), (["val"], None), (["heldout"], None)])
    path = tmp_path / "blend.json"
    path.write_text(json.dumps({"test": ["heldout"], "train": " ".join(train), "valid": "val"}))
    args.train_data_path = args.valid_data_path = args.test_data_path = None
    args.per_split_data_args_path = str(path)
    assert get_blend_and_blend_per_split(args) == cli
    args.per_split_data_args_path = None
    path.write_text("0.75 a\n0.25 b\n")
    args.data_args_path = str(path)
    assert get_blend_and_blend_per_split(args) == (cli[1][0], None)
    args.data_path = train
    with pytest.raises(AssertionError):
        get_blend_and_blend_per_split(args)


def test_meta_materialization_preserves_precomputed_buffers_and_respects_recursion():
    layer = torch.nn.Sequential(torch.nn.Linear(4, 3, device="meta"))
    layer.register_buffer("freqs", torch.tensor([0.25, 0.5]))
    layer.register_buffer("cache", torch.empty(2, device="meta", dtype=torch.long))
    cpu = torch.device("cpu")
    to_empty_if_meta_device(layer, device=cpu, recurse=False)
    assert layer.cache.device == cpu and layer.cache.dtype == torch.long
    assert layer[0].weight.is_meta
    to_empty_if_meta_device(layer, device=cpu)
    assert layer[0].weight.device == cpu and layer[0].weight.shape == (3, 4)
    assert layer.freqs.tolist() == [0.25, 0.5]


@pytest.mark.parametrize("chained", [False, True])
def test_common_checkpoint_is_rank_invariant_without_mutating_optimizer(chained):
    def rank_state(rank):
        groups = [dict.fromkeys(training.param_group_identifier_keys, n) for n in (1, 2)]
        if rank:
            groups.reverse()
        opt = {"optimizer": {"param_groups": groups}, "param_state": {}}
        return {
            "args": SimpleNamespace(rank=rank, local_rank=rank, use_distributed_optimizer=True),
            "optimizer": {0: opt, 1: {"param_state": {"step": 7}}} if chained else opt,
        }

    src = rank_state(1)
    common = training.preprocess_common_state_dict(src)
    assert common == training.preprocess_common_state_dict(rank_state(0))
    assert src == rank_state(1)
    assert common["args"] == {"use_distributed_optimizer": True}
    opt = common["optimizer"]
    if chained:
        assert opt[1]["param_state"] == {"step": 7}
        opt = opt[0]
    assert "param_state" not in opt
    assert len(opt["optimizer"]["param_groups"]) == 2


@pytest.mark.parametrize("reused,expected", [(False, 3), (True, 4)])
def test_indexer_metrics_count_repeated_prediction_heads(reused, expected):
    args = SimpleNamespace(
        num_layers=4,
        mtp_num_layers=2,
        experimental_attention_variant="dsa",
        indexer_types=["full", "share", "full", "shared"],
        mtp_use_repeated_layer=reused,
    )
    assert training._get_indexer_logging_layer_counts(args) == (6, expected)
    args.experimental_attention_variant = None
    assert training._get_indexer_logging_layer_counts(args) == (6, None)
