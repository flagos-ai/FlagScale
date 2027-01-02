# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Variable-length TP broadcast for packed Swift text batches."""

from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from megatron.training.arguments import _add_sft_args, _use_variable_seq_lengths


@pytest.fixture(autouse=True)
def megatron_path(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[4] / "flagscale/train/megatron")
    )


def _args(**overrides):
    args = _add_sft_args(ArgumentParser()).parse_args(["--sft", "--sft-data-backend", "swift"])
    args.enable_vision = False
    args.enable_variable_seq_lengths = True
    args.context_parallel_size = 1
    args.micro_batch_size = 1
    vars(args).update(overrides)
    return args


def test_gpt_variable_lengths_are_opt_in(monkeypatch):
    import train_gpt as gpt

    monkeypatch.setattr(gpt, "has_nvidia_modelopt", False)
    parser = gpt._add_gpt_args(_add_sft_args(ArgumentParser()))
    assert not parser.parse_args([]).enable_variable_seq_lengths
    assert parser.parse_args(["--enable-variable-seq-lengths"]).enable_variable_seq_lengths
    assert _use_variable_seq_lengths(_args())
    assert _use_variable_seq_lengths(_args(sft_data_backend="megatron", sft_online_packing=True))


@pytest.mark.parametrize(
    "overrides",
    [
        {"sft": False},
        {"sft_data_backend": "megatron"},
        {"enable_vision": True},
        {"enable_variable_seq_lengths": False},
        {"context_parallel_size": 2},
        {"micro_batch_size": 2},
        {"sft_pad_to_packing_length": True},
        {"sft_packing": False},
    ],
)
def test_other_paths_keep_fixed_length(overrides):
    assert not _use_variable_seq_lengths(_args(**overrides))


def test_variable_lengths_do_not_depend_on_model_or_template():
    args = _args(sft_model_type="deepseek_v4", sft_template="deepseek_v4_flash")
    del args.enable_vision  # Plain text entry points need no vision switch.
    assert _use_variable_seq_lengths(args)
    args.sft_pad_to_packing_length = True
    assert not _use_variable_seq_lengths(args)


@pytest.mark.parametrize("variable,expected", [(True, 8), (False, 16)])
@pytest.mark.parametrize("tp_rank", [0, 1])
def test_tp_broadcast_uses_collated_or_fixed_length(monkeypatch, variable, expected, tp_rank):
    import train_gpt as gpt

    args = _args(
        seq_length=16,
        variable_seq_lengths=variable,
        pipeline_model_parallel_size=1,
        create_attention_mask_in_dataloader=False,
        hybrid_context_parallel=False,
    )
    config = SimpleNamespace(pipeline_model_parallel_layout=None, mtp_num_layers=None)
    monkeypatch.setattr(gpt, "get_args", lambda: args)
    monkeypatch.setattr(gpt, "core_transformer_config_from_args", lambda _: config)
    monkeypatch.setattr(gpt, "is_first_or_last_pipeline_stage", lambda *a: True)
    monkeypatch.setattr(gpt, "mtp_on_this_rank_func", lambda **kw: False)
    monkeypatch.setattr(gpt, "cur_platform", SimpleNamespace(device=lambda: "cpu"))
    tp = SimpleNamespace(
        get_tensor_model_parallel_rank=lambda: tp_rank,
        get_tensor_model_parallel_world_size=lambda: 2,
        get_tensor_model_parallel_src_rank=lambda: 0,
        get_tensor_model_parallel_group=lambda: None,
        is_pipeline_first_stage=lambda: True,
        is_pipeline_last_stage=lambda: True,
        get_dualpipev_pipeline_model_parallel_world_size=lambda: None,
    )
    monkeypatch.setattr(gpt, "mpu", tp)
    lengths = []

    def broadcast(length, src, group):
        lengths.append(int(length))
        if tp_rank:
            length.fill_(8)

    class CapturedBatch(Exception):
        pass

    def capture(batch, **kwargs):
        assert kwargs["seq_length"] == expected
        if tp_rank == 0:
            for key in ("tokens", "labels", "loss_mask", "loss_scale", "position_ids"):
                assert batch[key].shape[-1] == expected
            assert batch["cu_seqlens"].tolist() == [[0, 3, 7] if variable else [0, 3, 7, 7]]
            assert batch["cu_seqlens_padded"].tolist() == [[0, 3, 8] if variable else [0, 3, 8, 16]]
        raise CapturedBatch

    monkeypatch.setattr(torch.distributed, "broadcast", broadcast)
    monkeypatch.setattr(gpt, "get_batch_on_this_tp_rank", capture)
    batch = {
        "tokens": torch.arange(8).unsqueeze(0),
        "labels": torch.arange(8).unsqueeze(0),
        "loss_mask": torch.ones(1, 8),
        "loss_scale": torch.ones(1, 8),
        "position_ids": torch.arange(8).unsqueeze(0),
        "cu_seqlens": torch.tensor([[0, 3, 7]], dtype=torch.int32),
        "cu_seqlens_padded": torch.tensor([[0, 3, 8]], dtype=torch.int32),
        "max_seqlen": torch.tensor([5], dtype=torch.int32),
    }
    with pytest.raises(CapturedBatch):
        gpt.get_batch(iter([batch]))
    assert lengths == ([0 if tp_rank else 8] if variable else [])
