# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU regression coverage for Qwen3.5 text-only Swift SFT."""

import json
from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from megatron.training.arguments import (
    _add_sft_args,
    _use_variable_seq_lengths,
    is_qwen35_swift_text,
)


@pytest.fixture(autouse=True)
def megatron_path(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[4] / "flagscale/train/megatron")
    )


def _args(**overrides):
    args = _add_sft_args(ArgumentParser()).parse_args(
        [
            "--sft",
            "--sft-data-backend",
            "swift",
            "--sft-model-type",
            "qwen3_5_moe",
            "--sft-template",
            "qwen3",
        ]
    )
    args.enable_vision = False
    args.enable_variable_seq_lengths = True
    args.context_parallel_size = 1
    args.micro_batch_size = 1
    vars(args).update(overrides)
    return args


def test_swift_options_are_opt_in():
    parser = _add_sft_args(ArgumentParser())
    assert not parser.parse_args([]).sft_dataset_shuffle
    assert parser.parse_args(["--sft-dataset-shuffle"]).sft_dataset_shuffle
    assert is_qwen35_swift_text(_args())
    assert _use_variable_seq_lengths(_args())
    assert _use_variable_seq_lengths(_args(sft_data_backend="megatron", sft_online_packing=True))


@pytest.mark.parametrize(
    "overrides",
    [
        {"sft": False},
        {"sft_data_backend": "megatron"},
        {"enable_vision": True},
        {"sft_model_type": "deepseek_v4"},
        {"sft_template": "deepseek_v4_flash"},
        {"enable_variable_seq_lengths": False},
        {"context_parallel_size": 2},
        {"micro_batch_size": 2},
        {"sft_pad_to_packing_length": True},
        {"sft_packing": False},
    ],
)
def test_other_paths_keep_fixed_length(overrides):
    assert not _use_variable_seq_lengths(_args(**overrides))


def test_processor_keeps_multimodal_guard(monkeypatch):
    from data.swift.processor import build_processor
    from transformers import AutoConfig, AutoTokenizer

    text = SimpleNamespace(max_position_embeddings=65536)
    config = SimpleNamespace(model_type="qwen3_5_moe", text_config=text, vision_config={})
    monkeypatch.setattr(AutoConfig, "from_pretrained", lambda *a, **kw: config)
    monkeypatch.setattr(
        AutoTokenizer, "from_pretrained", lambda path, **kw: SimpleNamespace(path=path)
    )
    with pytest.raises(ValueError, match="multimodal"):
        build_processor("hf", "qwen3_5_moe", "qwen3")
    tokenizer = build_processor("hf", "qwen3_5_moe", "qwen3", qwen35_text_only=True)
    assert tokenizer.path == "hf"
    assert tokenizer.model_info.config is text
    assert config.vision_config == {}
    config.model_type = "other"
    with pytest.raises(ValueError, match="Qwen3.5"):
        build_processor("hf", "qwen3_5_moe", "qwen3", qwen35_text_only=True)


class _Template:
    def encode(self, row, return_length):
        idx = int(row["messages"][-1]["content"])
        return {"input_ids": [1, 2, idx], "labels": [-100, -100, idx], "lengths": [3]}


@pytest.fixture
def build_dataset(monkeypatch, tmp_path):
    pytest.importorskip("datasets")
    from data.swift import sft_dataset as swift

    monkeypatch.setattr(swift, "_build_template", lambda config: _Template())
    source = tmp_path / "rows.jsonl"
    with source.open("w") as f:
        for i in range(6):
            messages = [
                {"role": "user", "content": "query"},
                {"role": "assistant", "content": str(i)},
            ]
            print(json.dumps({"messages": messages}), file=f)

    def build(*, train=True, **options):
        cfg = swift.SwiftSFTConfig(
            model_dir=str(tmp_path),
            cache_dir=str(tmp_path / "cache"),
            packing_strategy="sequential",
            packing_length=6,
            strict=True,
            **options,
        )
        return swift.SwiftSFTDataset(cfg, [str(source)], is_train=train)

    return build


@pytest.mark.parametrize("cache", [False, True])
def test_shuffle_only_training_rows_before_packing(build_dataset, cache):
    options = dict(load_from_cache_file=cache, packing=False, data_seed=42)

    def order(**kwargs):
        ds = build_dataset(**options, **kwargs)
        return [ds[i]["labels"][-1] for i in range(len(ds))]

    original = list(range(6))
    assert order() == original
    seed = np.random.RandomState(42).randint(np.iinfo(np.int32).max)
    expected = np.random.default_rng(seed).permutation(6).tolist()
    assert order(dataset_shuffle=True) == expected
    assert order(dataset_shuffle=True) == expected
    assert order(dataset_shuffle=True, train=False) == original


def test_text_only_rejects_media_columns(build_dataset, monkeypatch):
    from data.swift import dataset

    monkeypatch.setattr(
        dataset,
        "load_dataset",
        lambda *a, **kw: (SimpleNamespace(column_names=["messages", "videos"]), None),
    )
    with pytest.raises(ValueError, match="videos"):
        build_dataset(qwen35_text_only=True, load_from_cache_file=False)


def test_only_qwen35_cp1_packs_odd_lengths_without_rounding(build_dataset):
    assert len(build_dataset()) == 6
    assert len(build_dataset(qwen35_text_only=True, context_parallel_size=2)) == 6
    packed = build_dataset(qwen35_text_only=True)
    assert len(packed) == 3
    assert [row["labels"][-1] for row in packed[0]] == [0, 1]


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
            assert batch["tokens"].shape[-1] == expected
        raise CapturedBatch

    monkeypatch.setattr(torch.distributed, "broadcast", broadcast)
    monkeypatch.setattr(gpt, "get_batch_on_this_tp_rank", capture)
    with pytest.raises(CapturedBatch):
        gpt.get_batch(iter([{"tokens": torch.zeros(1, 8)}]))
    assert lengths == ([0 if tp_rank else 8] if variable else [])
