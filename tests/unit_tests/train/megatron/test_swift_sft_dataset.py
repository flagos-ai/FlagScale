# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU regression coverage for text-only Swift SFT."""

import json
from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from megatron.training.arguments import _add_sft_args


@pytest.fixture(autouse=True)
def megatron_path(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[4] / "flagscale/train/megatron")
    )


def _args(**overrides):
    args = _add_sft_args(ArgumentParser()).parse_args(["--sft", "--sft-data-backend", "swift"])
    args.context_parallel_size = 1
    vars(args).update(overrides)
    return args


def test_swift_options_are_opt_in():
    parser = _add_sft_args(ArgumentParser())
    assert not parser.parse_args([]).sft_dataset_shuffle
    assert parser.parse_args(["--sft-dataset-shuffle"]).sft_dataset_shuffle


@pytest.mark.parametrize("enable_vision", [False, True, None])
def test_only_explicit_vision_disable_selects_text_config(monkeypatch, enable_vision):
    import train_gpt as gpt
    from data import swift

    args = _args(
        sft_model_dir="hf",
        sft_dataset=["train.jsonl"],
        sft_model_type="llava",
        sft_template="llama3",
        seq_length=64,
        seed=42,
        sft_dataset_shuffle=True,
    )
    if enable_vision is not None:
        args.enable_vision = enable_vision
    monkeypatch.setattr(gpt, "get_args", lambda: args)
    monkeypatch.setattr(gpt, "get_parallel_context", lambda: None)
    monkeypatch.setattr(gpt, "core_gpt_dataset_config_from_args", lambda _: None)
    monkeypatch.setattr(gpt, "print_rank_0", lambda *args: None)
    monkeypatch.setattr(swift, "build_swift_sft_datasets", lambda config: (config, None))
    cfg, _, _ = gpt.train_valid_test_datasets_provider([1, 0, 0])
    assert cfg.dataset_shuffle
    assert cfg.use_text_config is (enable_vision is False)


@pytest.mark.parametrize("model_type,template", [("qwen3_5_moe", "qwen3"), ("llava", "llama3")])
def test_processor_keeps_multimodal_guard(monkeypatch, model_type, template):
    from data.swift.processor import build_processor
    from transformers import AutoConfig, AutoTokenizer

    text = SimpleNamespace(max_position_embeddings=65536)
    config = SimpleNamespace(model_type=model_type, text_config=text, vision_config={})
    monkeypatch.setattr(AutoConfig, "from_pretrained", lambda *a, **kw: config)
    monkeypatch.setattr(
        AutoTokenizer, "from_pretrained", lambda path, **kw: SimpleNamespace(path=path)
    )
    with pytest.raises(ValueError, match="multimodal"):
        build_processor("hf", model_type, template)
    tokenizer = build_processor("hf", model_type, template, use_text_config=True)
    assert tokenizer.path == "hf"
    assert tokenizer.model_info.config is text
    assert config.vision_config == {}
    assert tokenizer.model_info.model_type == model_type
    assert tokenizer.model_info.max_model_len == 65536
    assert tokenizer.model_meta.template == template

    config.text_config = None
    with pytest.raises(ValueError, match="multimodal"):
        build_processor("hf", model_type, template, use_text_config=True)

    config.text_config = {"max_position_embeddings": 8192}
    tokenizer = build_processor("hf", model_type, template, use_text_config=True)
    assert tokenizer.model_info.max_model_len == 8192

    config.text_config = {"vision_config": {}}
    with pytest.raises(ValueError, match="multimodal"):
        build_processor("hf", model_type, template, use_text_config=True)


def test_plain_text_checkpoint_uses_its_own_config(monkeypatch):
    from data.swift.processor import build_processor
    from transformers import AutoConfig, AutoTokenizer

    config = SimpleNamespace(model_type="llama", max_position_embeddings=4096)
    monkeypatch.setattr(AutoConfig, "from_pretrained", lambda *a, **kw: config)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *a, **kw: SimpleNamespace())
    tokenizer = build_processor("hf", "llama", "llama3", use_text_config=True)
    assert tokenizer.model_info.config is config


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
        build_dataset(use_text_config=True, load_from_cache_file=False)


def test_dataset_without_json_feature(build_dataset, monkeypatch):
    import datasets

    monkeypatch.delattr(datasets.features, "Json", raising=False)
    dataset = build_dataset(packing=False, load_from_cache_file=False)
    assert dataset[0]["labels"] == [-100, -100, 0]


@pytest.mark.parametrize("use_text_config", [False, True])
def test_packing_alignment_matches_context_parallelism(build_dataset, use_text_config):
    # With capacity six, two three-token rows fit together only at CP=1.
    packed = build_dataset(use_text_config=use_text_config)
    assert len(packed) == 3
    assert [row["labels"][-1] for row in packed[0]] == [0, 1]
    assert len(build_dataset(context_parallel_size=2, use_text_config=use_text_config)) == 6
