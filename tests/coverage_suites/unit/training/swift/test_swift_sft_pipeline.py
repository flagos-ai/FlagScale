# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.
"""Exercise the offline text SFT path with a local byte tokenizer and tiny samples."""

import json
from dataclasses import replace

import pytest
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from megatron.data.swift import SwiftSFTConfig, build_swift_sft_collator, sft_dataset as sft
from megatron.data.swift.template import MaxLengthError


@pytest.fixture
def config(tmp_path):
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    raw = Tokenizer(models.BPE({ch: i for i, ch in enumerate(alphabet)}, []))
    raw.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    raw.decoder = decoders.ByteLevel()
    hf = PreTrainedTokenizerFast(tokenizer_object=raw, eos_token="<|im_end|>", pad_token="<|pad|>")
    hf.add_special_tokens({"additional_special_tokens": ["<|im_start|>"]})
    hf.save_pretrained(tmp_path)
    (tmp_path / "config.json").write_text(
        json.dumps({"model_type": "qwen2", "max_position_embeddings": 512})
    )
    return SwiftSFTConfig(
        model_dir=str(tmp_path),
        model_type="qwen3",
        template="qwen3",
        max_length=128,
        loss_scale="default",
        add_non_thinking_prefix=False,
    )


def chat(question, answer):
    return {
        "messages": [
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer},
        ]
    }


@pytest.mark.parametrize("cp, boundaries", [(1, [0, 25, 51, 128]), (2, [0, 28, 56, 128])])
def test_chat_targets_and_physical_boundaries(config, cp, boundaries):
    template = sft._build_template(replace(config, context_parallel_size=cp))
    rows = [
        template.encode(chat(q, a), return_length=True) for q, a in [("one", "1"), ("two", "22")]
    ]
    batch = build_swift_sft_collator(template, padding_to=128)(rows)

    # ChatML consumes one byte per ordinary character and one token per delimiter.
    # CP=2 aligns each row to four tokens. Padding must not create new documents.
    assert batch["cu_seqlens"].tolist() == [[0, 25, 51, 51]]
    assert batch["cu_seqlens_padded"].tolist() == [boundaries]
    assert batch["max_seqlen"].dtype == torch.int32
    assert batch["max_seqlen"].tolist() == [128 - boundaries[2]]
    assert batch["position_ids"][0, boundaries[1]].item() == 0

    # Supervise only the next answer token, including the end delimiter and newline.
    expected = torch.zeros_like(batch["loss_mask"])
    for start, answer in zip(boundaries[:2], ["1", "22"], strict=True):
        target = template.tokenizer.encode(answer + "<|im_end|>\n", add_special_tokens=False)
        first = start + 21  # 22 prompt tokens; causal targets are shifted by one.
        expected[0, first : first + len(target)] = 1
        assert batch["labels"][0, first : first + len(target)].tolist() == target
    assert torch.equal(batch["loss_mask"], expected)
    assert not batch["labels"][expected == 0].any()


def test_long_prompt_does_not_leak_into_supervised_targets(config):
    sample = chat("x" * 200, "保留")
    with pytest.raises(MaxLengthError):
        sft._build_template(config).encode(sample)
    template = sft._build_template(replace(config, truncation_strategy="left"))
    row = template.encode(sample)
    assert len(row["input_ids"]) == config.max_length
    targets = [x for x in row["labels"] if x != -100]
    assert template.tokenizer.decode(targets) == "保留<|im_end|>\n"


def test_encoded_cache_rejects_partial_or_stale_training_rows(config, tmp_path):
    datasets = pytest.importorskip("datasets")
    sample = chat("one", "1")
    source = tmp_path / "data.jsonl"
    source.write_text(json.dumps(sample) + "\n")
    paths = [f"{source}#1"]
    manifest = sft._cache_manifest(config, paths, is_train=True)
    key = sft._manifest_key(manifest)
    cache = tmp_path / "encoded" / key
    row = sft._build_template(config).encode(sample)
    encoded = datasets.Dataset.from_list([row])
    sft._atomic_save_dataset(encoded, str(cache), manifest, key)
    assert sft._cache_ready(cache, key)
    assert datasets.load_from_disk(str(cache))[0] == row
    assert not sft._cache_ready(
        cache, sft._manifest_key(sft._cache_manifest(config, paths, is_train=False))
    )
    source.write_text(json.dumps(chat("one", "changed")) + "\n")
    assert not sft._cache_ready(
        cache, sft._manifest_key(sft._cache_manifest(config, paths, is_train=True))
    )
    (cache / "_SUCCESS").unlink()
    assert not sft._cache_ready(cache, key)
    sft._atomic_save_dataset(encoded, str(cache), manifest, key)
    assert sft._cache_ready(cache, key)
    (cache / "flagscale_cache.json").write_text("{")
    assert not sft._cache_ready(cache, key)


def test_preference_pair_preserves_prompt_and_separates_chosen_rejected_labels(config):
    template = sft._build_template(replace(config, padding_free=False))
    template.set_mode("rlhf")
    example = dict(chat("which?", "chosen"), rejected_response="other", margin=0.75)
    row = template.encode(example)
    assert example["rejected_response"] == "other"
    batch = template.data_collator([row])
    assert batch["margin"].tolist() == [0.75]
    assert batch["input_ids"].shape == batch["labels"].shape
    assert batch["labels"].shape[0] == 2
    for tokens, answer in zip(batch["labels"], ["chosen", "other"], strict=True):
        assert template.tokenizer.decode(tokens[tokens != -100].tolist()) == answer + "<|im_end|>\n"
    starts = (batch["labels"] != -100).int().argmax(dim=1)
    assert starts[0] == starts[1] and starts[0] > 0
    assert torch.equal(batch["input_ids"][0, : starts[0]], batch["input_ids"][1, : starts[1]])


@pytest.mark.parametrize(
    "bad,error",
    [
        ("yes", AssertionError),
        ([{"role": "user", "content": "new question"}], ValueError),
        (42, ValueError),
    ],
)
def test_preference_pair_rejects_duplicate_answers_and_changed_prompts(config, bad, error):
    template = sft._build_template(config)
    template.set_mode("rlhf")
    with pytest.raises(error, match="rejected_response"):
        template.encode(dict(chat("q", "yes"), rejected_response=bad))


def test_kto_without_reference_keeps_false_label_and_omits_kl_batch(config):
    template = sft._build_template(config)
    template.set_mode("kto")
    row = template.encode(dict(chat("q", "bad"), label=False))
    batch = template.data_collator([row])
    assert batch["label"] == [False]
    assert not any(key.startswith("KL_completion_") for key in batch)
    labels = batch["completion_labels"]
    assert template.tokenizer.decode(labels[labels != -100].tolist()) == "bad<|im_end|>\n"


def test_generation_stops_independently_and_ignores_prompt_delimiters(config):
    from transformers import GenerationConfig

    template = sft._build_template(config)
    tokenizer = template.tokenizer
    eos = tokenizer.eos_token_id
    a, b = tokenizer.encode("ab", add_special_tokens=False)
    gen = GenerationConfig()
    gen.stop_words = ["ab", [eos]]
    stop = template.prepare_generate_kwargs({"generation_config": gen})["stopping_criteria"][0]
    assert stop(torch.tensor([[eos, a], [eos, b]]), None).tolist() == [False, False]
    assert stop(torch.tensor([[eos, a, b], [eos, b, b]]), None).tolist() == [True, False]
    assert stop(torch.tensor([[eos, a, b, a], [eos, b, b, eos]]), None).tolist() == [True, True]
    assert template.decode_generate_ids([a, b, eos], first_token=False) == "ab"
