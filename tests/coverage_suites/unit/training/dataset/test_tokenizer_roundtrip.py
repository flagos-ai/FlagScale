# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.
"""Exercise FlagScale's tokenizer factories with offline, round-trippable vocabularies."""

import json
from argparse import Namespace

import pytest
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from megatron.training.tokenizer import build_tokenizer
from megatron.training.tokenizer.gpt2_tokenization import GPT2Tokenizer
from megatron.training.tokenizer.rwkv_tokenization import RWKVTokenizer


def tokenizer_args(kind, path, **kwargs):
    return Namespace(
        tokenizer_type=kind,
        tokenizer_path=str(path),
        rank=0,
        tensor_model_parallel_size=2,
        make_vocab_size_divisible_by=8,
        **kwargs,
    )


@pytest.fixture
def bpe_files(tmp_path):
    # An independent byte alphabet, plus ranked merges: 'ab' takes priority over 'bc'.
    words = [*sorted(pre_tokenizers.ByteLevel.alphabet()), "ab", "bc", "abc"]
    vocab = tmp_path / "vocab.json"
    merges = tmp_path / "merges.txt"
    vocab.write_text(json.dumps({v: i for i, v in enumerate(words)}))
    merges.write_text("#version: 0.2\na b\nb c\nab c\n")
    return str(vocab), str(merges)


def test_gpt2_save_preserves_merge_order_and_special_ids(bpe_files, tmp_path):
    original = GPT2Tokenizer(*bpe_files, special_tokens=["<eod>", "<pad>"])
    text = "abcab abc\n中文 🤖 it's 2026!"
    encoded = original.encode(text)
    assert encoded[:2] == [258, 256]
    assert original.decode(encoded) == text
    target = tmp_path / "saved"
    target.mkdir()
    vocab, merges, extra = original.save_vocabulary(str(target))
    with open(extra, encoding="utf-8") as f:
        restored = GPT2Tokenizer(vocab, merges, special_tokens=f.read().splitlines())
    assert len(restored) == 261
    assert restored.encode(text) == encoded
    assert restored.convert_tokens_to_ids("<pad>") == 260
    assert restored.convert_ids_to_tokens([259, 258, 260]) == ["<eod>", "abc", "<pad>"]
    assert restored.convert_ids_to_tokens([259, 258, 260], skip_special_tokens=True) == ["abc"]


def test_aquila_longest_special_tokens_and_tp_embedding_padding(tmp_path, bpe_files):
    vocab, merges = bpe_files
    special = tmp_path / "special_tokens.txt"
    special.write_text("</s>\n[CLS]\n<|endoftext|>\n<tool>\n<tool>call\n")
    args = tokenizer_args(
        "AquilaTokenizerFS",
        tmp_path,
        vocab_file=vocab,
        merge_file=merges,
        special_tokens_file=str(special),
    )
    tok = build_tokenizer(args)
    text = "[CLS]abc<tool>call<tool>中文</s><|endoftext|>"
    ids = tok.tokenize(text)
    assert ids[:4] == [tok.cls, 258, 263, 262]
    assert ids[-2:] == [tok.eod, tok.pad]
    assert tok.detokenize(ids) == text
    assert tok.inv_vocab[tok.vocab["<tool>call"]] == "<tool>call"
    assert tok.vocab_size == 264 and args.padded_vocab_size == 272
    assert tok.unique_identifiers["tokenizer_path"] == vocab
    with pytest.raises(NotImplementedError, match="chat templates"):
        tok.apply_chat_template([])


def test_rwkv_prefers_longest_utf8_match_and_rejects_unknown_prefix(tmp_path):
    args = tokenizer_args("RWKVTokenizer", tmp_path)
    with pytest.raises(ValueError, match="vocab files"):
        build_tokenizer(args)
    (tmp_path / "rwkv.txt").write_text(
        "0 '<eod>' 5\n1 '中' 3\n2 '中文' 6\n3 b'!' 1\n4 b'\\xff' 1\n"
    )
    tok = build_tokenizer(args)
    assert tok.tokenize("中文中!") == [2, 1, 3]
    assert tok.detokenize([2, 1, 3]) == "中文中!"
    assert tok.detokenize([4]) == "\ufffd"
    assert tok.inv_vocab[tok.vocab[b"!"]] == b"!"
    with pytest.raises(ValueError, match="No matching token"):
        tok.tokenize("中文?")
    extended = RWKVTokenizer.from_pretrained(tmp_path, special_tokens=["<pad>"])
    assert extended.convert_tokens_to_ids(["中文", b"!", "<pad>"]) == [2, 3, 5]
    assert extended.convert_ids_to_tokens([2, 3, 5]) == ["中文".encode(), b"!", "<pad>"]
    assert extended.vocab_size == len(extended) == tok.vocab_size + 1


@pytest.fixture
def local_hf(tmp_path):
    raw = Tokenizer(
        models.BPE({ch: i for i, ch in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}, [])
    )
    raw.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    raw.decoder = decoders.ByteLevel()
    hf = PreTrainedTokenizerFast(
        tokenizer_object=raw,
        eos_token="<|endoftext|>",
        bos_token="<|start|>",
        pad_token="<|padding|>",
    )
    hf.add_special_tokens({"additional_special_tokens": ["<|extra_203|>", "<|extra_204|>"]})
    hf.save_pretrained(tmp_path)
    return tmp_path


@pytest.mark.parametrize("kind", ["DeepSeekV4TokenizerFS", "Llama3TokenizerFS", "Qwen2TokenizerFS"])
def test_embedding_rows_cover_added_token_ids(local_hf, kind):
    args = tokenizer_args(kind, local_hf, vocab_size=320)
    tok = build_tokenizer(args)
    text = "中文<|extra_204|>!"
    ids = tok.tokenize(text)
    assert tok.detokenize(ids) == text
    assert tok.inv_vocab[ids[-2]] == "<|extra_204|>"
    assert max(tok.vocab.values()) < tok.vocab_size <= args.padded_vocab_size
    if kind == "Qwen2TokenizerFS":
        assert tok.vocab_size == 320
        names = ["<|extra_204|>", "<|extra_203|>", "<|endoftext|>"]
    else:
        assert tok.vocab_size == 261 and args.padded_vocab_size == 272
        names = ["<|endoftext|>", "<|start|>", "<|padding|>"]
    assert [tok.eod, tok.cls, tok.pad] == [tok.vocab[x] for x in names]


def test_tokenizers_json_uses_same_ids_as_transformers(local_hf):
    raw = build_tokenizer(tokenizer_args("HFTokenizersTokenizerFS", local_hf / "tokenizer.json"))
    hf = build_tokenizer(tokenizer_args("HFTokenizerFS", local_hf))
    text = "甲乙 az\n"
    ids = raw.tokenize(text).ids
    assert ids == hf.tokenize(text)
    assert raw.detokenize(ids) == hf.detokenize(ids) == text
    assert (raw.eod, raw.pad) == (hf.eod, hf.pad)
    assert raw.vocab == hf.vocab
    assert raw.inv_vocab == hf.inv_vocab


def test_factory_registry_restores_upstream_fallback_and_vocab_padding(monkeypatch):
    from megatron.training.tokenizer import tokenizer as tokenizer_module

    upstream_tokenizer = type("UpstreamTokenizer", (), {"vocab_size": 13})()
    calls = []

    def upstream_builder(args, **kwargs):
        calls.append((args, kwargs))
        return upstream_tokenizer

    monkeypatch.delitem(tokenizer_module._TOKENIZER_FACTORY_REGISTRY, "HFTokenizerFS")
    monkeypatch.setattr(tokenizer_module, "_upstream_build_tokenizer", upstream_builder)
    args = tokenizer_args("HFTokenizerFS", "/checkpoint/path")

    assert build_tokenizer(args) is upstream_tokenizer
    assert calls == [(args, {})]
    assert args.padded_vocab_size == 16
