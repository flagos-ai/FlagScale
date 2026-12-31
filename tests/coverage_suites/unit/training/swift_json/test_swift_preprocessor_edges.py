# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.
"""Exercise real local-file normalization and malformed-row policy in Swift SFT."""

import json

import pytest
from datasets import builder
from fsspec.implementations.local import LocalFileSystem

from megatron.data.swift._utils import disable_safe_ddp_synchronization
from megatron.data.swift.dataset import loader


def _write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return str(path)


@disable_safe_ddp_synchronization()
def test_local_sources_normalize_aliases_route_rows_and_apply_strict_policy(tmp_path, monkeypatch):
    """The training loader accepts distinct local schemas and drops only bad rows in lenient mode."""
    # Each rank has its own files. A strict-mode exception on rank 0 would
    # otherwise strand its peers at the shared cache's post-write barrier.
    monkeypatch.setenv("MODELSCOPE_CACHE", str(tmp_path / "cache"))
    # datasets 2.12 treats fsspec's ("file", "local") protocol as remote.
    # Adapt that check only; keep the real JSON reader, Arrow cache and row validation.
    is_remote = getattr(builder, "is_remote_filesystem", None)
    if is_remote and is_remote(LocalFileSystem()):
        monkeypatch.setattr(
            builder,
            "is_remote_filesystem",
            lambda fs: not isinstance(fs, LocalFileSystem) and is_remote(fs),
        )
    messages_path = _write_jsonl(
        tmp_path / "messages.jsonl",
        [
            {
                "messages": [
                    {"from": "human", "value": "question"},
                    {"from": "gpt", "value": "answer"},
                ],
                "unused": "removed after normalization",
            },
            {"messages": [{"from": "alien", "value": "malformed row"}]},
        ],
    )
    response_path = _write_jsonl(
        tmp_path / "responses.jsonl",
        [{"query": "follow up", "response": ["first answer", "alternate"]}],
    )

    train, valid = loader.load_dataset(
        [messages_path, f"{response_path}#1"],
        strict=False,
        num_proc=1,
        load_from_cache_file=False,
        shuffle=False,
    )

    assert valid is None
    assert train.column_names == ["messages", "dataset"]
    assert train["messages"] == [
        [
            {"role": "user", "content": "question"},
            {"role": "assistant", "content": "answer"},
        ],
        [
            {"role": "user", "content": "follow up"},
            {"role": "assistant", "content": "first answer"},
        ],
    ]
    assert train["dataset"] == [messages_path, response_path]

    # Strict mode is used by data-validation jobs: it must report the malformed
    # sample instead of silently shortening the training set.
    with pytest.raises(AssertionError, match="message"):
        loader.load_dataset(
            messages_path,
            strict=True,
            num_proc=1,
            load_from_cache_file=False,
            shuffle=False,
        )
