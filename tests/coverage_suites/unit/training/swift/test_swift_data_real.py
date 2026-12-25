# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.
"""Exercise real offline data, provider normalization and packing contracts."""

import json

import pytest
from datasets import Dataset

from megatron.data.swift.dataset import loader, packing
from megatron.data.swift.dataset.preprocessor.core import (
    AlpacaPreprocessor,
    AnthropicMessagesPreprocessor,
    ClsPreprocessor,
    MessagesPreprocessor,
    OpenAIMessagesPreprocessor,
    ResponsePreprocessor,
)


def test_local_jsonl_sampling_split_and_routing_tags(tmp_path):
    source = tmp_path / "train.jsonl"
    rows = [
        {"instruction": f"What is {i}?", "input": "", "output": str(i), "unused": "dropped"}
        for i in range(6)
    ]
    source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    syntax = loader.DatasetSyntax.parse(f"{source}#8")
    assert (syntax.dataset, syntax.dataset_sample) == (str(source), 8)
    assert loader.DatasetSyntax.parse(f"{source} #8") == loader.DatasetSyntax(
        dataset=str(source), dataset_sample=8
    )
    train, valid = loader._post_process(
        Dataset.from_dict({"value": list(range(6))}),
        dataset_sample=6,
        split_dataset_ratio=0.34,
        shuffle=False,
        random_state=__import__("numpy").random.RandomState(19),
    )
    assert len(train) == 4 and len(valid) == 2
    assert train["value"] == [0, 1, 2, 3]
    assert sorted(valid["value"]) == [4, 5]


def test_local_dataset_syntax_rejects_unsupported_and_malformed_specs(tmp_path):
    for raw, error in [
        ("hf::org/dataset", ValueError),
        ("ms::org/dataset", ValueError),
        ("relative#nan", ValueError),
        ("relative0#0", FileNotFoundError),
        ("relative#3", FileNotFoundError),
    ]:
        with pytest.raises(error):
            loader.DatasetSyntax.parse(raw)
    path = tmp_path / "tiny.jsonl"
    path.write_text('{"query":"x","response":"y"}\n')
    assert loader.DatasetSyntax.parse(str(path)).dataset_sample is None
    with pytest.raises(ValueError, match="must be positive"):
        loader.DatasetSyntax.parse(f"{path}#0")
    with pytest.raises(NotImplementedError, match="Packing needs"):
        loader.load_dataset(str(path), streaming=True)
    with pytest.raises(ValueError, match="must not be empty"):
        loader.load_dataset([])


def test_sampling_repeat_shuffle_is_seeded_and_preserves_full_cycles():
    source = Dataset.from_dict({"value": list("abcd")})
    repeated = loader._post_process(
        source, dataset_sample=10, split_dataset_ratio=0, shuffle=False, random_state=None
    )[0]
    assert repeated["value"] == list("abcd") * 2 + list("ab")
    no_split, no_validation = loader._post_process(
        source, dataset_sample=None, split_dataset_ratio=0, shuffle=False, random_state=None
    )
    assert no_split["value"] == list("abcd") and no_validation is None
    no_train, all_validation = loader._post_process(
        source, dataset_sample=4, split_dataset_ratio=1, shuffle=False, random_state=None
    )
    assert no_train is None and all_validation["value"] == list("abcd")
    with pytest.raises(AssertionError, match="val_sample"):
        loader._post_process(
            source, dataset_sample=5, split_dataset_ratio=1, shuffle=False, random_state=None
        )
    with pytest.raises(AssertionError):
        loader._post_process(
            source, dataset_sample=1, split_dataset_ratio=0.5, shuffle=False, random_state=None
        )
    one, _ = loader._post_process(
        source,
        dataset_sample=3,
        split_dataset_ratio=0,
        shuffle=True,
        random_state=__import__("numpy").random.RandomState(33),
    )
    two, _ = loader._post_process(
        source,
        dataset_sample=3,
        split_dataset_ratio=0,
        shuffle=True,
        random_state=__import__("numpy").random.RandomState(33),
    )
    assert one["value"] == two["value"] and len(set(one["value"])) == 3
    with pytest.raises(AssertionError):
        loader._post_process(
            source, dataset_sample=1, split_dataset_ratio=1.1, shuffle=False, random_state=None
        )


def test_response_and_alpaca_preprocessing_keep_history_and_auxiliary_rows():
    result = AlpacaPreprocessor().preprocess(
        {
            "instruction": "sum",
            "input": "1+2",
            "output": ["3", "four"],
            "history": "[['previous question', 'previous answer']]",
            "system": "math",
        }
    )
    assert result["messages"] == [
        {"role": "system", "content": "math"},
        {"role": "user", "content": "previous question"},
        {"role": "assistant", "content": "previous answer"},
        {"role": "user", "content": "sum\n1+2"},
        {"role": "assistant", "content": "3"},
    ]
    response = ResponsePreprocessor().preprocess(
        {"query": "why", "response": "because", "system": "facts", "meta": "discarded"}
    )
    assert response["messages"] == [
        {"role": "system", "content": "facts"},
        {"role": "user", "content": "why"},
        {"role": "assistant", "content": "because"},
    ]
    assert response["meta"] == "discarded"
    cls = ClsPreprocessor().preprocess({"query": "polarity", "response": "positive", "label": "2"})
    assert cls["label"] == 2 and cls["messages"][-1]["content"] == "positive"
    with pytest.raises(AssertionError, match="query"):
        AlpacaPreprocessor.concat_inst_input(3, None)


def test_sharegpt_and_role_alias_normalization_preserves_only_supported_keys():
    sharegpt = MessagesPreprocessor().preprocess(
        {
            "system": "help",
            "messages": [
                {"user": "question", "assistant": "answer"},
            ],
        }
    )
    assert sharegpt["messages"] == [
        {"role": "system", "content": "help"},
        {"role": "user", "content": "question"},
        {"role": "assistant", "content": "answer"},
    ]
    transcript = MessagesPreprocessor().preprocess(
        {
            "messages": [
                {
                    "role": "function-call",
                    "content": {"name": "search", "arguments": {}},
                    "loss": False,
                },
                {"role": "observations", "content": "found", "loss_scale": 0.25},
                {"role": "bot", "content": "done", "extraneous": "removed"},
            ]
        }
    )
    MessagesPreprocessor._check_messages(transcript)
    assert transcript["messages"] == [
        {"role": "tool_call", "content": {"name": "search", "arguments": {}}, "loss": False},
        {"role": "tool_response", "content": "found", "loss_scale": 0.25},
        {"role": "assistant", "content": "done"},
    ]
    assert MessagesPreprocessor().preprocess({"messages": []}) is None


def test_openai_tool_and_anthropic_content_blocks_normalize_to_training_rows():
    openai = OpenAIMessagesPreprocessor().preprocess(
        {
            "messages": [
                {"role": "user", "content": "find it"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call-1",
                            "type": "function",
                            "function": {"name": "lookup", "arguments": '{"term":"x"}'},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call-1", "content": "one result"},
                {"role": "assistant", "content": "done"},
            ]
        }
    )
    assert [message["role"] for message in openai["messages"]] == [
        "user",
        "tool_call",
        "tool",
        "assistant",
    ]
    assert openai["messages"][1]["content"] == {"name": "lookup", "arguments": {"term": "x"}}
    assert openai["messages"][2]["content"] == "one result"

    anthropic = AnthropicMessagesPreprocessor().preprocess(
        {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "what is in this picture?"},
                        {
                            "type": "image",
                            "source": {"type": "base64", "media_type": "image/png", "data": "AQID"},
                        },
                    ],
                },
                {
                    "role": "assistant",
                    "loss_scale": 0.5,
                    "content": [
                        {"type": "text", "text": "searching"},
                        {"type": "tool_use", "name": "search", "input": {"q": "x"}},
                        {"type": "tool_result", "content": "one result"},
                        {"type": "text", "text": "done"},
                    ],
                },
            ]
        }
    )
    assert anthropic["messages"] == [
        {"role": "user", "content": "what is in this picture?<image>"},
        {"role": "assistant", "content": "searching", "loss_scale": 0.5},
        {
            "role": "tool_call",
            "content": {"name": "search", "arguments": {"q": "x"}},
            "loss_scale": 0.5,
        },
        {"role": "tool_response", "content": "one result", "loss_scale": 0.5},
        {"role": "assistant", "content": "done", "loss_scale": 0.5},
    ]
    assert anthropic["images"] == ["data:image/png;base64,AQID"]
    with pytest.raises(ValueError, match="Invalid Anthropic base64"):
        MessagesPreprocessor(message_format="anthropic").preprocess(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image",
                                "source": {"type": "base64", "media_type": "image/png", "data": ""},
                            }
                        ],
                    }
                ]
            }
        )


def test_preprocessing_strict_mode_and_normalization_edges():
    row = {
        "messages": [
            {"role": "assistant", "content": "same"},
        ],
        "rejected_response": "same",
    }
    with pytest.raises(ValueError, match="rejected_response"):
        MessagesPreprocessor().batched_preprocess(
            {"messages": [row["messages"]], "rejected_response": [row["rejected_response"]]},
            strict=True,
            ignore_max_length_error=False,
        )
    with pytest.raises(AssertionError, match=r"len\(box\)"):
        ResponsePreprocessor().batched_preprocess(
            {
                "query": ["q"],
                "response": ["a"],
                "objects": [{"bbox": [[1, 2, 3]]}],
            },
            strict=True,
            ignore_max_length_error=False,
        )
    boxes = {
        "objects": {
            "image_id": [4],
            "bbox": [[9.0, 8.0, 1.0, 2.0]],
            "ref": ["thing"],
            "bbox_type": "xyxy",
            "future": "drop",
        }
    }
    ResponsePreprocessor._check_objects(boxes)
    assert list(boxes["objects"]) == ["ref", "bbox", "bbox_type", "image_id"]
    assert boxes["objects"]["bbox"] == [[1.0, 2.0, 9.0, 8.0]]
    media = {"images": []}
    assert (
        MessagesPreprocessor._anthropic_block_content(
            [
                {"type": "text", "text": "describe "},
                {
                    "type": "image",
                    "source": {"type": "url", "url": "https://example.invalid/i.png"},
                },
            ],
            media,
        )
        == "describe <image>"
    )
    assert media["images"] == ["https://example.invalid/i.png"]
    with pytest.raises(AssertionError, match="mix Anthropic"):
        MessagesPreprocessor(message_format="anthropic").preprocess(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image",
                                "source": {"type": "url", "url": "https://example.invalid/i.png"},
                            }
                        ],
                    }
                ],
                "images": ["local.png"],
            }
        )


def test_column_normalization_and_batch_recovery_keep_valid_sft_rows():
    source = Dataset.from_dict(
        {
            "QUERY": ["a", "bad", "b"],
            "answer": ["A", "B", "C"],
            "unused": [1, 2, 3],
        }
    )
    normalized = ResponsePreprocessor.safe_rename_columns(
        source, {"query": "query", "answer": "response"}
    )
    assert set(normalized.column_names) == {"query", "response", "unused"}
    assert normalized[0] == {"query": "a", "response": "A", "unused": 1}
    canonical = ResponsePreprocessor.remove_useless_columns(
        Dataset.from_dict({"messages": [[{"role": "user", "content": "q"}]], "unused": [1]})
    )
    assert canonical.column_names == ["messages"]

    preprocessor = MessagesPreprocessor(traceback_limit=None)
    encoded = preprocessor.batched_preprocess(
        {
            "__@messages": [
                [{"role": "human", "content": "question"}, {"role": "gpt", "content": "answer"}],
                [{"role": "alien", "content": "discard this malformed row"}],
                [{"role": "user", "content": "second"}, {"role": "assistant", "content": "reply"}],
            ],
            "__#source": ["alpha", "beta", "gamma"],
        },
        strict=False,
        ignore_max_length_error=True,
    )
    assert encoded["messages"] == [
        [{"role": "user", "content": "question"}, {"role": "assistant", "content": "answer"}],
        [{"role": "user", "content": "second"}, {"role": "assistant", "content": "reply"}],
    ]
    assert encoded["source"] == ["alpha", "gamma"]
    with pytest.raises(AssertionError, match="message"):
        MessagesPreprocessor().batched_preprocess(
            {"messages": [[{"role": "alien", "content": "bad"}]]},
            strict=True,
            ignore_max_length_error=True,
        )


def test_sequential_packing_preserves_order_and_context_alignment_budget():
    packs, carry = packing.calculate_matched_group(
        [(0, 4), (1, 5), (2, 4), (3, 2)], 10, is_finished=False, strategy="sequential"
    )
    assert packs == [[(0, 4), (1, 5)]] and carry == [(2, 4), (3, 2)]
    final, remainder = packing.calculate_matched_group(
        carry, 10, is_finished=True, strategy="sequential"
    )
    assert final == [[(2, 4), (3, 2)]] and remainder == []
    assert packing._round_up_length(9, 4) == 12
    assert packing._round_up_length(8, 4) == 8
    with pytest.raises(ValueError, match="must be positive"):
        packing._round_up_length(1, 0)

    from queue import Queue

    output = Queue()
    packing.PackingDataset.create_packed_idx(
        2,
        5,
        [4, 4, 2, 2],
        output,
        packing_length=8,
        packing_strategy="sequential",
    )
    rank, groups, count = output.get_nowait()
    assert (rank, groups, count) == (2, [[(5, 4), (6, 4)], [(7, 2), (8, 2)]], 4)
    assert output.get_nowait() == (2, [], -1)


def test_packing_cache_roundtrips_and_rejects_stale_or_corrupt_indices(tmp_path):
    source = Dataset.from_dict({"lengths": [2, 3, 4], "value": ["a", "b", "c"]})
    target = tmp_path / "packing" / "packed.pkl"
    packed = packing.PackingDataset.__new__(packing.PackingDataset)
    packed.packing_cache_file = str(target)
    packed.packing_cache_key = "manifest-v1"
    packed.dataset = source
    packed.packed_idx = [[0, 1], [2]]
    packed.packed_length = [5, 4]
    packed._save_packing_cache()

    restored = packing.PackingDataset.__new__(packing.PackingDataset)
    restored.packing_cache_file = str(target)
    restored.packing_cache_key = "manifest-v1"
    restored.dataset = source
    assert restored._load_packing_cache() is True
    assert restored.packed_idx == [[0, 1], [2]]
    assert restored.packed_length == [5, 4]

    restored.packing_cache_key = "manifest-v2"
    assert restored._load_packing_cache() is False
    restored.packing_cache_key = "manifest-v1"
    restored.dataset = Dataset.from_dict({"lengths": [2], "value": ["a"]})
    assert restored._load_packing_cache() is False
    target.write_bytes(b"truncated pickle")
    restored.dataset = source
    assert restored._load_packing_cache() is False
