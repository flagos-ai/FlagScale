# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from tools.datasets.qwenvl.data.dataset_helpers import IGNORE_IDX, TaskEncoder, encode_tool_chat


def tool_record():
    def call(index):
        function = {"name": "area", "arguments": {"id": index}}
        return {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"type": "function", "function": function}],
        }

    return {
        "input_format": "llamafactory",
        "tools": [{"type": "function", "function": {"name": "area"}}],
        "conversations": [
            {"role": "user", "content": "Compare the areas."},
            call(1),
            {"role": "tool", "content": "42"},
            call(2),
            {"role": "tool", "content": "17"},
            {"role": "assistant", "content": "The first is larger."},
        ],
    }


@pytest.fixture
def encoder():
    encoder = TaskEncoder.__new__(TaskEncoder)
    encoder.seq_len = 32
    encoder.merge_size = 2
    encoder.tokenizer = Mock(image_token_id=98, video_token_id=99)
    encoder.tokenizer.encode.return_value = [98, 99]
    return encoder


@pytest.mark.parametrize("serialize", [False, True])
def test_only_calls_and_final_reply_are_targets(encoder, serialize):
    data = tool_record()
    # Schema, user, call, observation, call, observation, answer + EOS, newline.
    encoder.tokenizer.apply_chat_template.return_value = {
        "input_ids": np.arange(9)[None, :],
        "assistant_masks": [[0, 0, 1, 0, 1, 0, 1, 1, 0]],
    }
    sample = SimpleNamespace(
        __key__="tools",
        __restore_key__=("shard", 42),
        __subflavor__=None,
        __sources__=None,
        __subflavors__={},
        imgs=[],
        videos=[],
        conversation=json.dumps(data) if serialize else data,
    )
    encoded = encoder.encode_chatml(sample)
    assert encoded.__restore_key__ == sample.__restore_key__
    encoder.tokenizer.apply_chat_template.assert_called_once_with(
        data["conversations"],
        tools=data["tools"],
        tokenize=True,
        return_dict=True,
        return_assistant_tokens_mask=True,
        return_tensors="np",
    )
    np.testing.assert_array_equal(encoded.text, np.arange(9))
    masked = IGNORE_IDX
    np.testing.assert_array_equal(
        encoded.target, [masked, 2, masked, 4, masked, 6, 7, masked, masked]
    )


@pytest.mark.parametrize("mask", [[0, 0, 0], [0, 1, 0], [1, 0, 1, 0, 1]])
def test_missing_or_incomplete_template_generation_spans(mask):
    tokenizer = Mock()
    tokenizer.apply_chat_template.return_value = {
        "input_ids": np.arange(3)[None, :],
        "assistant_masks": [mask],
    }
    data = tool_record()
    with pytest.raises(ValueError, match="generation span"):
        encode_tool_chat(tokenizer, data["conversations"], data["tools"])


def test_plain_chatml_keeps_existing_dialogue_path(encoder):
    turns = [{"from": "human", "value": "Q"}, {"from": "gpt", "value": "A"}]
    sample = SimpleNamespace(
        __key__="plain",
        __restore_key__=("shard", 43),
        __subflavor__=None,
        __sources__=None,
        __subflavors__={},
        imgs=[],
        videos=[],
        conversation={"input_format": "llamafactory", "conversations": turns},
    )
    encoder._encode_dialogue = Mock(
        return_value=(np.arange(3), np.array([IGNORE_IDX, IGNORE_IDX, 2]))
    )
    encoded = encoder.encode_chatml(sample)
    encoder._encode_dialogue.assert_called_once_with(turns, sample)
    np.testing.assert_array_equal(encoded.target, [IGNORE_IDX, 2, IGNORE_IDX])
