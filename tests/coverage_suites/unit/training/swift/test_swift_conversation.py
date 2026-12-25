# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.
"""Preserve conversation boundaries and supervision when expanding multimodal prompts."""

import pytest
import torch

from megatron.data.swift.template.template_inputs import StdTemplateInputs
from megatron.data.swift.template.utils import (
    align_image_inputs,
    findall,
    get_last_user_round,
    history_to_messages,
    messages_to_history,
    split_str_parts_by,
)


def test_pending_tool_result_roundtrips_without_inventing_a_reply():
    history = [["weather?", "checking"], ["rain", None]]
    roles = [["user", "assistant"], ["tool", "assistant"]]
    messages = history_to_messages(history, system="be concise", roles=roles)
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "tool"]
    assert get_last_user_round(messages) == 3
    assert messages_to_history(messages) == {
        "system": "be concise",
        "history": history[:1],
        "history_roles": roles[:1],
        "query": "rain",
        "query_role": "tool",
        "response": None,
    }
    assert len(messages) == 4


@pytest.mark.parametrize("roles", [["assistant", "user"], ["user", "tool"]])
def test_invalid_chat_order_is_not_accepted_as_a_training_pair(roles):
    with pytest.raises(AssertionError):
        messages_to_history([{"role": role, "content": "x"} for role in roles])


def test_media_placeholders_and_tool_payload_keep_order_and_source_unchanged():
    content = [
        {"type": "text", "text": "compare "},
        {"type": "image_url", "image_url": {"url": "left.png"}},
        {"type": "image", "image": "right.png"},
        {"type": "audio_url", "audio_url": "speech.wav"},
        {"type": "video", "video": "clip.mp4"},
    ]
    raw = {
        "messages": [
            {"role": "system", "content": "describe"},
            {"role": "user", "content": content},
            {"role": "tool_response", "content": {"count": 2}},
        ]
    }
    row = StdTemplateInputs.from_dict(raw)
    assert row.system == "describe" and row.is_multimodal
    assert row.images == ["left.png", "right.png"]
    assert row.audios == ["speech.wav"] and row.videos == ["clip.mp4"]
    assert row.messages[0]["content"] == "compare <image><image><audio><video>"
    assert row.messages[1] == {"role": "tool", "content": '{"count": 2}'}
    assert raw["messages"][1]["content"] == content and len(raw["messages"]) == 3
    with pytest.raises(AssertionError, match="images"):
        StdTemplateInputs.from_dict(dict(raw, images=["duplicate.png"]))


def test_image_expansion_does_not_shift_answer_supervision():
    inputs = [1, 99, 2, 99, 3, 4]
    expanded = torch.tensor([1, 81, 82, 2, 83, 84, 85, 3, 4])
    ids, labels = align_image_inputs(inputs, [-100, -100, 2, -100, 3, 4], expanded, 99)
    assert ids == expanded.tolist()
    assert labels == [-100, -100, -100, 2, -100, -100, -100, 3, 4]
    assert findall(ids, [3, 4]) == [7]
    assert inputs == [1, 99, 2, 99, 3, 4]
    with pytest.raises(ValueError, match="new_input_ids"):
        align_image_inputs(inputs, None, [42, 81, 82, 2], 99)


def test_splitting_tagged_text_is_lossless_even_for_multiline_tool_result():
    text = "a[img][img]b"
    assert split_str_parts_by(text, ["[img]"]) == [
        {"key": "", "content": "a"},
        {"key": "[img]", "content": ""},
        {"key": "[img]", "content": "b"},
    ]
    pattern = r"<tool>.*?</tool>"
    parts = split_str_parts_by("<tool>a\nb</tool>answer", [pattern], regex_mode=True)
    assert parts == [
        {"key": pattern, "content": "<tool>a\nb</tool>"},
        {"key": "", "content": "answer"},
    ]
