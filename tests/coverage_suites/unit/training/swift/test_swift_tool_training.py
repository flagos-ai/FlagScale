# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.
"""Offline supervision checks for Swift tool-use and reasoning conversations."""

import json

import pytest
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from megatron.data.swift import SwiftSFTConfig, build_swift_sft_collator, sft_dataset
from megatron.data.swift.agent_template import agent_template_map


@pytest.fixture
def make_template(tmp_path):
    vocab = {ch: i for i, ch in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    raw = Tokenizer(models.BPE(vocab, []))
    raw.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    raw.decoder = decoders.ByteLevel()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=raw,
        eos_token="<|im_end|>",
        pad_token="<|pad|>",
        additional_special_tokens=[
            "<|im_start|>",
            "<｜begin▁of▁sentence｜>",
            "<｜end▁of▁sentence｜>",
            "<｜User｜>",
            "<｜Assistant｜>",
        ],
    )
    tokenizer.save_pretrained(tmp_path)
    (tmp_path / "config.json").write_text('{"model_type":"qwen2","max_position_embeddings":4096}')

    def build(name="qwen3", **kwargs):
        config = SwiftSFTConfig(
            model_dir=str(tmp_path),
            model_type=name,
            template=name,
            add_non_thinking_prefix=False,
            **kwargs,
        )
        return sft_dataset._build_template(config)

    return build


def message(role, content, **kwargs):
    return {"role": role, "content": content, **kwargs}


def targets(template, row):
    return template.tokenizer.decode([token for token in row["labels"] if token != -100])


@pytest.mark.parametrize(
    "name,marker,result",
    [
        ("qwen3", "<tool_call>", "<tool_response>\n晴\n</tool_response>"),
        (
            "deepseek_v3_1",
            "<｜tool▁calls▁begin｜>",
            "<｜tool▁output▁begin｜>晴<｜tool▁output▁end｜>",
        ),
        ("deepseek_v4_flash", "<｜DSML｜tool_calls>", "<tool_result>晴</tool_result>"),
    ],
)
def test_parallel_calls_roundtrip_and_mask_tool_results(make_template, name, marker, result):
    template = make_template(name)
    calls = [
        {"name": "weather", "arguments": {"city": "北京", "days": 2, "hourly": False}},
        {"name": "convert", "arguments": {"values": [1, 2], "unit": "C"}},
    ]
    sample = {
        "tools": [
            {"name": "weather", "description": "Get weather"},
            {"type": "function", "function": {"name": "convert", "description": "Convert units"}},
        ],
        "messages": [
            message("system", "Use live data"),
            message("user", "Forecast?"),
            message(
                "assistant",
                None,
                tool_calls=[{"type": "function", "function": call} for call in calls],
            ),
            message("tool", "晴"),
            message("tool", "25 degrees"),
            message("assistant", "Sunny."),
        ],
    }
    row = template.encode(sample)
    rendered = template.tokenizer.decode(row["input_ids"])
    supervised = targets(template, row)
    assert "Get weather" in rendered and "Convert units" in rendered
    assert (
        rendered.index(marker, rendered.index("Forecast?"))
        < rendered.index(result)
        < rendered.index("25 degrees")
        < rendered.index("Sunny.")
    )
    assert marker in supervised and "Sunny." in supervised
    for masked in ["Forecast?", "Get weather", "晴", "25 degrees"]:
        assert masked not in supervised
    parsed = template.agent_template.get_toolcall(supervised)
    assert [{"name": f.name, "arguments": json.loads(f.arguments)} for f in parsed] == calls
    assert sample["messages"][2]["content"] is None


def test_hermes_weighted_calls_do_not_double_count_tokens(make_template):
    template = make_template(loss_scale="hermes+ignore_empty_think", context_parallel_size=2)
    sample = {
        "messages": [
            message("user", "Time?"),
            message("tool_call", {"name": "clock", "arguments": {}}),
            message("tool_response", "12:00"),
            message("assistant", "<think>\n\n</think>\n\nnoon"),
        ]
    }
    row = template.encode(sample, return_length=True)
    call = '<tool_call>\n{"name": "clock", "arguments": {}}\n</tool_call>'
    suffix = "<|im_end|>\n"
    expected = call + suffix + "noon" + suffix
    assert targets(template, row) == expected
    batch = build_swift_sft_collator(template, padding_to=256)([row])
    mask = batch["loss_mask"]
    weights = batch["loss_scale"]
    assert torch.equal(mask, (weights > 0).float())
    assert mask.sum().item() == len(template.tokenizer.encode(expected, add_special_tokens=False))
    assert template.tokenizer.decode(batch["labels"][weights == 2].tolist()) == call
    assert (
        template.tokenizer.decode(batch["labels"][weights == 1].tolist())
        == suffix + "noon" + suffix
    )
    assert weights.sum().item() == mask.sum().item() + len(call)


@pytest.mark.parametrize("name", ["hermes", "hunyuan_hermes", "deepseek_v3_1", "deepseek_v4"])
def test_react_compatibility_preserves_observation_boundaries(name):
    agent = agent_template_map[name]()
    action = 'Action: search\nAction Input: {"q": "time"}'
    parsed = agent.get_toolcall(action)
    assert [(f.name, json.loads(f.arguments)) for f in parsed] == [("search", {"q": "time"})]
    assistant, result = agent._format_tool_responses(
        action, [message("tool", "first"), message("tool", "second\n")]
    )
    assert assistant == action + "\nObservation:"
    assert "".join(result) == "first\nObservation:second\n"


def test_standalone_results_require_a_query_and_remain_unsupervised(make_template):
    template = make_template()
    messages = [message("tool", "one"), message("tool", "two"), message("assistant", "answer")]
    with pytest.raises(ValueError, match="must follow a user"):
        template.encode({"messages": messages})
    row = template.encode({"messages": [message("user", "query"), *messages]})
    rendered = template.tokenizer.decode(row["input_ids"])
    assert (
        "query<|im_end|>\n<|im_start|>user\n<tool_response>\none\n</tool_response>\n<tool_response>\ntwo\n</tool_response>"
        in rendered
    )
    assert targets(template, row) == "answer<|im_end|>\n"


@pytest.mark.parametrize(
    "level,prefix",
    [("max", "Beyond maximum"), ("high", "Absolute maximum"), ("low", None), ("unknown", None)],
)
def test_flash_reasoning_prefix_and_supervision_boundary(make_template, monkeypatch, level, prefix):
    monkeypatch.setenv("THINK_IN_PROMPT", "1")
    monkeypatch.setenv("REASONING_EFFORT", "low")
    template = make_template("deepseek_v4_flash")
    sample = {
        "messages": [
            message("system", "Compute."),
            message("user", "2+2"),
            message("assistant", "<think>sum</think>4"),
        ],
        "chat_template_kwargs": {"reasoning_effort": level},
    }
    row = template.encode(sample)
    rendered = template.tokenizer.decode(row["input_ids"])
    if prefix:
        assert rendered.startswith("<｜begin▁of▁sentence｜>Reasoning Effort: " + prefix)
    else:
        assert rendered.startswith("<｜begin▁of▁sentence｜>Compute.")
    assert rendered.endswith("<｜Assistant｜><think>sum</think>4<｜end▁of▁sentence｜>")
    assert targets(template, row) == "sum</think>4<｜end▁of▁sentence｜>"


@pytest.mark.parametrize("tools", [False, True])
def test_last_round_only_keeps_history_reasoning_for_tool_use(make_template, tools):
    template = make_template("deepseek_v4", loss_scale="last_round+ignore_empty_think")
    sample = {
        "messages": [
            message("user", "weather"),
            message("assistant", "<think>check forecast</think>rain"),
            message("user", "pack?"),
            message("assistant", "</think>umbrella"),
        ],
        "tools": json.dumps({"name": "forecast", "description": "weather"}) if tools else None,
    }
    row = template.encode(sample)
    rendered = template.tokenizer.decode(row["input_ids"])
    assert ("check forecast" in rendered) == tools
    assert "rain" in rendered
    assert targets(template, row) == "umbrella<｜end▁of▁sentence｜>"


def test_jinja_prompt_removes_pending_reply_and_restores_training_mode_on_error(make_template):
    from megatron.data.swift._protocol import InferRequest
    from megatron.data.swift.template import MaxLengthError, get_template

    tokenizer = make_template().tokenizer
    tokenizer.chat_template = (
        "{% for m in messages %}{{m.role}}={{m.content}};{% endfor %}"
        "{% if tools %}{{tools[0].function.name}};{% endif %}"
        "{% if add_generation_prompt %}assistant={% if enable_thinking %}<think>{% endif %}{% endif %}"
    )
    template = get_template(
        tokenizer, template_backend="jinja", default_system="Ready", max_length=64
    )
    template.set_mode("train")
    req = InferRequest(
        messages=[message("user", "clock?"), message("assistant", None)],
        tools=[{"name": "time", "description": "clock"}],
        chat_template_kwargs={"enable_thinking": True},
    )
    with pytest.raises(MaxLengthError), template.generate_context():
        row = template.encode(req)
        assert "labels" not in row
        assert (
            tokenizer.decode(row["input_ids"]) == "system=Ready;user=clock?;time;assistant=<think>"
        )
        template.encode({"messages": [message("user", "q" * 100)]})
    assert template.mode == "train"
    assert req.messages[-1] == message("assistant", None)
    train = template.encode({"messages": [message("user", "clock?"), message("assistant", "12")]})
    assert train["labels"] == [-100, *train["input_ids"][1:]]
    assert tokenizer.decode(train["input_ids"]) == "system=Ready;user=clock?;assistant=12;"


def test_hunyuan_groups_tool_calls_and_supports_fenced_arguments(make_template):
    from megatron.data.swift.template import get_template

    template = get_template(
        make_template().tokenizer, agent_template="hunyuan_hermes", add_non_thinking_prefix=False
    )
    template.set_mode("train")
    calls = [{"name": "clock", "arguments": {}}, {"name": "day", "arguments": {"offset": 1}}]
    row = template.encode(
        {
            "tools": [
                {"name": "clock", "description": "time"},
                {"name": "day", "description": "date"},
            ],
            "messages": [
                message("system", "Be brief."),
                message("user", "date and time?"),
                *(message("tool_call", call) for call in calls),
                message("tool", "noon"),
                message("tool", "Monday"),
                message("assistant", "Monday at noon"),
            ],
        }
    )
    rendered = template.tokenizer.decode(row["input_ids"])
    assert "Be brief.\n\n# Tools" in rendered
    assert (
        "<tool_responses><tool_response>noon</tool_response>\n<tool_response>Monday</tool_response></tool_responses>"
        in rendered
    )
    supervised = targets(template, row)
    assert (
        supervised.startswith("<tool_calls>\n<tool_call>") and "<tool_response>" not in supervised
    )
    functions = template.agent_template.get_toolcall(supervised)
    assert [{"name": f.name, "arguments": json.loads(f.arguments)} for f in functions] == calls
    fenced = template.agent_template.get_toolcall(
        '<tool_call>day\n```json\n{"offset": 1}\n```</tool_call>'
    )
    assert [(f.name, json.loads(f.arguments)) for f in fenced] == [("day", {"offset": 1})]
