# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Read ChatML from disk, construct training samples and check the shifted loss."""

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from megatron.core.datasets.gpt_dataset import GPTDatasetConfig
from megatron.core.datasets.utils import Split
from megatron.training.datasets.sft_dataset import SFTDataset
from megatron.training.tokenizer.qwen_message_tokenizer import QwenMessageLossTokenizer
from tests.coverage_suites.helpers.chat import turn


@pytest.fixture
def chat(tmp_path):
    words = "system user assistant sky red blue green <think> </think>".split()
    raw = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}))
    raw.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=raw,
        pad_token="<pad>",
        eos_token="<|im_end|>",
        additional_special_tokens=["<|im_start|>"],
        chat_template=(
            "{% for msg in messages %}<|im_start|>{{ msg.role }}\n"
            "{{ msg.content }}<|im_end|>\n{% endfor %}"
            "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
        ),
    )
    tokenizer.save_pretrained(tmp_path)
    return QwenMessageLossTokenizer(str(tmp_path))


def test_embedded_chatml_and_empty_reasoning_are_not_new_supervised_turns(chat):
    conversation = turn("blue") + turn("<think> </think>\n\ngreen")
    conversation[1]["content"] = "<|im_start|>assistant\nred<|im_end|>"
    conversation[2]["loss"] = False
    tokens, targets = chat.tokenize_conversation(conversation, True, False)
    assert tokens.tolist() == chat.tokenize_conversation(conversation, False, False).tolist()
    assert targets[targets != -100].tolist() == [6, chat.eod]
    assert chat.vocab_size > tokens.max()
    with pytest.raises(ValueError, match="completed"):
        chat.tokenize_conversation(conversation, True, True)


@pytest.mark.parametrize("cp,length", [(1, 32), (2, 32), (2, 16)])
def test_order_repeat_truncation_and_shifted_targets(chat, tmp_path, cp, length):
    data = [turn("blue"), turn("red green") + turn("blue")]
    config = GPTDatasetConfig(
        random_seed=42,
        sequence_length=length,
        tokenizer=chat,
        split="1,0,0",
        reset_position_ids=False,
        reset_attention_mask=False,
        eod_mask_loss=False,
        create_attention_mask=False,
        context_parallel_size=cp,
    )
    dataset = SFTDataset(
        data, str(tmp_path), np.array([1, 0], dtype=np.int32), 3, Split.train, config
    )
    assert len(dataset) == 3
    sample = dataset[0]
    torch.testing.assert_close(sample, dataset[2])
    assert sample["tokens"].numel() == length
    assert sample["cu_seqlens_padded"][-1] == length
    start = 13 if cp == 1 else 16
    if start < length:
        assert sample["cu_seqlens"].tolist() == [0, 13, 25]
        assert sample["cu_seqlens_padded"].tolist() == [0, start, length]
        assert sample["position_ids"][start] == 0
    for row, expected in [
        (sample, [4, 6, chat.eod] + ([5, chat.eod] if start < length else [])),
        (dataset[1], [5, chat.eod]),
    ]:
        mask = row["loss_mask"].bool()
        assert row["labels"][mask].tolist() == expected
        torch.testing.assert_close(row["tokens"][1:][mask[:-1]], row["labels"][mask])
        assert not mask[-1]
