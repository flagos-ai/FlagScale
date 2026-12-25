# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Numerical contracts for the exported Qwen decoder implementations on CPU."""

import pytest
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast

from tools.checkpoint.qwen3_engram.modeling_hf import modeling_qwen3engram as engram


@pytest.fixture(autouse=True)
def deterministic_weights():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(3)
        yield


def tiny_config():
    return dict(
        vocab_size=16,
        hidden_size=16,
        head_dim=4,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=24,
        max_position_embeddings=32,
        attn_implementation="eager",
        pad_token_id=0,
        use_cache=False,
    )


@pytest.fixture
def engram_config(tmp_path):
    # A local vocabulary with a deliberate collision after accent/case normalization.
    vocab = {"[PAD]": 0, "one": 1, "two": 2, "THREE": 3, "three": 4, "Óne": 5, "[UNK]": 6}
    tokenizer = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, unk_token="[UNK]", pad_token="[PAD]"
    ).save_pretrained(tmp_path)
    return engram.Qwen3EngramConfig(
        **tiny_config(),
        tokenizer_name_or_path=str(tmp_path),
        engram_layer_ids=[1],
        emb_size_enngram=8,
        num_engram_heads=2,
        pad_id=0,
        kernel_size=2,
        max_ngram_size=3,
    )


@torch.no_grad()
def test_engram_local_tokenizer_and_causal_prefix(engram_config):
    model = engram.Qwen3EngramForCausalLM(engram_config).eval()
    memory = model.model.layers[1].engram
    mapping = memory.hash_mapping
    ids = torch.tensor([[1, 2, 3, 4, 5]])
    aliases = torch.tensor([[5, 2, 4, 3, 1]])
    compressed = mapping.compressed_tokenizer
    assert len(compressed) == 5
    assert compressed([[-1, 1, 5, 99]]).tolist() == [[-1, 1, 1, 99]]
    torch.testing.assert_close(compressed(ids), compressed(aliases))
    indices = mapping.hash(ids, 1)
    assert indices.shape == (1, 5, 4)
    torch.testing.assert_close(indices, torch.from_numpy(mapping.hash(aliases.tolist(), 1)))
    sizes = torch.tensor(mapping.vocab_size_across_layers[1]).flatten()
    assert (indices >= 0).all() and (indices < sizes).all()
    assert len(sizes.unique()) == 4
    offsets = sizes.cumsum(0) - sizes
    expected = memory.multi_head_embedding.embedding.weight[indices + offsets]
    torch.testing.assert_close(memory.multi_head_embedding(indices), expected)
    output = model(ids, labels=ids)
    torch.testing.assert_close(output.loss, F.cross_entropy(output.logits[0, :-1], ids[0, 1:]))
    prefix = model(ids[:, :4], logits_to_keep=2)
    torch.testing.assert_close(prefix.logits, output.logits[:, 2:4])
    with pytest.raises(ValueError, match="exactly one"):
        model.model()


@torch.no_grad()
def test_dilated_short_conv_cannot_mix_heads_or_future_tokens():
    conv = engram.ShortConv(hidden_size=2, kernel_size=2, dilation=2, hc_mult=2, activation=False)
    conv.conv.weight.copy_(torch.tensor([[[1.0, 0.0]], [[1.0, 0.0]], [[0.0, 2.0]], [[0.0, 2.0]]]))
    x = torch.arange(1, 17, dtype=torch.float).reshape(1, 4, 2, 2)
    out = conv(x)
    normed = F.rms_norm(x, (2,), eps=1e-5)
    torch.testing.assert_close(out[:, :2, 0], torch.zeros(1, 2, 2))
    torch.testing.assert_close(out[:, 2:, 0], normed[:, :2, 0])
    torch.testing.assert_close(out[:, :, 1], 2 * normed[:, :, 1])
