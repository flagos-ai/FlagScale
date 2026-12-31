# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Offline numerical checks for the Qwen3 Hugging Face checkpoint export."""

from importlib.util import find_spec, module_from_spec

import pytest
import torch
import torch.nn.functional as F
import transformers.utils


@pytest.fixture(scope="module")
def qwen():
    # Transformers 4.57 folded LossKwargs into TransformersKwargs. Limit the
    # typing alias to this import and leave the normal module cache untouched.
    spec = find_spec("tools.checkpoint.qwen3.modeling_hf.modeling_qwen3")
    module = module_from_spec(spec)
    with pytest.MonkeyPatch.context() as patch:
        if not hasattr(transformers.utils, "LossKwargs"):
            patch.setattr(
                transformers.utils,
                "LossKwargs",
                transformers.utils.TransformersKwargs,
                raising=False,
            )
        spec.loader.exec_module(module)
    return module


@pytest.fixture(autouse=True)
def deterministic_weights():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(3)
        yield


def tiny_config(qwen, *, attn_implementation="eager", **kwargs):
    return qwen.Qwen3Config(
        vocab_size=16,
        hidden_size=16,
        head_dim=4,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=24,
        max_position_embeddings=32,
        attn_implementation=attn_implementation,
        pad_token_id=0,
        use_cache=False,
        **kwargs,
    )


@torch.no_grad()
def test_cached_decode_reproduces_full_logits_and_causal_mask(qwen):
    model = qwen.Qwen3ForCausalLM(tiny_config(qwen)).eval()
    ids = torch.tensor([[1, 2, 3, 4]])
    output = model(ids, labels=ids, output_attentions=True, output_hidden_states=True)
    expected = F.cross_entropy(output.logits[0, :-1], ids[0, 1:])
    torch.testing.assert_close(output.loss, expected)
    assert len(output.hidden_states) == 3
    assert len(output.attentions) == 2
    for prob in output.attentions:
        assert prob.shape == (1, 4, 4, 4)
        assert not prob.triu(1).any()
        torch.testing.assert_close(prob.sum(-1), torch.ones(1, 4, 4))
    prefix = model(ids[:, :3], use_cache=True)
    decoded = model(ids[:, 3:], past_key_values=prefix.past_key_values, use_cache=True)
    assert decoded.past_key_values.get_seq_length() == 4
    torch.testing.assert_close(decoded.logits, output.logits[:, 3:])
    embeddings = model.get_input_embeddings()(ids)
    torch.testing.assert_close(
        model(inputs_embeds=embeddings, logits_to_keep=2).logits, output.logits[:, 2:]
    )
    with pytest.raises(ValueError, match="exactly one"):
        model(ids, inputs_embeds=embeddings)
    with pytest.raises(ValueError, match="Cache"):
        model(ids, past_key_values=())


@torch.no_grad()
def test_sequence_head_pools_last_nonpadding_token(qwen):
    model = qwen.Qwen3ForSequenceClassification(tiny_config(qwen, num_labels=3)).eval()
    ids = torch.tensor([[0, 1, 2], [1, 2, 0]])
    labels = torch.tensor([2, 0])
    out = model(ids, attention_mask=ids.ne(0).long(), output_hidden_states=True, labels=labels)
    torch.testing.assert_close(out.loss, F.cross_entropy(out.logits, labels))
    hidden = out.hidden_states[-1]
    torch.testing.assert_close(out.logits, model.score(hidden[[0, 1], [2, 1]]))
    torch.testing.assert_close(out.logits[0], out.logits[1])


@torch.no_grad()
def test_token_and_span_head_losses(qwen):
    ids = torch.tensor([[1, 2, 3, 4]])
    labels = torch.tensor([[0, 1, -100, 2]])
    tagger = qwen.Qwen3ForTokenClassification(tiny_config(qwen, num_labels=3)).eval()
    tagged = tagger(ids, labels=labels)
    torch.testing.assert_close(tagged.loss, F.cross_entropy(tagged.logits[0], labels[0]))
    reader = qwen.Qwen3ForQuestionAnswering(tiny_config(qwen)).eval()
    start, end = torch.tensor([1]), torch.tensor([2])
    out = reader(ids, start_positions=start, end_positions=end)
    expected = (F.cross_entropy(out.start_logits, start) + F.cross_entropy(out.end_logits, end)) / 2
    torch.testing.assert_close(out.loss, expected)


@torch.no_grad()
def test_sliding_window_masks_old_and_future_keys(qwen):
    config = tiny_config(qwen, use_sliding_window=True, sliding_window=2, max_window_layers=0)
    model = qwen.Qwen3ForCausalLM(config).eval()
    ids = torch.tensor([[1, 2, 3, 4]])
    expected = torch.ones(4, 4, dtype=torch.bool).tril().triu(-1)
    output = model(ids, output_attentions=True)
    assert len(output.attentions) == 2
    for prob in output.attentions:
        torch.testing.assert_close(prob > 0, expected.expand_as(prob))


def test_gradient_checkpointing_disables_cache_and_preserves_gradients(qwen):
    model = qwen.Qwen3ForCausalLM(tiny_config(qwen)).train()
    ids = torch.tensor([[1, 2, 3, 4]])
    model(ids, labels=ids).loss.backward()
    embedding = model.get_input_embeddings().weight
    expected = embedding.grad.clone()
    assert expected.abs().sum() > 0
    model.zero_grad(set_to_none=True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    trained = model(ids, labels=ids, use_cache=True)
    assert trained.past_key_values is None
    trained.loss.backward()
    torch.testing.assert_close(embedding.grad, expected)


@torch.no_grad()
def test_sdpa_matches_eager_attention_with_and_without_padding(qwen):
    model = qwen.Qwen3ForCausalLM(tiny_config(qwen, attn_implementation="sdpa")).eval()
    ids = torch.tensor([[1, 2, 3, 4]])
    for mask in (None, torch.tensor([[1, 1, 0, 1]])):
        logits = model(ids, attention_mask=mask).logits
        # Requesting attention weights forces the export to fall back to eager.
        eager = model(ids, attention_mask=mask, output_attentions=True)
        assert len(eager.attentions) == 2
        torch.testing.assert_close(logits, eager.logits)
