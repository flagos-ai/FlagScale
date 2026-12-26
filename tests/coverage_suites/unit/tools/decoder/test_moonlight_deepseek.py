# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the Moonlight DeepSeek V3 checkpoint implementation."""

import math

import pytest
import torch
import torch.nn.functional as F

from tools.checkpoint.deepseek_v3.moonlight_deepseek import modeling_deepseek as deepseek


@pytest.fixture(autouse=True)
def deterministic_weights():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(7)
        yield


def tiny_config(*, q_lora_rank=4, **kwargs):
    return deepseek.DeepseekV3Config(
        vocab_size=16,
        hidden_size=16,
        intermediate_size=24,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        q_lora_rank=q_lora_rank,
        kv_lora_rank=4,
        qk_rope_head_dim=4,
        qk_nope_head_dim=4,
        v_head_dim=4,
        n_routed_experts=6,
        n_group=3,
        topk_group=1,
        num_experts_per_tok=2,
        moe_intermediate_size=8,
        max_position_embeddings=4,
        pad_token_id=0,
        attn_implementation="eager",
        use_cache=False,
        **kwargs,
    )


@pytest.mark.parametrize("q_lora_rank", [None, 4])
@torch.no_grad()
def test_causal_decoder_preserves_prefix_and_shifts_labels(q_lora_rank):
    config = tiny_config(q_lora_rank=q_lora_rank, first_k_dense_replace=1)
    model = deepseek.DeepseekV3ForCausalLM(config).eval()
    # This parameter normally comes from the checkpoint and starts uninitialized.
    model.get_decoder().layers[1].mlp.gate.e_score_correction_bias.zero_()
    ids = torch.tensor([[1, 2, 3, 4]])
    labels = torch.tensor([[1, 2, -100, 4]])
    out = model(ids, labels=labels, output_hidden_states=True, output_attentions=True)
    assert len(out.hidden_states) == 3
    assert len(out.attentions) == 2
    for probs in out.attentions:
        assert probs.shape == (1, 2, 4, 4)
        assert not probs.triu(1).any()
        torch.testing.assert_close(probs.sum(-1), torch.ones(1, 2, 4))
    torch.testing.assert_close(out.loss, F.cross_entropy(out.logits[0, :-1], labels[0, 1:]))
    torch.testing.assert_close(out.logits, model.get_output_embeddings()(out.hidden_states[-1]))
    embeddings = model.get_input_embeddings()(ids[:, :3])
    (prefix,) = model(inputs_embeds=embeddings, return_dict=False)
    torch.testing.assert_close(prefix, out.logits[:, :3])
    with pytest.raises(ValueError, match="both input_ids and inputs_embeds"):
        model(ids[:, :3], inputs_embeds=embeddings)
    with pytest.raises(ValueError, match="either input_ids or inputs_embeds"):
        model()


@torch.no_grad()
def test_group_bias_changes_routing_but_not_expert_weights():
    config = tiny_config()
    moe = deepseek.DeepseekV3MoE(config).eval()
    tokens = torch.eye(config.hidden_size)[:2]
    scores = torch.tensor([[0.9, 0.4, 0.6, 0.5, 0.2, 0.1], [0.7, 0.8, 0.1, 0.2, 0.4, 0.6]])
    moe.gate.weight[:, :2].copy_(scores.logit().T)
    # For the first token the correction makes group 1 outrank group 0.
    moe.gate.e_score_correction_bias.copy_(torch.tensor([0, 0, 0.3, 0, 0, 0]))
    inputs = tokens.unsqueeze(0)
    chosen, weights = moe.gate(inputs)
    torch.testing.assert_close(chosen.sort().values, torch.tensor([[2, 3], [0, 1]]))
    selected = scores.gather(1, chosen)
    expected_weights = config.routed_scaling_factor * selected / selected.sum(-1, keepdim=True)
    torch.testing.assert_close(weights, expected_weights)
    # Compare the batched dispatch and scatter against one expert at a time.
    expected = moe.shared_experts(tokens)
    for row, token in enumerate(tokens):
        for expert, weight in zip(chosen[row].tolist(), expected_weights[row], strict=True):
            expected[row] += weight * moe.experts[expert](token)
    torch.testing.assert_close(moe(inputs), expected.unsqueeze(0))


@pytest.mark.parametrize(
    ("num_labels", "labels", "loss_fn"),
    [
        (1, torch.tensor([[0.2], [-0.1]]), F.mse_loss),
        (3, torch.tensor([1, 2]), F.cross_entropy),
        (2, torch.tensor([[0.0, 1.0], [1.0, 1.0]]), F.binary_cross_entropy_with_logits),
    ],
)
@torch.no_grad()
def test_classification_pools_before_padding_and_selects_loss(num_labels, labels, loss_fn):
    model = deepseek.DeepseekV3ForSequenceClassification(tiny_config(num_labels=num_labels)).eval()
    ids = torch.tensor([[1, 2, 0, 0], [3, 4, 5, 6]])
    out = model(ids, attention_mask=ids.ne(0).long(), output_hidden_states=True, labels=labels)
    expected = model.score(out.hidden_states[-1][[0, 1], [1, 3]])
    torch.testing.assert_close(out.logits, expected)
    torch.testing.assert_close(out.loss, loss_fn(expected, labels))


@torch.no_grad()
def test_generation_prepares_only_uncached_tokens_and_reorders_beams():
    model = deepseek.DeepseekV3ForCausalLM(tiny_config()).eval()
    ids = torch.tensor([[0, 1, 2, 3], [4, 5, 6, 7]])
    mask = ids.ne(0).long()
    embeds = model.get_input_embeddings()(ids)
    first = model.prepare_inputs_for_generation(ids, attention_mask=mask, inputs_embeds=embeds)
    assert first["inputs_embeds"] is embeds and "input_ids" not in first
    torch.testing.assert_close(first["position_ids"], torch.tensor([[1, 0, 1, 2], [0, 1, 2, 3]]))
    cache = tuple((torch.randn(2, 2, 3, 8), torch.randn(2, 2, 3, 4)) for _ in range(2))
    for supplied in (ids, ids[:, -2:]):
        step = model.prepare_inputs_for_generation(
            supplied, attention_mask=mask, past_key_values=cache, inputs_embeds=embeds
        )
        assert "inputs_embeds" not in step
        torch.testing.assert_close(step["input_ids"], ids[:, -1:])
        torch.testing.assert_close(step["position_ids"], torch.tensor([[2], [3]]))
    beams = torch.tensor([1, 0, 1])
    reordered = model._reorder_cache(cache, beams)
    for original, updated in zip(cache, reordered, strict=True):
        for state, actual in zip(original, updated, strict=True):
            torch.testing.assert_close(actual, state[beams])


@pytest.mark.parametrize(
    ("method", "frequencies"),
    [("linear", [0.5, 0.005]), ("dynamic", [1.0, 0.01 / 3]), ("yarn", [1.0, 0.005])],
)
def test_rotary_scaling_beyond_training_length(method, frequencies):
    scaling = {"type": method, "factor": 2.0}
    if method == "yarn":
        scaling.update(original_max_position_embeddings=32, mscale_all_dim=1)
    attention = deepseek.DeepseekV3Attention(tiny_config(rope_scaling=scaling), layer_idx=0)
    cos, sin = attention.rotary_emb(torch.empty(1), seq_len=8)
    positions = torch.arange(8, dtype=torch.float)
    angles = torch.outer(positions, torch.tensor(frequencies * 2))
    torch.testing.assert_close(cos, angles.cos())
    torch.testing.assert_close(sin, angles.sin())
    scale = (1 + 0.1 * math.log(2)) ** 2 if method == "yarn" else 1.0
    assert attention.softmax_scale == pytest.approx(scale / math.sqrt(8))
