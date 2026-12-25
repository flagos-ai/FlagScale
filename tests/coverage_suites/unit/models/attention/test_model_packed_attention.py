# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.
"""Compare packed Qwen layers with per-sample, per-head attention on CPU."""

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from megatron.core.inference.contexts import StaticInferenceContext
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer import TransformerConfig
from megatron.core.transformer.attention import SelfAttentionSubmodules
from megatron.core.transformer.enums import AttnMaskType

from flagscale.models.megatron.qwen2_5_vl.vision_attention import SelfAttentionVision
from flagscale.models.megatron.qwen3_vl.vision_attention import VisionSelfAttention
from flagscale.models.megatron.qwen35.attention import Qwen35SelfAttention


class _Projection(nn.Linear):
    """Expose torch's dense projection through Megatron's (output, bias) interface."""

    def __init__(self, input_size, output_size, *, bias, **kwargs):
        super().__init__(input_size, output_size, bias=bias)

    def forward(self, x):
        return super().forward(x), None


class _HeadNorm(nn.LayerNorm):
    def __init__(self, hidden_size, eps, **kwargs):
        super().__init__(hidden_size, eps=eps, elementwise_affine=False)


class _PackedSDPA(nn.Module):
    """One SDPA over a block diagonal mask, expanding shared KV heads."""

    def __init__(self, *, config, **kwargs):
        super().__init__()
        self.repeats = config.num_attention_heads // config.num_query_groups

    def forward(self, q, k, v, attention_mask, *, packed_seq_params, **kwargs):
        ends = packed_seq_params.cu_seqlens_q
        sample = torch.arange(len(ends) - 1).repeat_interleave(ends.diff())
        mask = sample[:, None] == sample[None, :]
        k = k.repeat_interleave(self.repeats, dim=1)
        v = v.repeat_interleave(self.repeats, dim=1)
        return F.scaled_dot_product_attention(
            q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1), attn_mask=mask
        ).transpose(0, 1)


def _layer(cls, norm, gate):
    config = TransformerConfig(
        num_layers=1,
        hidden_size=16,
        num_attention_heads=4,
        num_query_groups=2,
        use_cpu_initialization=True,
        add_bias_linear=False,
        apply_rope_fusion=False,
        qk_layernorm=norm,
        attention_output_gate=gate,
    )
    config.apply_rotary_pos_emb_in_fp32 = True
    modules = SelfAttentionSubmodules(
        linear_qkv=_Projection,
        linear_proj=_Projection,
        core_attention=_PackedSDPA,
        q_layernorm=_HeadNorm if norm else None,
        k_layernorm=_HeadNorm if norm else None,
    )
    # No collective operations or global distributed initialization are needed.
    group = torch.distributed.ProcessGroup(0, 1)
    groups = ProcessGroupCollection(tp=group, cp=group)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(127)
        return cls(config, modules, layer_number=1, pg_collection=groups)


def _reference(layer, x, angles):
    # Each group stores two queries, optionally two gates, then one shared K and V.
    projected = x @ layer.linear_qkv.weight.T
    heads = []
    for group in projected.chunk(2, dim=-1):
        *queries, key, value = group.split(4, dim=-1)
        for i in range(2):
            q, k = queries[i], key
            if layer.config.qk_layernorm:
                q = F.layer_norm(q, (4,), eps=layer.config.layernorm_epsilon)
                k = F.layer_norm(k, (4,), eps=layer.config.layernorm_epsilon)
            # Complex multiplication rotates the two pairs (0,2) and (1,3).
            phase = torch.polar(torch.ones_like(angles), angles)
            q_rot = torch.complex(q[:, :2], q[:, 2:]) * phase
            k_rot = torch.complex(k[:, :2], k[:, 2:]) * phase
            scores = (q_rot @ k_rot.conj().T).real / 2
            result = scores.softmax(-1) @ value
            if layer.config.attention_output_gate:
                result = result * queries[i + 2].sigmoid()
            heads.append(result)
    return torch.cat(heads, dim=-1) @ layer.linear_proj.weight.T


@pytest.mark.parametrize(
    "cls, norm, gate",
    [
        (SelfAttentionVision, True, False),
        (SelfAttentionVision, False, False),
        (VisionSelfAttention, True, False),
        (VisionSelfAttention, False, False),
        (Qwen35SelfAttention, True, True),
        (Qwen35SelfAttention, False, False),
    ],
)
def test_packed_grouped_attention_matches_independent_heads_and_gradients(cls, norm, gate):
    layer = _layer(cls, norm, gate)
    x = torch.arange(80, dtype=torch.float32).sin().view(5, 1, 16).requires_grad_()
    ends = torch.tensor([0, 2, 5], dtype=torch.int32)
    packed = PackedSeqParams(qkv_format="thd", cu_seqlens_q=ends, cu_seqlens_kv=ends)
    angles = torch.arange(10).reshape(5, 2).float().square() / 13
    freqs = angles.repeat(1, 2)[:, None, None]
    out, bias = layer(x, attention_mask=None, rotary_pos_emb=freqs, packed_seq_params=packed)
    assert bias is None
    # Qwen3 VL uses the prefix of its frequency table for each packed sample.
    # The other two models receive precomputed absolute rotations for every token.
    second = angles[:3] if cls is VisionSelfAttention else angles[2:]
    expected = torch.cat(
        [_reference(layer, x[:2, 0], angles[:2]), _reference(layer, x[2:, 0], second)]
    )
    torch.testing.assert_close(out, expected[:, None], rtol=1e-5, atol=2e-6)
    inputs = (x, layer.linear_qkv.weight, layer.linear_proj.weight)
    actual_grads = torch.autograd.grad(out.square().sum(), inputs)
    expected_grads = torch.autograd.grad(expected.square().sum(), inputs)
    for actual, reference in zip(actual_grads, expected_grads):
        torch.testing.assert_close(actual, reference, rtol=2e-5, atol=1e-5)


def test_vision_cache_appends_decode_token_only_in_active_batch_slot():
    layer = _layer(SelfAttentionVision, norm=False, gate=False)
    context = StaticInferenceContext(max_batch_size=2, max_sequence_length=3)
    context.batch_size_offset = 1
    buffers = [torch.full((3, 2, 2, 4), -1.0) for _ in range(2)]
    context.key_value_memory_dict[1] = tuple(buffers)
    q = torch.arange(48).float().view(3, 1, 4, 4)
    k = q[:, :, :2]
    v = q[:, :, 2:]
    freqs = torch.arange(12).view(3, 1, 1, 4)

    def append(start, end):
        context.sequence_len_offset = start
        return layer._adjust_key_value_for_inference(
            context, q[start:end], k[start:end], v[start:end], (freqs, freqs)
        )

    _, keys, values, _, mask, _ = append(0, 2)
    torch.testing.assert_close(keys, k[:2])
    torch.testing.assert_close(values, v[:2])
    assert mask == AttnMaskType.padding
    context.enable_decode_mode()
    query, keys, values, (q_freqs, k_freqs), mask, _ = append(2, 3)
    assert mask == AttnMaskType.no_mask
    torch.testing.assert_close(query, q[2:])
    torch.testing.assert_close(keys, k)
    torch.testing.assert_close(values, v)
    torch.testing.assert_close(q_freqs, freqs[2:])
    torch.testing.assert_close(k_freqs, freqs)
    for buffer in buffers:
        assert buffer[:, 0].eq(-1).all()
    with pytest.raises(AssertionError, match="longer than expected"):
        layer._adjust_key_value_for_inference(context, q, k, v, None)
