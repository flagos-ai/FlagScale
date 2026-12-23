# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Adapted from KERV (MIT, Copyright (c) 2025 PineTreeWss).
"""Single-token Emu3 attention without materializing the repeated KV heads."""

from types import MethodType

import torch
from torch.nn.functional import scaled_dot_product_attention


def folded_attention(query, key, value, groups):
    """Run single-token SDPA with KV heads as batch and groups as heads."""
    _, kv_heads, length, head_dim = key.shape
    query = query.reshape(kv_heads, groups, 1, head_dim)
    key = key.reshape(kv_heads, 1, length, head_dim).expand(-1, groups, -1, -1)
    value = value.reshape(kv_heads, 1, length, head_dim).expand(-1, groups, -1, -1)
    return scaled_dot_product_attention(query, key, value, is_causal=False).reshape(1, 1, -1)


def install_folded_gqa(model):
    from emu3.mllm.modeling_emu3 import Emu3SdpaAttention, apply_rotary_pos_emb

    if model.training or not getattr(torch.version, "maca", None):
        raise ValueError("Folded Emu3 attention requires an evaluation model on MACA")
    if hasattr(model, "_kerv_folded_gqa"):
        return model._kerv_folded_gqa
    layers = [layer.self_attn for layer in model.model.layers]
    if not layers or not all(type(layer) is Emu3SdpaAttention for layer in layers):
        raise ValueError("Folded attention requires native Emu3 SDPA layers")
    counts = {
        "implementation": "MACA SDPA with stride-zero KV heads for single-token decoding",
        "layers": len(layers),
        "decode_calls": 0,
    }

    def attach(module):
        original = module.forward

        def forward(
            self,
            hidden_states,
            attention_mask=None,
            position_ids=None,
            past_key_value=None,
            output_attentions=False,
            use_cache=False,
        ):
            if (
                hidden_states.shape[:2] != (1, 1)
                or attention_mask is not None
                or self.training
                or hidden_states.dtype != torch.bfloat16
                or hidden_states.device.type != "cuda"
                or output_attentions
            ):
                return original(
                    hidden_states,
                    attention_mask,
                    position_ids,
                    past_key_value,
                    output_attentions,
                    use_cache,
                )

            shape = (1, 1, -1, self.head_dim)
            query = self.q_proj(hidden_states).view(shape).transpose(1, 2)
            key = self.k_proj(hidden_states).view(shape).transpose(1, 2)
            value = self.v_proj(hidden_states).view(shape).transpose(1, 2)
            length = 1 + (
                past_key_value.get_usable_length(1, self.layer_idx)
                if past_key_value is not None
                else 0
            )
            cos, sin = self.rotary_emb(value, seq_len=length)
            query, key = apply_rotary_pos_emb(query, key, cos, sin, position_ids)
            if past_key_value is not None:
                key, value = past_key_value.update(
                    key, value, self.layer_idx, {"sin": sin, "cos": cos}
                )

            attention = folded_attention(query, key, value, self.num_key_value_groups)
            counts["decode_calls"] += 1
            return self.o_proj(attention), None, past_key_value

        module.forward = MethodType(forward, module)

    for module in layers:
        attach(module)
    model._kerv_folded_gqa = counts
    return counts
