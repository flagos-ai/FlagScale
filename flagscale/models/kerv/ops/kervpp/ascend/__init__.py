# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.
# Adapted from KERV (MIT, Copyright (c) 2025 PineTreeWss).

"""Ascend OpenVLA verifier and MMModel drafter adapters."""

from inspect import unwrap
from types import MethodType

import torch

from ..bindings import bind_operator, install_rotary, verifier

NAME = "ascend"


def tree_parent_indices(sorted_indices, parent_ids, *, right=False):
    """Vectorized lower bound on AI Core for KERV's short candidate lists."""
    if sorted_indices.ndim != 1 or parent_ids.ndim != 1:
        raise ValueError("Expected one-dimensional sorted and parent indices")
    scores = sorted_indices.unsqueeze(0)
    parents = parent_ids.unsqueeze(1)
    return (scores <= parents if right else scores < parents).long().sum(dim=-1)


class _DraftTorch:
    """Replace only the draft's searchsorted call. torch itself is unchanged."""

    searchsorted = staticmethod(tree_parent_indices)

    def __getattr__(self, name):
        return getattr(torch, name)


def configure_draft(draft):
    """Keep KERV's no-grad tree generation while avoiding CANN AICPU Sort."""
    if getattr(draft, "_kerv_vectorized_search", False):
        return True
    original = unwrap(draft.topK_genrate.__func__)
    if "searchsorted" not in original.__code__.co_names:
        return False
    bound = bind_operator(draft, original, torch=_DraftTorch())
    draft.topK_genrate = torch.no_grad()(bound)
    draft._kerv_vectorized_search = True
    return True


def tree_causal_mask(tree_mask, cache_position, past_length, dtype):
    """Combine ancestor visibility with the causal prefix on the same device."""
    nodes = tree_mask.shape[-1]
    columns = torch.arange(past_length + nodes, device=tree_mask.device)
    visible = columns[None, :] <= cache_position.reshape(-1, 1)
    visible[:, past_length:] &= tree_mask.reshape(nodes, nodes).bool()
    return torch.zeros_like(visible, dtype=dtype).masked_fill_(~visible, torch.finfo(dtype).min)[
        None, None
    ]


def _rotary(q, k, cos, sin):
    from .rotary import fused_rotary

    return fused_rotary(q, k, cos, sin)


def configure_openvla(model, *, quantize=False):
    """Bind NPU-specific kernels before device transfer."""
    language_model = verifier(model)
    stats = {"platform": NAME, "rotary_layers": 0, "rotary_calls": 0, "mask_calls": 0}
    if quantize:
        from .quantization import apply_cpu_mlp_int8

        stats["quantization"] = apply_cpu_mlp_int8(language_model)
    install_rotary(language_model, "npu", _rotary, stats)
    original = getattr(language_model, "_update_causal_mask", None)
    if original is None:
        return stats

    def update(this, attention_mask, input_tensor, cache_position, past_seen_tokens):
        tree = getattr(this, "tree_mask", None)
        batch, nodes = input_tensor.shape[:2]
        if (
            attention_mask is None
            and batch == 1
            and isinstance(tree, torch.Tensor)
            and isinstance(cache_position, torch.Tensor)
            and tree.shape == (1, 1, nodes, nodes)
            and tree.device == input_tensor.device == cache_position.device
            and cache_position.numel() == nodes
            and not hasattr(this.model.layers[0].self_attn, "past_key_value")
        ):
            stats["mask_calls"] += 1
            return tree_causal_mask(tree, cache_position, past_seen_tokens, input_tensor.dtype)
        return original(attention_mask, input_tensor, cache_position, past_seen_tokens)

    language_model._update_causal_mask = MethodType(update, language_model)
    return stats
