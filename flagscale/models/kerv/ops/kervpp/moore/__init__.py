# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.
# Adapted from KERV (MIT, Copyright (c) 2025 PineTreeWss).

"""MUSA OpenVLA integration for a batch-one inference worker."""

from inspect import unwrap
from types import MethodType

import torch

from ..bindings import bind_operator, verifier

NAME = "moore"


class _DraftTorch:
    """Use stable ranking for the final flattened tree, leaving beam top-k alone."""

    def __init__(self, total_tokens):
        self.total_tokens = total_tokens

    def topk(self, scores, k, dim=-1, **kwargs):
        if scores.ndim != 1 or k != self.total_tokens or dim != -1 or kwargs:
            return torch.topk(scores, k, dim=dim, **kwargs)
        # BF16 cumulative scores can tie. Earlier nodes are ancestors and
        # must survive a tie at the boundary before their descendants.
        indices = torch.argsort(scores, descending=True, stable=True)[:k]
        return torch.return_types.topk((scores[indices], indices))

    def __getattr__(self, name):
        return getattr(torch, name)


def configure_draft(draft):
    if draft.total_tokens <= draft.top_k:
        return False
    original = unwrap(draft.topK_genrate.__func__)
    if "topk" not in original.__code__.co_names:
        return False
    bound = bind_operator(draft, original, torch=_DraftTorch(draft.total_tokens))
    draft.topK_genrate = torch.no_grad()(bound)
    return True


def _build_mask(cache, tree_mask, *, dtype, materialize=True):
    """Fill a reusable additive mask without importing upstream CUDA kernels."""
    nodes = cache.tree_length
    start = cache.tree_workspace_start
    if tree_mask.shape[-2:] != (nodes, nodes) or tree_mask.numel() != nodes * nodes:
        raise ValueError("Tree mask shape does not match the active MUSA tree")
    if not materialize:
        raise ValueError("MUSA eager attention requires a materialized tree mask")
    key = (nodes, start, dtype)
    output = cache._mask_buffers.get(key)
    if output is None:
        output = torch.empty((1, 1, nodes, start + nodes), dtype=dtype, device=cache.device)
        cache._mask_buffers[key] = output
        cache.mask_buffer_allocations += 1
    else:
        cache.mask_buffer_reuses += 1
    minimum = torch.finfo(dtype).min
    output[..., : cache.prefix_length].zero_()
    output[..., cache.prefix_length : start].fill_(minimum)
    visible = tree_mask.to(device=cache.device, dtype=torch.bool).view(nodes, nodes).tril()
    output[..., start:].zero_().masked_fill_(~visible, minimum)
    cache.mask_materializations += 1
    return output


def _commit(cache, tree_indices, previous_length):
    """Gather a full accepted branch before writing the possibly overlapping prefix."""
    if previous_length != cache.prefix_length or not cache.tree_mode:
        raise ValueError("MUSA KV commit needs the current prefix and an active tree")
    indices = tree_indices.to(device=cache.device, dtype=torch.long).reshape(-1)
    count = indices.numel()
    end = previous_length + count
    if end > cache.prefix_capacity or count > cache._commit_scratch.shape[-2]:
        raise ValueError("MUSA KV commit exceeds prefix or scratch capacity")
    # Narrowing the source also bounds index_select to the active tree, even
    # when its preallocated workspace is larger than the current node count.
    tree = cache.storage.narrow(-2, cache.tree_workspace_start, cache.tree_length)
    scratch = cache._commit_scratch[..., :count, :]
    torch.index_select(tree, -2, indices, out=scratch)
    cache.storage[..., previous_length:end, :].copy_(scratch)
    cache.commit_scratch_hits += 1
    cache.prefix_length = end
    cache.prefix_length_tensor.fill_(end)
    cache.tree_mode = False
    cache.commit_count += 1
    return cache


def configure_cache(cache):
    """Use the upstream KervPersistentTreeCache layout with native MUSA operations."""
    cache.build_tree_attention_mask = MethodType(_build_mask, cache)
    cache.commit_tree = MethodType(_commit, cache)


def configure_openvla(model, *, quantize=False, vision_graph=False):
    """Configure verifier MLP packing and fixed-input visual feature replay."""
    # Older MUSA drivers expose the graph API but reject graph capture.
    stats = {
        "platform": NAME,
        "vision_graph": vision_graph,
        "vision_captures": 0,
        "vision_replays": 0,
    }
    backbone = getattr(model, "vision_backbone", None)
    if vision_graph and backbone is None:
        raise ValueError("A vision backbone is required for MUSA graph capture")
    if quantize:
        from .weight_only_int8 import quantize_linears

        stats["quantization"] = quantize_linears(verifier(model))
    if vision_graph:
        from .vision_graph import VisionReplay

        backbone.forward = VisionReplay(backbone, stats)
    return stats
