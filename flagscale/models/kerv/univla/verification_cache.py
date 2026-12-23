# SPDX-License-Identifier: MIT
# Copyright (c) 2025 PineTreeWss
# Adapted from KERV UniVLA for FlagScale. See ../THIRD_PARTY_NOTICES.md.

"""Request-local Emu3 cache that appends new rows and crops rejected suffixes."""

import torch
from transformers.cache_utils import DynamicCache


class VerificationCache(DynamicCache):
    """Reuse per-layer storage across speculative verification rounds.

    The prefill consumes the original key and value layout. Subsequent calls
    see only the current prefix even when a rejected branch remains in storage.
    """

    def __init__(self, capacity):
        super().__init__()
        self.capacity = capacity
        self.key_buffers, self.value_buffers = [], []
        self.append_calls = 0

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        prefix = self.get_seq_length(layer_idx)
        end = prefix + key_states.shape[-2]
        if end > self.capacity:
            raise ValueError("Verification cache capacity exceeded")
        if layer_idx == len(self.key_buffers):
            self.key_buffers.append(
                key_states.new_empty((*key_states.shape[:-2], self.capacity, key_states.shape[-1]))
            )
            self.value_buffers.append(torch.empty_like(self.key_buffers[-1]))
            self.key_cache.append(key_states)
            self.value_cache.append(value_states)
        keys, values = self.key_buffers[layer_idx], self.value_buffers[layer_idx]
        keys[..., prefix:end, :].copy_(key_states)
        values[..., prefix:end, :].copy_(value_states)
        if prefix:
            self.key_cache[layer_idx] = keys[..., :end, :]
            self.value_cache[layer_idx] = values[..., :end, :]
        if layer_idx == 0:
            self._seen_tokens = end
        self.append_calls += 1
        return self.key_cache[layer_idx], self.value_cache[layer_idx]

    def crop(self, max_length):
        if not 0 < max_length <= self.get_seq_length():
            raise ValueError("Verification cache must retain the nonempty prompt prefix")
        self.key_cache = [keys[..., :max_length, :] for keys in self.key_buffers]
        self.value_cache = [values[..., :max_length, :] for values in self.value_buffers]
        self._seen_tokens = max_length
