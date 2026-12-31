# SPDX-License-Identifier: MIT
# Copyright (c) 2025 PineTreeWss
# Adapted from KERV UniVLA for FlagScale. See ../THIRD_PARTY_NOTICES.md.

"""Keep Emu3 action, special and visual input rows on its inference device."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from operator import index
from typing import TYPE_CHECKING

import torch
from torch import nn
from torch.nn import functional as F

if TYPE_CHECKING:
    from collections.abc import Sequence


class HotColdEmbedding(nn.Module):
    """An inference-only embedding with a same-precision CPU language prefix.

    ``weight`` is the resident suffix, and ``num_embeddings`` remains the full
    vocabulary size. Install this runtime view after loading weights and placing
    the model on its device. Use the original checkpoint to restore or train it.
    """

    def __init__(self, original: nn.Embedding, hot_start: int):
        super().__init__()
        self.num_embeddings = original.num_embeddings
        self.embedding_dim = original.embedding_dim
        self.padding_idx = original.padding_idx
        if not 0 < hot_start < self.num_embeddings:
            raise ValueError("Expected nonempty CPU language and resident vocabulary ranges")
        self.hot_start = hot_start
        original_weight = original.weight.detach()
        self._cold = original_weight[:hot_start].to(device="cpu", copy=True)
        self.weight = nn.Parameter(original_weight[hot_start:].clone(), requires_grad=False)
        self._input_plan = ContextVar("univla_embedding_input_plan", default=None)

    @property
    def cold_bytes(self) -> int:
        return self._cold.numel() * self._cold.element_size()

    def _check_ids(self, cpu_ids: torch.Tensor) -> bool:
        if cpu_ids.numel() == 0:
            return False
        minimum, maximum = torch.aminmax(cpu_ids)
        if int(minimum) < 0 or int(maximum) >= self.num_embeddings:
            raise IndexError("Input token is outside the full embedding vocabulary")
        return int(minimum) < self.hot_start

    @contextmanager
    def input_ids_on_cpu(self, tokens: Sequence[int]):
        """Build a batch-one device input from its existing host-side token list.

        The lookup can reuse the host IDs for this exact input tensor. Calls
        with other tensors continue to work through the general lookup path.
        """
        cpu_ids = torch.tensor([tokens], dtype=torch.long, device="cpu")
        has_cold = self._check_ids(cpu_ids)
        device_ids = cpu_ids.to(self.weight.device)
        plan = self._input_plan.set((device_ids, cpu_ids, has_cold))
        try:
            yield device_ids
        finally:
            self._input_plan.reset(plan)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        if self.training:
            raise RuntimeError("The split UniVLA embedding is for evaluation only")
        if (
            input_ids.dtype not in (torch.int32, torch.int64)
            or input_ids.device != self.weight.device
        ):
            raise ValueError("Expected integer input IDs on the embedding device")

        flat_ids = input_ids.reshape(-1)
        plan = self._input_plan.get()
        if plan is not None and input_ids is plan[0]:
            cpu_ids, has_cold = plan[1].reshape(-1), plan[2]
        else:
            cpu_ids = flat_ids.detach().cpu()
            has_cold = self._check_ids(cpu_ids)

        hot_indices = flat_ids - self.hot_start
        if has_cold:
            cold_positions = (cpu_ids < self.hot_start).nonzero(as_tuple=True)[0]
            cold_rows = self._cold.index_select(0, cpu_ids.index_select(0, cold_positions))
            hidden = F.embedding(hot_indices.clamp_min(0), self.weight)
            hidden.index_copy_(
                0, cold_positions.to(hidden.device), cold_rows.to(hidden.device, dtype=hidden.dtype)
            )
        else:
            hidden = F.embedding(hot_indices, self.weight)
        return hidden.reshape(*input_ids.shape, self.embedding_dim)


def _shared_weight(left: torch.Tensor, right: torch.Tensor) -> bool:
    return (
        left.device == right.device
        and left.dtype == right.dtype
        and left.shape == right.shape
        and left.stride() == right.stride()
        and left.data_ptr() == right.data_ptr()
    )


@torch.no_grad()
def offload_cold_input_embeddings(
    target_model: nn.Module,
    draft_model: nn.Module | None = None,
    *,
    action_token_ids: Sequence[int],
    tokenizer=None,
) -> HotColdEmbedding:
    """Install one shared split lookup after any reference draft is loaded.

    Emu3's FAST action range immediately precedes its special-token suffix.
    That suffix includes both the visual vocabulary and the control markers.
    """
    if target_model.training or (draft_model is not None and draft_model.training):
        raise ValueError("Input embedding offload requires inference models in eval mode")
    original = target_model.get_input_embeddings()
    if (
        type(original) is not nn.Embedding
        or original.max_norm is not None
        or original.weight.is_meta
        or not original.weight.is_floating_point()
    ):
        raise TypeError("Expected the native, materialized Emu3 embedding")
    head = target_model.get_output_embeddings()
    if getattr(target_model.config, "tie_word_embeddings", False) or _shared_weight(
        original.weight, head.weight
    ):
        raise ValueError("Input embedding offload requires an independent output head")

    if tokenizer is None:
        # The native Emu3 checkpoint's pad ID is its first reserved ID.
        reserved = range(index(target_model.config.pad_token_id), original.num_embeddings)
    else:
        reserved = tokenizer.special_tokens.values()
    hot = set(map(index, reserved)) | set(map(index, action_token_ids))
    if (
        not hot
        or min(hot) <= 0
        or max(hot) != original.num_embeddings - 1
        or len(hot) != original.num_embeddings - min(hot)
    ):
        raise ValueError(
            "The action and special/visual IDs must form the native Emu3 vocabulary suffix"
        )

    if draft_model is not None:
        draft_embedding = draft_model.get_input_embeddings()
        if not _shared_weight(original.weight, draft_embedding.weight):
            raise ValueError("Target and reference draft must share the original input embedding")
        draft_setter = getattr(draft_model, "set_input_embeddings", None)
        if (
            draft_setter is None
            and getattr(draft_model, "embed_tokens", None) is not draft_embedding
        ):
            raise ValueError("Cannot replace the reference draft input embedding")

    replacement = HotColdEmbedding(original, min(hot)).eval()
    target_model.set_input_embeddings(replacement)
    if draft_model is not None:
        try:
            if draft_setter is None:
                draft_model.embed_tokens = replacement
            else:
                draft_setter(replacement)
        except Exception:
            target_model.set_input_embeddings(original)
            raise
    return replacement
