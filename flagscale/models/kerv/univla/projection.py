# SPDX-License-Identifier: MIT
# Copyright (c) 2025 PineTreeWss
# Adapted from KERV UniVLA for FlagScale. See ../THIRD_PARTY_NOTICES.md.

"""Compact action projection for the discrete UniVLA/Emu3 verifier."""

from __future__ import annotations

from dataclasses import dataclass
from operator import index
from typing import TYPE_CHECKING, Any
from weakref import ref

import torch
from torch import nn
from torch.nn import functional as F

if TYPE_CHECKING:
    from collections.abc import Sequence


@dataclass(frozen=True)
class VerificationOutput:
    last_hidden_state: torch.Tensor
    past_key_values: Any
    next_token_ids: torch.Tensor | None = None
    restricted_logits: torch.Tensor | None = None


class RestrictedVerification:
    """Run the Emu3 decoder and project only the allowed action rows.

    Prepare once for an inference model after placing it on its device. A
    CPU-resident dense output head is supported. Recreate the scorer after
    changing the head weights, allowed tokens or decoder device.
    """

    def __init__(
        self,
        model: nn.Module,
        allowed_token_ids: Sequence[int] | torch.Tensor,
        *,
        device: torch.device | str | None = None,
    ):
        if model.training or getattr(model.config, "action_experts", False):
            raise ValueError("Verification requires the discrete Emu3 action model in eval mode")
        if getattr(model.config, "pretraining_tp", 1) != 1:
            raise ValueError("Restricted projection requires pretraining_tp=1")
        head = model.get_output_embeddings()
        if (
            type(head) is not nn.Linear
            or not head.weight.is_floating_point()
            or head.weight.is_meta
        ):
            raise TypeError(
                "Restricted projection requires a materialized, dense linear output head"
            )
        if isinstance(allowed_token_ids, torch.Tensor):
            if allowed_token_ids.ndim != 1:
                raise ValueError("Allowed action IDs must be one-dimensional")
            allowed_token_ids = allowed_token_ids.tolist()
        allowed = sorted({index(token_id) for token_id in allowed_token_ids})
        if not allowed or allowed[0] < 0 or allowed[-1] >= head.weight.shape[0]:
            raise ValueError("Allowed action IDs must fall inside the output vocabulary")

        self._model = model
        self._head = ref(head)
        self.decoder = model.get_decoder()
        device = (
            torch.device(device)
            if device is not None
            else model.get_input_embeddings().weight.device
        )
        head_ids = torch.tensor(allowed, dtype=torch.long, device=head.weight.device)
        self.token_ids = head_ids.to(device=device)
        self._weight = head.weight.detach().index_select(0, head_ids).to(device=device)
        self._bias = (
            None
            if head.bias is None
            else head.bias.detach().index_select(0, head_ids).to(device=device)
        )

    @torch.no_grad()
    def offload_full_head(self) -> nn.Linear:
        """Keep the target's original-dtype dense head on CPU.

        Use only after selecting compact rows for every active decoder. Replace
        the target module so external aliases retain their original device.
        Return the CPU head for a caller that also owns a shared draft alias.
        """
        model = self._model
        head = model.get_output_embeddings()
        if head is not self._head():
            raise RuntimeError("Output head changed; prepare a new verifier before offloading")
        embedding_weight = model.get_input_embeddings().weight
        if getattr(model.config, "tie_word_embeddings", False) or (
            head.weight.device == embedding_weight.device
            and head.weight.untyped_storage().data_ptr()
            == embedding_weight.untyped_storage().data_ptr()
        ):
            raise ValueError("Cannot offload a head tied to the target input embeddings")
        if head.weight.device.type == "cpu":
            return head

        cpu_head = nn.Linear(
            head.in_features,
            head.out_features,
            bias=head.bias is not None,
            dtype=head.weight.dtype,
            device="meta",
        )
        weight = head.weight.detach().to(device="cpu")
        cpu_head.weight = nn.Parameter(weight, requires_grad=head.weight.requires_grad)
        if head.bias is not None:
            bias = head.bias.detach().to(device="cpu")
            cpu_head.bias = nn.Parameter(bias, requires_grad=head.bias.requires_grad)
        cpu_head.train(head.training)
        model.set_output_embeddings(cpu_head)
        self._head = ref(cpu_head)
        return cpu_head

    def _logits(self, hidden: torch.Tensor) -> torch.Tensor:
        if (
            hidden.ndim != 3
            or hidden.shape[-1] != self._weight.shape[-1]
            or hidden.device != self._weight.device
        ):
            raise ValueError("Expected [batch, tokens, hidden] features on the compact head device")
        # Smaller GEMM shapes can round low-precision scores differently from
        # the dense projection. Compare discrete traces on the target device.
        return F.linear(hidden.to(self._weight.dtype), self._weight, self._bias).float()

    @torch.inference_mode()
    def next_ids(self, hidden: torch.Tensor) -> torch.Tensor:
        """Project target or shared-draft features to global greedy IDs."""
        # Ascending IDs retain the dense vocabulary's first-index tie break.
        return self.token_ids[self._logits(hidden).argmax(dim=-1)]

    @torch.inference_mode()
    def __call__(
        self,
        input_ids: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        past_key_values: Any = None,
        last_only: bool = False,
        return_logits: bool = False,
    ) -> VerificationOutput:
        """Retain every new hidden row and native decoder KV for the drafter.

        The default returns global token IDs with shape [batch, positions].
        With return_logits, score columns instead correspond to self.token_ids
        in ascending vocabulary order. last_only restricts just the projection
        to the final input position, as needed for prompt prefill.
        """
        if input_ids.ndim != 2 or input_ids.numel() == 0:
            raise ValueError("Expected nonempty input IDs with shape [batch, tokens]")
        if self.decoder.training:
            raise ValueError("Restricted verification requires an evaluation decoder")
        decoded = self.decoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=True,
            output_hidden_states=False,
            return_dict=True,
        )
        hidden = decoded.last_hidden_state
        if (
            hidden.ndim != 3
            or hidden.shape[:2] != input_ids.shape
            or decoded.past_key_values is None
        ):
            raise RuntimeError(
                "The Emu3 decoder must return its KV cache and one feature row per new token"
            )

        selected_hidden = hidden[:, -1:, :] if last_only else hidden
        if return_logits:
            return VerificationOutput(
                hidden, decoded.past_key_values, restricted_logits=self._logits(selected_hidden)
            )
        return VerificationOutput(
            hidden, decoded.past_key_values, next_token_ids=self.next_ids(selected_hidden)
        )
