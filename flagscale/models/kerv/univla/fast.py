# SPDX-License-Identifier: MIT
# Copyright (c) 2025 PineTreeWss
# Adapted from KERV UniVLA for FlagScale. See ../THIRD_PARTY_NOTICES.md.

"""Completion of a verified FAST byte prefix with a host Kalman prior.

FAST encodes flattened, quantized DCT coefficients as Unicode scalars and then
applies byte-level BPE. A verified language-model token can end inside a UTF-8
scalar. The tokenizer's ordinary decoder replaces malformed bytes and the FAST
action decoder pads missing coefficients, so neither defines verification.
"""

from __future__ import annotations

import codecs
import math
import operator
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..runtime import kalman_predict

if TYPE_CHECKING:
    from torch import Tensor


def _byte_level_inverse() -> dict[str, int]:
    # The ByteLevel alphabet preserves printable bytes and maps the rest in
    # original byte order to Unicode code points starting at U+0100.
    literal_bytes = [*range(33, 127), *range(161, 173), *range(174, 256)]
    literal_set = set(literal_bytes)
    escaped_bytes = [byte for byte in range(256) if byte not in literal_set]
    inverse = {chr(byte): byte for byte in literal_bytes}
    inverse.update({chr(256 + index): byte for index, byte in enumerate(escaped_bytes)})
    return inverse


_BYTE_LEVEL_INVERSE = _byte_level_inverse()


@dataclass(frozen=True)
class FastPrefix:
    coefficients: tuple[int, ...]
    decoded_coefficient_count: int
    pending_bytes: bytes
    ended: bool
    action_tokens: int
    cleanup_sensitive: bool = False

    @property
    def coefficient_count(self) -> int:
        """Verified complete coefficients that contribute to the action block."""
        return len(self.coefficients)


@dataclass(frozen=True)
class FastCompletion:
    actions: Tensor
    normalized_actions: Tensor
    prefix: FastPrefix
    method: str
    gripper_mode: str
    compensated_coefficients: int = 0

    def metadata(self) -> dict:
        return {
            "method": self.method,
            "verified_action_tokens": self.prefix.action_tokens,
            "verified_eoa": self.prefix.ended,
            "verified_coefficients": self.prefix.coefficient_count,
            "decoded_coefficient_count": self.prefix.decoded_coefficient_count,
            "utf8_pending_bytes": self.prefix.pending_bytes.hex(),
            "compensated_coefficients": self.compensated_coefficients,
            "gripper_mode": self.gripper_mode,
            "compensation_device": str(self.actions.device),
        }


class FastPrefixCompleter:
    """Parse language-model FAST IDs and reconstruct complete 10×7 action blocks.

    ``executed_history`` contains actual controller commands on the CPU, in the
    policy's action units and with the native binary gripper convention. The
    original KERV random-walk filter estimates the current action and the
    first difference separately. Damped velocity propagates the state over the
    horizon. The inferred suffix keeps the continuous DCT values in FAST's
    scaled coefficient units, so compensation is not erased by re-tokenization.
    Only the small prior and verified coefficients cross to the device. DCT,
    prefix replacement, IDCT and action rescaling run on ``device``.
    """

    def __init__(
        self,
        action_tokenizer,
        *,
        last_vocab_id,
        action_low,
        action_high,
        device,
        eos_token_id=151845,
        velocity_decay=0.65,
    ):
        import torch

        self.torch = torch
        self.device = torch.device(device)
        self.action_tokenizer = action_tokenizer
        self.last_vocab_id = operator.index(last_vocab_id)
        self.eos_token_id = operator.index(eos_token_id)
        self.velocity_decay = float(velocity_decay)
        if not 0 <= self.velocity_decay < 1:
            raise ValueError("Velocity decay must be in [0, 1)")
        self.scale = float(action_tokenizer.scale)
        self.min_token = operator.index(action_tokenizer.min_token)
        if not math.isfinite(self.scale) or self.scale <= 0:
            raise ValueError("FAST coefficient scale must be finite and positive")
        self.low = tuple(float(value) for value in action_low)
        self.high = tuple(float(value) for value in action_high)
        self.horizon, self.dimensions = 10, 7
        self.coefficient_limit = self.horizon * self.dimensions
        if (
            len(self.low) != self.dimensions
            or len(self.high) != self.dimensions
            or not all(
                math.isfinite(lo) and math.isfinite(hi) and lo < hi
                for lo, hi in zip(self.low, self.high)
            )
        ):
            raise ValueError("Expected seven finite increasing UniVLA q01/q99 pairs")

        tokenizer = action_tokenizer.bpe_tokenizer
        backend = getattr(tokenizer, "backend_tokenizer", None)
        if (
            type(getattr(backend, "model", None)).__name__ != "BPE"
            or type(getattr(backend, "decoder", None)).__name__ != "ByteLevel"
        ):
            raise ValueError(
                "FAST coefficient parsing requires the original ByteLevel BPE tokenizer"
            )
        self.cleanup = bool(getattr(tokenizer, "clean_up_tokenization_spaces", False))
        self.token_bytes = {
            token_id: bytes(_BYTE_LEVEL_INVERSE[char] for char in token)
            for token, token_id in tokenizer.get_vocab().items()
            if all(char in _BYTE_LEVEL_INVERSE for char in token)
            and token_id < action_tokenizer.vocab_size
            and token_id not in tokenizer.all_special_ids
        }
        n = self.horizon
        inverse_basis = [
            [
                math.sqrt((1 if k == 0 else 2) / n) * math.cos(math.pi * (t + 0.5) * k / n)
                for k in range(n)
            ]
            for t in range(n)
        ]
        self.cpu_inverse_basis = inverse_basis
        self.inverse_basis = self._tensor(inverse_basis)
        self.forward_basis = self.inverse_basis.T.contiguous()
        self.device_low = self._tensor(self.low)
        self.device_range = self._tensor(self.high) - self.device_low

    def _tensor(self, values) -> Tensor:
        return self.torch.as_tensor(values, device=self.device, dtype=self.torch.float32)

    def _transform(self, basis, values) -> Tensor:
        # An explicit FP32 reduction avoids autocast/TF32 matmul on this 10x7 block.
        return (basis[:, :, None] * values[None, :, :]).sum(dim=1, dtype=self.torch.float32)

    def _fast_ids(self, verified_ids):
        ids = tuple(operator.index(token_id) for token_id in verified_ids)
        ended = bool(ids and ids[-1] == self.eos_token_id)
        payload = ids[:-1] if ended else ids
        if self.eos_token_id in payload:
            raise ValueError("Verified FAST IDs contain tokens after EOA")
        fast_ids = tuple(self.last_vocab_id - token_id for token_id in payload)
        return fast_ids, ended

    def parse(self, verified_ids) -> FastPrefix:
        fast_ids, ended = self._fast_ids(verified_ids)
        try:
            data = b"".join(self.token_bytes[token_id] for token_id in fast_ids)
        except KeyError as error:
            raise ValueError(
                f"Verified token is outside the FAST byte vocabulary: {error.args[0]}"
            ) from error
        decoder = codecs.getincrementaldecoder("utf-8")(errors="strict")
        try:
            text = decoder.decode(data, final=ended)
        except UnicodeDecodeError as error:
            raise ValueError("Verified FAST IDs contain an invalid UTF-8 sequence") from error
        pending, _ = decoder.getstate()
        coefficients = tuple(ord(char) + self.min_token for char in text[: self.coefficient_limit])
        # HF's optional prose cleanup can suppress an ASCII space depending on
        # later punctuation. Do not extrapolate from a spacing-sensitive prefix.
        return FastPrefix(
            coefficients, len(text), pending, ended, len(fast_ids), self.cleanup and " " in text
        )

    def _prior(self, executed_history) -> tuple[Tensor, float]:
        if (
            isinstance(executed_history, self.torch.Tensor)
            and executed_history.device.type != "cpu"
        ):
            raise ValueError("Executed history must reside on the CPU")
        history = tuple(executed_history)
        if not history:
            raise ValueError("At least one executed action is required for FAST compensation")
        if any(
            len(row) != self.dimensions or not all(math.isfinite(float(x)) for x in row)
            for row in history
        ):
            raise ValueError("Expected finite seven-dimensional executed actions")
        predicted = kalman_predict(history).tolist()
        gripper = float(history[-1][-1])
        if gripper not in (-1.0, 1.0):
            raise ValueError("Last executed gripper command must have the native binary value")
        differences = [
            [float(b) - float(a) for a, b in zip(before, after)]
            for before, after in zip(history, history[1:])
        ]
        velocity = kalman_predict(differences).tolist() if differences else [0.0] * self.dimensions
        velocity[-1] = 0.0
        predicted[-1] = gripper
        trajectory = []
        for _ in range(self.horizon):
            predicted = [value + change for value, change in zip(predicted, velocity)]
            trajectory.append(predicted)
            velocity = [change * self.velocity_decay for change in velocity]
        # Training data uses the frozen q01/q99 normalization and clipping.
        prior = self._tensor(
            [
                [
                    min(1.0, max(-1.0, 2.0 * (x - lo) / (hi - lo + 1e-8) - 1.0))
                    for x, lo, hi in zip(row, self.low, self.high)
                ]
                for row in trajectory
            ]
        )
        coefficients = (self._transform(self.forward_basis, prior) * self.scale).clamp_min(
            self.min_token
        )
        return coefficients, gripper

    def _rescale(self, normalized, gripper=None) -> Tensor:
        actions = 0.5 * (normalized + 1) * self.device_range + self.device_low
        if gripper is None:
            actions[..., -1] = self.torch.where(actions[..., -1] > 0, 1, -1)
        else:
            actions[..., -1] = gripper
        return actions

    def complete(self, prefix: FastPrefix, executed_history=()) -> FastCompletion:
        """Fill only an unambiguous incomplete prefix. EOA uses native FAST."""
        if prefix.ended or prefix.pending_bytes:
            raise ValueError("A complete UTF-8 prefix without EOA is required")
        if prefix.cleanup_sensitive:
            raise ValueError(
                "FAST whitespace cleanup would make the incomplete coefficient boundary ambiguous"
            )
        count = prefix.coefficient_count
        if not count:
            raise ValueError("FAST completion needs at least one verified complete coefficient")
        missing = self.coefficient_limit - count
        if missing:
            coefficients, gripper = self._prior(executed_history)
            coefficients.view(-1)[:count] = self._tensor(prefix.coefficients)
        else:
            coefficients = self._tensor(prefix.coefficients).view(self.horizon, self.dimensions)
            gripper = None
        normalized = self._transform(self.inverse_basis, coefficients / self.scale)
        # Missing frequencies cannot introduce a new grasp command. The
        # generator also checks for sign changes before committing the block.
        return FastCompletion(
            self._rescale(normalized, gripper),
            normalized,
            prefix,
            "kalman_dct" if missing else "verified_coefficients",
            "hold_executed_gripper" if missing else "native_sign",
            missing,
        )
