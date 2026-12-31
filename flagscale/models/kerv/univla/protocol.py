# SPDX-License-Identifier: MIT
# Copyright (c) 2025 PineTreeWss
# Adapted from KERV UniVLA for FlagScale. See ../THIRD_PARTY_NOTICES.md.

"""Batch-one speculative decoding with optional FAST acceptance and completion.

Without either hook the committed sequence follows target greedy decoding.
A completion is a separate action block and never increases token counts.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from collections.abc import Sequence


class Drafter(Protocol):
    def propose(self, prefix: Sequence[int], count: int) -> list[int]: ...


class Verifier(Protocol):
    def start(self, prompt: Sequence[int]) -> int:
        """Prefill prompt and return its next greedy token."""

    def verify(self, prefix: Sequence[int], candidates: Sequence[int]) -> list[int]:
        """Return len(candidates)+1 conditional predictions in one target pass.

        prefix[-1] is the pending committed token, not yet present in the cache.
        Position i predicts candidate i; the last position predicts a bonus.
        Predictions after the first mismatch must never be committed.
        """

    def commit(self, prefix: Sequence[int]) -> None:
        """Roll target cache back to prefix[:-1], excluding the pending token."""


@dataclass
class DecodeStats:
    acceptance_mode: str = "strict_token_equality"
    target_prefill_calls: int = 0
    target_verification_calls: int = 0
    draft_rounds: int = 0
    proposed_tokens: int = 0
    accepted_draft_tokens: int = 0
    accepted_draft_action_tokens: int = 0
    accepted_draft_end_markers: int = 0
    accepted_relaxed_action_tokens: int = 0
    target_correction_tokens: int = 0
    target_bonus_tokens: int = 0
    initial_target_tokens: int = 0
    generated_tokens: int = 0
    stopped_on_eos: bool = False
    stopped_with_completion: bool = False

    def to_dict(self):
        result = asdict(self)
        n = self.target_verification_calls
        result["draft_acceptance_rate"] = (
            self.accepted_draft_tokens / self.proposed_tokens if self.proposed_tokens else 0.0
        )
        result["accepted_draft_tokens_per_verification"] = (
            self.accepted_draft_tokens / n if n else 0.0
        )
        result["accepted_draft_action_tokens_per_verification"] = (
            self.accepted_draft_action_tokens / n if n else 0.0
        )
        result["accepted_exact_action_tokens"] = (
            self.accepted_draft_action_tokens - self.accepted_relaxed_action_tokens
        )
        result["committed_tokens_per_verification"] = (
            (self.generated_tokens - self.initial_target_tokens) / n if n else 0.0
        )
        return result


@dataclass
class DecodeResult:
    sequences: list[int]
    generated: list[int]
    stats: DecodeStats
    completion: object = None
    verification_events: list | None = None


def strict_decode(
    prompt: Sequence[int],
    verifier: Verifier,
    drafter: Drafter,
    *,
    max_new_tokens: int,
    eos_token_id: int,
    lookahead: int = 4,
    accept_motion=None,
    complete=None,
    trace_verification=False,
) -> DecodeResult:
    """Decode a batch of one, defaulting to exact token-equality acceptance.

    The initial target token and every correction/bonus are excluded from the
    accepted-draft numerator.  One output slot is reserved for a correction or
    bonus so an all-accepted block never exceeds max_new_tokens.

    Motion acceptance may permit an action-token mismatch on the causal draft
    path. The completion hook can stop after a target verification and returns
    actions separately from the committed tokens. EOS always requires equality.
    """
    if not prompt:
        raise ValueError("A nonempty prompt is required")
    if max_new_tokens < 0 or lookahead < 1:
        raise ValueError("max_new_tokens must be >=0 and lookahead must be >=1")
    sequence = [int(x) for x in prompt]
    generated = []
    stats = DecodeStats()
    events = [] if trace_verification else None
    completion = None
    if accept_motion is not None:
        stats.acceptance_mode = "fast_action_distance"
    if max_new_tokens == 0:
        return DecodeResult(sequence, generated, stats)

    first = int(verifier.start(sequence))
    stats.target_prefill_calls = 1
    stats.initial_target_tokens = 1
    sequence.append(first)
    generated.append(first)

    while len(generated) < max_new_tokens and generated[-1] != eos_token_id:
        capacity = max_new_tokens - len(generated)
        count = min(lookahead, capacity - 1)
        candidates = [int(x) for x in drafter.propose(sequence, count)] if count else []
        if len(candidates) > count:
            raise ValueError("Drafter returned more tokens than requested")
        if count:
            stats.draft_rounds += 1
        stats.proposed_tokens += len(candidates)
        predictions = [int(x) for x in verifier.verify(sequence, candidates)]
        stats.target_verification_calls += 1
        if len(predictions) != len(candidates) + 1:
            raise ValueError("Verifier returned an invalid prediction block")

        accepted = 0
        relaxed = 0
        while accepted < len(candidates):
            token = candidates[accepted]
            expected = predictions[accepted]
            if token != expected:
                if (
                    accept_motion is None
                    or eos_token_id in (token, expected)
                    or not accept_motion(generated, token, expected)
                ):
                    break
                relaxed += 1
            sequence.append(token)
            generated.append(token)
            accepted += 1
            stats.accepted_draft_tokens += 1
            if token == eos_token_id:
                stats.accepted_draft_end_markers += 1
            else:
                stats.accepted_draft_action_tokens += 1
            if token == eos_token_id:
                break

        stats.accepted_relaxed_action_tokens += relaxed
        correction = None
        bonus = None
        if generated[-1] != eos_token_id:
            if accepted < len(candidates):
                next_token = predictions[accepted]
                correction = next_token
                stats.target_correction_tokens += 1
            else:
                next_token = predictions[-1]
                bonus = next_token
                stats.target_bonus_tokens += 1
            sequence.append(next_token)
            generated.append(next_token)

        verifier.commit(sequence)
        if events is not None:
            events.append(
                {
                    "round": stats.target_verification_calls,
                    "candidates": candidates,
                    "candidate_count": len(candidates),
                    "accepted_prefix": candidates[:accepted],
                    "accepted_action_tokens": sum(t != eos_token_id for t in candidates[:accepted]),
                    "accepted_relaxed_action_tokens": relaxed,
                    "rejection_index": accepted if accepted < len(candidates) else None,
                    "target_correction": correction,
                    "target_bonus": bonus,
                }
            )
        if complete is not None and generated[-1] != eos_token_id:
            completion = complete(generated, stats.target_verification_calls)
            if completion is not None:
                break

    stats.generated_tokens = len(generated)
    stats.stopped_on_eos = generated[-1] == eos_token_id
    stats.stopped_with_completion = completion is not None
    assert stats.generated_tokens == (
        stats.initial_target_tokens
        + stats.accepted_draft_tokens
        + stats.target_correction_tokens
        + stats.target_bonus_tokens
    )
    return DecodeResult(sequence, generated, stats, completion, events)
