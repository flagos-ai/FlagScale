# SPDX-License-Identifier: MIT
# Copyright (c) 2025 PineTreeWss
# Adapted from KERV UniVLA for FlagScale. See ../THIRD_PARTY_NOTICES.md.

"""Motion-conditioned speculative decoding for the native FAST action block."""

import math
import time
from collections import deque

from .draft import load_reference_draft
from .fast import FastPrefixCompleter
from .policy import EOA_TOKEN_ID
from .protocol import strict_decode
from .verification import (
    ReferenceSpeculativeGenerator,
    _FeatureConditionedDraft,
    _TargetFeatureVerifier,
)


class FastKervGenerator(ReferenceSpeculativeGenerator):
    def __init__(
        self,
        draft,
        policy,
        *,
        mode,
        lookahead,
        completion_round,
        min_coefficients,
        base_tolerance,
        max_tolerance,
        history_size,
        offload_full_head,
        preallocate_verifier_cache,
        offload_cold_embeddings,
        projection=None,
    ):
        super().__init__(draft, lookahead=lookahead)
        import numpy as np

        if mode not in {"strict", "kerv", "kerv++"}:
            raise ValueError("mode must be strict, kerv, or kerv++")
        if completion_round < 0 or not 1 <= min_coefficients <= 70 or history_size < 2:
            raise ValueError("Invalid FAST completion configuration")
        if not 0 <= base_tolerance <= max_tolerance < 1:
            raise ValueError("Require 0 <= base_tolerance <= max_tolerance < 1")
        if mode != "kerv++" and (
            offload_full_head or preallocate_verifier_cache or offload_cold_embeddings
        ):
            raise ValueError("Head and embedding offload and cache preallocation require KERV++")
        self.mode, self.policy = mode, policy
        self.completion_round, self.min_coefficients = completion_round, min_coefficients
        self.base_tolerance, self.max_tolerance = base_tolerance, max_tolerance
        self.history = deque(maxlen=history_size)
        self.projection = projection
        self.offload_full_head = offload_full_head
        self.preallocate_verifier_cache = preallocate_verifier_cache
        self.offload_cold_embeddings = offload_cold_embeddings
        self.completer = FastPrefixCompleter(
            policy.action_tokenizer,
            last_vocab_id=policy.last_vocab_id,
            action_low=policy.action_low,
            action_high=policy.action_high,
            device=policy.device,
            eos_token_id=EOA_TOKEN_ID,
        )
        self.inverse_basis = np.asarray(self.completer.cpu_inverse_basis)
        if mode == "kerv++" and self.projection is None:
            from .projection import RestrictedVerification

            self.projection = RestrictedVerification(policy.model, policy.allowed_token_ids)
        if offload_full_head:
            target_head = policy.model.get_output_embeddings()
            draft_head = draft.get_output_embeddings()
            if draft_head.weight.data_ptr() != target_head.weight.data_ptr():
                raise ValueError("Target and draft must share the original output head weights")
            if target_head.weight.device.type != "cpu":
                draft.lm_head = self.projection.offload_full_head()
            del target_head, draft_head
        if offload_cold_embeddings:
            from .embedding import offload_cold_input_embeddings

            offload_cold_input_embeddings(
                policy.model,
                draft,
                action_token_ids=policy.allowed_token_ids,
                tokenizer=policy.tokenizer,
            )
        if (offload_full_head or offload_cold_embeddings) and policy.device.type in {
            "cuda",
            "npu",
            "musa",
        }:
            getattr(policy.torch, policy.device.type).empty_cache()

    def reset_episode(self):
        self.history.clear()

    def record_executed_action(self, action):
        row = tuple(map(float, action))
        if len(row) != 7 or not all(map(math.isfinite, row)) or row[-1] not in (-1.0, 1.0):
            raise ValueError("Expected a finite seven-dimensional command with binary gripper")
        self.history.append(row)

    def _new_verifier(self, target_model, mask, allowed, *, max_new_tokens):
        capacity = mask.shape[1] + max_new_tokens if self.preallocate_verifier_cache else None
        return _TargetFeatureVerifier(
            target_model, mask, allowed, self.projection, cache_capacity=capacity
        )

    def _new_drafter(self, verifier, allowed, eos_token_id):
        project = self.projection.next_ids if self.projection is not None else None
        return _FeatureConditionedDraft(
            self.draft_model, verifier, allowed, eos_token_id, projection=project
        )

    def _decode(self, prompt, verifier, drafter, *, max_new_tokens, eos_token_id):
        import numpy as np

        history = tuple(self.history)
        self.motion_events = []
        self.motion_ms = 0.0
        self.threshold = None
        self.completion_at_round = None
        self.completion_rejections = []
        accept_motion, complete = None, None
        if self.mode != "strict" and len(history) >= 2:
            action_span = np.asarray(self.policy.action_high) - np.asarray(self.policy.action_low)
            span = np.where(action_span[:6] > 0, action_span[:6], 1)
            motion = np.median(np.abs(np.diff(np.asarray(history)[:, :6], axis=0)) / span)
            self.threshold = min(self.max_tolerance, self.base_tolerance + float(motion))

            def accept_motion(generated, candidate, target):
                started = time.perf_counter()
                left, right = [*generated, candidate], [*generated, target]
                try:
                    left_prefix, right_prefix = (
                        self.completer.parse(left),
                        self.completer.parse(right),
                    )
                    aligned = (
                        left_prefix.coefficient_count == right_prefix.coefficient_count
                        and left_prefix.coefficient_count > 0
                        and left_prefix.decoded_coefficient_count
                        == right_prefix.decoded_coefficient_count
                        and not left_prefix.pending_bytes
                        and not right_prefix.pending_bytes
                        and not left_prefix.cleanup_sensitive
                        and not right_prefix.cleanup_sensitive
                    )
                    if not aligned:
                        return False
                    # With a shared suffix the two completions' difference is
                    # exactly the inverse transform of their known difference.
                    delta = np.zeros(70)
                    count = left_prefix.coefficient_count
                    delta[:count] = np.subtract(left_prefix.coefficients, right_prefix.coefficients)
                    grip_equal = not np.any(delta[6::7])
                    action_delta = self.inverse_basis @ delta.reshape(10, 7) / self.completer.scale
                    motion_error = 0.5 * float(np.max(np.abs(action_delta[:, :6])))
                except ValueError:
                    return False
                finally:
                    self.motion_ms += (time.perf_counter() - started) * 1000
                accepted = bool(grip_equal and motion_error <= self.threshold)
                self.motion_events.append(
                    {
                        "token_position": len(generated),
                        "candidate": candidate,
                        "target": target,
                        "max_action_error_normalized": motion_error,
                        "threshold": self.threshold,
                        "accepted": accepted,
                    }
                )
                return accepted

            def complete(generated, round_number):
                if not self.completion_round or round_number < self.completion_round:
                    return None
                started = time.perf_counter()
                try:
                    prefix = self.completer.parse(generated)
                    if prefix.pending_bytes or prefix.coefficient_count < self.min_coefficients:
                        return None
                    result = self.completer.complete(prefix, history)
                    if result.compensated_coefficients:
                        # The continuous reconstruction can already imply a
                        # grip change. Finish model verification rather than
                        # letting a held gripper override that command.
                        low, high = (
                            float(self.policy.action_low[-1]),
                            float(self.policy.action_high[-1]),
                        )
                        grip = 0.5 * (result.normalized_actions[:, -1] + 1) * (high - low) + low
                        valid = (grip > 0) == (history[-1][-1] > 0)
                        if not bool(valid.all().item()):
                            self.completion_rejections.append(
                                {
                                    "round": round_number,
                                    "verified_coefficients": prefix.coefficient_count,
                                    "reason": "gripper_change_predicted",
                                }
                            )
                            return None
                    self.completion_at_round = round_number
                    return result
                except ValueError:
                    return None
                finally:
                    self.motion_ms += (time.perf_counter() - started) * 1000

        result = strict_decode(
            prompt,
            verifier,
            drafter,
            max_new_tokens=max_new_tokens,
            eos_token_id=eos_token_id,
            lookahead=self.lookahead,
            accept_motion=accept_motion,
            complete=complete,
            trace_verification=True,
        )
        if self.mode != "strict" and result.stats.stopped_on_eos:
            # Native FAST tolerates invalid UTF-8 and unknown IDs. Check the
            # KERV output before the robot controller sees a decoded block.
            self.completer.parse(result.generated)
        return result

    def __call__(self, **request):
        if (
            set(request["allowed_token_ids"]) != set(self.policy.allowed_token_ids)
            or request["eos_token_id"] != EOA_TOKEN_ID
        ):
            raise ValueError("The policy action vocabulary or EOA marker changed")
        if request["target_model"] is not self.policy.model:
            raise ValueError("FAST verifier belongs to a different policy")
        result = super().__call__(**request)
        completion = result["completion"]
        completion_stats = completion.metadata() if completion is not None else None
        if completion_stats is not None:
            completion_stats["verification_round"] = self.completion_at_round
        result["stats"].update(
            method={
                "strict": "strict_reference_feature_speculation",
                "kerv": "kerv_fast",
                "kerv++": "kerv_plus_fast",
            }[self.mode],
            relaxed_acceptance=self.threshold is not None,
            kalman_compensation=completion is not None and completion.method == "kalman_dct",
            action_vocabulary_projection=self.projection is not None,
            full_output_head_offloaded=self.offload_full_head,
            cold_input_embeddings_offloaded=self.offload_cold_embeddings,
            preallocated_verifier_cache=self.preallocate_verifier_cache,
            draft_source_checkpoint_sha256=self.draft_model._speculative_provenance.get(
                "runtime_bfloat16_source_sha256"
            ),
            motion_threshold=self.threshold,
            motion_feedback={
                "source": "executed_simulator_commands",
                "samples": list(self.history),
                "kinematics_device": "cpu",
                "compensation_device": str(self.policy.device),
            },
            motion_events=self.motion_events,
            motion_processing_ms=self.motion_ms,
            completion_rejections=self.completion_rejections,
            completion=completion_stats,
        )
        return result


def load_generator(
    policy,
    draft_checkpoint,
    *,
    mode="kerv++",
    lookahead=12,
    completion_round=1,
    min_coefficients=49,
    base_tolerance=0.025,
    max_tolerance=0.05,
    history_size=8,
    offload_full_head=None,
    preallocate_verifier_cache=False,
    offload_cold_embeddings=None,
):
    """Bind a trained feature draft and action scorer to a single policy instance."""
    if offload_full_head is None:
        offload_full_head = mode == "kerv++"
    if offload_cold_embeddings is None:
        offload_cold_embeddings = mode == "kerv++" and policy.device.type == "musa"
    projection = None
    if offload_full_head:
        if mode != "kerv++":
            raise ValueError("Output-head offload requires KERV++")
        from .projection import RestrictedVerification

        projection = RestrictedVerification(policy.model, policy.allowed_token_ids)
        # Compact rows are shared by both decoders. Free the dense head before
        # placing the independent draft layers on the device.
        projection.offload_full_head()
    draft = load_reference_draft(
        policy.model,
        draft_checkpoint,
        parameter_dtype=policy.model.get_input_embeddings().weight.dtype,
        allow_cpu_head=offload_full_head,
    )
    return FastKervGenerator(
        draft,
        policy,
        mode=mode,
        lookahead=lookahead,
        completion_round=completion_round,
        min_coefficients=min_coefficients,
        base_tolerance=base_tolerance,
        max_tolerance=max_tolerance,
        history_size=history_size,
        offload_full_head=offload_full_head,
        preallocate_verifier_cache=preallocate_verifier_cache,
        offload_cold_embeddings=offload_cold_embeddings,
        projection=projection,
    )
