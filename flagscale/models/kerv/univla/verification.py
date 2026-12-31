# SPDX-License-Identifier: MIT
# Copyright (c) 2025 PineTreeWss
# Adapted from KERV UniVLA for FlagScale. See ../THIRD_PARTY_NOTICES.md.

"""Strict feature-conditioned speculation for the independent reference drafter.

Target last-layer features f[t] are paired with the embedding of token[t+1].
Speculative feature inputs are discarded and replaced by verified target
features after every verification. The FAST generator adds its motion and
completion callbacks during the acceptance step.
"""

import time
from contextlib import nullcontext

from .protocol import strict_decode


def _sync(device):
    import torch

    if device.type in {"cuda", "npu", "musa"}:
        getattr(torch, device.type).synchronize(device)


def _model_device(model):
    return next(model.parameters()).device


def crop_cache(cache, length):
    """Crop only the sequence axis; support HF dynamic and Emu3 legacy caches."""
    if cache is None:
        if length:
            raise RuntimeError("Model did not return KV cache")
        return None
    if hasattr(cache, "crop"):
        cache.crop(length)
        return cache
    # Transformers 4.40 DynamicCache predates its public crop() method.
    if isinstance(getattr(cache, "key_cache", None), list) and isinstance(
        getattr(cache, "value_cache", None), list
    ):
        cache.key_cache = [t[..., :length, :] for t in cache.key_cache]
        cache.value_cache = [t[..., :length, :] for t in cache.value_cache]
        if hasattr(cache, "_seen_tokens"):
            cache._seen_tokens = length
        return cache
    if isinstance(cache, (tuple, list)):
        layers = []
        for layer in cache:
            if len(layer) != 2:
                raise TypeError("Expected a legacy (key, value) cache per layer")
            layers.append(tuple(t[..., :length, :] for t in layer))
        return tuple(layers)
    raise TypeError("Unsupported KV cache type: " + type(cache).__name__)


def _restricted_greedy(logits, allowed):
    """Sorted IDs preserve full-vocabulary torch.argmax tie-breaking."""
    import torch

    ids = torch.tensor(sorted(set(int(x) for x in allowed)), device=logits.device, dtype=torch.long)
    if ids.numel() == 0:
        raise ValueError("No allowed action tokens")
    if int(ids.min()) < 0 or int(ids.max()) >= logits.shape[-1]:
        raise ValueError("Allowed token ID is outside model vocabulary")
    return ids[logits.index_select(-1, ids).argmax(-1)]


def _token_input(model, tokens, device):
    import torch

    host_ids = getattr(model.get_input_embeddings(), "input_ids_on_cpu", None)
    if host_ids is not None:
        return host_ids(tokens)
    return nullcontext(torch.tensor([tokens], device=device, dtype=torch.long))


class _TargetFeatureVerifier:
    def __init__(self, model, initial_mask, allowed, projection=None, *, cache_capacity=None):
        self.model, self.initial_mask, self.allowed = model, initial_mask, allowed
        self.device = _model_device(model)
        self.projection = projection
        self.cache, self.features = None, None
        self.feature_buffer = None
        self.cache_capacity = cache_capacity
        if cache_capacity is not None:
            from .verification_cache import VerificationCache

            self.cache = VerificationCache(cache_capacity)
        self.cached_tokens = []
        self.cache_length = 0
        self.prefill_ms = self.verification_ms = self.cache_crop_ms = 0.0
        self.forward_calls = 0

    def _forward(self, tokens, *, last_only=False):
        import torch

        length = self.cache_length + len(tokens)
        mask = torch.ones((1, length), device=self.device, dtype=self.initial_mask.dtype)
        with torch.inference_mode(), _token_input(self.model, tokens, self.device) as ids:
            if self.projection is None:
                output = self.model(
                    input_ids=ids,
                    attention_mask=mask,
                    past_key_values=self.cache,
                    use_cache=True,
                    output_hidden_states=True,
                    return_dict=True,
                )
                hidden = output.hidden_states[-1] if output.hidden_states else None
                logits = output.logits[0, -1:] if last_only else output.logits[0]
                predictions = _restricted_greedy(logits, self.allowed)
            else:
                output = self.projection(
                    ids, attention_mask=mask, past_key_values=self.cache, last_only=last_only
                )
                hidden, predictions = output.last_hidden_state, output.next_token_ids[0]
        if output.past_key_values is None or hidden is None:
            raise RuntimeError("The target must return its KV cache and last-layer features")
        hidden = hidden.detach()
        if hidden.ndim != 3 or hidden.shape[:2] != ids.shape:
            raise RuntimeError("Target features must describe exactly the new input tokens")
        if self.cache_capacity is None:
            self.features = (
                hidden if self.features is None else torch.cat((self.features, hidden), dim=1)
            )
        else:
            if self.feature_buffer is None:
                self.feature_buffer = hidden.new_empty((1, self.cache_capacity, hidden.shape[-1]))
            self.feature_buffer[:, self.cache_length : length].copy_(hidden)
            self.features = self.feature_buffer[:, :length]
        self.cache = output.past_key_values
        self.cached_tokens.extend(int(token) for token in tokens)
        self.cache_length = length
        self.forward_calls += 1
        return predictions.tolist()

    def start(self, prompt):
        if self.cache_length or self.cached_tokens:
            raise RuntimeError("A verifier instance handles one generation request")
        _sync(self.device)
        started = time.perf_counter()
        predictions = self._forward(list(prompt), last_only=True)
        _sync(self.device)
        self.prefill_ms += (time.perf_counter() - started) * 1000
        return int(predictions[-1])

    def verify(self, prefix, candidates):
        if self.cache_length != len(prefix) - 1 or self.cached_tokens != list(prefix[:-1]):
            raise RuntimeError(
                "Target KV/features must exclude exactly the committed pending token"
            )
        _sync(self.device)
        started = time.perf_counter()
        predictions = self._forward([int(prefix[-1]), *map(int, candidates)])
        _sync(self.device)
        self.verification_ms += (time.perf_counter() - started) * 1000
        return predictions

    def commit(self, prefix):
        length = len(prefix) - 1
        if length > self.cache_length or self.cached_tokens[:length] != list(prefix[:-1]):
            raise RuntimeError("Cannot retain target features from an unverified token prefix")
        _sync(self.device)
        started = time.perf_counter()
        self.cache = crop_cache(self.cache, length)
        self.features = self.features[:, :length]
        self.cached_tokens = self.cached_tokens[:length]
        self.cache_length = length
        _sync(self.device)
        self.cache_crop_ms += (time.perf_counter() - started) * 1000


class _FeatureConditionedDraft:
    def __init__(self, model, verifier, allowed, eos_token_id, *, projection=None):
        import torch

        self.model, self.verifier = model, verifier
        self.allowed, self.eos_token_id = list(allowed), int(eos_token_id)
        self.device = _model_device(model)
        self.cache, self.cache_length = None, 0
        self.verified_pair_count = 0
        self.verified_next_tokens = []
        self.last_verified_prediction = None
        self.forward_calls = self.feature_rebases = self.discarded_speculative_pairs = 0
        self.true_feature_rows_processed = 0
        self.elapsed_ms = 0.0
        self.projection = projection
        if projection is None:
            self.allowed_tensor = torch.tensor(allowed, device=self.device, dtype=torch.long)
            # A frozen action-row gather changes no target/draft decoder weights.
            head = model.get_output_embeddings()
            head_indices = self.allowed_tensor.to(head.weight.device)
            self.selected_head = head.weight.detach().index_select(0, head_indices).to(self.device)
            bias = getattr(head, "bias", None)
            self.selected_bias = (
                None
                if bias is None
                else bias.detach().index_select(0, head_indices).to(self.device)
            )

    def _forward(self, hidden, next_tokens, total_length):
        import torch

        mask = torch.ones((1, total_length), device=self.device, dtype=torch.long)
        with torch.inference_mode(), _token_input(self.model, next_tokens, self.device) as ids:
            output = self.model(
                hidden_states=hidden,
                input_ids=ids,
                attention_mask=mask,
                past_key_values=self.cache,
                use_cache=True,
                return_dict=True,
            )
        if output.past_key_values is None or output.last_hidden_state.shape[:2] != ids.shape:
            raise RuntimeError("Reference drafter must return matching predicted features and KV")
        self.cache, self.cache_length = output.past_key_values, total_length
        self.forward_calls += 1
        return output.last_hidden_state[:, -1:].detach()

    def _condition_verified_prefix(self, prefix):
        """Retain only pairs previously built from actual target features.

        Even a token accepted by the verifier had a predicted feature during
        drafting. Its associated feature-input KV cannot be retained merely
        because the token ID matched. Rebuild that suffix using target truth.
        """
        count = len(prefix) - 1
        features = self.verifier.features
        if (
            self.verifier.cached_tokens != list(prefix[:-1])
            or features is None
            or features.shape[1] != count
        ):
            raise RuntimeError("Reference drafting requires verified features for prefix[:-1]")
        if features.device != self.device:
            raise ValueError("Target and reference drafter must share the selected device")
        shared = min(self.verified_pair_count, count)
        next_tokens = list(prefix[1:])
        if self.verified_next_tokens[:shared] != next_tokens[:shared]:
            raise RuntimeError("Previously verified draft conditioning tokens changed")
        discarded = self.cache_length - shared
        if discarded < 0:
            raise RuntimeError("Draft cache lost its verified feature prefix")
        if discarded:
            self.feature_rebases += 1
            self.discarded_speculative_pairs += discarded
        self.cache = crop_cache(self.cache, shared) if self.cache is not None else None
        if not shared:
            self.cache = None
        self.cache_length = shared
        if count > shared:
            self.last_verified_prediction = self._forward(
                features[:, shared:count], next_tokens[shared:count], count
            )
            self.true_feature_rows_processed += count - shared
        elif self.last_verified_prediction is None:
            raise RuntimeError("Missing next-feature prediction for the verified prefix")
        self.verified_pair_count = count
        self.verified_next_tokens = next_tokens
        return self.last_verified_prediction

    def _next_token(self, hidden):
        if self.projection is not None:
            return int(self.projection(hidden).reshape(-1)[-1])
        import torch
        from torch.nn import functional as F

        with torch.inference_mode():
            scores = F.linear(
                hidden.to(self.selected_head.dtype), self.selected_head, self.selected_bias
            ).float()
        return int(self.allowed_tensor[scores[0, -1].argmax()])

    def propose(self, prefix, count):
        if count < 1:
            return []
        _sync(self.device)
        started = time.perf_counter()
        predicted_hidden = self._condition_verified_prefix(prefix)
        candidates = []
        for index in range(count):
            token = self._next_token(predicted_hidden)
            candidates.append(token)
            if token == self.eos_token_id:
                break
            if index + 1 < count:
                # This is a predicted feature, not a hidden target forward.
                predicted_hidden = self._forward(predicted_hidden, [token], self.cache_length + 1)
        _sync(self.device)
        self.elapsed_ms += (time.perf_counter() - started) * 1000
        return candidates


class ReferenceSpeculativeGenerator:
    def __init__(self, draft_model, *, lookahead=4):
        if lookahead < 1:
            raise ValueError("lookahead must be positive")
        self.draft_model, self.lookahead = draft_model, lookahead

    def _new_verifier(self, target_model, mask, allowed, *, max_new_tokens):
        return _TargetFeatureVerifier(target_model, mask, allowed)

    def _new_drafter(self, verifier, allowed, eos_token_id):
        return _FeatureConditionedDraft(self.draft_model, verifier, allowed, eos_token_id)

    def _decode(self, prompt, verifier, drafter, *, max_new_tokens, eos_token_id):
        return strict_decode(
            prompt,
            verifier,
            drafter,
            max_new_tokens=max_new_tokens,
            eos_token_id=eos_token_id,
            lookahead=self.lookahead,
        )

    def __call__(
        self,
        *,
        target_model,
        input_ids,
        attention_mask,
        allowed_token_ids,
        eos_token_id,
        max_new_tokens=80,
        **unused,
    ):
        import torch

        if input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] < 1:
            raise ValueError("UniVLA requires one nonempty unpadded request")
        if self.draft_model is target_model:
            raise ValueError("A full target cannot masquerade as its own reference drafter")
        if target_model.training or self.draft_model.training:
            raise ValueError("Target and reference drafter must be in eval mode")
        if getattr(target_model.config, "action_experts", False):
            raise ValueError("Only the discrete native FAST action path is supported")
        mask = attention_mask if attention_mask is not None else torch.ones_like(input_ids)
        if mask.shape != input_ids.shape or not bool(torch.all(mask == 1)):
            raise ValueError("Reference generation requires an all-one prompt mask")
        device = _model_device(target_model)
        if input_ids.device != device or _model_device(self.draft_model) != device:
            raise ValueError("Inputs, target and reference drafter must be on one selected device")
        vocab = target_model.get_output_embeddings().weight.shape[0]
        allowed = sorted(set(int(token) for token in allowed_token_ids) | {int(eos_token_id)})
        if not allowed or allowed[0] < 0 or allowed[-1] >= vocab:
            raise ValueError("Allowed action IDs must fall inside the target vocabulary")
        identity = getattr(target_model, "_univla_target_identity", None)
        provenance = getattr(self.draft_model, "_speculative_provenance", {})
        expected_identity = provenance.get("target_model_identity")
        if expected_identity is not None and expected_identity != identity:
            raise ValueError("Reference drafter belongs to a different target/adapter identity")
        _sync(device)
        started = time.perf_counter()
        verifier = self._new_verifier(target_model, mask, allowed, max_new_tokens=max_new_tokens)
        drafter = self._new_drafter(verifier, allowed, eos_token_id)
        result = self._decode(
            input_ids[0].tolist(),
            verifier,
            drafter,
            max_new_tokens=max_new_tokens,
            eos_token_id=int(eos_token_id),
        )
        sequences = torch.tensor([result.sequences], dtype=input_ids.dtype, device=device)
        _sync(device)
        stats = result.stats.to_dict()
        stats.update(
            method="strict_reference_feature_speculation",
            draft_kind=provenance.get("draft_kind", "reference_feature_fusion"),
            draft_trained=bool(provenance.get("trained", False)),
            feature_conditioning="target_last_layer_hidden_plus_next_token_embedding",
            draft_inference_parameter_dtype=str(next(self.draft_model.parameters()).dtype),
            draft_training_parameter_dtype=provenance.get("precision_independent_parameters"),
            target_embedding_dtype=str(target_model.get_input_embeddings().weight.dtype),
            draft_checkpoint_sha256=provenance.get("checkpoint_sha256"),
            target_prefill_ms=verifier.prefill_ms,
            target_verify_ms=verifier.verification_ms,
            target_cache_crop_ms=verifier.cache_crop_ms,
            target_forward_calls=verifier.forward_calls,
            draft_forward_ms=drafter.elapsed_ms,
            draft_forward_calls=drafter.forward_calls,
            draft_feature_rebases=drafter.feature_rebases,
            draft_discarded_speculative_pairs=drafter.discarded_speculative_pairs,
            draft_true_feature_rows_processed=drafter.true_feature_rows_processed,
            target_feature_rows_kept=0 if verifier.features is None else verifier.features.shape[1],
            target_preallocated_cache_appends=getattr(verifier.cache, "append_calls", 0),
            generation_wall_ms=(time.perf_counter() - started) * 1000,
            relaxed_acceptance=False,
            kalman_compensation=False,
        )
        if result.verification_events is not None:
            stats["verification_events"] = result.verification_events
        return {"sequences": sequences, "stats": stats, "completion": result.completion}
