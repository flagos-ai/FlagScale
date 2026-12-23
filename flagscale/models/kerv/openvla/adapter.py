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

"""OpenVLA tree decoding against the public KERV 4abb3df model API."""

from __future__ import annotations

import json
import shutil
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from ..runtime import verify_candidates
from .verified_suffix import ACTION_DIM, ActionTokens, use_verified_suffix


class OpenVLAPolicy:
    """Run the KERV target and draft without changing their generation methods.

    The public model owns the KV layout and the draft tree. FlagScale chooses
    the accepted path and the completion schedule. Call record_executed only
    after the simulator accepts the action, then reset between episodes.
    """

    def __init__(self, model, tree_ops, *, suffix_steps: int = 3, cache=None):
        if suffix_steps < 0:
            raise ValueError("suffix_steps must be non-negative")
        if model.get_action_dim() != ACTION_DIM:
            raise ValueError("This policy requires seven-dimensional OpenVLA actions")
        self.model = model
        self.tree_ops = tree_ops
        self.suffix_steps = suffix_steps
        self.cache = cache
        self.vocabulary = range(model.vocab_size - len(model.bin_centers) - 1, model.vocab_size)
        self.reset()

    def reset(self) -> None:
        self.model.start_rollout(kalman_cfg={"enabled": True, "tree_enabled": True})
        self.history: list[np.ndarray] = []

    def to_action(self, result: ActionTokens) -> np.ndarray:
        """Dequantize OpenVLA's reverse-ordered bins using suite-specific statistics."""
        stats = self.model.get_action_stats()
        indices = self.model.vocab_size - 1 - np.asarray(result.tokens)
        centers = self.model.bin_centers
        normalized = centers[indices.clip(0, len(centers) - 1)]
        low, high = np.asarray(stats["q01"]), np.asarray(stats["q99"])
        action = np.where(
            stats.get("mask", True), low + (normalized + 1) * 0.5 * (high - low), normalized
        )
        if action.shape != (ACTION_DIM,) or not np.isfinite(action).all():
            raise ValueError("Invalid OpenVLA action")
        return action

    def record_executed(self, result: ActionTokens) -> None:
        # KERV uses the original, unbinarized gripper value for motion feedback.
        self.history.append(self.to_action(result))
        self.model._token_history.append(list(result.tokens))

    @torch.inference_mode()
    def decode(self, inputs, *, threshold: float) -> ActionTokens:
        """Verify one action, reusing the public tree and KV commit primitives."""
        model = self.model
        language = model.base_model.language_model
        step = len(self.history)
        use_suffix = use_verified_suffix(step, self.suffix_steps, has_history=bool(self.history))
        model.set_step_context(step, self.history)
        model.set_dynamic_threshold(threshold)
        model.ea_layer.reset_kv()
        self.tree_ops.reset_tree_mode(model.ea_layer)
        language.tree_mask = None
        language._flagos_external_causal_mask = None

        ids, attention = inputs["input_ids"], inputs["attention_mask"]
        # The token after the OpenVLA instruction is a single Llama space.
        if ids.shape[0] != 1:
            raise ValueError("Expected a single observation")
        if ids[0, -1].item() != 29871:
            ids = torch.cat((ids, ids.new_full((1, 1), 29871)), dim=1)
            attention = torch.cat((attention, attention.new_ones((1, 1))), dim=1)
        prompt = model.base_model.prepare_inputs_for_generation(
            ids, attention_mask=attention, pixel_values=inputs["pixel_values"], use_cache=True
        )
        if self.cache is not None:
            self.cache.reset()
            prompt["past_key_values"] = self.cache
        draft, paths, mask, positions, _, _, _, past, embeds, attention = (
            self.tree_ops.initialize_tree(prompt, model, None)
        )
        input_length = ids.shape[1] - 1
        prefix: list[int] = []
        accepts: list[int] = []
        while len(prefix) < ACTION_DIM:
            language.tree_mask = mask.to(ids.device)
            draft, paths = draft.to(ids.device), paths.to(ids.device)
            logits, hidden, _, past, _ = self.tree_ops.tree_decoding(
                model, embeds, draft, attention, past, positions, paths
            )
            # A -1 retrieval index means a padded path, not the last action.
            candidates = torch.nn.functional.pad(draft[0], (0, 1), value=-1)[paths]
            chosen = verify_candidates(candidates, logits, threshold)
            row = chosen.best_path
            accepted = min(chosen.accept_length, ACTION_DIM - len(prefix) - 1)
            prefix.extend(candidates[row, : accepted + 1].tolist())
            accepts.append(accepted)
            if len(prefix) == ACTION_DIM or use_suffix:
                break
            if chosen.next_token.item() not in self.vocabulary:
                raise ValueError("Verifier ended the action before all dimensions were decoded")
            # Public KERV commits the target root AND the accepted drafts.
            # It then starts the next tree at the target's correction token.
            ids, draft, paths, mask, positions, _, embeds, past, attention, stop = (
                self.tree_ops.update_inference_inputs(
                    embeds,
                    ids,
                    input_length,
                    candidates,
                    row,
                    accepted,
                    paths,
                    None,
                    len(prefix) - accepted - 1,
                    past,
                    model,
                    hidden,
                    logits[row, accepted],
                    attention,
                    precomputed_token=chosen.next_token,
                    return_stop=True,
                )
            )
            if stop:
                raise ValueError("Unexpected end of a partial OpenVLA action")
        # kelman_predict_tokens is the spelling in the public KERV model.
        estimate = model.kelman_predict_tokens() if len(prefix) < ACTION_DIM else None
        return ActionTokens.complete(
            prefix, accepts, vocabulary=self.vocabulary, prediction=estimate
        )


def _load_speculative_model(model_cls, base, checkpoint, draft_checkpoint):
    """Normalize CUDA storage tags before KERV loads the local draft.

    KERV 4abb3df loads pytorch_model.bin without map_location. Re-serialize
    only the CPU state dict in a private directory while constructing the
    wrapper. The verifier supplies the shared token embedding.
    """
    source = Path(draft_checkpoint)
    with TemporaryDirectory(prefix="kerv-draft-") as directory:
        target = Path(directory)
        shutil.copyfile(source / "config.json", target / "config.json")
        state = torch.load(source / "pytorch_model.bin", map_location="cpu", weights_only=True)
        state.pop("embed_tokens.weight", None)
        torch.save(state, target / "pytorch_model.bin")
        del state
        return model_cls(base, str(checkpoint), directory)


def load_policy(
    checkpoint: str,
    draft_checkpoint: str,
    suite: str,
    *,
    platform: str,
    device_index: int,
    suffix_steps: int,
    quantize: bool,
    musa_vision_graph: bool = False,
    musa_resident_kv: bool = False,
):
    """Load a matching local OpenVLA verifier and KERV drafter on one device."""
    from ..platforms import resolve_device

    if musa_vision_graph and platform != "moore":
        raise ValueError("musa_vision_graph requires the moore platform")
    if musa_resident_kv and platform != "moore":
        raise ValueError("musa_resident_kv requires the moore platform")
    device = resolve_device(platform, device_index)
    backend = import_module(f"flagscale.models.kerv.platforms.{platform}")
    # Import from KERV/openvla/prismatic to avoid the training-only RLDS imports
    # in prismatic/__init__.py. FlagScale scopes this path to the worker.
    from extern.hf import utils
    from extern.hf.configuration_prismatic import OpenVLAConfig
    from extern.hf.modeling_prismatic import OpenVLAForActionPrediction
    from extern.hf.modeling_speculation import SpecVLAforActionPrediction
    from extern.hf.processing_prismatic import (
        PrismaticImageProcessor,
        PrismaticProcessor,
    )

    # KERV passes the nested text config directly to the Llama constructor.
    # Keep the explicit tree mask on the eager path in both configurations.
    config = OpenVLAConfig.from_pretrained(checkpoint, local_files_only=True, use_spec=True)
    config.text_config._attn_implementation = "eager"
    base = OpenVLAForActionPrediction.from_pretrained(
        checkpoint,
        config=config,
        local_files_only=True,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        attn_implementation="eager",
    ).eval()
    stats_path = Path(checkpoint) / "dataset_statistics.json"
    stats = json.loads(stats_path.read_text()) if stats_path.is_file() else base.norm_stats
    if not stats:
        raise ValueError("Missing OpenVLA action statistics in the checkpoint")
    key = suite if suite in stats else f"{suite}_no_noops"
    if key not in stats:
        raise ValueError(f"No action statistics for {suite}")
    # KERV's Kalman tree calls get_action_dim() without a suite argument.
    base.norm_stats = {key: stats[key]}
    model = _load_speculative_model(SpecVLAforActionPrediction, base, checkpoint, draft_checkpoint)
    options = {"vision_graph": musa_vision_graph} if platform == "moore" else {}
    info = backend.configure_openvla(base, quantize=quantize, **options)
    info["attention"] = base.language_model.config._attn_implementation
    model.eval().to(device)
    # MMModel's tree mask and position IDs are ordinary tensor attributes.
    model.ea_layer.init_tree()
    if platform == "ascend":
        info["vectorized_searchsorted"] = backend.configure_draft(model.ea_layer)
    elif platform == "moore":
        info["stable_draft_selection"] = backend.configure_draft(model.ea_layer)
    # A path limit changes which candidates participate in verification.
    # Keep the platform-specific widths used by the deployment profiles.
    model._flagos_static_tree_runtime_enabled = True
    model._flagos_tree_verify_max_paths = 24 if platform == "moore" else 0
    model._flagos_kv_commit_batched_enabled = True
    info["verify_max_paths"] = model._flagos_tree_verify_max_paths
    model._flagos_tree_builder_enabled = True
    model._flagos_kalman_batch_enabled = True
    cache = None
    if musa_resident_kv:
        from extern.hf.flagos_persistent_cache import KervPersistentTreeCache

        cache = KervPersistentTreeCache(
            base.language_model.config,
            prefix_capacity=320,
            tree_capacity=320,
            device=device,
            dtype=torch.bfloat16,
        )
        backend.configure_cache(cache)
    processor = PrismaticProcessor(
        image_processor=PrismaticImageProcessor.from_pretrained(checkpoint, local_files_only=True),
        tokenizer=model.tokenizer,
    )
    policy = OpenVLAPolicy(model, utils, suffix_steps=suffix_steps, cache=cache)
    return policy, processor, device, info
