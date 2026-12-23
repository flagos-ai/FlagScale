# SPDX-License-Identifier: MIT
# Copyright (c) 2025 PineTreeWss
# Adapted from KERV UniVLA for FlagScale. See ../THIRD_PARTY_NOTICES.md.

"""UniVLA image policy using local Emu3, FAST and LIBERO assets.

Image processing, vocabulary bounds, normalization and gripper signs follow
the upstream image wrapper at a91ee5f. External processors must be trusted.
"""

from __future__ import annotations

import contextlib
import io
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable

UPSTREAM_COMMIT = "a91ee5f269d7ad46d46635ee6481d2eb655b4af9"
MODEL_REVISION = "df6c94ff872f4fc056693e507c033ca390694118"
EOA_TOKEN_ID = 151845


def decode_fast_without_error_fallback(processor, tokens, *, time_horizon, action_dim):
    """Turn upstream's printed decode-error/zero fallback into an explicit error.

    Valid FAST decoding is delegated unchanged, including coefficient padding or
    truncation. This integration runs serial batch-one decoding; stdout capture
    is not a general thread-safe tokenizer wrapper.
    """
    captured = io.StringIO()
    try:
        with contextlib.redirect_stdout(captured):
            result = processor.decode(tokens, time_horizon=time_horizon, action_dim=action_dim)
    finally:
        diagnostic = captured.getvalue()
        if diagnostic:
            sys.stdout.write(diagnostic)
    error_prefixes = ("Shape Error:", "Token Decode Error:", "Unexpected Error:")
    errors = [
        line.strip() for line in diagnostic.splitlines() if line.lstrip().startswith(error_prefixes)
    ]
    if errors:
        raise ValueError(
            "FAST decoder reported an error and substituted zero coefficients: "
            + " | ".join(errors)
        )
    return result


def completed_action_token_ids(tokens: list[int], eos_token_id: int = EOA_TOKEN_ID) -> list[int]:
    """Do not silently drop a real action token when generation hits its limit."""
    if not tokens or tokens[-1] != eos_token_id:
        raise ValueError(
            "Action generation did not finish with EOA; increase max_new_tokens or inspect the policy"
        )
    if eos_token_id in tokens[:-1]:
        raise ValueError("Unexpected tokens after the first EOA")
    if len(tokens) == 1:
        raise ValueError("Policy returned EOA without any action tokens")
    return tokens[:-1]


@dataclass
class NativePolicyConfig:
    source_root: Path
    checkpoint: Path
    vision_tokenizer: Path
    fast_tokenizer: Path | None = None
    normalizer: Path | None = None
    platform: str = "ascend"
    device_index: int = 0
    attn_implementation: str = "sdpa"
    max_new_tokens: int = 80
    base_revision: str = MODEL_REVISION
    metax_w8a16: bool = False
    metax_w8a16_execution: str = "grouped"
    metax_fused_swiglu: bool = False
    metax_folded_gqa: bool = False

    def validate(self) -> None:
        self.source_root = Path(self.source_root).expanduser().resolve()
        self.checkpoint = Path(self.checkpoint).expanduser().resolve()
        self.vision_tokenizer = Path(self.vision_tokenizer).expanduser().resolve()
        self.fast_tokenizer = Path(
            self.fast_tokenizer or self.source_root / "pretrain/fast"
        ).resolve()
        self.normalizer = Path(
            self.normalizer or self.source_root / "configs/normalizer_libero/norm_stats.json"
        ).resolve()
        for path in (self.source_root, self.checkpoint, self.vision_tokenizer, self.fast_tokenizer):
            if not path.is_dir():
                raise FileNotFoundError(path)
        for path in (
            self.checkpoint / "config.json",
            self.normalizer,
            self.source_root / "reference/Emu3/emu3/mllm/modeling_emu3.py",
        ):
            if not path.is_file():
                raise FileNotFoundError(path)
        if self.max_new_tokens < 2:
            raise ValueError("max_new_tokens must allow action tokens and EOA")
        if self.platform != "metax" and (
            self.metax_w8a16 or self.metax_folded_gqa or self.metax_fused_swiglu
        ):
            raise ValueError("MetaX options require platform=metax")
        if self.metax_folded_gqa and self.attn_implementation != "sdpa":
            raise ValueError("Folded GQA requires SDPA")


@contextlib.contextmanager
def _source_path(root):
    """Expose the external UniVLA checkout only while importing its model."""
    before = sys.path[:]
    try:
        sys.path[:0] = [str(root / "reference/Emu3"), str(root)]
        yield
    finally:
        sys.path[:] = before


class NativePolicy:
    """Decode a single pair of full and wrist images into ten control actions."""

    def __init__(self, config: NativePolicyConfig):
        config.validate()
        import numpy as np
        import torch
        from transformers import AutoImageProcessor, AutoModel, AutoProcessor

        from ..platforms import resolve_device
        from .draft import bind_target_identity

        self.device = resolve_device(config.platform, config.device_index)
        with _source_path(config.source_root):
            from emu3.mllm import Emu3MoE, Emu3Processor, Emu3Tokenizer

            self.model = Emu3MoE.from_pretrained(
                str(config.checkpoint),
                torch_dtype=torch.bfloat16,
                attn_implementation=config.attn_implementation,
                local_files_only=True,
            )
        self.config, self.np, self.torch = config, np, torch
        if getattr(self.model.config, "action_experts", False):
            raise ValueError("The UniVLA image policy requires discrete FAST actions")
        self.weight_quantization = None
        if config.metax_w8a16:
            from ..platforms.metax.metax_weight_quantization import apply_metax_w8a16

            self.weight_quantization = apply_metax_w8a16(
                self.model, execution=config.metax_w8a16_execution
            )
        self.model = self.model.to(self.device)
        self.swiglu_fusion = None
        if config.metax_fused_swiglu:
            from ..platforms.metax.metax_swiglu import install_rounded_swiglu

            self.swiglu_fusion = install_rounded_swiglu(self.model)
        bind_target_identity(self.model, config.checkpoint, config.base_revision)
        self.model.eval()
        self.folded_gqa = None
        if config.metax_folded_gqa:
            from ..platforms.metax.metax_folded_gqa import install_folded_gqa

            self.folded_gqa = install_folded_gqa(self.model)
        self.tokenizer = Emu3Tokenizer.from_pretrained(
            str(config.checkpoint),
            model_max_length=self.model.config.max_position_embeddings,
            padding_side="right",
            use_fast=False,
            local_files_only=True,
        )
        self.image_processor = AutoImageProcessor.from_pretrained(
            str(config.vision_tokenizer),
            trust_remote_code=True,
            local_files_only=True,
        )
        # Preserve the official FP32 VQ encoder rather than silently quantizing it.
        self.image_tokenizer = (
            AutoModel.from_pretrained(
                str(config.vision_tokenizer),
                trust_remote_code=True,
                local_files_only=True,
            )
            .to(self.device)
            .eval()
        )
        self.image_processor.min_pixels = 80 * 80
        self.processor = Emu3Processor(self.image_processor, self.image_tokenizer, self.tokenizer)
        self.action_tokenizer = AutoProcessor.from_pretrained(
            str(config.fast_tokenizer),
            trust_remote_code=True,
            local_files_only=True,
        )
        self.last_vocab_id = self.tokenizer.pad_token_id - 1
        # The inclusive range is intentionally identical to the official wrapper.
        self.allowed_token_ids = [
            *range(self.last_vocab_id - self.action_tokenizer.vocab_size, self.last_vocab_id + 1),
            EOA_TOKEN_ID,
        ]
        stats = json.loads(config.normalizer.read_text())["norm_stats"]["libero"]
        self.action_low = np.asarray(stats["q01"], dtype=float)
        self.action_high = np.asarray(stats["q99"], dtype=float)
        if self.action_low.shape != (7,) or self.action_high.shape != (7,):
            raise ValueError("LIBERO normalization must describe seven action dimensions")

    def synchronize(self) -> None:
        if self.device.type in {"cuda", "npu", "musa"}:
            getattr(self.torch, self.device.type).synchronize(self.device)

    def prepare_inputs(self, image: dict[str, Any], goal: str) -> dict[str, Any]:
        """Accept already rotated full_image/wrist_image, as the official evaluator."""
        from PIL import Image

        codes = []
        with self.torch.inference_mode():
            for key in ("full_image", "wrist_image"):
                view = Image.fromarray(image[key]).resize((200, 200))
                pixels = self.image_processor(view, return_tensors="pt")["pixel_values"].to(
                    self.device
                )
                codes.append(self.image_tokenizer.encode(pixels).unsqueeze(1))
            processed = self.processor.video_process(
                text=goal,
                video_tokens=codes[0],
                gripper_tokens=codes[1],
                context_frames=1,
                frames=1,
                return_tensors="pt",
                mode="VLA",
                padding="longest",
            )
        return {k: processed[k].to(self.device) for k in ("input_ids", "attention_mask")}

    def _generate(self, inputs, generator):
        with self.torch.inference_mode():
            result = generator(
                target_model=self.model,
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                allowed_token_ids=self.allowed_token_ids,
                eos_token_id=EOA_TOKEN_ID,
                max_new_tokens=self.config.max_new_tokens,
            )
        sequence = result["sequences"]
        prefix_len = inputs["input_ids"].shape[1]
        if sequence.ndim != 2 or sequence.shape[0] != 1:
            raise ValueError("UniVLA image inference requires batch size one")
        if not self.torch.equal(sequence[:, :prefix_len], inputs["input_ids"]):
            raise ValueError("Generator did not return the original complete prefix")
        tokens = sequence[0, prefix_len:].detach().cpu().tolist()
        completion = result.get("completion")
        if completion is None:
            completed_action_token_ids(tokens)
        elif (
            not tokens
            or EOA_TOKEN_ID in tokens
            or any(t not in self.allowed_token_ids for t in tokens)
        ):
            raise ValueError("An action-space completion requires a valid unfinished FAST prefix")
        return tokens, result.get("stats", {}), completion

    def decode_actions(self, generated_ids: list[int]):
        ids = completed_action_token_ids(generated_ids)
        fast_ids = self.np.asarray([[self.last_vocab_id - token for token in ids]])
        normalized = decode_fast_without_error_fallback(
            self.action_tokenizer,
            fast_ids,
            time_horizon=10,
            action_dim=7,
        )[0]
        if normalized.shape != (10, 7) or not self.np.isfinite(normalized).all():
            raise ValueError("FAST produced a malformed/nonfinite action chunk")
        actions = 0.5 * (normalized + 1) * (self.action_high - self.action_low) + self.action_low
        actions[..., -1] = self.np.where(actions[..., -1] > 0, 1, -1)
        return actions, normalized

    def act(self, image: dict[str, Any], goal: str, generator: Callable):
        self.synchronize()
        start = time.perf_counter()
        inputs = self.prepare_inputs(image, goal)
        self.synchronize()
        prepared = time.perf_counter()
        tokens, stats, completion = self._generate(inputs, generator)
        self.synchronize()
        generated = time.perf_counter()
        if completion is None:
            actions, normalized = self.decode_actions(tokens)
        else:
            actions = completion.actions.detach().cpu().numpy()
            normalized = completion.normalized_actions.detach().cpu().numpy()
            if (
                actions.shape != (10, 7)
                or normalized.shape != (10, 7)
                or not self.np.isfinite(actions).all()
                or not self.np.isfinite(normalized).all()
            ):
                raise ValueError("FAST completion produced a malformed or nonfinite action chunk")
        decoded = time.perf_counter()
        trace = {
            "generated_ids": tokens,
            "generated_tokens": len(tokens),
            "finished_by": "fast_completion" if completion is not None else "eoa",
            "normalized_actions": normalized.tolist(),
            "actions": actions.tolist(),
            "preprocess_seconds": prepared - start,
            "generation_seconds": generated - prepared,
            "decode_seconds": decoded - generated,
            "policy_seconds": decoded - start,
            "generation_stats": stats,
        }
        return actions, trace
