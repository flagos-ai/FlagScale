# SPDX-License-Identifier: MIT
# Copyright (c) 2025 PineTreeWss
# Adapted from KERV UniVLA for FlagScale. See ../THIRD_PARTY_NOTICES.md.

"""KERV-size feature-conditioned drafter; never executes the target decoder.

Only the independent fusion/decoder weights are saved. The frozen native
vocabulary embedding and output head are shared with the verifier at inference.
Torch is imported lazily so documentation/help remains usable without it.
"""

import copy
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace


@dataclass
class ReferenceDraftConfig:
    hidden_size: int = 4096
    intermediate_size: int = 11008
    num_hidden_layers: int = 1
    num_attention_heads: int = 32
    num_key_value_heads: int = 32
    max_position_embeddings: int = 4096
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    vocab_size: int = 184622
    initializer_range: float = 0.02

    def __post_init__(self):
        for name in (
            "hidden_size",
            "intermediate_size",
            "num_hidden_layers",
            "num_attention_heads",
            "num_key_value_heads",
            "max_position_embeddings",
            "vocab_size",
        ):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(name + " must be a positive integer")
        if (
            self.hidden_size % self.num_attention_heads
            or self.num_attention_heads % self.num_key_value_heads
            or (self.hidden_size // self.num_attention_heads) % 2
        ):
            raise ValueError(
                "Attention heads require divisible dimensions and an even RoPE head dimension"
            )
        if self.rms_norm_eps <= 0 or self.rope_theta <= 0:
            raise ValueError("RMSNorm epsilon and RoPE base must be positive")

    def trainable_parameter_count(self):
        d, i = self.hidden_size, self.intermediate_size
        kv = self.num_key_value_heads * (d // self.num_attention_heads)
        # Fusion has a bias. Attention/FFN do not. First layer has no input norm.
        return (
            2 * d * d
            + d
            + self.num_hidden_layers * (2 * d * d + 2 * d * kv + 3 * d * i + d)
            + (self.num_hidden_layers - 1) * d
        )


def build_reference_draft(target_model, config=None, *, parameter_dtype=None, allow_cpu_head=False):
    import torch
    from torch import nn
    from torch.nn import functional as F

    config = ReferenceDraftConfig() if config is None else config
    if isinstance(config, dict):
        config = ReferenceDraftConfig(**config)
    embedding, head = target_model.get_input_embeddings(), target_model.get_output_embeddings()
    expected = (config.vocab_size, config.hidden_size)
    if tuple(embedding.weight.shape) != expected or tuple(head.weight.shape) != expected:
        raise ValueError(
            "Target embedding/head shapes do not match reference drafter configuration"
        )
    if getattr(head, "bias", None) is not None:
        raise ValueError("Reference UniVLA requires a bias-free target LM head")
    if not embedding.weight.is_floating_point() or not head.weight.is_floating_point():
        raise TypeError("UniVLA requires floating point vocabulary matrices")
    if embedding.weight.device != head.weight.device and not (
        allow_cpu_head and head.weight.device.type == "cpu"
    ):
        raise ValueError("Vocabulary matrices must be on the same device")
    dtype = torch.float32 if parameter_dtype is None else parameter_dtype
    device = embedding.weight.device

    class RMSNorm(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(config.hidden_size))

        def forward(self, hidden):
            normalized = hidden.float() * torch.rsqrt(
                hidden.float().square().mean(-1, keepdim=True) + config.rms_norm_eps
            )
            return self.weight * normalized.to(hidden.dtype)

    class Attention(nn.Module):
        def __init__(self):
            super().__init__()
            d, hd = config.hidden_size, config.hidden_size // config.num_attention_heads
            self.q_proj = nn.Linear(d, d, bias=False)
            self.k_proj = nn.Linear(d, hd * config.num_key_value_heads, bias=False)
            self.v_proj = nn.Linear(d, hd * config.num_key_value_heads, bias=False)
            self.o_proj = nn.Linear(d, d, bias=False)

        def forward(self, hidden, attention_mask, position_ids, past, use_cache):
            b, length, d = hidden.shape
            hd = d // config.num_attention_heads
            q = self.q_proj(hidden).view(b, length, config.num_attention_heads, hd).transpose(1, 2)
            k = self.k_proj(hidden).view(b, length, config.num_key_value_heads, hd).transpose(1, 2)
            v = self.v_proj(hidden).view(b, length, config.num_key_value_heads, hd).transpose(1, 2)
            inverse = 1.0 / (
                config.rope_theta ** (torch.arange(0, hd, 2, device=hidden.device).float() / hd)
            )
            phases = position_ids.float()[..., None] * inverse[None, None, :]
            phases = torch.cat((phases, phases), dim=-1)[:, None]
            cosine, sine = phases.cos().to(q.dtype), phases.sin().to(q.dtype)

            def rotate_half(x):
                first, second = x.chunk(2, dim=-1)
                return torch.cat((-second, first), dim=-1)

            q, k = q * cosine + rotate_half(q) * sine, k * cosine + rotate_half(k) * sine
            old = 0 if past is None else past[0].shape[-2]
            if past is not None:
                k, v = torch.cat((past[0], k), -2), torch.cat((past[1], v), -2)
            cache = (k, v) if use_cache else None
            groups = config.num_attention_heads // config.num_key_value_heads
            if groups != 1:
                k, v = k.repeat_interleave(groups, dim=1), v.repeat_interleave(groups, dim=1)
            queries = torch.arange(old, old + length, device=hidden.device)
            keys = torch.arange(old + length, device=hidden.device)
            allowed = (keys[None, :] <= queries[:, None])[None, None] & attention_mask[
                :, None, None, :
            ].bool()
            attended = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed, dropout_p=0.0)
            return self.o_proj(attended.transpose(1, 2).contiguous().view(b, length, d)), cache

    class Block(nn.Module):
        def __init__(self, index):
            super().__init__()
            self.self_attn = Attention()
            if index:
                self.input_layernorm = RMSNorm()
            self.post_attention_layernorm = RMSNorm()
            self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
            self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
            self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

        def forward(self, hidden, attention_mask, position_ids, past, use_cache):
            normalized = (
                self.input_layernorm(hidden) if hasattr(self, "input_layernorm") else hidden
            )
            attended, cache = self.self_attn(
                normalized, attention_mask, position_ids, past, use_cache
            )
            hidden = hidden + attended
            normalized = self.post_attention_layernorm(hidden)
            hidden = hidden + self.down_proj(
                F.silu(self.gate_proj(normalized)) * self.up_proj(normalized)
            )
            return hidden, cache

    target_identity = copy.deepcopy(getattr(target_model, "_univla_target_identity", None))

    class ReferenceDrafter(nn.Module):
        def __init__(self, embedding, head):
            super().__init__()
            self.config = config
            self.fc = nn.Linear(2 * config.hidden_size, config.hidden_size, bias=True)
            self.layers = nn.ModuleList(Block(i) for i in range(config.num_hidden_layers))
            # Move independent weights first. Attaching shared matrices later
            # avoids an accidental FP32 copy of the 1.5B frozen parameters.
            self.to(device=device, dtype=dtype)
            self.embed_tokens = nn.Embedding.from_pretrained(embedding.weight.detach(), freeze=True)
            self.lm_head = nn.Linear(
                config.hidden_size, config.vocab_size, bias=False, device="meta"
            )
            self.lm_head.weight = nn.Parameter(head.weight.detach(), requires_grad=False)
            self._speculative_provenance = {
                "draft_kind": "kerv_reference_feature_fusion",
                "trained": False,
                "training_steps": 0,
                "target_model_identity": copy.deepcopy(target_identity),
                "independent_trainable_parameters": config.trainable_parameter_count(),
                "frozen_shared_input_output_weights": True,
                "architecture_source": "KERV:4abb3dfdbe24783a738a23a893a6bd374beca0a3:cnets.MMModel",
                "precision_independent_parameters": str(dtype),
            }

        def get_input_embeddings(self):
            return self.embed_tokens

        def get_output_embeddings(self):
            return self.lm_head

        def forward(
            self,
            hidden_states,
            input_ids=None,
            input_embeddings=None,
            attention_mask=None,
            position_ids=None,
            past_key_values=None,
            use_cache=True,
            return_dict=True,
        ):
            if (input_ids is None) == (input_embeddings is None):
                raise ValueError("Provide exactly one of input_ids/input_embeddings")
            embedded = (
                self.embed_tokens(input_ids) if input_embeddings is None else input_embeddings
            )
            if (
                embedded.shape != hidden_states.shape
                or hidden_states.shape[-1] != config.hidden_size
            ):
                raise ValueError(
                    "Teacher features and next-token embeddings must have matching [B,L,D] shape"
                )
            b, length, _ = hidden_states.shape
            if length < 1:
                raise ValueError("At least one fusion position is required")
            old = 0 if past_key_values is None else past_key_values[0][0].shape[-2]
            if old + length > config.max_position_embeddings:
                raise ValueError("Reference drafter context exceeds max_position_embeddings")
            if past_key_values is not None and len(past_key_values) != config.num_hidden_layers:
                raise ValueError("Cache layer count differs from drafter configuration")
            if attention_mask is None:
                attention_mask = torch.ones(
                    (b, old + length), dtype=torch.bool, device=hidden_states.device
                )
            if tuple(attention_mask.shape) != (b, old + length):
                raise ValueError("attention_mask must cover past plus current fusion positions")
            if position_ids is None:
                position_ids = torch.arange(old, old + length, device=hidden_states.device)[
                    None
                ].expand(b, -1)
            if tuple(position_ids.shape) != (b, length):
                raise ValueError("position_ids shape differs from current fusion positions")
            hidden = self.fc(
                torch.cat(
                    (embedded.to(self.fc.weight.dtype), hidden_states.to(self.fc.weight.dtype)),
                    dim=-1,
                )
            )
            caches = []
            for i, layer in enumerate(self.layers):
                past = None if past_key_values is None else past_key_values[i]
                hidden, cache = layer(hidden, attention_mask, position_ids, past, use_cache)
                if use_cache:
                    caches.append(cache)
            output = SimpleNamespace(
                last_hidden_state=hidden, past_key_values=tuple(caches) if use_cache else None
            )
            return output if return_dict else (output.last_hidden_state, output.past_key_values)

    result = ReferenceDrafter(embedding, head)
    actual = sum(p.numel() for p in result.parameters() if p.requires_grad)
    if actual != config.trainable_parameter_count():
        raise AssertionError("Reference architecture parameter count mismatch")
    return result


def load_reference_draft(target_model, path, *, parameter_dtype=None, allow_cpu_head=False):
    import torch

    path = Path(path)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("format") != "univla_reference_draft_v1":
        raise ValueError("Unsupported reference drafter format")
    expected = getattr(target_model, "_univla_target_identity", None)
    identity = payload.get("provenance", {}).get("target_model_identity")
    if identity is None or expected is None or identity != expected:
        raise ValueError("Reference draft target identity is missing or differs from verifier")
    if not payload["provenance"].get("trained"):
        raise ValueError("UniVLA requires a trained reference drafter")
    draft = build_reference_draft(
        target_model,
        payload["config"],
        parameter_dtype=parameter_dtype,
        allow_cpu_head=allow_cpu_head,
    )
    missing, unexpected = draft.load_state_dict(payload["state_dict"], strict=False)
    if set(missing) != {"embed_tokens.weight", "lm_head.weight"} or unexpected:
        raise ValueError(
            "Reference checkpoint independent state is incomplete or has unexpected weights"
        )
    draft._speculative_provenance = copy.deepcopy(payload["provenance"])
    draft._speculative_provenance["checkpoint_sha256"] = file_sha256(path)
    return draft.eval()


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def compute_base_identity(checkpoint_dir, base_revision):
    """Portable declared Hub revision + local config/index hashes and shard sizes.

    This deliberately does not claim a complete rehash of 17 GB of model shards.
    The download manifest must separately preserve their pinned Hub provenance.
    """
    root = Path(checkpoint_dir)
    if not re.fullmatch(r"[0-9a-f]{40}", str(base_revision)):
        raise ValueError("A fixed 40-character base revision is required")
    config = root / "config.json"
    index = root / "model.safetensors.index.json"
    shards = []
    if index.exists():
        names = sorted(set(json.loads(index.read_text())["weight_map"].values()))
        for name in names:
            p = root / name
            if not p.is_file():
                raise FileNotFoundError(p)
            shards.append({"name": name, "bytes": p.stat().st_size})
    elif (root / "model.safetensors").exists():
        p = root / "model.safetensors"
        shards = [{"name": p.name, "bytes": p.stat().st_size}]
    identity = {
        "declared_hub_revision": str(base_revision),
        "config_sha256": file_sha256(config),
        "index_sha256": file_sha256(index) if index.exists() else None,
        "weight_shards": shards,
        "verification": "declared_revision_config_index_hashes_and_shard_sizes",
    }
    identity["identity_sha256"] = hashlib.sha256(
        json.dumps(identity, sort_keys=True).encode()
    ).hexdigest()
    return identity


def bind_target_identity(model, checkpoint_dir, revision):
    """Match the trained image drafter to the original, unadapted UniVLA model."""
    model._univla_target_identity = {
        "schema_version": "univla-target-v1",
        "base_identity": compute_base_identity(checkpoint_dir, revision),
        "adapter_sha256": None,
    }
