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

# Adapted from KERV (MIT, Copyright (c) 2025 PineTreeWss).
"""Fused BF16 SiLU and multiplication for independent Emu3 projections."""

from functools import wraps
from threading import RLock
from types import MethodType

import torch
from torch.nn import functional as F

_MIN_FUSED_ELEMENTS = 4 * 1024 * 1024


def _validated_runtime():
    return (
        getattr(torch.version, "maca", None) == "3.8.1.0"
        and torch.__version__ == "2.10.0+metax3.8.1.0"
    )


def rounded_swiglu(gate, up):
    """Compute silu(gate) * up with the original BF16 rounding boundary."""
    if gate.shape != up.shape or gate.device != up.device:
        raise ValueError("Expected gate and up with the same shape and device")
    if gate.device.type != "cuda" or gate.dtype != torch.bfloat16 or up.dtype != torch.bfloat16:
        raise ValueError("Expected colocated BF16 tensors on MACA")
    if not gate.is_contiguous() or not up.is_contiguous():
        raise ValueError("Expected contiguous gate and up projections")
    if gate.requires_grad or up.requires_grad:
        raise ValueError("Rounded SwiGLU is inference-only")
    count = gate.numel()
    if count < _MIN_FUSED_ELEMENTS or not _validated_runtime():
        return F.silu(gate) * up
    import triton

    from .swiglu_kernel import _rounded_swiglu

    output = torch.empty_like(gate)
    block = 4096
    _rounded_swiglu[(triton.cdiv(count, block),)](
        gate,
        up,
        output,
        count,
        block,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return output


def install_rounded_swiglu(model) -> dict:
    """Install the optional multi-row fusion on the regular Emu3 SiLU MLPs."""
    from emu3.mllm.modeling_emu3 import Emu3MLP

    if not _validated_runtime():
        raise ValueError("Rounded SwiGLU requires the verified MACA 3.8.1/PyTorch 2.10 runtime")
    if hasattr(model, "_univla_swiglu_manifest"):
        return model._univla_swiglu_manifest
    decoder = model.model
    selected = [
        layer.mlp
        for layer in decoder.layers
        if type(layer.mlp) is Emu3MLP
        and layer.mlp.config.pretraining_tp == 1
        and layer.mlp.config.hidden_act == "silu"
    ]
    if not selected:
        raise ValueError("No original Emu3 SiLU MLP with pretraining_tp=1 was found")
    manifest = {
        "implementation": "MACA Triton rounded BF16 SiLU + multiply",
        "module_count": len(selected),
        "min_fused_elements": _MIN_FUSED_ELEMENTS,
        "fused_calls": 0,
    }

    def fused_forward(mlp, value, *, original):
        elements = value.numel() // mlp.hidden_size * mlp.intermediate_size
        if (
            elements < _MIN_FUSED_ELEMENTS
            or mlp.training
            or value.requires_grad
            or value.device.type != "cuda"
            or value.dtype != torch.bfloat16
        ):
            return original(value)
        gate = mlp.gate_proj(value)
        up = mlp.up_proj(value)
        if not gate.is_contiguous() or not up.is_contiguous():
            return mlp.down_proj(mlp.act_fn(gate) * up)
        intermediate = rounded_swiglu(gate, up)
        manifest["fused_calls"] += 1
        return mlp.down_proj(intermediate)

    dispatchers = []
    for mlp in selected:
        original = mlp.forward

        def dispatch(self, value, original=original):
            return fused_forward(self, value, original=original)

        dispatchers.append((mlp, MethodType(dispatch, mlp)))

    original_decoder = decoder.forward
    projection_width = max(mlp.intermediate_size for mlp in selected)
    lock = RLock()

    @wraps(original_decoder)
    def decoder_forward(*args, **kwargs):
        input_ids = kwargs.get("input_ids", args[0] if args else None)
        inputs_embeds = kwargs.get("inputs_embeds", args[4] if len(args) > 4 else None)
        if input_ids is not None:
            tokens = input_ids.numel()
        elif inputs_embeds is not None:
            tokens = inputs_embeds.numel() // inputs_embeds.shape[-1]
        else:
            tokens = 0
        with lock:
            if tokens * projection_width < _MIN_FUSED_ELEMENTS or decoder.training:
                return original_decoder(*args, **kwargs)
            # Scope MLP replacements to the prefill call. Single-token decoding
            # enters the original MLPs without a per-layer dispatch wrapper.
            previous = [(mlp, mlp.__dict__.get("forward")) for mlp, _ in dispatchers]
            try:
                for mlp, forward in dispatchers:
                    object.__setattr__(mlp, "forward", forward)
                return original_decoder(*args, **kwargs)
            finally:
                for mlp, previous_forward in previous:
                    if previous_forward is None:
                        mlp.__dict__.pop("forward", None)
                    else:
                        object.__setattr__(mlp, "forward", previous_forward)

    decoder.forward = decoder_forward
    model._univla_swiglu_manifest = manifest
    return manifest
