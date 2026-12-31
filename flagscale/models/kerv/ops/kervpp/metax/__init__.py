# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.
# Adapted from KERV (MIT, Copyright (c) 2025 PineTreeWss).

"""OpenVLA operators for the CUDA-compatible MACA PyTorch backend."""

from types import MethodType

import torch

from ..bindings import install_rotary, verifier

NAME = "metax"


def require_maca():
    """Reject incompatible CUDA builds before installing or packing MetaX operators."""
    if not getattr(torch.version, "maca", None):
        raise RuntimeError("KERV++ MetaX operators require a MACA build of PyTorch")


def _rotary(q, k, cos, sin):
    from .pointwise import rope

    return rope(q, k, cos, sin)


def configure_openvla(model, *, quantize=False):
    """Preserve vendor RMS reduction order and BF16 product boundaries."""
    require_maca()
    language_model = verifier(model)
    stats = {
        "platform": NAME,
        "rotary_layers": 0,
        "rotary_calls": 0,
        "rms_layers": 0,
        "rms_calls": 0,
    }
    if quantize:
        from .weight_only import apply_cpu_weight_only

        stats["quantization"] = apply_cpu_weight_only(language_model)
    install_rotary(language_model, "cuda", _rotary, stats)
    for module in language_model.modules():
        if type(module).__name__ != "LlamaRMSNorm":
            continue

        def rms(this, hidden_states, _original=module.forward):
            if (
                hidden_states.device.type != "cuda"
                or hidden_states.dtype != torch.bfloat16
                or this.weight.dtype != torch.bfloat16
                or hidden_states.shape[-1] != 4096
                or not hidden_states.is_contiguous()
                or not this.weight.is_contiguous()
                or torch.is_grad_enabled()
                or not hidden_states.numel()
            ):
                return _original(hidden_states)
            from .pointwise import rms_native

            result = rms_native(hidden_states, this.weight, this.variance_epsilon)
            stats["rms_calls"] += 1
            return result

        module.forward = MethodType(rms, module)
        stats["rms_layers"] += 1
    return stats
