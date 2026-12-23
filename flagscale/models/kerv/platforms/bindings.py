# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.

"""Bind backend-specific KERV operators to one loaded model at a time."""

from functools import update_wrapper
from types import FunctionType, MethodType

import torch


def verifier(model):
    """Accept either the OpenVLA checkpoint or its SpecVLA wrapper."""
    return (
        model.language_model
        if hasattr(model, "language_model")
        else model.base_model.language_model
    )


def bind_operator(module, function, **operators):
    """Adapt a Python implementation that calls a module-level helper directly.

    Llama attention calls apply_rotary_pos_emb between Q/K projection and KV
    update. Module hooks cannot reach this point. Reuse the installed forward
    with a private helper namespace so other instances keep their original code.
    """
    namespace = {**function.__globals__, **operators}
    bound = FunctionType(
        function.__code__, namespace, function.__name__, function.__defaults__, function.__closure__
    )
    bound.__kwdefaults__ = function.__kwdefaults__
    return MethodType(update_wrapper(bound, function), module)


def install_rotary(language_model, backend, fused, stats):
    """Specialize the directly indexed Llama 4.40 BF16 verifier path only."""
    for layer in language_model.model.layers:
        attention = getattr(layer, "self_attn", None)
        function = getattr(getattr(attention, "forward", None), "__func__", None)
        if function is None or "apply_rotary_pos_emb" not in function.__code__.co_names:
            continue
        original = function.__globals__.get("apply_rotary_pos_emb")
        if original is None:
            continue

        def rotary(q, k, cos, sin, *args, _original=original, **kwargs):
            axis = args[1] if len(args) > 1 else kwargs.get("unsqueeze_dim", 1)
            if (
                axis == 1
                and q.device.type == backend
                and q.device == k.device == cos.device == sin.device
                and q.dtype == k.dtype == cos.dtype == sin.dtype == torch.bfloat16
                and q.ndim == 4
                and q.shape == k.shape
                and q.shape[0] == 1
                and q.shape[3] == 128
                and q.stride(-1) == k.stride(-1) == 1
                and cos.shape == sin.shape == (1, q.shape[2], 128)
                and not torch.is_grad_enabled()
                and q.numel()
            ):
                result = fused(q, k, cos, sin)
                stats["rotary_calls"] += 1
                return result
            return _original(q, k, cos, sin, *args, **kwargs)

        attention.forward = bind_operator(attention, function, apply_rotary_pos_emb=rotary)
        stats["rotary_layers"] += 1
