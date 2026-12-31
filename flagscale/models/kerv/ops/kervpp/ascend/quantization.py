# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.
# Adapted from KERV (MIT, Copyright (c) 2025 PineTreeWss).

"""Explicit NPU W8A16 MLP profile, quantized on CPU before NPU residency.

Activations remain BF16; symmetric scales are BF16 per output row and K group.
Original checkpoints are read-only. No BF16 shadow copy is retained on device.
"""

import torch
from torch import nn


class NPUWeightOnlyLinear(nn.Module):
    def __init__(self, linear, manifest, group_size=128):
        super().__init__()
        if linear.weight.device.type != "cpu":
            raise RuntimeError(
                "Quantize on CPU before device transfer; late conversion would hide load-time peaks"
            )
        if linear.weight.dtype != torch.bfloat16:
            raise ValueError("This profile requires original BF16 weights")
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        if (
            group_size not in [32, 64, 128]
            or group_size >= self.in_features
            or self.in_features % group_size
        ):
            raise ValueError("Group size must be 32/64/128, divide K, and be smaller than K")
        self.group_size = group_size
        weights = linear.weight.detach().float().reshape(self.out_features, -1, group_size)
        scales = (weights.abs().amax(-1) / 127).clamp_min(1e-8).to(torch.bfloat16)
        q = (weights / scales.float().unsqueeze(-1)).round().clamp(-127, 127).to(torch.int8)
        self.register_buffer("qweight", q.reshape(self.out_features, self.in_features).contiguous())
        self.register_buffer("antiquant_scale", scales.contiguous())
        self.register_buffer("bias", None if linear.bias is None else linear.bias.detach().clone())
        self._manifest = manifest

    def forward(self, x):
        import torch_npu

        if x.device.type != "npu" or x.dtype != self.antiquant_scale.dtype:
            raise RuntimeError(f"W8A16 expects NPU BF16 activations, got {x.device}/{x.dtype}")
        shape = x.shape
        result = torch_npu.npu_weight_quant_batchmatmul(
            x.reshape(-1, self.in_features),
            self.qweight.t(),
            self.antiquant_scale.t(),
            bias=self.bias,
            antiquant_group_size=self.group_size,
        )
        self._manifest["forward_calls"] += 1
        return result.reshape(*shape[:-1], self.out_features)


@torch.no_grad()
def apply_cpu_mlp_int8(language_model):
    """Prepare the uncalibrated group-128 OpenVLA profile before NPU transfer."""
    if getattr(language_model.config, "pretraining_tp", 1) != 1:
        raise ValueError("NPU W8A16 requires pretraining_tp=1")
    layers = language_model.model.layers
    if not layers:
        raise ValueError("Expected at least one decoder layer")
    manifest = {"group_size": 128, "module_count": 3 * len(layers), "forward_calls": 0}
    replacements = [
        (layer.mlp, name, NPUWeightOnlyLinear(getattr(layer.mlp, name), manifest))
        for layer in layers
        for name in ("gate_proj", "up_proj", "down_proj")
    ]
    for mlp, name, replacement in replacements:
        setattr(mlp, name, replacement.eval())
    return manifest
