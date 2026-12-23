# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.
# Adapted from KERV (MIT, Copyright (c) 2025 PineTreeWss).

"""MACA group-32 weight packing shared by OpenVLA and UniVLA.

Each policy owns one BF16 reconstruction buffer. This backend expects sequential
inference on a single stream. Views are resolved after the model moves to the device.
"""

import torch
from torch import nn


class WeightOnlyLinear(nn.Module):
    """A projection into the decoder's contiguous INT8 and scale storage."""

    def __init__(self, linear, storage, offset, manifest, execution):
        super().__init__()
        self.out_features, self.in_features = linear.weight.shape
        self.offset = offset
        self.count = linear.weight.numel()
        self.execution = execution
        # Register shared buffers on the decoder once. Resolve views after .to().
        object.__setattr__(self, "storage", storage)
        self.manifest = manifest

    def forward(self, value):
        if (
            value.device.type != "cuda"
            or not getattr(torch.version, "maca", None)
            or value.dtype != torch.bfloat16
            or value.device != self.storage.qweight.device
            or value.shape[-1] != self.in_features
            or value.requires_grad
        ):
            raise ValueError(
                "Expected inference-only MACA BF16 activations matching the projection"
            )
        shape = (self.out_features, self.in_features)
        quantized = self.storage.qweight.narrow(0, self.offset, self.count).view(shape)
        scales = self.storage.scales.narrow(0, self.offset // 32, self.count // 32)
        if self.execution == "fused" and value.numel() == self.in_features:
            from .metax_w8a16_kernels import decode_w8a16

            result = decode_w8a16(value, quantized, scales)
            self.manifest["fused_decode_calls"] += 1
        else:
            from .metax_w8a16_unpack import unpack_w8a16

            weight = self.storage.workspace[: self.count].view(shape)
            unpack_w8a16(quantized, scales, weight, grouped=self.execution == "grouped")
            result = nn.functional.linear(value, weight)
            key = "grouped_unpack_calls" if self.execution == "grouped" else "reconstruction_calls"
            self.manifest[key] += 1
        self.manifest["forward_calls"] += 1
        return result


@torch.no_grad()
def apply_cpu_weight_only(language_model, execution="reconstruct"):
    """Quantize the selected middle MLP range of a 32-layer policy on CPU."""
    if execution not in {"reconstruct", "grouped", "fused"}:
        raise ValueError(f"Unknown W8A16 execution mode: {execution}")
    layers = language_model.model.layers
    if len(layers) != 32 or getattr(language_model.config, "pretraining_tp", 1) != 1:
        raise ValueError("MACA W8A16 requires 32 layers and pretraining_tp=1")
    retained_down = {15, 16, 19, 20}
    projections = [
        (index, name, getattr(layers[index].mlp, name))
        for index in range(7, 25)
        for name in ("gate_proj", "up_proj", "down_proj")
        if name != "down_proj" or index not in retained_down
    ]
    for index, name, linear in projections:
        if (
            not isinstance(linear, nn.Linear)
            or linear.bias is not None
            or linear.weight.device.type != "cpu"
            or linear.weight.dtype != torch.bfloat16
            or linear.in_features % 32
        ):
            raise ValueError(f"Unsupported W8A16 projection model.layers.{index}.mlp.{name}")

    counts = [linear.weight.numel() for _, _, linear in projections]
    storage = nn.Module()
    storage.register_buffer("qweight", torch.empty(sum(counts), dtype=torch.int8, device="cpu"))
    storage.register_buffer(
        "scales", torch.empty(sum(counts) // 32, dtype=torch.bfloat16, device="cpu")
    )
    storage.register_buffer(
        "workspace", torch.empty(max(counts), dtype=torch.bfloat16, device="cpu"), persistent=False
    )
    manifest = {
        "profile": "metax_w8a16_middle_mlp_g32",
        "group_size": 32,
        "execution": execution,
        "workspace_bytes": max(counts) * 2,
        "retained_down_layers": sorted(retained_down),
        "modules": [],
        "module_count": len(projections),
        "forward_calls": 0,
        "fused_decode_calls": 0,
        "grouped_unpack_calls": 0,
        "reconstruction_calls": 0,
    }
    offset = 0
    replacements = []
    for index, name, linear in projections:
        source = linear.weight.float().reshape(-1, 32)
        scales = (source.abs().amax(-1) / 127).clamp_min(1e-12).to(torch.bfloat16)
        quantized = (source / scales.float().unsqueeze(-1)).round().clamp_(-127, 127)
        count = quantized.numel()
        storage.qweight.narrow(0, offset, count).copy_(quantized.reshape(-1))
        storage.scales.narrow(0, offset // 32, scales.numel()).copy_(scales)
        replacement = WeightOnlyLinear(linear, storage, offset, manifest, execution)
        replacements.append((layers[index].mlp, name, replacement))
        manifest["modules"].append(
            {
                "name": f"model.layers.{index}.mlp.{name}",
                "shape": list(linear.weight.shape),
                "bf16_bytes": count * 2,
                "quantized_bytes": count + scales.numel() * 2,
            }
        )
        offset += count
    language_model.add_module("_metax_packed_storage", storage)
    for mlp, name, replacement in replacements:
        setattr(mlp, name, replacement.eval())
    return manifest
