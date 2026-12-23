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

# Adapted from the KERVRuntimeOptimization MUSA backend (Apache-2.0).
"""Inference-only groupwise W8A16 storage for the MUSA verifier.

Weights remain INT8 between calls. Each Linear materializes only its own BF16
weight, calls the native floating-point GEMM and releases the temporary. This
keeps the full set of BF16 weights off the device.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class Int8WeightOnlyLinear(nn.Module):
    def __init__(self, in_features, out_features, group_size=128):
        super().__init__()
        if group_size <= 0:
            raise ValueError("group_size must be positive")
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.group_size = int(group_size)
        groups = (in_features + group_size - 1) // group_size
        self.register_buffer("qweight", torch.empty(out_features, in_features, dtype=torch.int8))
        self.register_buffer("scales", torch.empty(out_features, groups, dtype=torch.float32))
        self.register_buffer("bias", None)
        self.forward_calls = 0

    @classmethod
    @torch.no_grad()
    def from_linear(cls, linear, group_size=128):
        if linear.weight.device.type != "cpu":
            raise ValueError("Quantize on CPU before transferring the model to the accelerator")
        if not linear.weight.is_floating_point() or linear.weight.is_meta:
            raise ValueError("Expected materialized floating-point Linear weights")
        result = cls(linear.in_features, linear.out_features, group_size)
        groups = result.scales.shape[1]
        # Bound temporary CPU FP32 storage, including the largest MLP projection.
        for start in range(0, linear.out_features, 128):
            end = min(start + 128, linear.out_features)
            value = linear.weight[start:end].detach().float()
            value = F.pad(value, (0, groups * group_size - linear.in_features))
            value = value.reshape(end - start, groups, group_size)
            scale = value.abs().amax(-1) / 127.0
            scale = torch.where(scale == 0, torch.ones_like(scale), scale)
            quantized = (value / scale.unsqueeze(-1)).round().clamp(-127, 127).to(torch.int8)
            result.qweight[start:end].copy_(
                quantized.reshape(end - start, -1)[:, : linear.in_features]
            )
            result.scales[start:end].copy_(scale)
        if linear.bias is not None:
            result.bias = linear.bias.detach().clone()
        return result.eval()

    def dequantize(self, dtype):
        if self.qweight.device.type == "musa":
            from .weight_only_int8_kernels import dequantize

            return dequantize(self.qweight, self.scales, self.group_size, dtype)
        columns = torch.arange(self.in_features, device=self.qweight.device) // self.group_size
        return (self.qweight.float() * self.scales[:, columns]).to(dtype)

    def forward(self, value):
        if value.requires_grad:
            raise RuntimeError("Weight-only INT8 is inference-only")
        if value.device != self.qweight.device:
            raise ValueError("Input and quantized weights must be on the same device")
        if value.dtype not in {torch.bfloat16, torch.float16, torch.float32}:
            raise ValueError("W8A16 requires floating-point activations")
        weight = self.dequantize(value.dtype)
        result = F.linear(value, weight, self.bias)
        self.forward_calls += 1
        return result


def quantize_linears(language_model, group_size=128):
    """Restrict MUSA packing to verifier MLPs and leave attention weights intact."""
    if getattr(language_model.config, "pretraining_tp", 1) != 1:
        raise ValueError("MUSA W8A16 requires pretraining_tp=1")
    projections = [
        (layer.mlp, name, getattr(layer.mlp, name))
        for layer in language_model.model.layers
        for name in ("gate_proj", "up_proj", "down_proj")
    ]
    if not projections or not all(isinstance(linear, nn.Linear) for _, _, linear in projections):
        raise ValueError("Expected unquantized verifier MLPs")
    packed = [Int8WeightOnlyLinear.from_linear(linear, group_size) for _, _, linear in projections]
    for (mlp, name, _), projection in zip(projections, packed):
        setattr(mlp, name, projection)
    return {
        "module_count": len(packed),
        "group_size": group_size,
        "weight_bytes_before": sum(linear.weight.nbytes for _, _, linear in projections),
        "weight_bytes_after": sum(layer.qweight.nbytes + layer.scales.nbytes for layer in packed),
    }
