# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.
"""TE E4M3 block quantization, not a cast to torch.float8 or TE NVFP4.

The main MCore DCP is dense FP32 staging. TE owns FP8 payload/scale creation;
MCore's normal load_state_dict subsequently loads the target training recipe.
"""

from __future__ import annotations

import math

import torch

from .. import MappingError
from .hf import RawEncoded


class TEFP8Converter:
    def __init__(self, device):
        self.device = torch.device(device)
        if self.device.type != "cuda" or not torch.cuda.is_available():
            raise MappingError(
                "--dtype fp8 requires --device cuda[:N] and a CUDA-enabled TransformerEngine"
            )
        try:
            from transformer_engine.pytorch.constants import DType
            from transformer_engine.pytorch.tensor.float8_blockwise_tensor import (
                Float8BlockQuantizer,
            )
        except ImportError as error:
            raise MappingError(
                "--dtype fp8 requires TransformerEngine-FL Float8BlockQuantizer"
            ) from error
        self.quantizer = Float8BlockQuantizer(
            DType.kFloat8E4M3,
            rowwise=True,
            columnwise=False,
            block_scaling_dim=2,
            force_pow_2_scales=True,
        )
        self.tensor_count = 0
        self.max_absolute_error = 0.0

    def quantize(self, name, tensor):
        if tensor.ndim != 2 or any(size % 128 for size in tensor.shape):
            raise MappingError(
                f"TE FP8 128x128 quantization requires aligned matrix: {name}: {tuple(tensor.shape)}"
            )
        value = tensor.detach().to(device=self.device, dtype=torch.float32).contiguous()
        if not bool(torch.isfinite(value).all()):
            raise MappingError(f"Non-finite TE FP8 input: {name}")
        quantized = self.quantizer(value)
        dense = quantized.dequantize(dtype=torch.float32)
        if not bool(torch.isfinite(dense).all()):
            raise MappingError(f"Non-finite TE FP8 output: {name}")
        self.tensor_count += 1
        self.max_absolute_error = max(self.max_absolute_error, float((dense - value).abs().max()))
        rows, cols = tensor.shape
        scales = quantized._rowwise_scale_inv[: math.ceil(rows / 128), : math.ceil(cols / 128)]
        return (
            dense.cpu(),
            RawEncoded(quantized._rowwise_data.detach().cpu(), "F8_E4M3"),
            scales.detach().cpu().contiguous(),
        )

    def decode(self, name, tensor):
        return self.quantize(name, tensor)[0]

    def report(self):
        return {
            "implementation": "TransformerEngine.Float8BlockQuantizer",
            "format": "e4m3",
            "weight_block_size": [128, 128],
            "quantized_tensor_count": self.tensor_count,
            "max_absolute_error": self.max_absolute_error,
            "mcore_storage": "dense_fp32_staging",
            "packed_native_mcore": False,
            "lossless": False,
        }
