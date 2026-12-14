# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.
"""CPU-only verification of official MXFP4 -> block-scaled E4M3 promotion.

Independent from TE kernels. This checks the official rescaling algorithm on
real expert tensors, not the converter's CUDA quantization policy.
"""

import json
import os

import pytest
import torch

from tools.checkpoint.hf_mcore_dcp.storage.hf import SafetensorReader

OFFICIAL = os.environ.get("FLAGSCALE_DSV4_REAL_WEIGHTS_DIR")
pytestmark = pytest.mark.skipif(not OFFICIAL, reason="opt-in real MXFP4 CPU promotion")


@pytest.mark.parametrize("layer", [0, 21, 42])
def test_official_cpu_fp4_to_fp8_values_are_representable(layer, tmp_path):
    # All operations stay on CPU, including native torch E4M3 conversion.
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU tests must hide all GPUs"
    assert not torch.cuda.is_initialized()
    reader = SafetensorReader(OFFICIAL)
    name = f"layers.{layer}.ffn.experts.0.w1.weight"
    packed = reader.get_bytes(name)
    encoded = reader.get_bytes(name.removesuffix(".weight") + ".scale")
    assert packed.device.type == encoded.device.type == "cpu"
    assert not bool((encoded == 255).any())
    scales = torch.exp2(encoded.float() - 127)
    table = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]
    )
    values = torch.stack([table[(packed & 15).long()], table[(packed >> 4).long()]], -1)
    values = values.reshape(packed.shape[0], -1)
    expected = values * scales.repeat_interleave(32, 1)
    rows, cols = values.shape
    blocks = values.reshape(rows // 128, 128, cols // 128, 128).transpose(1, 2)
    scale_blocks = scales.reshape(rows // 128, 128, cols // 128, 4).transpose(1, 2)
    # Official algorithm: max FP4(6)*2**6 fits E4M3(448), and scales are pow2.
    new_scale = scale_blocks.flatten(2).amax(-1) / 64
    offsets = scale_blocks / new_scale[:, :, None, None]
    promoted = (blocks * offsets.repeat_interleave(32, -1)).transpose(1, 2).reshape(rows, cols)
    fp8 = promoted.to(torch.float8_e4m3fn)
    actual = fp8.float() * new_scale.repeat_interleave(128, 0).repeat_interleave(128, 1)
    max_error = float((actual - expected).abs().max())
    mismatch_count = int((actual != expected).sum())
    assert torch.isfinite(actual).all()
    assert mismatch_count == 0, (name, max_error, mismatch_count)
    report = {
        "tensor": name,
        "device": "cpu",
        "fp8_format": "e4m3fn",
        "scale_shape": list(new_scale.shape),
        "mismatch_count": mismatch_count,
        "max_absolute_error": max_error,
        "converter_te_mode_validated": False,
    }
    (tmp_path / "cpu-promotion.json").write_text(json.dumps(report, indent=2))
    print(f"CPU FP4->FP8 {name}: max_error={max_error}, mismatches={mismatch_count}")
