# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.
"""CPU read checks of selected regions from a real existing MCore checkpoint.

This module never writes the source checkpoint or executes a training model.
"""

import json
import os
from copy import copy
from pathlib import Path

import pytest
import torch

from tests.unit_tests.checkpoint.test_dsv4_official_weights import _independent_decode
from tools.checkpoint.hf_mcore_dcp import convert
from tools.checkpoint.hf_mcore_dcp.storage.dcp import StreamingCheckpointReader
from tools.checkpoint.hf_mcore_dcp.storage.hf import SafetensorReader
from tools.checkpoint.hf_mcore_dcp.storage.preserved import tensor_digest

ROOT = Path(__file__).resolve().parents[3]
CHECKPOINT = os.environ.get("FLAGSCALE_DSV4_EXISTING_MCORE")
OFFICIAL = os.environ.get("FLAGSCALE_DSV4_REAL_WEIGHTS_DIR")
pytestmark = pytest.mark.skipif(
    not CHECKPOINT or not OFFICIAL, reason="opt-in existing MCore CPU checks"
)


def test_existing_checkpoint_selected_real_values(tmp_path):
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU checks must hide all GPUs"
    assert not torch.cuda.is_initialized()
    args = convert.build_parser().parse_args(
        [
            "mcore-to-hf",
            "--mapping",
            str(ROOT / "tools/checkpoint/deepseek_v4/mapping.yaml"),
            "--mapping-override",
            str(ROOT / "tools/checkpoint/deepseek_v4/no_mtp.yaml"),
            "--source",
            CHECKPOINT,
            "--hf-reference",
            OFFICIAL,
            "--output",
            str(tmp_path / "unused"),
            "--device",
            "cpu",
            "--dry-run",
        ]
    )
    context = convert.prepare(args)
    selected = {"hc_head_base", "layers.0.ffn.gate.tid2eid"}
    for layer in (0, 21, 42):
        selected.update(
            {
                f"layers.{layer}.attn.wkv.weight",
                f"layers.{layer}.attn_norm.weight",
                f"layers.{layer}.hc_attn_scale",
                f"layers.{layer}.ffn.experts.0.w1.weight",
                f"layers.{layer}.ffn.experts.0.w3.weight",
                f"layers.{layer}.ffn.experts.0.w2.weight",
            }
        )
    assert selected <= context.profile.shapes.keys()
    # Validate the full source metadata first. Only afterward narrow its region
    # iterator, leaving file/storage integrity checks for all model keys intact.
    reader = StreamingCheckpointReader(CHECKPOINT, context.profile, ignore=context.plan["ignored"])
    reader.profile = copy(reader.profile)
    reader.profile.shapes = {
        name: shape for name, shape in reader.profile.shapes.items() if name in selected
    }
    reader.by_hf = {name: pieces for name, pieces in reader.by_hf.items() if name in selected}
    reference = SafetensorReader(OFFICIAL)
    reports = []
    for name, actual in reader.tensors():
        expected = _independent_decode(reference, name)
        if expected.is_floating_point() and reference.tensor_dtypes()[name] != "F32":
            expected = expected.bfloat16()
        if name in context.transforms:
            actual = context.transforms[name](actual)
        assert actual.device.type == expected.device.type == "cpu"
        assert tensor_digest(actual) == tensor_digest(expected), name
        reports.append(
            {
                "tensor": name,
                "dtype": str(actual.dtype),
                "shape": list(actual.shape),
                "bit_exact": True,
            }
        )
    assert len(reports) == len(selected)
    (tmp_path / "existing-checkpoint-values.json").write_text(json.dumps(reports, indent=2))
    print(
        f"Existing full MCore checkpoint: {len(reports)} real tensors bit-exact to official BF16 decode"
    )
