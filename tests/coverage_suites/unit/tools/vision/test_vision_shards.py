# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Check vision checkpoint sharding against independent tensor slices."""

import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture(name="converter", scope="module", params=["qwen2_5_vl", "qwen3_vl"])
def converter_fixture(request):
    # The conversion CLIs modify backend flags and the module path on import.
    root = Path(__file__).resolve().parents[5]
    (script,) = (root / "tools/checkpoint" / request.param).glob("hf2mcore*.py")
    cuda = torch.backends.cuda
    orig = sys.path[:]
    flash, efficient, tf32 = (
        cuda.flash_sdp_enabled(),
        cuda.mem_efficient_sdp_enabled(),
        cuda.matmul.allow_tf32,
    )
    try:
        with torch.backends.cudnn.flags():
            yield runpy.run_path(str(script))
    finally:
        sys.path[:] = orig
        cuda.enable_flash_sdp(flash)
        cuda.enable_mem_efficient_sdp(efficient)
        cuda.matmul.allow_tf32 = tf32


class VisionWeights:
    config = SimpleNamespace(hidden_size=16, ffn_hidden_size=32, num_query_groups=16)

    def __init__(self):
        self.weights = {
            "decoder.linear_qkv.weight": torch.arange(48 * 16).view(48, 16),
            "decoder.linear_qkv.bias": torch.arange(48),
            "decoder.linear_proj.weight": torch.arange(256).view(16, 16),
            "decoder.linear_fc1.weight": torch.arange(1024).view(64, 16),
            "decoder.linear_fc1.bias": torch.arange(32),
            "decoder.linear_fc2.weight": torch.arange(512).view(16, 32),
            "decoder.linear_fc2.bias": torch.arange(16),
            "projection.linear_fc1.weight": torch.arange(256).view(16, 16),
            "patch_embed.weight": torch.arange(24).view(3, 8),
            "decoder._extra_state": torch.ones(1),
        }

    def state_dict_for_save_checkpoint(self):
        return self.weights.copy()

    def load_state_dict(self, state, strict):
        self.restored = dict(state)
        return [], []


@pytest.mark.parametrize("tp", [1, 2, 4])
def test_vision_parallel_roundtrip(converter, tp):
    args = SimpleNamespace(tensor_model_parallel_size=tp)
    model = VisionWeights()
    parts = converter["split_vision_model"](model, args)
    assert set(parts) == {(rank, 0) for rank in range(tp)}
    for (rank, _), part in parts.items():
        assert part["vision_model.decoder._extra_state"] is None
        for name, dim in [
            ("decoder.linear_qkv.weight", 0),
            ("decoder.linear_proj.weight", 1),
            ("decoder.linear_fc2.weight", 1),
        ]:
            torch.testing.assert_close(
                part["vision_model." + name], model.weights[name].chunk(tp, dim)[rank]
            )
        torch.testing.assert_close(
            part["vision_model.patch_embed.weight"], model.weights["patch_embed.weight"]
        )
    converter["load_split_state_dict_to_vision_model"](parts, model, args)
    torch.testing.assert_close(model.restored, {**model.weights, "decoder._extra_state": None})


def test_reject_uneven_attention_heads(converter):
    with pytest.raises(AssertionError):
        converter["split_vision_model"](
            VisionWeights(), SimpleNamespace(tensor_model_parallel_size=3)
        )


def test_layer_ownership_excludes_vision_decoder(converter):
    owned = {10: 0, 11: 1}
    belongs = converter["check_layer"]
    assert belongs(owned, "language_model.decoder.layers.10.mlp.linear_fc2.weight")
    assert not belongs(owned, "language_model.decoder.layers.1.mlp.linear_fc2.weight")
    assert not belongs(owned, "vision_model.decoder.layers.10.mlp.linear_fc2.weight")
