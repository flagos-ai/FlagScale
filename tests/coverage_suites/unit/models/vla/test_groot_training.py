# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Tiny offline GR00T components with explicit loss and gradient checks."""

import importlib.util
import os
import sys

import pytest
import torch

pytestmark = pytest.mark.skipif(
    os.getenv("FLAGSCALE_TEST_PLATFORM") not in {"ppu", "metax", "hygon", "enflame"}
    or any(importlib.util.find_spec(name) is None for name in ("draccus", "diffusers")),
    reason="Requires an approved training runtime with optional policy dependencies",
)


@pytest.mark.parametrize("horizon", [1, 2, 5])
def test_camera_order_normalization_and_action_inverse(horizon, monkeypatch):
    # Hygon can preload a CuPy stub that breaks einops dispatch for CPU tensors.
    if os.getenv("FLAGSCALE_TEST_PLATFORM") == "hygon" and not hasattr(
        sys.modules.get("cupy"), "ndarray"
    ):
        monkeypatch.delitem(sys.modules, "cupy", raising=False)

    from flagscale.models.vla.gr00t_n1_5.processor_gr00t import (
        GrootActionUnpackUnnormalizeStep,
        GrootPackInputsStep,
    )
    from flagscale.train.processor import TransitionKey as K, create_transition

    stats = {
        "action": {"min": [-4.0, 2.0], "max": [4.0, 2.0]},
        "observation.state": {"min": [0.0, 1.0], "max": [10.0, 1.0]},
    }
    pack = GrootPackInputsStep(
        action_horizon=3,
        max_action_dim=4,
        max_state_dim=3,
        stats=stats,
        formalize_language=True,
        embodiment_tag="so100",
    )
    cmd = torch.tensor([[[2.0, 2.0], [-4.0, 2.0], [4.0, 2.0], [1.0, 2.0], [0.0, 2.0]]])[:, :horizon]
    image = torch.zeros(1, 3, 8, 12)
    obs = {
        "observation.images.wrist": image + 1,
        "observation.images.front": image,
        "observation.state": torch.tensor([[5.0, 1.0]]),
    }
    batch = pack(
        create_transition(
            observation=obs,
            action=cmd[:, 0] if horizon == 1 else cmd,
            complementary_data={"task": ["Lift CUP!"]},
        )
    )
    meta = batch[K.COMPLEMENTARY_DATA]
    assert meta["language"] == "lift cup" and meta["embodiment_id"].tolist() == [2]
    assert meta["action_mask"].tolist() == [[[True, True, False, False]] * 3]
    video = batch[K.OBSERVATION]["video"]
    assert (
        video.shape == (1, 1, 2, 3, 8, 12)
        and video[0, 0, 0].max() == 0
        and video[0, 0, 1].min() == 255
    )
    assert batch[K.OBSERVATION]["state"].count_nonzero() == 0
    assert batch[K.ACTION][0, 0].tolist() == [0.5, 0.0, 0.0, 0.0]
    unpack = GrootActionUnpackUnnormalizeStep(env_action_dim=2)
    original = GrootActionUnpackUnnormalizeStep(env_action_dim=2, stats=stats)
    unpack.load_state_dict(original.state_dict())
    torch.testing.assert_close(
        unpack(batch)[K.ACTION], cmd[:, [min(i, horizon - 1) for i in range(3)]]
    )
    recovered = GrootPackInputsStep(**pack.get_config())
    recovered.load_state_dict(pack.state_dict())
    torch.testing.assert_close(recovered.state_dict(), pack.state_dict())


@pytest.mark.parametrize("interleaved", [False, True])
def test_conditioned_denoiser_is_batch_equivariant(interleaved):
    from flagscale.models.vla.action_model.flow_matching_head.cross_attention_dit import (
        DiT,
        SelfAttentionTransformer,
    )

    dims = dict(
        num_attention_heads=2,
        attention_head_dim=8,
        num_layers=2,
        dropout=0.0,
        max_num_positional_embeddings=12,
    )
    context = SelfAttentionTransformer(**dims).eval()
    denoise = DiT(
        **dims, output_dim=3, cross_attention_dim=16, interleave_self_attention=interleaved
    ).eval()
    x = torch.randn(2, 4, 16, requires_grad=True)
    y = torch.randn(2, 5, 16, requires_grad=True)
    t = torch.tensor([2, 6])
    encoded, history = context(y, return_all_hidden_states=True)
    out, layers = denoise(x, encoded, t, return_all_hidden_states=True)
    assert out.shape == (2, 4, 3) and len(history) == len(layers) == 3
    torch.testing.assert_close(denoise(x.flip(0), context(y.flip(0)), t.flip(0)), out.flip(0))
    out.square().mean().backward()
    for tensor in [x, y]:
        assert torch.isfinite(tensor.grad).all() and tensor.grad.abs().sum() > 0


def test_category_selection_routes_gradients_to_active_embodiments():
    from flagscale.models.vla.action_model.gr00t_action_header import (
        CategorySpecificLinear,
        MultiEmbodimentActionEncoder,
    )

    layer = CategorySpecificLinear(4, 3, 5)
    x = torch.randn(2, 6, 3, requires_grad=True)
    ids = torch.tensor([3, 1])
    out = layer(x, ids)
    assert out.shape == (2, 6, 5)
    out.square().mean().backward()
    for p in layer.parameters():
        assert p.grad[[0, 2]].count_nonzero() == 0
        assert p.grad[[1, 3]].abs().sum() > 0
    encoder = MultiEmbodimentActionEncoder(3, 16, 4)
    t = torch.tensor([10, 20])
    actual = encoder(x, t, ids)
    assert actual.shape == (2, 6, 16)
    torch.testing.assert_close(actual[:1], encoder(x[:1], t[:1], ids[:1]))


@pytest.mark.parametrize("language", ["LlamaForCausalLM", "Qwen3ForCausalLM"])
def test_eagle_replaces_image_tokens_and_masks_unused_tiles(language):
    from flagscale.models.vla.gr00t_n1_5.eagle2.configuration_eagle2_5_vl import Eagle25VLConfig
    from flagscale.models.vla.gr00t_n1_5.eagle2.modeling_eagle2_5_vl import (
        Eagle25VLForConditionalGeneration,
    )

    dims = dict(hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2)
    cfg = Eagle25VLConfig(
        _attn_implementation="eager",
        vision_config=dict(dims, model_type="siglip_vision_model", image_size=16, patch_size=4),
        text_config=dict(
            dims, architectures=[language], num_key_value_heads=1, head_dim=8, vocab_size=32
        ),
        image_token_index=30,
        downsample_ratio=0.5,
        force_image_size=16,
        select_layer=-1,
    )
    from transformers import SiglipVisionModel

    cfg.vision_config._attn_implementation = "eager"
    cfg.text_config._attn_implementation = "eager"
    model = Eagle25VLForConditionalGeneration(
        cfg, vision_model=SiglipVisionModel(cfg.vision_config)
    ).eval()
    x = torch.randn(2, 3, 16, 16, requires_grad=True)
    ids = torch.tensor([[1, 30, 30, 30, 30, 2, 3]])
    labels = torch.tensor([[-100] * 5 + [2, 3]])
    out = model(
        pixel_values=x,
        image_flags=torch.tensor([1, 0]),
        input_ids=ids,
        labels=labels,
        use_cache=False,
    )
    expected = torch.nn.functional.cross_entropy(out.logits[0, 4:6], labels[0, -2:])
    torch.testing.assert_close(expected, out.loss)
    out.loss.backward()
    assert x.grad[1].count_nonzero() == 0 and x.grad[0].abs().sum() > 0
    single = model(pixel_values=x[:1], input_ids=ids, return_dict=False, use_cache=False)
    torch.testing.assert_close(single[0], out.logits, atol=1e-5, rtol=1e-5)
    assert cfg.to_dict()["text_config"]["architectures"] == [language]
