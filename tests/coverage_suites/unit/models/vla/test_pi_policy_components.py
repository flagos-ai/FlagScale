# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""PI0 and PI05 checkpoint contracts, image and causal-mask semantics."""

import importlib.util
import json
import os
from importlib import import_module
from types import SimpleNamespace

import pytest
import torch

pytestmark = pytest.mark.skipif(
    os.getenv("FLAGSCALE_TEST_PLATFORM") not in {"ppu", "metax", "hygon", "enflame"}
    or "LOCAL_RANK" not in os.environ
    or any(importlib.util.find_spec(name) is None for name in ("draccus", "diffusers")),
    reason="Requires an approved training runtime with optional policy dependencies",
)


@pytest.fixture(params=["pi0", "pi05"])
def policy(request):
    return import_module(f"flagscale.models.{request.param}.modeling_{request.param}")


@pytest.mark.parametrize("wrapped", [False, True])
def test_image_projection_retains_dtype_and_gradient(policy, wrapped):
    def project(image):
        assert image.dtype == torch.float32
        patches = image * 2
        if wrapped:
            return SimpleNamespace(pooler_output=patches, last_hidden_state=image)
        return patches

    model = SimpleNamespace(get_image_features=project)
    expert = SimpleNamespace(paligemma=SimpleNamespace(model=model))
    pixels = torch.ones(1, 3, 4, 4, dtype=torch.float16, requires_grad=True)
    result = policy.PaliGemmaWithExpertModel.embed_image(expert, pixels)
    torch.testing.assert_close(result, pixels * 2)
    result.sum().backward()
    torch.testing.assert_close(pixels.grad, torch.full_like(pixels, 2))


def test_configuration_recovers_registered_features(policy, tmp_path):
    from flagscale.models.vla.pretrained_config import PreTrainedConfig

    config_cls = policy.PI0Config if hasattr(policy, "PI0Config") else policy.PI05Config
    cfg = config_cls(
        empty_cameras=2, chunk_size=4, n_action_steps=3, max_action_dim=5, max_state_dim=6
    )
    cfg.validate_features()
    assert cfg.robot_state_feature.shape == (6,)
    assert cfg.action_feature.shape == (5,)
    assert len(cfg.image_features) == 2
    assert cfg.action_delta_indices == list(range(4))
    cfg._save_pretrained(tmp_path)
    path = tmp_path / "config.json"
    blob = json.loads(path.read_text())
    blob.update(type=blob["type"].lower(), private=True)
    path.write_text(json.dumps(blob))
    recovered = PreTrainedConfig.from_pretrained(tmp_path)
    assert type(recovered) is config_cls
    assert recovered.input_features == cfg.input_features
    assert recovered.output_features == cfg.output_features
    assert recovered.normalization_mapping == cfg.normalization_mapping
    for option in [
        dict(n_action_steps=51),
        dict(dtype="int8"),
        dict(paligemma_variant="typo"),
        dict(action_expert_variant="typo"),
    ]:
        with pytest.raises(ValueError):
            config_cls(**option)


def test_prefix_and_suffix_have_separate_visibility(policy):
    pad = torch.tensor([[1, 1, 0, 1, 1]], dtype=torch.bool)
    blocks = torch.tensor([[0, 0, 0, 1, 1]])
    actual = policy.make_att_2d_masks(pad, blocks)
    expected = torch.tensor(
        [[1, 1, 0, 0, 0], [1, 1, 0, 0, 0], [0] * 5, [1, 1, 0, 1, 0], [1, 1, 0, 1, 1]],
        dtype=torch.bool,
    )
    assert torch.equal(actual[0], expected)
    for p, b in [(pad[0], blocks), (pad, blocks[0])]:
        with pytest.raises(ValueError):
            policy.make_att_2d_masks(p, b)
    x = torch.randn(2, 3, 4, requires_grad=True)
    padded = policy.pad_vector(x, 8)
    assert padded[..., 4:].count_nonzero() == 0
    torch.testing.assert_close(padded[..., :4], x)
    padded.sum().backward()
    torch.testing.assert_close(x.grad, torch.ones_like(x))


@pytest.mark.parametrize("dtype", [torch.uint8, torch.float32])
def test_letterbox_equivalence_across_layouts(policy, dtype):
    img = torch.ones(3, 6, 12, dtype=dtype)
    if dtype == torch.uint8:
        img *= 255
    expected = torch.zeros(1, 3, 13, 12, dtype=dtype)
    expected[:, :, 3:9] = img
    torch.testing.assert_close(policy.resize_with_pad_torch(img, 13, 12), expected)
    hwc = policy.resize_with_pad_torch(img.permute(1, 2, 0), 13, 12)
    torch.testing.assert_close(hwc.permute(0, 3, 1, 2), expected)


def test_flow_time_encoding(policy):
    times = torch.tensor([0.0, 0.25, 1.0])
    emb = policy.create_sinusoidal_pos_embedding(times, 8, 0.25, 1.0, device=times.device)
    sine, cosine = emb.chunk(2, -1)
    torch.testing.assert_close(sine.square() + cosine.square(), torch.ones_like(sine))
    assert cosine[0].tolist() == [1.0] * 4
    assert sine[1, -1].item() == pytest.approx(1.0)
    assert (
        policy.get_gemma_config("gemma_2b").width == 2 * policy.get_gemma_config("gemma_300m").width
    )
    with pytest.raises(ValueError):
        policy.create_sinusoidal_pos_embedding(times, 7, 0.25, 1.0, device=times.device)


@pytest.mark.parametrize("adaptive", [False, True])
def test_gemma_incremental_decode_matches_a_single_forward(adaptive):
    from transformers import GemmaConfig

    from flagscale.models.pi05.pi_gemma import PiGemmaModel

    config = GemmaConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        max_position_embeddings=32,
        use_adarms=adaptive,
        adarms_cond_dim=4 if adaptive else None,
    )
    model = PiGemmaModel(config).eval()
    tokens = torch.tensor([[1, 2, 3, 4]])
    cond = torch.full((1, 4), 0.25) if adaptive else None
    full = model(tokens, use_cache=False, output_hidden_states=True, adarms_cond=cond)
    assert len(full.hidden_states) == 3
    past = model(tokens[:, :3], use_cache=True, adarms_cond=cond).past_key_values
    assert past.get_seq_length() == 3
    inc = model(tokens[:, 3:], past_key_values=past, use_cache=True, adarms_cond=cond)
    torch.testing.assert_close(
        inc.last_hidden_state, full.last_hidden_state[:, 3:], atol=1e-5, rtol=1e-5
    )
    assert inc.past_key_values.get_seq_length() == 4
    full.last_hidden_state[..., 0].sum().backward()
    assert model.embed_tokens.weight.grad[1:5].abs().sum() > 0
    with pytest.raises(ValueError, match="exactly one"):
        model(input_ids=tokens, inputs_embeds=model.embed_tokens(tokens))


def test_tiny_policy_trains_and_decodes_a_full_action_chunk(policy, monkeypatch):
    """Scale only the backbone dimensions; use the actual vision, expert and sampler implementations."""
    from transformers import PaliGemmaConfig

    from flagscale.models.configs.types import FeatureType, PolicyFeature

    def small_pali():
        config = PaliGemmaConfig(
            vision_config=dict(
                hidden_size=32,
                num_hidden_layers=1,
                num_attention_heads=4,
                patch_size=8,
                image_size=16,
                projection_dim=32,
            ),
            projection_dim=32,
            hidden_size=32,
        )

        # The GCU fused backward path only supports half precision, whereas
        # this test exercises float32 projections and checks gradients.
        if os.getenv("FLAGSCALE_TEST_PLATFORM") == "enflame":
            config._attn_implementation = "eager"
            config.vision_config._attn_implementation = "eager"
            config.text_config._attn_implementation = "eager"
        return config

    monkeypatch.setattr(
        policy, "CONFIG_MAPPING", {"paligemma": small_pali, "gemma": policy.CONFIG_MAPPING["gemma"]}
    )
    tiny = policy.GemmaConfig(
        width=32, depth=1, mlp_dim=64, num_heads=8, num_kv_heads=1, head_dim=4
    )
    monkeypatch.setattr(policy, "get_gemma_config", lambda variant: tiny)
    variant = "PI0" if hasattr(policy, "PI0Config") else "PI05"
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    camera = "observation.images.front"
    cfg = getattr(policy, variant + "Config")(
        device=str(device),
        chunk_size=3,
        n_action_steps=2,
        num_inference_steps=2,
        max_state_dim=4,
        max_action_dim=4,
        image_resolution=(16, 16),
        input_features={camera: PolicyFeature(FeatureType.VISUAL, (3, 16, 16))},
        output_features={"action": PolicyFeature(FeatureType.ACTION, (2,))},
    )
    model = getattr(policy, variant + "Policy")(cfg)
    # Both production policies hard-code a 2048-wide visual projection for Gemma 2B.
    projector = model.model.paligemma_with_expert.paligemma.model.multi_modal_projector
    projector.linear = torch.nn.Linear(projector.linear.in_features, tiny.width, device=device)
    batch = {
        camera: torch.rand(1, 3, 16, 16, device=device),
        policy.OBS_LANGUAGE_TOKENS: torch.tensor([[2, 3, 4]], device=device),
        policy.OBS_LANGUAGE_ATTENTION_MASK: torch.tensor([[True, True, False]], device=device),
        "observation.state": torch.ones(1, 2, device=device),
        "action": torch.randn(1, 3, 2, device=device),
    }
    model.train()
    loss, metrics = model(batch)
    assert torch.isfinite(loss) and len(metrics["loss_per_dim"]) == 2
    assert loss.item() == pytest.approx(sum(metrics["loss_per_dim"]) / 2, rel=1e-5)
    loss.backward()
    grad = model.model.action_out_proj.weight.grad
    assert torch.isfinite(grad).all() and grad[:2].abs().sum() > 0 and grad[2:].count_nonzero() == 0
    noise = torch.zeros(1, 3, 4, device=device)
    sample = model.predict_action_chunk(batch, noise=noise)
    assert sample.shape == (1, 3, 2) and torch.isfinite(sample).all()
    torch.testing.assert_close(model.predict_action_chunk(batch, noise=noise), sample)
    assert len(model.fsdp_units()) > 0
    model.reset()
    assert model.select_action(batch).shape == (1, 2)
    queued = model._action_queue[0].clone()
    torch.testing.assert_close(model.select_action(batch), queued)
    assert len(model._action_queue) == 0

    from flagscale.train import train_pi
    from flagscale.train.utils.logging_utils import AverageMeter, MetricsTracker

    tracker = MetricsTracker(
        1, 8, 2, {k: AverageMeter(k) for k in ("loss", "grad_norm", "lr", "update_s")}
    )
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    optimizer.zero_grad()
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.5)
    train_pi.validate_visual_features_consistency(cfg, cfg.input_features)
    before = model.model.action_out_proj.weight.detach().clone()
    train_pi.update_policy(tracker, model, batch, optimizer, 1.0, lr_scheduler=scheduler)
    tracker.step()
    assert tracker.steps == 1 and tracker.to_dict()["lr"] == pytest.approx(0.005)
    assert tracker.to_dict()["grad_norm"] > 0
    assert not torch.equal(before, model.model.action_out_proj.weight)
    assert "step:" in str(tracker)
    tracker.reset_averages()
