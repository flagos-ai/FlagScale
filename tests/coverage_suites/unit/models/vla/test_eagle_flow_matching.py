# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Offline Eagle input alignment and masked GR00T training on small tensors."""

import importlib.util
import os

import pytest
import torch

pytestmark = pytest.mark.skipif(
    os.getenv("FLAGSCALE_TEST_PLATFORM") not in {"ppu", "metax", "hygon", "enflame"}
    or any(importlib.util.find_spec(name) is None for name in ("draccus", "diffusers")),
    reason="Requires an approved training runtime with optional policy dependencies",
)


@pytest.mark.parametrize("thumbnail,pad", [(False, False), (True, True)])
def test_tiles_match_token_count_and_camera_order(tmp_path, thumbnail, pad):
    import base64

    from PIL import Image
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast

    from flagscale.models.vla.gr00t_n1_5.eagle2.image_processing_eagle2_5_vl_fast import (
        Eagle25VLImageProcessorFast,
    )
    from flagscale.models.vla.gr00t_n1_5.eagle2.processing_eagle2_5_vl import (
        Eagle25VLProcessor,
        fetch_image,
    )

    path = tmp_path / "wrist.png"
    frame = Image.new("RGBA", (32, 16), (255, 0, 0, 255))
    frame.paste((0, 0, 0, 0), (16, 0, 32, 16))
    frame.save(path)
    inline = "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()
    for source in (frame, str(path), path.as_uri(), inline):
        rgb = fetch_image({"image_url": source, "scale_factor": 2})
        assert rgb.mode == "RGB" and rgb.size == (64, 32)
        assert rgb.getpixel((0, 0)) == (255, 0, 0) and rgb.getpixel((60, 20)) == (255, 255, 255)
    with pytest.raises(ValueError, match="Unrecognized"):
        fetch_image({"image": "data:image/jpeg"})
    tok = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]")),
        unk_token="[UNK]",
        additional_special_tokens=["<img>", "</img>", "<IMG_CONTEXT>"],
    )
    size = {"height": 16, "width": 16}
    vision = Eagle25VLImageProcessorFast(
        size=size,
        crop_size=size,
        min_dynamic_tiles=1,
        max_dynamic_tiles=2,
        use_thumbnail=thumbnail,
        pad_during_tiling=pad,
        do_normalize=False,
    )
    processor = Eagle25VLProcessor(image_processor=vision, tokenizer=tok, tokens_per_tile=4)
    images, videos = processor.process_vision_info(
        [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": str(path)},
                    {"type": "text", "text": "move"},
                ],
            }
        ]
    )
    assert len(images) == 1 and videos is None
    count = processor.get_number_tiles_based_on_image_size((16, 32), 1, 2, thumbnail, 16)
    assert count == 2 + int(thumbnail)
    batch = processor(images=images, text=["look <image-1>"], return_tensors="pt")
    assert batch.pixel_values.shape == (count, 3, 16, 16)
    assert batch.pixel_values[0, 1].mean() < batch.pixel_values[1, 1].mean()
    assert (batch.input_ids == processor.image_token_id).sum() == 4 * count
    assert "pixel_values" not in processor(text=["move"], return_tensors="pt")


@pytest.mark.parametrize("expand", [None, 2])
def test_flow_loss_respects_masks_and_frozen_parameters(expand):
    from flagscale.models.vla.gr00t_n1_5.gr00t_n1 import (
        FlowmatchingActionHead,
        FlowmatchingActionHeadConfig,
    )

    dims = dict(
        num_attention_heads=2,
        attention_head_dim=8,
        num_layers=2,
        dropout=0.0,
        max_num_positional_embeddings=16,
    )
    cfg = FlowmatchingActionHeadConfig(
        hidden_size=16,
        input_embedding_dim=16,
        backbone_embedding_dim=16,
        diffusion_model_cfg=dict(dims, output_dim=16, cross_attention_dim=16),
        vl_self_attention_cfg=dims,
        max_state_dim=4,
        action_dim=3,
        action_horizon=2,
        max_num_embodiments=2,
        num_target_vision_tokens=2,
        num_inference_timesteps=2,
        use_vlln=True,
        noise_s=1.0,
        expand_batch=expand,
    )
    head = FlowmatchingActionHead(cfg)
    features = torch.randn(2, 4, 16, requires_grad=True)

    def vision():
        return head.prepare_input(dict(backbone_features=features))

    def actions(mask):
        return head.prepare_input(
            dict(
                embodiment_id=torch.tensor([0, 1]),
                state=torch.ones(2, 1, 4),
                action=torch.ones(2, 2, 3),
                action_mask=mask,
            )
        )

    # Reuse identical noise and timesteps for complementary masks.
    def loss(mask):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(903)
            return head(vision(), actions(mask)).loss

    mask = torch.zeros(2, 2, 3, dtype=torch.bool)
    mask[:, :, 0] = True
    total = loss(torch.ones_like(mask))
    torch.testing.assert_close(total, (loss(mask) + 2 * loss(~mask)) / 3)
    total.backward()
    assert features.grad.isfinite().all() and features.grad.abs().sum() > 0
    assert len(head.fsdp_units()) == 2
    head.set_trainable_parameters(False, False)
    head.train()
    head.set_frozen_modules_to_eval_mode()
    for module in (head.model, head.action_decoder, head.action_encoder, head.state_encoder):
        assert not module.training and not any(p.requires_grad for p in module.parameters())
    sampled = head.eval().get_action(vision(), actions(mask)).action_pred
    assert sampled.shape == (2, 2, 3) and not sampled.requires_grad and sampled.isfinite().all()


@pytest.mark.parametrize("state_dim", [0, 4])
def test_robobrain_padding_is_excluded_from_the_velocity_loss(monkeypatch, state_dim):
    from omegaconf import OmegaConf

    from flagscale.models.robobrain_x import groot_action_header as head

    monkeypatch.setitem(
        head.DiTConfig,
        "tiny",
        dict(input_embedding_dim=16, num_attention_heads=2, attention_head_dim=8),
    )
    cfg = OmegaConf.create(
        dict(
            framework=dict(
                action_model=dict(
                    action_model_type="tiny",
                    action_dim=3,
                    state_dim=state_dim,
                    action_horizon=3,
                    future_action_window_size=2,
                    hidden_size=16,
                    num_target_vision_tokens=2,
                    max_seq_len=16,
                    add_pos_embed=True,
                    diffusion_model_cfg=dict(
                        output_dim=16,
                        cross_attention_dim=16,
                        num_layers=2,
                        dropout=0.0,
                        max_num_positional_embeddings=16,
                    ),
                    num_inference_timesteps=2,
                    noise_beta_alpha=1.5,
                    noise_beta_beta=1.0,
                    noise_s=1.0,
                    num_timestep_buckets=100,
                    no_random=True,
                )
            )
        )
    )
    model = head.get_action_model(cfg).eval()
    x = torch.randn(2, 4, 16, requires_grad=True)
    state = torch.randn(2, 1, state_dim) if state_dim else None
    actions = torch.randn(2, 3, 2)
    decoded = []
    hook = model.action_decoder.register_forward_hook(
        lambda module, args, out: decoded.append(out.detach())
    )
    try:
        loss = model(x, actions, state)
    finally:
        hook.remove()
    # In no_random mode the noise is one. The third coordinate is model padding.
    torch.testing.assert_close(loss, (decoded[0][:, -3:, :2] - (actions - 1)).square().mean())
    loss.backward()
    assert x.grad.isfinite().all() and x.grad.abs().sum() > 0
    assert model.action_decoder.layer2.weight.grad[2].count_nonzero() == 0
    predicted = model.predict_action(x, state)
    assert predicted.shape == (2, 3, 3) and not predicted.requires_grad
    torch.testing.assert_close(predicted, model.predict_action(x, state))
