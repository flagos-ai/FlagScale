# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Use a tiny local DDPM checkpoint to check inference after a training update."""

import importlib.util
import os

import pytest
import torch

pytestmark = pytest.mark.skipif(
    os.getenv("FLAGSCALE_TEST_PLATFORM") not in {"ppu", "metax", "hygon", "enflame"}
    or any(importlib.util.find_spec(name) is None for name in ("draccus", "diffusers")),
    reason="Requires an approved training runtime with optional policy dependencies",
)

from omegaconf import OmegaConf


@pytest.fixture(autouse=True)
def cpu_diffusion_backend(monkeypatch):
    # These DDPM fixtures only use CPU. Diffusers 0.36 probes an installed
    # accelerator extension on import even when no GPU pipeline is requested.
    if os.getenv("FLAGSCALE_TEST_PLATFORM") == "enflame":
        from diffusers.utils import import_utils

        monkeypatch.setattr(import_utils, "_flash_attn_available", False)


@pytest.mark.parametrize("loader", ["auto", "transformers", "custom", "unsupported"])
def test_unsupported_loaders_fail_before_inference(tmp_path, loader):
    from flagscale.inference.core.inference_engine import InferenceEngine

    cfg = OmegaConf.create(
        {
            "model": str(tmp_path),
            "loader": loader,
            "results_path": str(tmp_path),
            "output_format": "image",
        }
    )
    with pytest.raises(
        ValueError if loader == "unsupported" else NotImplementedError, match="loader"
    ):
        InferenceEngine(cfg)
    cfg.output_format = None
    with pytest.raises(ValueError, match="output_format"):
        InferenceEngine(cfg)


def test_denoising_step_survives_export_and_seeded_generation(tmp_path):
    import numpy as np
    from diffusers import DDPMPipeline, DDPMScheduler, UNet2DModel
    from PIL import Image

    from flagscale.inference.core.inference_engine import InferenceEngine
    from flagscale.inference.runtime_context import current_ctx

    net = UNet2DModel(
        sample_size=8,
        in_channels=3,
        out_channels=3,
        layers_per_block=1,
        block_out_channels=(8,),
        down_block_types=("DownBlock2D",),
        up_block_types=("UpBlock2D",),
        norm_num_groups=4,
        attention_head_dim=4,
    )
    scheduler = DDPMScheduler(num_train_timesteps=4)
    noise = torch.randn(1, 3, 8, 8)
    t = torch.tensor([2])
    noisy = scheduler.add_noise(torch.zeros_like(noise), noise, t)
    opt = torch.optim.SGD(net.parameters(), lr=0.01)
    before = net.conv_out.weight.detach().clone()
    torch.nn.functional.mse_loss(net(noisy, t).sample, noise).backward()
    opt.step()
    assert not torch.equal(net.conv_out.weight, before)
    DDPMPipeline(unet=net, scheduler=scheduler).save_pretrained(tmp_path / "trained")
    cfg = OmegaConf.create(
        dict(
            model=str(tmp_path / "trained"),
            loader="diffusers",
            device="cpu",
            results_path=str(tmp_path / "predictions"),
            output_format="image",
            torch_dtype="float32",
            pipeline={
                "class": "diffusers.DDPMPipeline",
                "from_pretrained": {"local_files_only": True},
            },
        )
    )
    engine = InferenceEngine(cfg)
    torch.testing.assert_close(engine.backbone.state_dict(), net.state_dict())
    with pytest.raises(ValueError, match="seed"):
        engine.generate(generator={"device": "cpu"})
    a, b = [engine.generate(generator={"seed": 42}, num_inference_steps=2) for _ in range(2)]
    assert current_ctx() is None
    assert engine.save(a, name_prefix="frame")
    with Image.open(tmp_path / "predictions" / "frame_output_0.png") as image:
        assert image.size == (8, 8)
        np.testing.assert_array_equal(np.asarray(image), np.asarray(b.images[0]))
