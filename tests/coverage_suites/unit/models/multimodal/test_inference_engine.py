# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Exercise local inference configuration, pipeline wiring, and scoped generation."""

import importlib.util
import sys
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
import torch
from omegaconf import OmegaConf
from PIL import Image

from flagscale.inference.runtime_context import RuntimeContext, current_ctx


class Backbone(torch.nn.Module):
    def forward(self, timestep):
        ctx = current_ctx()
        return ctx.timestep_index, ctx.timestep, ctx.state_scope


class Pipeline:
    def __init__(self):
        self.unet = Backbone()
        self.device = torch.device("cpu")

    def to(self, device):
        self.device = torch.device(device)

    def __call__(self, *, generator, return_dict, **kwargs):
        assert return_dict
        trace = [self.unet(timestep=t) for t in (5, 5, 3)]
        return torch.rand(4, generator=generator, device="cpu"), trace


@pytest.fixture
def engine(monkeypatch):
    # Load the real engine while keeping both optional Diffusers entry points local.
    spec = importlib.util.find_spec("flagscale.inference.core.inference_engine")
    module = importlib.util.module_from_spec(spec)
    loader = Mock()
    loader.from_pretrained.side_effect = lambda *args, **kwargs: Pipeline()
    with monkeypatch.context() as isolated:
        isolated.setitem(
            sys.modules,
            "diffusers.pipelines.pipeline_utils",
            SimpleNamespace(DiffusionPipeline=Pipeline),
        )
        isolated.setitem(sys.modules, "diffusers.utils", SimpleNamespace(export_to_video=Mock()))
        spec.loader.exec_module(module)
    monkeypatch.setattr(Pipeline, "from_pretrained", loader.from_pretrained, raising=False)
    return module


@pytest.fixture
def config(tmp_path):
    return OmegaConf.create(
        {
            "model": "local-model",
            "loader": "diffusers",
            "device": "cpu",
            "torch_dtype": "bf16",
            "results_path": str(tmp_path / "runs"),
            "output_format": "image",
        }
    )


def test_seeded_generation_starts_a_fresh_timestep_session(engine, config):
    config.state_scopes = ["positive", "negative"]
    config.transformations = {"TimestepTrackerTransformation": {}}
    instance = engine.InferenceEngine(config)
    engine.DiffusionPipeline.from_pretrained.assert_called_once_with(
        "local-model", torch_dtype=torch.bfloat16
    )
    assert instance.backbone is instance.model_or_pipeline.unet
    with RuntimeContext().session() as outer:
        first, trace = instance.generate(
            generator=OmegaConf.create({"seed": "18"}), return_dict=False
        )
        assert current_ctx() is outer
        second, repeated = instance.generate(generator={"seed": 18, "device": "cpu"})
        assert current_ctx() is outer
    assert trace == repeated == [(0, 5, "positive"), (0, 5, "negative"), (1, 3, "positive")]
    assert torch.equal(first, second)
    with pytest.raises(ValueError, match="generator.seed"):
        instance.generate(generator={})


def test_component_and_pipeline_overrides_are_separate(engine, config, monkeypatch):
    component = Mock()
    factory = Mock()
    backbone = torch.nn.Identity()
    pipeline = SimpleNamespace(transformer=backbone, to=Mock())
    factory.from_pretrained.return_value = pipeline
    monkeypatch.setitem(
        sys.modules, "models_for_test", SimpleNamespace(VAE=component, Pipeline=factory)
    )
    config.components = {
        "vae": {
            "class": "models_for_test.VAE",
            "from_pretrained": {"torch_dtype": "half", "subfolder": "vae"},
        },
    }
    config.pipeline = {
        "class": "models_for_test.Pipeline",
        "from_pretrained": {"torch_dtype": "torch.float32", "revision": "v2"},
    }
    instance = engine.InferenceEngine(config)
    component.from_pretrained.assert_called_once_with(
        pretrained_model_name_or_path="local-model", torch_dtype=torch.float16, subfolder="vae"
    )
    factory.from_pretrained.assert_called_once_with(
        "local-model",
        torch_dtype=torch.float32,
        revision="v2",
        vae=component.from_pretrained.return_value,
    )
    pipeline.to.assert_called_once_with("cpu")
    assert instance.backbone is backbone
    assert config.components.vae.from_pretrained.torch_dtype == "half"


@pytest.mark.parametrize("loader", ["auto", "custom", "transformers"])
def test_unimplemented_loader_does_not_fall_back_to_diffusers(engine, config, loader):
    config.loader = loader
    with pytest.raises(NotImplementedError, match="not implemented"):
        engine.InferenceEngine(config)
    engine.DiffusionPipeline.from_pretrained.assert_not_called()


@pytest.mark.parametrize(
    "overrides, error",
    [
        ({"output_format": "audio"}, "Unsupported output_format"),
        ({"loader": "other"}, "Unsupported loader"),
        ({"components": {"vae": {}}}, "requires a 'class'"),
        ({"pipeline": {"class": "Pipeline"}}, "Invalid class path"),
    ],
)
def test_invalid_config_is_rejected_before_pipeline_loading(engine, config, overrides, error):
    with pytest.raises(ValueError, match=error):
        engine.InferenceEngine(OmegaConf.merge(config, overrides))
    engine.DiffusionPipeline.from_pretrained.assert_not_called()


def test_missing_required_fields_are_reported_together(engine):
    with pytest.raises(ValueError, match="model, loader, results_path, output_format"):
        engine.InferenceEngine(OmegaConf.create({}))


def test_missing_backbone_prevents_generation(engine, config):
    engine.DiffusionPipeline.from_pretrained.side_effect = None
    engine.DiffusionPipeline.from_pretrained.return_value = SimpleNamespace(to=Mock())
    with pytest.raises(ValueError, match="Failed to find the backbone"):
        engine.InferenceEngine(config)


@pytest.mark.parametrize("output_format", ["image", "video"])
def test_save_names_and_orders_each_output(engine, config, output_format, tmp_path):
    config.output_format = output_format
    instance = engine.InferenceEngine(config)
    output = tmp_path / "runs"
    frames = [Image.new("L", (1, 1), value) for value in (33, 91)]
    if output_format == "image":
        assert instance.save(SimpleNamespace(images=frames), name_prefix="trial")
        for index, value in enumerate((33, 91)):
            with Image.open(output / f"trial_output_{index}.png") as saved:
                assert saved.getpixel((0, 0)) == value
    else:
        assert instance.save(SimpleNamespace(frames=[[frame] for frame in frames]))
        assert engine.export_to_video.call_args_list == [
            call([frame], str(output / f"output_{index}.mp4"), fps=15)
            for index, frame in enumerate(frames)
        ]
    with pytest.raises(NotImplementedError):
        instance.save(SimpleNamespace(images=[], frames=[]))
