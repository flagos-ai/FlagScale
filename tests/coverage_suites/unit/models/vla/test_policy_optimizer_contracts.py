# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compare VLA trainers with closed-form gradients for the same batch."""

import importlib.util
import os

import pytest
import torch

pytestmark = pytest.mark.skipif(
    os.getenv("FLAGSCALE_TEST_PLATFORM") not in {"ppu", "metax", "hygon", "enflame"}
    or any(importlib.util.find_spec(name) is None for name in ("draccus", "diffusers")),
    reason="Requires an approved training runtime with optional policy dependencies",
)

from itertools import islice
from types import SimpleNamespace


@pytest.fixture(params=["train_qwen_gr00t", "train_gr00t_n1_5"])
def trainer(request):
    from importlib import import_module

    from datasets.features import features

    if not hasattr(features, "register_feature"):
        pytest.skip("Requires LeRobot dataset feature registration")
    return import_module("flagscale.train." + request.param)


def test_temporal_offsets_are_in_seconds_and_batch_cycle_restarts(trainer):
    cfg = SimpleNamespace(action_delta_indices=[0, 1, 2], observation_delta_indices=[-2, 0])
    meta = SimpleNamespace(features=["observation.state", "action", "task"], fps=20)
    assert trainer._resolve_delta_timestamps(cfg, meta) == {
        "observation.state": [-0.1, 0],
        "action": [0, 0.05, 0.1],
    }
    cfg.action_delta_indices = cfg.observation_delta_indices = None
    assert trainer._resolve_delta_timestamps(cfg, meta) is None
    assert list(islice(trainer.cycle([1, 2]), 5)) == [1, 2, 1, 2, 1]


def test_step_registry_overrides_and_rejects_ambiguous_entries(trainer):
    from omegaconf import OmegaConf

    name = "rename_observations_processor"
    override = {name: {"rename_map": {"observation.arm": "observation.state"}}}

    def build(entries):
        if hasattr(trainer, "make_preprocessor_from_config"):
            return trainer.make_preprocessor_from_config(entries, overrides=override)
        return trainer._build_pipeline_from_config(entries, "camera", overrides=override)

    for cfg in (
        [name],
        [{name: {"rename_map": {}}}],
        OmegaConf.create({"steps": [{"registry_name": name}]}),
    ):
        p = build(cfg)
        out = p.steps[0].observation({"observation.arm": 7, "other": 2})
        assert out == {"observation.state": 7, "other": 2}
    for cfg in (None, [3], [{"x": 1, "y": 2}], [{name: {"bad_argument": True}}]):
        with pytest.raises(ValueError, match="Config must|Step config|Failed to instantiate"):
            build(cfg)
    if hasattr(trainer, "make_pre_post_processors"):
        policy = SimpleNamespace(
            input_features={}, output_features={}, config=SimpleNamespace(normalization_mapping={})
        )
        config = SimpleNamespace(preprocessor=["device_processor"], postprocessor=[name])
        pre, post = trainer.make_pre_post_processors(policy, config, {}, "cpu")
        assert str(pre.steps[0].device) == "cpu" and post.steps[0].rename_map == {}


@pytest.mark.parametrize("clip", [0.0, 0.25])
def test_weighted_loss_clipping_and_lr_step(trainer, clip):
    from flagscale.train.utils.logging_utils import AverageMeter, MetricsTracker

    class LinearPolicy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.ones(()))

        def forward(self, x, vlm_batch=None):
            result = {"loss": (self.w * x).square()}
            if vlm_batch is not None:
                result["vlm_loss"] = (self.w * vlm_batch).square()
            return result

    model = LinearPolicy()
    optim = torch.optim.SGD(model.parameters(), lr=0.2)
    sched = torch.optim.lr_scheduler.StepLR(optim, 1, gamma=0.5)
    tracker = MetricsTracker(
        1,
        8,
        2,
        {key: AverageMeter(key) for key in ("loss", "grad_norm", "lr", "update_s", "vlm_loss")},
    )
    multi = trainer.__name__.endswith("qwen_gr00t")
    extra = {"vlm_batch": torch.tensor(1.0), "vlm_loss_scale": 0.5} if multi else {}
    trainer.update_policy(
        tracker, model, torch.tensor(2.0), optim, False, clip, lr_scheduler=sched, **extra
    )
    grad = 9.0 if multi else 8.0
    assert tracker.metrics["loss"].val == grad / 2
    assert tracker.metrics["grad_norm"].val == grad
    assert tracker.metrics["lr"].val == 0.1
    assert model.w.item() == pytest.approx(1.0 - 0.2 * (clip or grad))
    if multi:
        assert tracker.metrics["vlm_loss"].val == 1
    assert "loss:" in trainer.format_train_tracker_step(tracker)
