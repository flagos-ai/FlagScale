# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Verify that camera layouts, joint order and commands survive policy preprocessing."""

import math
import os
import sys

import numpy as np
import pytest
import torch

from flagscale.models.configs.types import FeatureType, PipelineFeatureType, PolicyFeature
from flagscale.models.utils.constants import OBS_ENV_STATE, OBS_IMAGE, OBS_IMAGES, OBS_STATE
from flagscale.train.processor import (
    DataProcessorPipeline,
    IdentityProcessorStep,
    MapDeltaActionToRobotActionStep,
    MapTensorToDeltaActionDictStep,
    PolicyActionToRobotActionProcessorStep,
    RobotActionToPolicyActionProcessorStep,
    TransitionKey,
    VanillaObservationProcessorStep,
    create_transition,
)
from flagscale.train.processor.env_processor import LiberoProcessorStep


@pytest.mark.parametrize("multiple", [False, True])
def test_camera_schema_matches_tensor_layout(multiple, monkeypatch):
    # Some Hygon training imports leave a CuPy placeholder in sys.modules.
    # einops probes that module before PyTorch even for CPU image tensors.
    if os.getenv("FLAGSCALE_TEST_PLATFORM") == "hygon" and not hasattr(
        sys.modules.get("cupy"), "ndarray"
    ):
        monkeypatch.delitem(sys.modules, "cupy", raising=False)
    img = np.arange(6 * 8 * 3, dtype=np.uint8).reshape(6, 8, 3)
    pixels = {"front": img, "rear": 255 - img} if multiple else img
    obs = {
        "pixels": pixels,
        "agent_pos": np.array([1.0, 2.0]),
        "environment_state": np.array([3]),
        "task": "lift",
    }
    pipe = DataProcessorPipeline([VanillaObservationProcessorStep()])
    result = pipe.process_observation(obs)
    assert obs["pixels"] is pixels and result["task"] == "lift"
    torch.testing.assert_close(result[OBS_STATE], torch.tensor([[1.0, 2.0]]))
    torch.testing.assert_close(result[OBS_ENV_STATE], torch.tensor([[3.0]]))
    for key, frame in pixels.items() if multiple else [("", img)]:
        tensor = result[f"{OBS_IMAGES}.{key}" if key else OBS_IMAGE]
        assert tensor.is_contiguous() and tensor.shape == (1, 3, 6, 8)
        torch.testing.assert_close(
            tensor[0].permute(1, 2, 0), torch.from_numpy(frame).float() / 255
        )
    feat = PolicyFeature(FeatureType.VISUAL, (3, 6, 8))
    features = (
        {"observation.pixels.front": feat, "pixels.rear": feat} if multiple else {"pixels": feat}
    )
    transformed = pipe.transform_features({PipelineFeatureType.OBSERVATION: features})
    assert set(transformed[PipelineFeatureType.OBSERVATION]) == set(result) - {
        OBS_STATE,
        OBS_ENV_STATE,
        "task",
    }


@pytest.mark.parametrize("image", [np.zeros((3, 8, 8), dtype=np.uint8), np.ones((8, 8, 3))])
def test_rejects_ambiguous_camera_input(image):
    with pytest.raises(ValueError, match="Expected"):
        VanillaObservationProcessorStep().observation({"pixels": image})


def test_libero_packs_degenerate_and_half_turn_rotations():
    frame = torch.arange(24).view(2, 1, 3, 4)
    obs = {
        f"{OBS_IMAGES}.hand": frame,
        "observation.robot_state": {
            "eef": {"pos": torch.ones(2, 3), "quat": torch.tensor([[0, 0, 0, 1], [0, 1, 0, 0]])},
            "gripper": {"qpos": torch.tensor([[0.1, 0.2], [0.3, 0.4]])},
        },
    }
    result = DataProcessorPipeline([LiberoProcessorStep()]).process_observation(obs)
    torch.testing.assert_close(
        result[OBS_STATE],
        torch.tensor([[1, 1, 1, 0, 0, 0, 0.1, 0.2], [1, 1, 1, 0, math.pi, 0, 0.3, 0.4]]),
    )
    torch.testing.assert_close(result[f"{OBS_IMAGES}.hand"], frame.rot90(2, (-2, -1)))
    with pytest.raises(ValueError, match="shape"):
        LiberoProcessorStep()._quat2axisangle(torch.zeros(4))


@pytest.mark.parametrize("motion,enabled", [(0.0, False), (0.5, False), (-0.75, True)])
def test_command_threshold_is_applied_before_scaling(motion, enabled):
    pipe = DataProcessorPipeline(
        [
            MapTensorToDeltaActionDictStep(),
            MapDeltaActionToRobotActionStep(position_scale=3.0, noise_threshold=0.5),
        ]
    )
    result = pipe.process_action(torch.tensor([[motion, 0.0, 0.0, 1.0]]))
    assert result["enabled"] is enabled
    assert result["target_x"] == 3 * motion and result["gripper_vel"] == 1
    assert all(
        result[k] == 0 for k in ("target_y", "target_z", "target_wx", "target_wy", "target_wz")
    )
    schema = pipe.transform_features({PipelineFeatureType.ACTION: {}})[PipelineFeatureType.ACTION]
    assert schema["target_x"].shape == (1,)


def test_motor_names_preserve_order_through_hooks_and_slices():
    names = ["shoulder", "wrist"]
    pipe = DataProcessorPipeline(
        [
            RobotActionToPolicyActionProcessorStep(names),
            PolicyActionToRobotActionProcessorStep(names),
        ],
        to_transition=lambda data: create_transition(action=data),
        to_output=lambda x: x[TransitionKey.ACTION],
    )
    events = []

    def before(index, state):
        events.append((index, "start"))

    def after(index, state):
        events.append((index, "finish"))

    pipe.register_before_step_hook(before)
    pipe.register_after_step_hook(after)
    first = pipe[:1]
    command = {"wrist.pos": 2.0, "shoulder.pos": -1.0}
    assert pipe(command) == command
    assert events == [(0, "start"), (0, "finish"), (1, "start"), (1, "finish")]
    pipe.unregister_before_step_hook(before)
    pipe.unregister_after_step_hook(after)
    assert len(first) == 1 and first[0] is pipe[0]
    torch.testing.assert_close(first(command), torch.tensor([-1.0, 2.0]))
    assert len(events) == 6
    steps = list(pipe.step_through(command))
    assert len(steps) == 3 and steps[-1][TransitionKey.ACTION] == command
    with pytest.raises(ValueError, match="not found"):
        pipe.unregister_before_step_hook(before)
    for step, bad in zip(pipe.steps, [{}, torch.zeros(3)], strict=True):
        with pytest.raises(ValueError, match="elements"):
            step.action(bad)


def test_identity_retains_transition_metadata():
    pipe = DataProcessorPipeline([IdentityProcessorStep()])
    assert pipe.process_reward(0.75) == 0.75
    assert pipe.process_done(False) is False
    assert pipe.process_truncated(True) is True
    assert pipe.process_info({"episode": 2}) == {"episode": 2}
    assert pipe.process_complementary_data({"task": "move"}) == {"task": "move"}
    with pytest.raises(TypeError, match="ProcessorStep"):
        DataProcessorPipeline([object()])
