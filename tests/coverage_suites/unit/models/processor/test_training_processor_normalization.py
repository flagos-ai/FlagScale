# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""State and action calibration for local robot policy checkpoints."""

import json

import numpy as np
import pytest
import torch
from safetensors.torch import load_file

from flagscale.models.configs.types import FeatureType, NormalizationMode, PolicyFeature
from flagscale.train.processor import (
    DataProcessorPipeline,
    DeviceProcessorStep,
    NormalizerProcessorStep,
    RenameObservationsProcessorStep,
    UnnormalizerProcessorStep,
    create_transition,
    hotswap_stats,
)
from flagscale.train.processor.pipeline import get_device_override
from flagscale.train.processor.rename_processor import rename_stats


@pytest.fixture
def calibration():
    return dict(
        features={
            "observation.state": PolicyFeature(FeatureType.STATE, (2,)),
            "observation.target": PolicyFeature(FeatureType.STATE, (2,)),
            "action": PolicyFeature(FeatureType.ACTION, (2,)),
        },
        norm_map={
            FeatureType.STATE: NormalizationMode.MEAN_STD,
            FeatureType.ACTION: NormalizationMode.MIN_MAX,
        },
        stats={
            "observation.state": {"mean": np.array([10, 6]), "std": [2, 4]},
            "observation.target": {"mean": [5, 5], "std": [1, 1]},
            "action": {"min": [-2, 0], "max": [2, 8]},
        },
        normalize_observation_keys={"observation.state"},
    )


def test_policy_checkpoint_keeps_stats_separate_from_config(tmp_path, calibration):
    pipeline = DataProcessorPipeline(
        [
            RenameObservationsProcessorStep({"observation.joint": "observation.state"}),
            NormalizerProcessorStep(**calibration),
            DeviceProcessorStep(device="cpu", float_dtype="float32"),
        ],
        name="Arm Policy-v1",
    )
    directory = tmp_path / "pretrained_model"
    pipeline.save_pretrained(directory, config_filename="policy.json")
    config_path = directory / "policy.json"
    config = json.loads(config_path.read_text())
    rename, norm, device = config["steps"]
    assert "state_file" not in rename and "state_file" not in device
    assert "stats" not in norm["config"]
    assert norm["config"]["normalize_observation_keys"] == ["observation.state"]
    assert norm["state_file"] == "arm_policy_v1_step_1_normalizer_processor.safetensors"
    state = load_file(directory / norm["state_file"])
    torch.testing.assert_close(state["observation.state.mean"], torch.tensor([10.0, 6.0]))
    torch.testing.assert_close(state["action.max"], torch.tensor([2.0, 8.0]))

    batch = {
        "observation.joint": torch.tensor([12.0, 2.0]),
        "observation.target": torch.tensor([8.0, 9.0]),
        "action": torch.tensor([1.0, 2.0]),
    }
    restored = DataProcessorPipeline.from_pretrained(tmp_path, "policy.json", local_files_only=True)
    result = restored(batch)
    assert restored.name == "Arm Policy-v1" and len(restored) == 3
    assert "observation.joint" not in result and "observation.state" not in batch
    torch.testing.assert_close(result["observation.state"], torch.tensor([1.0, -1.0]))
    torch.testing.assert_close(result["action"], torch.tensor([0.5, -0.5]))
    torch.testing.assert_close(result["observation.target"], batch["observation.target"])
    np.testing.assert_array_equal(restored[1].stats["observation.state"]["std"], [2, 4])

    # A deployment calibration takes precedence over serialized training statistics.
    overrides = get_device_override("cpu")
    overrides["device_processor"]["float_dtype"] = "double"
    overrides["normalizer_processor"] = {"stats": {"action": {"min": [0, 0], "max": [2, 2]}}}
    deployed = DataProcessorPipeline.from_pretrained(
        config_path, "policy.json", overrides=overrides
    )
    torch.testing.assert_close(
        deployed(batch)["action"], torch.tensor([0.0, 1.0], dtype=torch.float64)
    )
    torch.testing.assert_close(restored(batch)["action"], result["action"])


@pytest.mark.parametrize(
    "mode,low,high",
    [
        (NormalizationMode.MIN_MAX, "min", "max"),
        (NormalizationMode.QUANTILES, "q01", "q99"),
        (NormalizationMode.QUANTILE10, "q10", "q90"),
    ],
)
def test_quantile_and_range_scaling_preserve_outliers_and_constant_channels(
    calibration, mode, low, high
):
    calibration["norm_map"][FeatureType.ACTION] = mode
    calibration["stats"]["action"] = {low: [-2, 3], high: [6, 3]}
    normalizer = NormalizerProcessorStep(**calibration)
    inverse = UnnormalizerProcessorStep(**calibration)
    action = torch.tensor([[-2, 3], [2, 3], [6, 3], [10, 3]], dtype=torch.float64)
    original = create_transition(action=action)
    scaled = normalizer(original)
    torch.testing.assert_close(
        scaled["action"], action.new_tensor([[-1, -1], [0, -1], [1, -1], [2, -1]])
    )
    torch.testing.assert_close(inverse(scaled)["action"], action)
    assert normalizer.state_dict()[f"action.{low}"].dtype == torch.float64
    assert original["action"] is action


def test_recalibration_isolated_from_original_model_and_source_statistics(calibration):
    source = {"observation.encoder": {"mean": [0, 0], "std": [4, 2]}}
    stats = rename_stats(source, {"observation.encoder": "observation.state"})
    source["observation.encoder"]["mean"][0] = 100
    preprocessor = DataProcessorPipeline([NormalizerProcessorStep(**calibration)])
    updated = hotswap_stats(preprocessor, stats)
    raw = {"observation.state": torch.tensor([[12.0, 2.0]])}
    normalized = updated.process_observation(raw)
    torch.testing.assert_close(normalized["observation.state"], torch.tensor([[3.0, 1.0]]))
    torch.testing.assert_close(
        preprocessor.process_observation(raw)["observation.state"], torch.tensor([[1.0, -1.0]])
    )
    postprocessor = hotswap_stats(
        DataProcessorPipeline([UnnormalizerProcessorStep(**calibration)]), stats
    )
    torch.testing.assert_close(postprocessor.process_observation(normalized), raw)
    # No action stats in the replacement dataset.
    action = torch.tensor([4.0, 2.0])
    torch.testing.assert_close(updated.process_action(action), action)


@pytest.mark.parametrize(
    "mode,missing",
    [
        (NormalizationMode.MIN_MAX, "min and max"),
        (NormalizationMode.QUANTILES, "q01 and q99"),
        (NormalizationMode.QUANTILE10, "q10 and q90"),
        (NormalizationMode.MEAN_STD, "mean and std"),
    ],
)
def test_incomplete_calibration_reports_required_statistics(calibration, mode, missing):
    calibration["norm_map"][FeatureType.ACTION] = mode
    calibration["stats"]["action"] = {"count": np.array(40)}
    normalizer = NormalizerProcessorStep(**calibration)
    with pytest.raises(ValueError, match=missing):
        normalizer(create_transition(action=torch.ones(2)))


@pytest.mark.parametrize("step", [NormalizerProcessorStep, UnnormalizerProcessorStep])
def test_normalization_requires_a_policy_tensor(calibration, step):
    with pytest.raises(ValueError, match="PolicyAction"):
        step(**calibration)(create_transition(action={"gripper.pos": 0.5}))
