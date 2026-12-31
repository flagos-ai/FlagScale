# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Exercise offline policy training data before it enters a model."""

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from flagscale.train.datasets import compute_stats as stats, utils as data


@pytest.fixture
def episode_images(tmp_path):
    frames = []
    rgb = np.array([[0, 50, 250], [200, 150, 0]], dtype=np.uint8)
    for i, color in enumerate(rgb):
        image = tmp_path / f"{i}.png"
        Image.fromarray(np.broadcast_to(color, (4, 6, 3))).save(image)
        frames.append(str(image))
    return frames, rgb.astype(float) / 255


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="RunningQuantileStats squares uint8 pixels before promotion, overflowing above 15",
)
def test_episode_image_std_preserves_high_intensity_variation(episode_images):
    frames, rgb = episode_images
    result = stats.compute_episode_stats({"front": frames}, {"front": {"dtype": "image"}})
    np.testing.assert_allclose(result["front"]["std"], rgb.std(axis=0)[:, None, None], atol=1e-6)


def test_merge_episodes_matches_population_not_average_of_per_episode_deviations(
    tmp_path, episode_images
):
    frames, rgb = episode_images
    states = np.array([[0.0, 1.0], [1.0, 2.0], [20.0, 5.0], [30.0, 7.0], [40.0, 9.0]])
    a = stats.compute_episode_stats(
        {"observation.images.front": frames, "state": states[:2], "task": ["left", "right"]},
        {
            "observation.images.front": {"dtype": "image"},
            "state": {"dtype": "float32"},
            "task": {"dtype": "string"},
        },
    )
    assert "task" not in a
    image = a["observation.images.front"]
    assert image["count"].tolist() == [2]
    for key in ("min", "max", "mean"):
        expected = getattr(rgb, key)(axis=0)
        np.testing.assert_allclose(image[key], expected[:, None, None], atol=1e-6)
    b = {"state": stats.get_feature_stats(states[2:], axis=0, keepdims=False)}
    full = stats.aggregate_stats([a, b])
    assert full["state"]["count"].tolist() == [5]
    for key in ("min", "max", "mean", "std"):
        np.testing.assert_allclose(full["state"][key], getattr(states, key)(axis=0))
    assert data.load_stats(tmp_path) is None
    data.write_stats(full, tmp_path)
    recovered = data.load_stats(tmp_path)
    for feature, values in full.items():
        for key, value in values.items():
            np.testing.assert_allclose(recovered[feature][key], value)


def test_adaptive_histograms_extend_in_both_directions():
    stream = stats.RunningQuantileStats(num_quantile_bins=500)
    with pytest.raises(ValueError, match="less than 2"):
        stream.get_statistics()
    x = np.linspace(-30, 30, 601)
    values = np.column_stack([x, x * 2 + 7])
    for part in (values[200:400], values[:200], values[400:]):
        stream.update(part)
    result = stream.get_statistics()
    for name in ("mean", "std", "min", "max"):
        np.testing.assert_allclose(result[name], getattr(values, name)(axis=0), atol=1e-9)
    for key, q in [("q10", 0.1), ("q50", 0.5), ("q90", 0.9)]:
        np.testing.assert_allclose(result[key], np.quantile(values, q, axis=0), atol=0.8)


@pytest.mark.parametrize("axis,keep", [(0, False), ((1,), True), (None, False)])
def test_training_statistics_reduce_requested_axes(axis, keep):
    x = np.arange(12, dtype=float).reshape(4, 3)
    values = stats.get_feature_stats(x, axis=axis, keepdims=keep)
    for key in ("mean", "min", "max", "std"):
        expected = getattr(x, key)(axis=axis, keepdims=keep)
        np.testing.assert_allclose(values[key], np.atleast_1d(expected))


def test_single_frame_and_invalid_stat_shapes():
    value = stats.get_feature_stats(np.array([[2.0, 4.0]]), axis=0, keepdims=False)
    np.testing.assert_array_equal(value["q50"], [2.0, 4.0])
    np.testing.assert_array_equal(value["std"], [0.0, 0.0])
    for key, broken in [("count", np.ones(2)), ("mean", 2.0), ("max", np.array(2.0))]:
        with pytest.raises(ValueError):
            stats.aggregate_stats([{"state": dict(value, **{key: broken})}])
    with pytest.raises(ValueError, match="3,1,1"):
        stats.aggregate_stats([{"observation.images.wrist": value}])


@pytest.mark.parametrize("video", [False, True])
def test_sensor_schema_roundtrip_preserves_joint_order_and_camera_axes(tmp_path, video):
    obs = data.hw_to_dataset_features(
        {"wrist": float, "elbow": float, "front": (5, 7, 3)}, "observation", video
    )
    act = data.hw_to_dataset_features({"gripper": float}, "action")
    features = obs | act
    frame = data.build_dataset_frame(
        features,
        {"elbow": 2.0, "wrist": -3.0, "front": np.zeros((5, 7, 3), dtype=np.uint8)},
        "observation",
    )
    frame.update(data.build_dataset_frame(features, {"gripper": 1.0}, "action"), task="lift")
    data.validate_frame(frame, features)
    assert frame["observation.state"].tolist() == [-3, 2]
    model = data.dataset_to_policy_features(features)
    assert model["observation.images.front"].shape == (3, 5, 7)
    assert model["action"].shape == (1,)
    info = data.create_empty_dataset_info("v3.0", 20, features, video)
    data.write_info(info, tmp_path)
    loaded = data.load_info(tmp_path)
    assert loaded["features"] == features
    assert (loaded["video_path"] is not None) == video
    for bad in [
        {"action": np.ones(2, dtype=np.float32)},
        {"observation.state": np.ones(2, dtype=np.int32)},
        {"observation.images.front": np.ones((7, 7, 3))},
        {"unknown": 1},
    ]:
        with pytest.raises(ValueError, match=next(iter(bad))):
            data.validate_frame(frame | bad, features)
    del frame["task"]
    with pytest.raises(ValueError, match="task"):
        data.validate_frame(frame, features)


def test_compatible_sensor_merge_deduplicates_and_preserves_order():
    a = data.hw_to_dataset_features({"z": float, "a": float}, "action")
    b = data.hw_to_dataset_features({"a": float, "b": float}, "action")
    merged = data.combine_feature_dicts(a, b)
    assert merged["action"]["names"] == ["z", "a", "b"]
    assert merged["action"]["shape"] == (3,)
    b["action"]["dtype"] = "int64"
    with pytest.raises(ValueError, match="dtype mismatch"):
        data.combine_feature_dicts(a, b)


def test_timestamps_align_with_nearest_real_frame():
    times = {"state": [-0.10, -0.05, 0.0, 0.050001], "action": [0.15]}
    assert data.check_delta_timestamps(times, 20, tolerance_s=1e-4)
    assert data.get_delta_indices(times, 20) == {"state": [-2, -1, 0, 1], "action": [3]}
    times["action"].append(0.123)
    assert not data.check_delta_timestamps(times, 20, 1e-4, raise_value_error=False)
    with pytest.raises(ValueError, match="action"):
        data.check_delta_timestamps(times, 20, 1e-4)


def test_task_table_survives_parquet_and_file_rotation(tmp_path):
    tasks = pd.DataFrame({"task_index": [0, 1]}, index=["pick", "place"])
    data.write_tasks(tasks, tmp_path)
    pd.testing.assert_frame_equal(data.load_tasks(tmp_path), tasks)
    path = tmp_path / data.DEFAULT_TASKS_PATH
    assert data.get_parquet_num_frames(path) == 2
    assert data.get_parquet_file_size_in_mb(path) > 0
    assert data.update_chunk_file_indices(2, 0, 2) == (2, 1)
    assert data.update_chunk_file_indices(2, 1, 2) == (3, 0)


def test_stream_peek_does_not_consume_samples_at_end_of_shard():
    stream = data.Backtrackable(iter(range(5)), history=3, lookahead=2)
    assert stream.peek_ahead(2) == 1
    assert [next(stream) for _ in range(4)] == [0, 1, 2, 3]
    assert stream.peek_back(2) == 1
    with pytest.raises(data.LookBackError):
        stream.peek_back(3)
    assert not stream.can_peek_ahead(2)
    assert stream.peek_ahead() == 4
    assert list(stream) == [4]
    with pytest.raises(data.LookAheadError):
        stream.peek_ahead()
