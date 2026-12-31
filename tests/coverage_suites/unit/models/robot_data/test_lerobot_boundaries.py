# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Exercise episode indexing and metadata transforms without remote data or training."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch


@pytest.fixture
def robot(tmp_path):
    from flagscale.train.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset.create(
        "arm",
        10,
        {"action": {"dtype": "float32", "shape": (2,), "names": ["x", "y"]}},
        root=tmp_path / "arm",
        robot_type="tabletop",
        use_videos=False,
    )
    try:
        yield ds
    finally:
        ds.finalize()


def test_action_buffer_rejects_invalid_samples_without_advancing(robot):
    robot.episode_buffer = None
    for i in range(3):
        robot.add_frame({"action": torch.tensor([float(i), -float(i)]), "task": "lift"})
    for bad in (
        {"action": np.zeros(2, dtype=np.float32)},
        {"action": torch.zeros(3), "task": "lift"},
        {"action": torch.ones(2, dtype=torch.int64), "task": "lift"},
    ):
        with pytest.raises(ValueError):
            robot.add_frame(bad)
    buf = robot.episode_buffer
    assert buf["size"] == 3 and buf["task"] == ["lift"] * 3
    assert buf["timestamp"] == pytest.approx([0, 0.1, 0.2])
    assert buf["frame_index"] == [0, 1, 2]
    np.testing.assert_equal(buf["action"][2], [2.0, -2.0])
    robot.clear_episode_buffer()
    assert robot.episode_buffer["size"] == 0
    assert robot.create_episode_buffer(9)["episode_index"] == 9


@pytest.mark.parametrize(
    "idx, expected, pad",
    [
        (5, [5, 5, 5, 6, 7], [True, True, False, False, False]),
        (7, [5, 6, 7, 7, 7], [False, False, False, True, True]),
        (6, [5, 5, 6, 7, 7], [True, False, False, False, True]),
    ],
)
def test_temporal_context_cannot_bleed_across_episode_boundaries(robot, idx, expected, pad):
    robot.meta.episodes = [{}, {"dataset_from_index": 5, "dataset_to_index": 8}]
    robot.delta_indices = {"action": [-2, -1, 0, 1, 2]}
    query, masks = robot._get_query_indices(idx, 1)
    assert query == {"action": expected}
    torch.testing.assert_close(masks["action_is_pad"], torch.tensor(pad))


def test_chunk_limits_and_unique_task_ids(robot):
    from flagscale.train.datasets.utils import load_info, load_tasks

    meta = robot.meta
    settings = dict(chunks_size=3, data_files_size_in_mb=20, video_files_size_in_mb=42)
    meta.update_chunk_settings(**settings)
    for key in settings:
        with pytest.raises(ValueError, match="positive"):
            meta.update_chunk_settings(**{key: 0})
    assert meta.get_chunk_settings() == settings
    info = load_info(robot.root)
    assert all(info[k] == v for k, v in settings.items())
    for tasks in (["reach", "lift"], ["lift", "place"], ["reach"]):
        meta.save_episode_tasks(tasks)
    with pytest.raises(ValueError, match="unique"):
        meta.save_episode_tasks(["new", "new"])
    assert meta.get_task_index("new") is None
    assert meta.get_task_index("place") == 2
    assert load_tasks(robot.root)["task_index"].to_dict() == {"reach": 0, "lift": 1, "place": 2}


def test_shared_data_shards_and_sparse_video_cache(robot):
    from datasets import Dataset

    meta = robot.meta
    meta.info.update(
        total_episodes=3, video_path="videos/{video_key}/{chunk_index}/{file_index}.mp4"
    )
    meta.info["features"]["eye"] = {
        "dtype": "video",
        "shape": (8, 12, 3),
        "names": ["height", "width", "channels"],
    }
    meta.episodes = [
        {
            "data/chunk_index": 2,
            "data/file_index": 1,
            "videos/eye/chunk_index": 0,
            "videos/eye/file_index": i,
        }
        for i in range(3)
    ]
    assert not robot._check_cached_episodes_sufficient()
    robot.hf_dataset = Dataset.from_dict({"episode_index": [0, 2]})
    assert not robot._check_cached_episodes_sufficient()
    robot.episodes = [0, 2]
    assert not robot._check_cached_episodes_sufficient()
    for i in robot.episodes:
        video = robot.root / meta.get_video_file_path(i, "eye")
        video.parent.mkdir(parents=True, exist_ok=True)
        video.touch()
    assert robot._check_cached_episodes_sufficient()
    assert set(robot.get_episodes_file_paths()) == {
        str(meta.get_data_file_path(0)),
        "videos/eye/0/0.mp4",
        "videos/eye/0/2.mp4",
    }
    assert robot._get_query_timestamps(0.2) == {"eye": [0.2]}
    with pytest.raises(IndexError):
        meta.get_data_file_path(3)
    with pytest.raises(IndexError):
        meta.get_video_file_path(3, "eye")


@pytest.mark.parametrize(
    "field,other", [("fps", 15), ("features", {}), ("robot_type", "different")]
)
def test_metadata_validation_before_concatenation(robot, field, other):
    from flagscale.train.datasets.aggregate import validate_all_metadata

    meta = robot.meta
    fields = dict(fps=10, features=meta.features, robot_type="tabletop")
    assert validate_all_metadata([meta, SimpleNamespace(**fields)]) == (
        10,
        "tabletop",
        meta.features,
    )
    fields[field] = other
    with pytest.raises(ValueError, match=field):
        validate_all_metadata([meta, SimpleNamespace(**fields)])


def test_task_indices_follow_labels_after_merging(robot):
    from flagscale.train.datasets.aggregate import update_data_df

    robot.meta.save_episode_tasks(["lift", "place", "reach"])
    robot.meta.info.update(total_episodes=3, total_frames=19)
    src = SimpleNamespace(tasks=pd.DataFrame(index=["reach", "lift"]))
    data = pd.DataFrame(dict(task_index=[0, 1, 0], index=[0, 1, 2], episode_index=[0, 0, 1]))
    result = update_data_df(data, src, robot.meta)
    assert result.to_dict("list") == dict(
        task_index=[2, 0, 2], index=[19, 20, 21], episode_index=[3, 3, 4]
    )


@pytest.mark.parametrize("mode", ["legacy", "offsets", "mapping"])
def test_video_timestamp_offsets_and_destinations(mode):
    from flagscale.train.datasets.aggregate import update_meta_data

    video = dict(chunk=8, file=9, latest_duration=3.0)
    if mode != "legacy":
        video["src_to_offset"] = {(0, 0): 3.0, (0, 1): 6.0}
    if mode == "mapping":
        video["src_to_dst"] = {(0, 0): (1, 2), (0, 1): (3, 4)}
    src = {
        f"{prefix}/{key}_index": [0, 1] if key == "file" else [0, 0]
        for prefix in ("videos/eye", "meta/episodes", "data")
        for key in ("chunk", "file")
    }
    src.update(
        {
            "videos/eye/from_timestamp": [0.0, 0.25],
            "videos/eye/to_timestamp": [0.5, 0.75],
            "episode_index": [0, 1],
            "dataset_from_index": [0, 5],
            "dataset_to_index": [5, 10],
        }
    )
    result = update_meta_data(
        pd.DataFrame(src),
        SimpleNamespace(info=dict(total_frames=8, total_episodes=2)),
        dict(chunk=1, file=2),
        dict(chunk=3, file=4),
        {"eye": video},
    )
    assert set(result) == set(src)
    assert result["episode_index"].tolist() == [2, 3]
    assert result["data/file_index"].tolist() == [4, 5]
    assert result["dataset_to_index"].tolist() == [13, 18]
    assert result["videos/eye/file_index"].tolist() == ([2, 4] if mode == "mapping" else [9, 9])
    assert result["videos/eye/from_timestamp"].tolist() == [3.0, 3.25 if mode == "legacy" else 6.25]
    assert (result["videos/eye/to_timestamp"] - result["videos/eye/from_timestamp"]).tolist() == [
        0.5,
        0.5,
    ]


def test_reopen_local_episodes_preserves_actions_tasks_and_boundaries(robot):
    from flagscale.train.datasets.lerobot_dataset import LeRobotDataset

    for label, values in (("lift", [1, 2]), ("place", [5, 6, 7])):
        for value in values:
            robot.add_frame(
                {"action": torch.tensor([value, -value], dtype=torch.float32), "task": label}
            )
        robot.save_episode()
    robot.finalize()
    reopened = LeRobotDataset(root=robot.root, download_videos=False)
    assert len(reopened) == 5
    assert reopened.meta.total_episodes == 2
    assert reopened.meta.total_tasks == 2
    for index, label, value, local_frame in [
        (1, "lift", 2, 1),
        (2, "place", 5, 0),
        (4, "place", 7, 2),
    ]:
        row = reopened[index]
        assert row["task"] == label
        assert row["frame_index"].item() == local_frame
        torch.testing.assert_close(
            row["action"], torch.tensor([value, -value], dtype=torch.float32)
        )
