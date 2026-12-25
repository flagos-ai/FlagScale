# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Exercise offline LeRobot storage with small, locally generated recordings."""

import numpy as np
import pytest
import torch


@pytest.fixture
def recordings(tmp_path):
    from datasets.features import features

    if not hasattr(features, "register_feature"):
        pytest.skip("LeRobot storage requires datasets with register_feature")
    pytest.importorskip("av")
    from flagscale.train.datasets.lerobot_dataset import LeRobotDataset

    def record(name, start=0, images=False):
        root = tmp_path / name
        schema = {"action": {"dtype": "float32", "shape": (2,), "names": ["x", "y"]}}
        if images:
            schema["observation.images.front"] = {
                "dtype": "image",
                "shape": (8, 12, 3),
                "names": ["height", "width", "channels"],
            }
        ds = LeRobotDataset.create(
            name,
            10,
            schema,
            root=root,
            use_videos=False,
            robot_type="test_arm",
            image_writer_threads=1 if images else 0,
        )
        try:
            for task in ["lift", "place"]:
                for i in range(3):
                    frame = {
                        "task": task,
                        "action": torch.tensor([start + i, start - i], dtype=torch.float32),
                    }
                    if images:
                        frame["observation.images.front"] = np.full(
                            (8, 12, 3), i * 5, dtype=np.uint8
                        )
                    ds.add_frame(frame)
                ds.save_episode()
                start += 10
            assert ds.meta.total_tasks == 2 and ds.meta.total_frames == 6
        finally:
            ds.stop_image_writer()
            ds.finalize()
        return LeRobotDataset(root=root, delta_timestamps={"action": [-0.1, 0, 0.1]})

    return record


@pytest.mark.parametrize("images", [False, True])
def test_parquet_roundtrip_clamps_queries_at_episode_boundary(recordings, images):
    ds = recordings("camera", images=images)
    assert len(ds) == 6 and ds.num_episodes == 2 and ds.fps == 10
    assert ds.meta.robot_type == "test_arm"
    last, first = ds[2], ds[3]
    assert (last["task"], first["task"]) == ("lift", "place")
    assert last["action_is_pad"].tolist() == [False, False, True]
    assert first["action_is_pad"].tolist() == [True, False, False]
    torch.testing.assert_close(
        first["action"], torch.tensor([[10.0, 10.0], [10.0, 10.0], [11.0, 9.0]])
    )
    if images:
        torch.testing.assert_close(
            last["observation.images.front"], torch.full((3, 8, 12), 10 / 255)
        )
    assert ds.meta.get_task_index("absent") is None
    assert str(ds.meta.get_data_file_path(1)) in ds.get_episodes_file_paths()


def test_deterministic_mixture_and_merged_metadata(recordings, tmp_path):
    from flagscale.train.datasets.aggregate import aggregate_datasets
    from flagscale.train.datasets.lerobot_dataset import LeRobotDataset
    from flagscale.train.datasets.lerobot_mixture_dataset import LeRobotMixtureDataset

    a, b = recordings("left"), recordings("right", 20)
    # The mixture API expects tensor statistics, while metadata loads NumPy arrays.
    for source in (a, b):
        source.meta.stats = {
            key: {stat: torch.as_tensor(value, dtype=torch.float32) for stat, value in row.items()}
            for key, row in source.meta.stats.items()
        }
    mixture = LeRobotMixtureDataset([(a, 1.0), (b, 1.0)])
    torch.testing.assert_close(mixture.merged_stats["action"]["mean"], torch.tensor([16.0, 14.0]))
    assert mixture.num_episodes == 4 and mixture.num_frames == 12

    def draws(epoch):
        mixture.set_epoch(epoch)
        return [mixture.sample_step(i) for i in range(20)]

    assert draws(0) != draws(1) and draws(2) == draws(2)
    assert "action" in mixture[0]
    with pytest.raises(ValueError, match="No valid datasets"):
        LeRobotMixtureDataset([])
    aggregate_datasets([str(a.root), str(b.root)], "all", aggr_root=tmp_path / "all")
    result = LeRobotDataset(root=tmp_path / "all")
    assert len(result) == 12 and result.meta.total_tasks == 2
    assert result[6]["episode_index"].item() == 2 and result[6]["task"] == "lift"
    assert result[6]["action"].tolist() == [20, 20]
    np.testing.assert_allclose(result.meta.stats["action"]["mean"], [16, 14])


def test_replay_buffer_persists_and_respects_episode_weights(recordings, tmp_path):
    from flagscale.train.datasets.online_buffer import OnlineBuffer, compute_sampler_weights

    offline = recordings("offline")
    spec = {"action": {"shape": (2,), "dtype": np.dtype("float32")}}

    def open_buffer():
        return OnlineBuffer(
            tmp_path / "buffer", spec, 7, fps=10, delta_timestamps={"action": [-0.1, 0, 0.1]}
        )

    buffer = open_buffer()
    with pytest.raises(ValueError, match="Missing data"):
        buffer.add_data({})
    for offset in [0, 10]:
        indices = np.arange(3)
        buffer.add_data(
            dict(
                index=indices.copy(),
                episode_index=np.zeros(3, dtype=np.int64),
                frame_index=indices,
                timestamp=indices / 10,
                action=offset + np.arange(6).reshape(3, 2),
            )
        )
    loaded = open_buffer()
    assert loaded.num_frames == 6 and loaded.num_episodes == 2
    assert loaded[3]["action_is_pad"].tolist() == [True, False, False]
    assert loaded[3]["action"].tolist() == [[10, 11], [10, 11], [12, 13]]
    weights = compute_sampler_weights(
        offline,
        offline_drop_n_last_frames=1,
        online_dataset=loaded,
        online_sampling_ratio=0.25,
        online_drop_n_last_frames=1,
    )
    torch.testing.assert_close(
        weights, torch.tensor([0.1875, 0.1875, 0] * 2 + [0.0625, 0.0625, 0] * 2)
    )
    with pytest.raises(ValueError, match="together"):
        compute_sampler_weights(offline, online_sampling_ratio=0.5)
