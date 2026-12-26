# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Replay, sampler weighting and mixture statistics on deterministic tiny datasets."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from flagscale.train.datasets.lerobot_mixture_dataset import LeRobotMixtureDataset
from flagscale.train.datasets.online_buffer import OnlineBuffer, compute_sampler_weights


def rollout(n):
    return dict(
        index=np.arange(n),
        frame_index=np.arange(n),
        episode_index=np.zeros(n, dtype=np.int64),
        timestamp=np.arange(n) / 10,
        action=np.arange(n, dtype=np.float32)[:, None],
    )


@pytest.fixture
def buffer(tmp_path):
    return OnlineBuffer(
        tmp_path, {"action": {"shape": (1,), "dtype": np.dtype("float32")}}, 5, fps=10
    )


@pytest.mark.parametrize("key", ["_mask", "index", "episode_index", "timestamp"])
def test_reserved_fields_are_not_overwritten(key, tmp_path):
    with pytest.raises(ValueError, match="data_spec"):
        OnlineBuffer(tmp_path, {key: {}}, 5)


def test_ring_wrap_keeps_most_recent_five_and_renumbers_episodes(buffer):
    with pytest.raises(ValueError, match="Missing data keys"):
        buffer.add_data({})
    bad = rollout(2)
    bad["action"] = bad["action"][:1]
    with pytest.raises(ValueError, match="same length"):
        buffer.add_data(bad)
    assert len(buffer) == 0
    buffer.add_data(rollout(3))
    buffer.add_data(rollout(4))
    assert len(buffer) == 5 and buffer.num_episodes == 2
    assert sorted(buffer.get_data_by_key("index").tolist()) == [2, 3, 4, 5, 6]
    assert buffer[0]["episode_index"].item() == 1
    assert buffer[0]["action"].item() == 2
    for bad_index in (5, -6):
        with pytest.raises(IndexError):
            buffer[bad_index]


def test_temporal_samples_use_episode_local_nearest_frames(buffer):
    buffer.add_data(rollout(3))
    buffer.add_data(rollout(2))
    buffer.set_delta_timestamps({"action": [-0.1, 0.0, 0.1]})
    assert buffer[3]["action"].flatten().tolist() == [0.0, 0.0, 1.0]
    assert buffer[3]["action_is_pad"].tolist() == [True, False, False]
    assert buffer[2]["action"].flatten().tolist() == [1.0, 2.0, 2.0]
    assert buffer[2]["action_is_pad"].tolist() == [False, False, True]


class Offline:
    def __init__(self, name, n, mean):
        self.root = Path(name)
        self.num_frames = n
        self.num_episodes = 1
        self.meta = SimpleNamespace(
            camera_keys=["eye"],
            episodes={"dataset_from_index": [0], "dataset_to_index": [n]},
            stats={
                "action": {
                    k: torch.tensor([v], dtype=torch.float32)
                    for k, v in dict(mean=mean, std=1.0, min=mean - 1, max=mean + 1).items()
                }
            },
        )

    def __len__(self):
        return self.num_frames

    def __getitem__(self, idx):
        assert 0 <= idx < len(self)
        return {"index": idx}


def test_sampler_respects_ratio_and_per_episode_tail_mask(buffer):
    offline = Offline("offline", 4, 0.0)
    with pytest.raises(ValueError, match="At least one"):
        compute_sampler_weights([])
    with pytest.raises(ValueError, match="together"):
        compute_sampler_weights(offline, online_dataset=buffer)
    buffer.add_data(rollout(2))
    buffer.add_data(rollout(3))
    weights = compute_sampler_weights(offline, 1, buffer, 0.6, 1)
    torch.testing.assert_close(
        weights, torch.tensor([0.4 / 3] * 3 + [0.0, 0.2, 0.0, 0.2, 0.2, 0.0])
    )


def test_mixture_balances_by_length_and_accounts_for_between_dataset_variance():
    a, b = Offline("short", 2, 0.0), Offline("long", 6, 4.0)
    with pytest.raises(ValueError, match="No valid"):
        LeRobotMixtureDataset([([], 1.0)])
    ds = LeRobotMixtureDataset([(a, 1.0), (b, 1.0), ([], 1.0)])
    assert len(ds) == ds.num_frames == 8 and ds.num_episodes == 2
    assert ds.meta is a.meta
    stats = ds.merged_stats["action"]
    assert {k: v.item() for k, v in stats.items()} == pytest.approx(
        dict(mean=3.0, std=2.0, min=-1.0, max=5.0)
    )
    initial = [ds[i] for i in range(16)]
    assert all(item["_image_feature_keys"] == ["eye"] for item in initial)
    ds.set_epoch(1)
    assert [ds[i] for i in range(16)] != initial
    ds.set_epoch(0)
    assert [ds[i] for i in range(16)] == initial


def test_evaluation_sampling_is_invariant_to_epoch():
    ds = LeRobotMixtureDataset(
        [(Offline("a", 2, 0.0), 0.5), (Offline("b", 4, 3.0), 0.5)],
        mode="eval",
        balance_dataset_weights=False,
    )
    sample = ds[3]
    ds.set_epoch(55)
    assert ds[3] == sample
    assert ds.merged_stats["action"]["mean"].item() == 1.5
