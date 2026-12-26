# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Physical token limits and the sample index actually persisted by Swift."""

from types import SimpleNamespace

import pytest

from megatron.data.swift.dataset.packing import PackingDataset, calculate_matched_group

from flagscale.train.datasets.sampler import EpisodeAwareSampler


def test_episode_filter_trims_both_ends_before_shuffle():
    options = dict(
        dataset_from_indices=[0, 4, 8],
        dataset_to_indices=[4, 8, 13],
        episode_indices_to_use=[0, 2],
        drop_n_first_frames=1,
        drop_n_last_frames=1,
    )
    expected = [1, 2, 9, 10, 11]
    sampler = EpisodeAwareSampler(**options)
    assert len(sampler) == len(expected) and list(sampler) == expected
    assert sorted(EpisodeAwareSampler(**options, shuffle=True)) == expected


def test_sequential_stream_carries_only_the_unfinished_pack():
    data = list(enumerate([3, 5, 2, 1, 5, 7, 3]))
    rest = []
    packed = []
    for start in range(0, len(data), 2):
        rows, rest = calculate_matched_group(rest + data[start : start + 2], 8, False, "sequential")
        packed.extend(rows)
    assert packed == [data[:2], data[2:5], data[5:6]] and rest == data[6:]


def test_spawn_packing_cache_survives_restart_and_rejects_stale_keys(tmp_path, monkeypatch):
    from datasets import Dataset

    # Each rank exercises independent local caches. No process group is needed.
    for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE"):
        monkeypatch.delenv(key, raising=False)
    cache = tmp_path / "index.pkl"

    def build(lengths, key="v1"):
        ds = Dataset.from_dict({"id": list(range(len(lengths))), "lengths": lengths})
        return PackingDataset(
            SimpleNamespace(max_length=8),
            ds,
            packing_strategy="sequential",
            packing_alignment=4,
            packing_cache_file=str(cache),
            packing_cache_key=key,
            multiprocessing_context="spawn",
        )

    lengths = [1, 3, 5, 2]
    first = build(lengths)
    assert first.packed_length == [8, 8, 4] and len(first) == 3
    assert [row["id"] for row in first[0]] == [0, 1]
    stamp = cache.stat().st_mtime_ns
    assert build(lengths).packed_idx == [[0, 1], [2], [3]]
    assert cache.stat().st_mtime_ns == stamp
    with pytest.raises(RuntimeError, match="physical length"):
        build([9, 3, 5, 2], key="v2")
    assert build(lengths).packed_length == first.packed_length
    cache.write_bytes(b"")
    assert not first._load_packing_cache()
    assert not list(tmp_path.glob(".packing.*.tmp"))
