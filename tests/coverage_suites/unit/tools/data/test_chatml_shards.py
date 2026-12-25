# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Verify local ChatML shards by reading back each serialized field."""

import json
import tarfile
from pathlib import Path
from unittest.mock import patch

import pytest

from tools.datasets.qwenvl import replace_llava_image_key


def test_wrapped_llava_entries_become_flat_chatml_without_losing_fields(tmp_path):
    source = tmp_path / "llava.json"
    output = tmp_path / "nested" / "chatml.json"
    rows = [[{"id": "a", "image": "a.jpg", "text": "酸"}], [{"id": "b"}], {"images": ["c.jpg"]}]
    source.write_text(json.dumps(rows))
    replace_llava_image_key.process(source, output)
    assert json.loads(output.read_text()) == [
        {"id": "a", "images": ["a.jpg"], "text": "酸"},
        {"id": "b"},
        {"images": ["c.jpg"]},
    ]


def test_distributed_shard_remainders_rotate_evenly():
    from tools.datasets.qwenvl.convert_custom_dataset_to_wds_chatml_str import (
        split_samples_to_workers,
    )

    assert split_samples_to_workers(10, 4) == [3, 2, 3, 2]
    assert split_samples_to_workers(10, 4, rotation_offset=2) == [2, 3, 2, 3]
    for world in (1, 3, 5, 8):
        for size in (0, 1, 7, 33):
            counts = [
                split_samples_to_workers(size, world, rotation_offset=r) for r in range(world)
            ]
            assert all(sum(row) == size and max(row) - min(row) <= 1 for row in counts)
            assert [sum(column) for column in zip(*counts)] == [size] * world


@pytest.mark.parametrize(
    "kind,drop_last,order",
    [
        ("qwen", False, [0, 2, 4, 1, 3]),
        ("legacy", False, [0, 2, 4, 1, 3]),
        ("legacy", True, [0, 2, 1, 3, 4]),
        ("vla", False, [0, 2, 4, 1, 3]),
        ("vla", True, [0, 2, 1, 3, 4]),
    ],
)
def test_rank_order_video_pairs_and_metadata_survive_shard_rollover(
    tmp_path, kind, drop_last, order
):
    from webdataset.writer import default_handlers

    from tools.datasets.qwenvl import (
        convert_custom_dataset_to_wds_chatml_str as qwen,
        convert_custom_dataset_to_wds_chatml_str_legacy as legacy,
    )
    from tools.datasets.vla import convert as vla
    from tools.datasets.vla.data.energon.chatml import NestedImagesPathHandler

    converter = {"qwen": qwen, "legacy": legacy, "vla": vla}[kind]
    for clip in ("front", "side"):
        directory = tmp_path / clip
        directory.mkdir()
        for frame in ("02", "00", "01"):
            (directory / f"{frame}.jpg").touch()
    (tmp_path / "front.json").write_text('{"fps": "4"}')
    rows = [
        {"id": f"row{i}", "conversations": [{"from": "human", "value": f"move {i}"}]}
        for i in range(5)
    ]
    rows[0].update(images="one.png", videos=["front.mp4", "side.mp4"], action_eepose_token=[[7, 8]])
    rows[4].update(images=["a.png", "b.png"], task="grasp")
    source = tmp_path / "records.jsonl"
    source.write_text("\n".join(map(json.dumps, rows)) if not drop_last else json.dumps(rows))
    # Conversion registers encoders in a process-wide WebDataset dictionary.
    with patch.dict(default_handlers):
        out = converter.convert(
            tmp_path,
            tmp_path,
            source.name,
            image_key="images",
            dp_size=2,
            max_count=2,
            drop_last=drop_last,
        )

    shards = sorted(Path(out).glob("*.tar"))
    assert len(shards) == 3
    decode = NestedImagesPathHandler("torchrgb")
    records = {}
    for shard in shards:
        with tarfile.open(shard) as archive:
            for member in archive:
                key, ext = member.name.split(".")
                raw = archive.extractfile(member).read()
                row = records.setdefault(key, {})
                assert ext not in row
                row[ext] = json.loads(raw) if ext == "json" else decode(member.name, raw)
    assert list(records) == [f"row{i}" for i in order]
    assert records["row0"]["jpgs"] == ["one.png"]
    assert records["row4"]["jpgs"] == ["a.png", "b.png"]
    assert records["row0"]["videos"] == [
        ["front/00.jpg", "front/01.jpg"],
        ["side/00.jpg", "side/01.jpg"],
    ]
    assert records["row0"]["json"]["second_per_grid_ts"] == [0.25, 0.5]
    for row in rows:
        assert records[row["id"]]["json"]["conversations"] == row["conversations"]
    if kind == "vla":
        assert records["row0"]["metadata"] == {"action_eepose_token": [[7, 8]]}
        assert records["row4"]["metadata"] == {"task": "grasp"}
        assert records["row2"]["metadata"] == {}
