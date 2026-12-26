# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Verify local video manifests and frame selection independently of installed codecs."""

import json
import multiprocessing.pool
import runpy
import sys
from unittest.mock import Mock

import pytest


@pytest.fixture
def frames(monkeypatch):
    # The conversion script installs a method on Pool during import. Restore it on teardown.
    pool = multiprocessing.pool.Pool
    monkeypatch.setattr(pool, "istarmap", getattr(pool, "istarmap", None), raising=False)
    codec = Mock()
    monkeypatch.setitem(sys.modules, "cv2", codec)
    module = runpy.run_module("tools.datasets.qwenvl.build_llava_frame_dataset")
    return module, codec


@pytest.mark.parametrize("interval,indices", [(0.5, [0, 2, 4]), (0.01, [0, 1, 2, 3, 4])])
def test_sampled_frames_and_effective_fps(frames, tmp_path, interval, indices):
    module, codec = frames
    broken = Mock()
    broken.isOpened.return_value = False
    video = Mock()
    video.get.return_value = 4.0
    video.read.side_effect = [(True, i) for i in range(5)] + [(False, None)]
    codec.VideoCapture.side_effect = [broken, video]
    module["extract_video_frames"](tmp_path, ["bad.mp4", "clip.mp4"], interval)
    assert not (tmp_path / "bad.json").exists()
    assert [c.args for c in codec.imwrite.call_args_list] == [
        (str(tmp_path / "clip" / f"frame_{i:06}.jpg"), i) for i in indices
    ]
    assert float(json.loads((tmp_path / "clip.json").read_text())["fps"]) == min(4, 1 / interval)


def test_nested_json_and_jsonl_preserve_paths_and_text(frames, tmp_path, monkeypatch):
    module, _ = frames
    folder = tmp_path / "split"
    folder.mkdir()

    def sample(**paths):
        return dict(conversations=[{"value": "<clip> turn left"}], **paths)

    (folder / "train.json").write_text(json.dumps([[sample(image="a.jpg")]]))
    (folder / "eval.jsonl").write_text(
        "\n".join(json.dumps(sample(video=name)) for name in ["a.mp4", "b.mp4"])
    )
    pool = Mock()
    pool.istarmap.return_value = iter([None, None])
    convert = module["process"]
    monkeypatch.setitem(convert.__globals__, "Pool", Mock(return_value=pool))
    convert(tmp_path, "out.json", interval=0.25, video_token="<clip>")
    rows = json.loads((tmp_path / "out.json").read_text())
    assert rows[0]["images"] == ["split/a.jpg"] and "image" not in rows[0]
    assert [r["videos"] for r in rows[1:]] == [["split/a.mp4"], ["split/b.mp4"]]
    assert all(r["conversations"] == [{"value": "<video> turn left"}] for r in rows)
    assert pool.istarmap.call_args.args[1] == [(tmp_path, r["videos"], 0.25) for r in rows[1:]]
