# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Offline image augmentation and video recording contracts."""

import logging

import numpy as np
import pytest


def test_rgb_recording_keeps_frame_order_across_clip_boundaries(tmp_path, monkeypatch):
    from datasets.features import features

    if not hasattr(features, "register_feature"):
        pytest.skip("VideoFrame requires datasets with register_feature")
    av = pytest.importorskip("av")
    from flagscale.train.datasets import video_utils as video
    from flagscale.train.datasets.image_writer import AsyncImageWriter

    monkeypatch.setattr(logging.getLogger("libav"), "level", logging.getLogger("libav").level)
    clips = []
    for clip in range(2):
        path = tmp_path / str(clip)
        path.mkdir()
        writer = AsyncImageWriter(num_threads=2)
        try:
            for i in reversed(range(4)):
                pixels = np.full((32, 48, 3), 20 + 25 * (4 * clip + i), dtype=np.uint8)
                writer.save_image(pixels, path / f"frame-{i:06d}.png")
            writer.wait_until_done()
        finally:
            writer.stop()
        clips.append(path / "clip.mp4")
        video.encode_video_frames(path, clips[-1], fps=10, vcodec="h264", crf=12)
        info = video.get_video_info(clips[-1])
        assert [info["video." + key] for key in ("height", "width", "channels", "fps")] == [
            32,
            48,
            3,
            10,
        ]
        assert video.get_video_duration_in_s(clips[-1]) == pytest.approx(0.4)
    output = tmp_path / "both.mp4"
    video.concatenate_video_files(clips, output)
    with av.open(str(output)) as stream:
        intensities = [frame.to_ndarray(format="rgb24").mean() for frame in stream.decode(video=0)]
    np.testing.assert_allclose(intensities, 20 + 25 * np.arange(8), atol=4)
    assert (
        video.get_video_pixel_channels("gray") == 1 and video.get_video_pixel_channels("rgba") == 4
    )
    with pytest.raises(ValueError, match="codec"):
        video.encode_video_frames(tmp_path, output, 10, vcodec="invalid")
    with pytest.raises(FileNotFoundError):
        video.encode_video_frames(tmp_path, tmp_path / "empty.mp4", 10)
