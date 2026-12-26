# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Test frame selection independently of FFmpeg and real codec availability."""

from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
import torch

from flagscale.train.datasets import video_utils as video


@pytest.mark.parametrize("backend", ["pyav", "video_reader", "torchcodec"])
def test_decoding_preserves_order_duplicates_and_normalization(monkeypatch, backend):
    frames = torch.tensor([0, 127, 255], dtype=torch.uint8).view(3, 1, 1, 1)
    query = [0.19, 0.0, 0.1, 0.1]
    timestamps = [0.0, 0.1, 0.2]
    if backend == "torchcodec":
        decoder = Mock()
        decoder.metadata.average_fps = 10
        decoder.get_frames_at.return_value = SimpleNamespace(
            data=frames[[2, 0, 1, 1]], pts_seconds=torch.tensor([0.2, 0.0, 0.1, 0.1])
        )
        monkeypatch.setattr(video._default_decoder_cache, "get_decoder", lambda path: decoder)
    else:
        reader = MagicMock()
        reader.__iter__.return_value = [
            dict(pts=ts, data=frame) for ts, frame in zip(timestamps, frames, strict=True)
        ]
        monkeypatch.setattr(video.torchvision, "set_video_backend", Mock())
        monkeypatch.setattr(video.torchvision.io, "VideoReader", Mock(return_value=reader))
    actual = video.decode_video_frames("episode.mp4", query, 0.02, backend)
    torch.testing.assert_close(actual, frames[[2, 0, 1, 1]].float() / 255)
    if backend == "torchcodec":
        decoder.get_frames_at.assert_called_once_with(indices=[2, 0, 1, 1])
    else:
        reader.seek.assert_called_once_with(0.0, keyframes_only=backend == "pyav")
        assert reader.container.close.call_count == int(backend == "pyav")


@pytest.mark.parametrize(
    "fmt,channels",
    [("gray16", 1), ("depth", 1), ("rgba", 4), ("yuva420p", 4), ("rgb24", 3), ("yuv420p", 3)],
)
def test_feature_channel_counts(fmt, channels):
    assert video.get_video_pixel_channels(fmt) == channels


def test_reject_unknown_media_before_io():
    with pytest.raises(ValueError, match="Unknown format"):
        video.get_video_pixel_channels("unknown")
    with pytest.raises(ValueError, match="Unsupported video backend"):
        video.decode_video_frames("missing", [0.0], 0.1, backend="unknown")


def test_interrupted_recording_flushes_complete_episodes_only(tmp_path):
    images = tmp_path / "images"
    files = [images / str(i) / "0.png" for i in (3, 4)]
    for frame in files:
        frame.parent.mkdir(parents=True)
        frame.touch()
    dataset = Mock(root=tmp_path, num_episodes=4, episodes_since_last_encoding=2)
    dataset.meta.video_keys = ["eye"]
    dataset._get_image_file_path.return_value = files[1]
    with pytest.raises(InterruptedError), video.VideoEncodingManager(dataset):
        raise InterruptedError
    dataset._batch_save_episode_video.assert_called_once_with(2, 4)
    dataset.finalize.assert_called_once_with()
    dataset._get_image_file_path.assert_called_once_with(
        episode_index=4, image_key="eye", frame_index=0
    )
    assert files[0].exists() and not files[1].exists()
