# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Exercise camera recording and training data transforms on local frames."""

from types import SimpleNamespace

import datasets
import numpy as np
import pytest
import torch
from PIL import Image

from tools.datasets.qwenvl.data import image_processing
from tools.datasets.qwenvl.remote_sensing_images import open_remote_sensing_image

from flagscale.train.datasets import image_writer, pipeline_features, utils
from flagscale.train.processor import DataProcessorPipeline, RenameObservationsProcessorStep


def test_camera_writer_drains_pending_frames_on_recording_failure(tmp_path):
    writer = image_writer.AsyncImageWriter(num_threads=2)
    pixels = np.arange(4 * 8 * 3, dtype=np.uint8).reshape(4, 8, 3)

    @image_writer.safe_stop_image_writer
    def record(dataset):
        dataset.image_writer.save_image(pixels, tmp_path / "array.png")
        dataset.image_writer.save_image(Image.fromarray(pixels), tmp_path / "pil.png")
        dataset.image_writer.wait_until_done()
        chw = torch.from_numpy(pixels).permute(2, 0, 1).float() / 255
        dataset.image_writer.save_image(chw, tmp_path / "tensor.png")
        raise RuntimeError("recording interrupted")

    try:
        with pytest.raises(RuntimeError, match="recording interrupted"):
            record(dataset=SimpleNamespace(image_writer=writer))
        assert not any(t.is_alive() for t in writer.threads)
    finally:
        writer.stop()
    for stem in ("array", "pil", "tensor"):
        with Image.open(tmp_path / f"{stem}.png") as image:
            np.testing.assert_array_equal(image, pixels)


def test_writer_rejects_invalid_layouts_and_reports_failed_saves(tmp_path, capsys):
    with pytest.raises(ValueError, match="threads"):
        image_writer.AsyncImageWriter(num_threads=0)
    with pytest.raises(ValueError, match="dimensions"):
        image_writer.image_array_to_pil_image(np.ones((4, 4)))
    with pytest.raises(NotImplementedError, match="channels"):
        image_writer.image_array_to_pil_image(np.ones((4, 4, 1)))
    with pytest.raises(ValueError, match="range"):
        image_writer.image_array_to_pil_image(np.full((4, 4, 3), 1.1))
    path = tmp_path / "invalid.png"
    image_writer.write_image(None, path)
    assert not path.exists() and "Unsupported image type" in capsys.readouterr().out


def test_vision_resize_preserves_aspect_and_alpha_blends_on_white(tmp_path):
    assert image_processing.smart_resize(28, 28) == (56, 56)
    assert image_processing.smart_resize(112, 224, max_pixels=56 * 112) == (56, 112)
    with pytest.raises(ValueError, match="factor"):
        image_processing.smart_resize(27, 28)
    with pytest.raises(ValueError, match="aspect ratio"):
        image_processing.smart_resize(28, 28 * 201)
    path = tmp_path / "alpha.png"
    Image.new("RGBA", (56, 56), (255, 0, 0, 0)).save(path)
    (result,) = image_processing.get_visual_transform(path)
    expected = (1 - image_processing.pixel_mean) / image_processing.pixel_std
    torch.testing.assert_close(result, expected.expand(3, 56, 56))
    with open_remote_sensing_image(path) as original:
        assert original.mode == "RGBA"
        assert image_processing.convert_to_rgb(original.convert("L")).mode == "RGB"


def test_truncated_jpeg_marker_is_repaired_in_memory_only(tmp_path, monkeypatch):
    from PIL import ImageFile

    monkeypatch.setattr(ImageFile, "LOAD_TRUNCATED_IMAGES", False)
    path = tmp_path / "satellite.png"
    Image.new("RGB", (32, 32), (25, 100, 200)).save(path, format="JPEG")
    with Image.open(path) as original:
        expected = np.array(original)
    data = path.read_bytes()[:-2]
    path.write_bytes(data)
    with open_remote_sensing_image(path, "AiRound") as image:
        np.testing.assert_array_equal(image, expected)
    assert path.read_bytes() == data


def test_pipeline_renames_before_filtering_joints_and_preserves_camera_layout():
    pipe = DataProcessorPipeline([RenameObservationsProcessorStep({"encoder": "state.elbow"})])
    features = pipeline_features.create_initial_features(
        action={"action.hand": float, "speed": float},
        observation={"encoder": float, "ignored": float, "images.front": (8, 16, 3)},
    )
    schema = pipeline_features.aggregate_pipeline_dataset_features(
        pipe, features, patterns=[r"hand$", r"elbow$"]
    )
    assert schema["action"]["names"] == ["hand"]
    assert schema["observation.state"]["names"] == ["elbow"]
    assert schema["observation.images.front"] == {
        "shape": (8, 16, 3),
        "dtype": "video",
        "names": ["height", "width", "channels"],
    }
    no_camera = pipeline_features.aggregate_pipeline_dataset_features(
        pipe, features, use_videos=False
    )
    assert set(no_camera) == {"action", "observation.state"}
    assert no_camera["action"]["names"] == ["hand", "speed"]


def test_huggingface_schema_separates_videos_from_stored_images_and_tensors():
    spec = {
        "front": {"dtype": "video"},
        "rear": {"dtype": "image"},
        "index": {"shape": (1,), "dtype": "int64"},
        **{f"a{n}": {"shape": (2,) * n, "dtype": "float32"} for n in range(1, 6)},
    }
    features = utils.get_hf_features_from_features(spec)
    assert "front" not in features and isinstance(features["rear"], datasets.Image)
    assert features["index"].dtype == "int64" and features["a1"].length == 2
    for n in range(2, 6):
        assert features[f"a{n}"].shape == (2,) * n
    with pytest.raises(ValueError, match="not valid"):
        utils.get_hf_features_from_features({"bad": {"shape": (2,) * 6, "dtype": "float32"}})
    batch = utils.hf_transform_to_torch(
        {
            "rear": [Image.new("RGB", (4, 3), (0, 255, 0))],
            "action": [[1, 2]],
            "task": ["lift"],
            "missing": [None],
        }
    )
    assert batch["rear"][0].shape == (3, 3, 4)
    assert batch["rear"][0][:, 0, 0].tolist() == [0, 1, 0]
    assert batch["task"] == ["lift"] and batch["missing"] == [None]
    item = utils.item_to_torch({"action": np.array([1, 2]), "task": ["lift"]})
    assert item["task"] == batch["task"]
    torch.testing.assert_close(item["action"], batch["action"][0])


def test_robot_batch_aligns_cameras_and_pads_or_trims_each_horizon(tmp_path):
    from tools.datasets.vla.data.dataset_helpers import TaskEncoder

    encoder = TaskEncoder(
        SimpleNamespace(
            vision_root=tmp_path,
            action_horizon=3,
            state_key="joints",
            action_key="grip",
        )
    )
    samples = []
    for size, task in [(2, "lift"), (4, "release")]:
        images = []
        for i in range(3):
            path = tmp_path / f"view-{size}-{i}.png"
            Image.new("RGB", (6, 4), (size, i, 255)).save(path)
            images.append(str(path))
        path = tmp_path / f"pose{size}.npy"
        np.save(path, np.arange(1, 1 + size * 2).reshape(2, size))
        sample = SimpleNamespace(
            imgs=images,
            conversation={"conversations": [{"value": f"<image>{task}"}]},
            metadata={"state": {"joints": str(path)}, "action": {"grip": str(path)}},
        )
        samples.append(encoder.encode_sample(sample))
    batch = encoder.encode_batch(encoder.batch(samples))
    assert batch["task"] == ["lift", "release"]
    torch.testing.assert_close(
        batch["observation.state"], torch.tensor([[1.0, 2.0, 0.0], [1.0, 2.0, 3.0]])
    )
    assert batch["action"].tolist() == [[[1, 2, 0], [3, 4, 0]], [[1, 2, 3], [5, 6, 7]]]
    for i in range(3):
        camera = batch[f"observation.images.camera{i}"]
        assert camera.shape == (2, 3, 4, 6)
        torch.testing.assert_close(
            camera[:, :, 0, 0], torch.tensor([[2, i, 255], [4, i, 255]]) / 255
        )


def test_dataset_revisions_resolve_compatible_versions_from_local_refs(monkeypatch):
    from packaging.version import Version

    repo = "local/gripper"
    refs = SimpleNamespace(
        branches=[SimpleNamespace(name="main"), SimpleNamespace(name="v3.0")],
        tags=[SimpleNamespace(name="v3.1.4"), SimpleNamespace(name="v3.9")],
    )

    def local_refs(self, repo_id, repo_type):
        assert (repo_id, repo_type) == (repo, "dataset")
        return refs

    monkeypatch.setattr(utils.HfApi, "list_repo_refs", local_refs)
    assert utils.is_valid_version("v3.1.4") and not utils.is_valid_version("main")
    assert utils.get_safe_version(repo, "3.0") == "v3.0"
    assert utils.get_safe_version(repo, Version("3.2")) == "v3.1.4"
    with pytest.raises(utils.ForwardCompatibilityError, match="3.0"):
        utils.get_safe_version(repo, "2.1")
    refs.branches = []
    refs.tags = [SimpleNamespace(name="v2.1")]
    with pytest.raises(utils.BackwardCompatibilityError, match="convert_dataset_v21_to_v30"):
        utils.get_safe_version(repo, "3.0")
    with pytest.raises(utils.BackwardCompatibilityError, match=repo):
        utils.check_version_compatibility(repo, "2.1", "3.0")
    utils.check_version_compatibility(repo, Version("3.0"), Version("3.1"))
    refs.tags = []
    with pytest.raises(utils.RevisionNotFoundError, match="tagged"):
        utils.get_safe_version(repo, "3.0")


def test_episode_columns_keep_schema_and_filter_across_parquet_chunks(tmp_path):
    from datasets.utils import logging as dataset_logging

    with pytest.raises(FileNotFoundError, match="parquet"):
        utils.load_nested_dataset(tmp_path, episodes=[1])
    episodes = datasets.Dataset.from_dict({"episode_index": [0, 1], "length": [5, 6]})
    utils.write_episodes(episodes, tmp_path)
    root = tmp_path / utils.EPISODES_DIR
    next_chunk = root / "chunk-001"
    next_chunk.mkdir()
    datasets.Dataset.from_dict({"episode_index": [2], "length": [8]}).to_parquet(
        str(next_chunk / "file-000.parquet")
    )
    progress = dataset_logging.is_progress_bar_enabled()
    try:
        selected = utils.load_nested_dataset(root, features=episodes.features, episodes=[1, 2])
        empty = utils.load_nested_dataset(root, episodes=[7])
    finally:
        if not progress:
            dataset_logging.disable_progress_bar()
    assert selected.features == episodes.features
    assert selected.to_dict() == {"episode_index": [1, 2], "length": [6, 8]}
    assert len(empty) == 0


def test_episode_validation_requires_contiguous_nonempty_recordings():
    features = {"episode_index": {}, "action": {}}
    buffer = {"episode_index": 1, "task": ["lift"], "action": [[1, 2]], "size": 1}
    utils.validate_episode_buffer(buffer, 1, features)
    with pytest.raises(NotImplementedError, match="episode_index"):
        utils.validate_episode_buffer(buffer, 0, features)
    with pytest.raises(ValueError, match="add_frame"):
        utils.validate_episode_buffer(dict(buffer, size=0), 1, features)
    for key in ["task", "size", "action"]:
        bad = buffer.copy()
        del bad[key]
        with pytest.raises(ValueError, match=key):
            utils.validate_episode_buffer(bad, 1, features)
    stats = {
        "action": {"min": np.float32(0), "max": torch.tensor([1.0, 2.0]), "count": 4, "q": [[1, 2]]}
    }
    assert utils.serialize_dict(stats) == {
        "action": {"min": 0.0, "max": [1.0, 2.0], "count": 4, "q": [[1, 2]]}
    }
    with pytest.raises(NotImplementedError, match="supported"):
        utils.serialize_dict({"bad": "unknown"})
