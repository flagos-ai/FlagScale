# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint storage and pipeline ownership shared by the Qwen VL converters."""

import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file

from tools.checkpoint.qwen2_5_vl import utils


def pipeline(*, first=None, virtual=None):
    return SimpleNamespace(
        num_layers=6,
        pipeline_model_parallel_size=2,
        target_decoder_first_pipeline_num_layers=first,
        target_num_layers_per_virtual_pipeline_stage=virtual,
    )


@pytest.mark.parametrize(
    ("args", "chunks"),
    [
        (pipeline(), [(0, 0, 3), (1, 0, 3)]),
        (pipeline(first=2), [(0, 0, 2), (1, 0, 4)]),
        (pipeline(virtual=1), [(rank, stage, 1) for stage in range(3) for rank in range(2)]),
    ],
)
def test_layer_ids_restart_on_each_physical_and_virtual_stage(args, chunks):
    local, global_ids = utils.build_layer_id_mapping(args)
    owners = [(rank, stage, layer) for rank, stage, count in chunks for layer in range(count)]
    assert global_ids == dict(enumerate(owners))
    assert local == {owner: index for index, owner in enumerate(owners)}


def test_incompatible_virtual_stage_layouts_are_rejected():
    with pytest.raises(AssertionError, match="uneven VPP"):
        utils.build_layer_id_mapping(pipeline(first=2, virtual=1))
    with pytest.raises(AssertionError):
        utils.build_layer_id_mapping(pipeline(virtual=2))


def test_save_hf_shards_and_replace_obsolete_indexes(tmp_path):
    args = SimpleNamespace(save=tmp_path, save_safetensors=True)
    weights = {"vision.weight": torch.arange(12), "language.weight": torch.arange(8)}
    utils.save_hfmodel(args, weights, max_shard_size=100)
    index_path = tmp_path / "model.safetensors.index.json"
    index = json.loads(index_path.read_text())
    assert index["metadata"]["total_size"] == 160
    assert index["weight_map"].keys() == weights.keys()
    assert len(set(index["weight_map"].values())) == 2
    for key, filename in index["weight_map"].items():
        torch.testing.assert_close(load_file(tmp_path / filename), {key: weights[key]})

    legacy_index = tmp_path / "pytorch_model.bin.index.json"
    legacy_index.write_text("{}")
    utils.save_hfmodel(args, weights, max_shard_size=200)
    assert not index_path.exists() and not legacy_index.exists()
    torch.testing.assert_close(load_file(tmp_path / "model.safetensors"), weights)


@pytest.mark.parametrize("virtual", [False, True])
def test_checkpoint_chunk_names_and_metadata(tmp_path, virtual):
    path = tmp_path / "rank_00" / "model.pt"
    chunks = [{"weight": torch.arange(4) + i} for i in range(2 if virtual else 1)]
    args = {"num_layers": 2}
    utils.save_state_dict(args, chunks, path, has_vpp=virtual, save_args=not virtual)
    saved = torch.load(path, map_location="cpu", weights_only=True)
    expected = {"checkpoint_version": 3.0, "iteration": 0}
    if virtual:
        expected.update(model0=chunks[0], model1=chunks[1])
    else:
        expected.update(model=chunks[0], args=args)
    torch.testing.assert_close(saved, expected)


def test_safe_copy_validates_dtype_and_shape_before_writing():
    source = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    target = torch.zeros_like(source, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="source dtype"):
        utils.safe_copy(source, target)
    with pytest.raises(AssertionError, match="source shape"):
        utils.safe_copy(source.T, target, skip_dtype_assert=True)
    assert not target.any()
    assert utils.safe_copy(source, target, skip_dtype_assert=True) == 6
    source.zero_()
    torch.testing.assert_close(target.float(), torch.arange(6, dtype=torch.float32).reshape(2, 3))
