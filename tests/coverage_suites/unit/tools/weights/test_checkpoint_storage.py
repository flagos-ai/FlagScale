# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Exercise byte-level precision handling and checkpoint publication using tiny shards."""

import json

import pytest
import torch

from tools.checkpoint.hf_mcore_dcp import MappingError
from tools.checkpoint.hf_mcore_dcp.storage.hf import (
    RawEncoded,
    SafetensorReader,
    ShardedSafetensorWriter,
    copy_hf_assets,
)
from tools.checkpoint.hf_mcore_dcp.storage.metadata import (
    HuggingFaceIOError,
    read_safetensors_index,
    resolve_iteration_dir,
)
from tools.checkpoint.hf_mcore_dcp.storage.precision import (
    PrecisionError,
    PrecisionSource,
    encode_hf_tensors,
    output_config,
    resolve_precision,
)
from tools.checkpoint.hf_mcore_dcp.utils import staged_output

QUANT = {
    "quantization_config": {"quant_method": "fp8", "scale_fmt": "ue8m0"},
    "expert_dtype": "fp4",
}


def test_quantized_shards_decode_to_dense_and_consume_companion_scales(tmp_path):
    # E4M3 +1 in four differently scaled blocks, including partial blocks at both edges.
    payload = torch.full((129, 129), 0x38, dtype=torch.uint8)
    payload[0, 0] = 0xB8
    scales = torch.tensor([[127, 128], [126, 129]], dtype=torch.uint8)
    writer = ShardedSafetensorWriter(tmp_path, max_shard_size="1KB")
    writer.add("attn.weight", RawEncoded(payload, "F8_E4M3"))
    writer.add("attn.weight_scale_inv", RawEncoded(scales, "F8_E8M0"))
    # MXFP4 low nibble +1, high nibble -2. Two groups of 32 values.
    writer.add("expert.weight", RawEncoded(torch.full((1, 32), 0xC2, dtype=torch.uint8), "U8"))
    writer.add("expert.scale", torch.tensor([[2.0, 0.5]]))
    writer.add("norm.scale", torch.tensor([1.0, 2.0], dtype=torch.bfloat16))
    index = read_safetensors_index(writer.finish())
    assert len(set(index["weight_map"].values())) == 2
    assert index["metadata"]["total_size"] == 129 * 129 + 4 + 32 + 8 + 4
    reader = SafetensorReader(tmp_path)
    assert reader.tensor_storage("expert.weight") == ("U8", (1, 32), 32)
    source = PrecisionSource(reader, QUANT, mxfp4=lambda key: key == "expert.weight")
    assert source.keys == {"attn.weight", "expert.weight", "norm.scale"}
    policy = resolve_precision(source, QUANT, "auto", "cpu", to_mcore=True)
    assert policy.report()["source_quantized_kinds"] == ["fp8", "mxfp4"]
    assert policy.dtype == "fp32"
    with pytest.raises(PrecisionError, match="ordinary tensor"):
        resolve_precision(source, QUANT, "auto", "cpu", to_mcore=False)
    attn = source.get_tensor("attn.weight")
    torch.testing.assert_close(attn[[0, -1]][:, [0, -1]], torch.tensor([[-1.0, 2.0], [0.5, 4.0]]))
    expert = source.get_tensor("expert.weight")
    torch.testing.assert_close(expert, torch.tensor([[2.0, -4.0] * 16 + [0.5, -1.0] * 16]))
    with pytest.raises(PrecisionError, match="norm.scale"):
        source.validate_consumed()
    torch.testing.assert_close(
        source.get_tensor("norm.scale"), torch.tensor([1.0, 2.0], dtype=torch.bfloat16)
    )
    source.validate_consumed()
    assert output_config(QUANT, policy) == {"torch_dtype": "float32", "expert_dtype": "fp32"}


@pytest.mark.parametrize(
    "byte,scale,error",
    [(0x7F, 127, "Non-finite"), (0x38, 255, "NaN scale"), (0x7E, 254, "overflowing")],
)
def test_quantized_input_rejects_nonfinite_values(tmp_path, byte, scale, error):
    writer = ShardedSafetensorWriter(tmp_path)
    writer.add("q.weight", RawEncoded(torch.tensor([[byte]], dtype=torch.uint8), "F8_E4M3FN"))
    writer.add("q.scale", RawEncoded(torch.tensor([[scale]], dtype=torch.uint8), "U8"))
    writer.finish()
    source = PrecisionSource(SafetensorReader(tmp_path), QUANT)
    with pytest.raises(PrecisionError, match=error):
        source.get_tensor("q.weight")


def test_dense_export_preserves_fp32_and_integer_tables(tmp_path):
    writer = ShardedSafetensorWriter(tmp_path)
    weights = {
        "w": torch.arange(6, dtype=torch.bfloat16).reshape(2, 3).T,
        "norm": torch.tensor([2.0, 3.0]),
        "ids": torch.tensor([1, 3]),
    }
    for key, tensor in weights.items():
        writer.add(key, tensor)
    with pytest.raises(HuggingFaceIOError, match="Duplicate"):
        writer.add("ids", weights["ids"])
    # Include a byte table to exercise mixed raw and dense payloads in a single shard.
    writer.add("unused", RawEncoded(torch.tensor([1], dtype=torch.uint8), "U8"))
    writer.finish().unlink()
    source = PrecisionSource(SafetensorReader(tmp_path), {}, skip=lambda k: k == "unused")
    assert source.keys == set(weights)
    dense = {key: source.get_tensor(key) for key in source.keys}
    torch.testing.assert_close(dense, weights)
    policy = resolve_precision(source, QUANT, "fp16", "cpu", to_mcore=False)
    assert policy.warnings
    exported = dict(encode_hf_tensors(dense.items(), source, policy))
    torch.testing.assert_close(exported, {**weights, "w": weights["w"].half()})
    with pytest.raises(PrecisionError, match="Unwritten"):
        list(encode_hf_tensors([("norm", weights["norm"])], source, policy))
    with pytest.raises(PrecisionError, match="shape mismatch"):
        list(encode_hf_tensors([("w", weights["w"].T)], source, policy))


def test_output_transaction_replaces_only_complete_exports(tmp_path):
    src = tmp_path / "source"
    src.mkdir()
    for name in [
        "tokenizer.json",
        "config.json",
        "conversion_report.json",
        "model.safetensors",
        "model.safetensors.index.json",
    ]:
        (src / name).write_text("{}")
    output = tmp_path / "output"
    output.mkdir()
    marker = output / "previous"
    marker.write_text("preserve")
    with pytest.raises(MappingError, match="overlaps"), staged_output(src / "inside", True, [src]):
        pytest.fail("overlapping staging directory accepted")
    with (
        pytest.raises(RuntimeError, match="incomplete"),
        staged_output(output, True, [src]) as stage,
    ):
        copy_hf_assets(src, stage)
        raise RuntimeError("incomplete")
    assert marker.read_text() == "preserve" and not stage.exists()
    with staged_output(output, True, [src]) as stage:
        copy_hf_assets(src, stage)
        assert marker.exists()
    assert {p.name for p in output.iterdir()} == {"tokenizer.json", "config.json"}
    assert {p.name for p in tmp_path.iterdir()} == {"source", "output"}


def test_recover_complete_iteration_and_validate_tracker(tmp_path):
    iteration = tmp_path / "iter_0000007"
    iteration.mkdir()
    (iteration / ".metadata").touch()
    tracker = tmp_path / "latest_checkpointed_iteration.txt"
    tracker.write_text("7")
    with pytest.raises(MappingError, match="completion marker"):
        resolve_iteration_dir(tmp_path)
    (iteration / "metadata.json").write_text(json.dumps({"sharded_backend": "torch_dist"}))
    assert resolve_iteration_dir(tmp_path) == iteration.resolve()
    assert resolve_iteration_dir(iteration) == iteration.resolve()
    tracker.write_text("release")
    with pytest.raises(MappingError, match="incomplete"):
        resolve_iteration_dir(tmp_path)
    tracker.unlink()
    assert resolve_iteration_dir(tmp_path) == iteration.resolve()


@pytest.mark.parametrize(
    "shard",
    ["../weights.safetensors", "weights.bin", "/abs.safetensors", r"D:\weights.safetensors"],
)
def test_index_requires_relative_safetensor_filenames(tmp_path, shard):
    path = tmp_path / "model.safetensors.index.json"
    path.write_text(json.dumps({"weight_map": {"q.weight": shard}}))
    with pytest.raises(ValueError, match="Invalid relative"):
        read_safetensors_index(path)
