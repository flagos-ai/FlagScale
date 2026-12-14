# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.
"""CPU-only contracts for the rule-driven HF / MCore DCP converter.

All checkpoints are tiny synthetic tensors. No model, training runtime, process
group or accelerator is needed; quantized expectations are independent of the
converter's lookup tables.
"""

import json
import struct
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint import FileSystemReader
from torch.distributed.checkpoint.metadata import BytesStorageMetadata, TensorStorageMetadata

from tools.checkpoint.hf_mcore_dcp import MappingError, convert
from tools.checkpoint.hf_mcore_dcp.layout.compiler import Piece, Profile
from tools.checkpoint.hf_mcore_dcp.schema.mapping import compose_mapping
from tools.checkpoint.hf_mcore_dcp.storage.dcp import (
    StreamingCheckpointReader,
    save_streaming_checkpoint,
)
from tools.checkpoint.hf_mcore_dcp.storage.hf import (
    RawEncoded,
    SafetensorReader,
    ShardedSafetensorWriter,
)
from tools.checkpoint.hf_mcore_dcp.storage.precision import (
    PrecisionError,
    PrecisionPolicy,
    PrecisionSource,
    TensorSpec,
)


def _json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def _rule(name, hf, mcore, **kwargs):
    return {"id": name, "hf": hf, "mcore": mcore, **kwargs}


def _mapping():
    # Direct rules deliberately avoid model profiles/adapters and catalog selections.
    return {
        "schema_version": 2,
        "profile": "synthetic",
        "config_map": {
            "hidden_size": "hidden_size",
            "vocab_size": "padded_vocab_size",
            "num_hidden_layers": "num_layers",
        },
        "rules": [
            _rule("embedding", ["model.embed_tokens.weight"], ["embedding.weight"]),
            _rule("head", ["lm_head.weight"], ["output_layer.weight"]),
            _rule("norm", ["model.norm.weight"], ["decoder.final_layernorm.weight"]),
            _rule(
                "gate_up",
                ["model.layers.0.mlp.gate_proj.weight", "model.layers.0.mlp.up_proj.weight"],
                ["decoder.layers.0.mlp.linear_fc1.weight"],
                op="swiglu",
                extra_state=["decoder.layers.0.mlp.linear_fc1._extra_state"],
            ),
            _rule(
                "down",
                ["model.layers.0.mlp.down_proj.weight"],
                ["decoder.layers.0.mlp.linear_fc2.weight"],
                op="permute",
                params={"dims": [1, 0]},
            ),
            _rule(
                "split_columns",
                ["model.layers.0.proj.weight"],
                ["decoder.layers.0.proj_a.weight", "decoder.layers.0.proj_b.weight"],
                op="split",
                params={"axis": 1, "sizes": [2, 4]},
            ),
            _rule("int32", ["model.routing.table"], ["decoder.routing.table"]),
            _rule("int64", ["model.position_ids"], ["decoder.position_ids"]),
        ],
    }


def _dense_tensors():
    def values(shape, dtype, offset=0):
        return (torch.arange(torch.tensor(shape).prod().item()).reshape(shape) / 8 + offset).to(
            dtype
        )

    return {
        "model.embed_tokens.weight": values((7, 4), torch.bfloat16),
        "lm_head.weight": values((7, 4), torch.float16, -3),
        # This must not overflow or round even when --dtype fp16/bf16 is explicit.
        "model.norm.weight": torch.tensor([1.00001, 65536.0, -1.00003, 1e-9]),
        "model.layers.0.mlp.gate_proj.weight": values((3, 4), torch.bfloat16, 2),
        "model.layers.0.mlp.up_proj.weight": values((3, 4), torch.bfloat16, -2),
        "model.layers.0.mlp.down_proj.weight": values((4, 3), torch.float16, 1),
        "model.layers.0.proj.weight": values((4, 6), torch.float16, -1),
        "model.routing.table": torch.tensor([[0, 100001], [-17, 2147483647]], dtype=torch.int32),
        "model.position_ids": torch.tensor([0, 2**40 + 3, -(2**40)], dtype=torch.int64),
    }


def _write_hf(path, tensors, config=None, shard_size=128):
    path.mkdir()
    _json(
        path / "config.json",
        config
        if config is not None
        else {"hidden_size": 4, "vocab_size": 7, "num_hidden_layers": 1},
    )
    (path / "tokenizer_config.json").write_text('{"tokenizer_class":"Synthetic"}')
    (path / "chat_template.jinja").write_text("{{ messages }}\n")
    writer = ShardedSafetensorWriter(path, shard_size)
    for name, tensor in tensors.items():
        writer.add(name, tensor)
    writer.finish()
    return path


@pytest.fixture
def dense_checkpoint(tmp_path):
    tensors = _dense_tensors()
    source = _write_hf(tmp_path / "source", tensors)
    mapping = _json(tmp_path / "mapping.json", _mapping())
    return SimpleNamespace(source=source, mapping=mapping, tensors=tensors)


def _argv(command, source, output, mapping=None, reference=None, dtype=None, **options):
    args = [command, "--source", str(source), "--output", str(output), "--device", "cpu"]
    if mapping is not None:
        args += ["--mapping", str(mapping)]
    if reference is not None:
        args += ["--hf-reference", str(reference)]
    if dtype is not None:
        args += ["--dtype", dtype]
    for key, value in options.items():
        args.append("--" + key.replace("_", "-"))
        if value is not True:
            args.append(str(value))
    return args


def _import(checkpoint, output, dtype="auto", **options):
    args = _argv(
        "hf-to-mcore", checkpoint.source, output, checkpoint.mapping, dtype=dtype, **options
    )
    assert convert.main(args) == 0
    return output


def _read_hf(path):
    reader = SafetensorReader(path)
    return {name: reader.get_tensor(name) for name in reader.keys}


def _assert_tensors(actual, expected):
    assert actual.keys() == expected.keys()
    for name, tensor in expected.items():
        assert actual[name].device.type == "cpu", name
        torch.testing.assert_close(actual[name], tensor, rtol=0, atol=0, msg=name)


@pytest.mark.parametrize("dtype", ["auto", "fp32", "fp16", "bf16"])
def test_dense_roundtrip_preserves_values_and_protected_dtypes(tmp_path, dense_checkpoint, dtype):
    c = dense_checkpoint
    mcore = _import(c, tmp_path / "mcore", dtype=dtype, max_shard_size="64B")
    iteration = mcore / "iter_0000000"
    expected = {
        name: tensor.to(
            getattr(torch, {"fp16": "float16", "bf16": "bfloat16", "fp32": "float32"}[dtype])
        )
        if dtype != "auto" and tensor.dtype in (torch.bfloat16, torch.float16)
        else tensor
        for name, tensor in c.tensors.items()
    }
    assert (mcore / "latest_checkpointed_iteration.txt").read_text() == "0"
    marker = json.loads((iteration / "metadata.json").read_text())
    assert marker["sharded_backend"] == "torch_dist"
    common = torch.load(iteration / "common.pt", map_location="cpu", weights_only=False)
    assert common["args"].ckpt_format == "torch_dist"
    assert common["args"].world_size == 1
    assert common["args"].padded_vocab_size == 7
    assert common["args"].no_save_optim and common["args"].no_save_rng
    assert common["args"].fp8 is None and common["args"].fp4 is None
    assert common["checkpoint_version"] == 3.0
    assert common["content_metadata"]["checkpoint_content"] == "model_only"
    metadata = FileSystemReader(iteration).read_metadata()
    fused = metadata.state_dict_metadata["decoder.layers.0.mlp.linear_fc1.weight"]
    assert tuple(fused.size) == (6, 4)
    assert [tuple(chunk.offsets) for chunk in fused.chunks] == [(0, 0), (3, 0)]
    assert fused.properties.dtype == expected["model.layers.0.mlp.gate_proj.weight"].dtype
    assert isinstance(
        metadata.state_dict_metadata["decoder.layers.0.mlp.linear_fc1._extra_state"],
        BytesStorageMetadata,
    )
    assert len(list(iteration.glob("*.distcp"))) > 1
    # Exercise both saved-mapping discovery and a reference containing assets only.
    exported = tmp_path / "exported"
    reference = iteration / "hf_assets"
    assert not list(reference.glob("*.safetensors"))
    assert convert.main(_argv("mcore-to-hf", mcore, exported, reference=reference)) == 0
    _assert_tensors(_read_hf(exported), expected)
    for asset in ("tokenizer_config.json", "chat_template.jinja"):
        assert (exported / asset).read_bytes() == (c.source / asset).read_bytes()
    assert json.loads((exported / "config.json").read_text())["vocab_size"] == 7


def test_hf_import_defaults_to_fp32(tmp_path, dense_checkpoint):
    output = tmp_path / "mcore"
    context = convert.prepare(
        convert.build_parser().parse_args(
            _argv("hf-to-mcore", dense_checkpoint.source, output, dense_checkpoint.mapping)
        )
    )
    assert context.policy.dtype == "fp32"
    assert not context.policy.preserve_source_dtypes
    convert.execute(context)
    actual = dict(StreamingCheckpointReader(output, context.profile).tensors())
    _assert_tensors(
        actual,
        {
            name: tensor.float() if tensor.is_floating_point() else tensor
            for name, tensor in dense_checkpoint.tensors.items()
        },
    )


@pytest.mark.parametrize("dtype", ["fp16", "bf16", "fp32"])
def test_export_explicit_dtype_keeps_fp32_and_integers(tmp_path, dense_checkpoint, dtype):
    c = dense_checkpoint
    mcore = _import(c, tmp_path / "mcore")
    output = tmp_path / "hf"
    assert convert.main(_argv("mcore-to-hf", mcore, output, reference=c.source, dtype=dtype)) == 0
    target = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[dtype]
    _assert_tensors(
        _read_hf(output),
        {
            name: tensor.to(target) if tensor.dtype in (torch.bfloat16, torch.float16) else tensor
            for name, tensor in c.tensors.items()
        },
    )


def _quantized_case(kind, scale_code="F32", payload_code=None):
    name = "quant.weight"
    if kind == "fp8":
        # Include signs, signed zero, subnormal, normal and largest finite E4M3FN.
        codes = torch.tensor([0, 128, 1, 129, 56, 184, 64, 192, 126, 254], dtype=torch.uint8)
        decoded = torch.tensor([0.0, -0.0, 2**-9, -(2**-9), 1, -1, 2, -2, 448, -448])
        indices = torch.arange(129 * 130).reshape(129, 130) % len(codes)
        payload = codes[indices]
        scales = torch.tensor([[1.25, 2.5], [0.75, 3.0]])
        expected = (
            decoded[indices]
            * scales.repeat_interleave(128, 0).repeat_interleave(128, 1)[:129, :130]
        )
        config = {"quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128]}}
        scale_name = "quant.weight_scale_inv"
        payload_code = payload_code or "F8_E4M3"
        scale = scales
    else:
        # Different low/high nibbles expose accidental high-nibble-first decoding.
        codes = torch.arange(2 * 64, dtype=torch.uint8).reshape(2, 64) % 16
        payload = codes[:, 0::2] | (codes[:, 1::2] << 4)
        values = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6])
        encoded_scales = torch.tensor([[126, 127], [128, 129]], dtype=torch.uint8)
        scales = torch.tensor([[0.5, 1.0], [2.0, 4.0]])
        expected = values[codes.long()] * scales.repeat_interleave(32, 1)
        config = {"expert_dtype": "fp4"}
        if scale_code == "U8":
            config["quantization_config"] = {"quant_method": "fp8", "scale_fmt": "ue8m0"}
        scale_name = "quant.scale"
        payload_code = payload_code or "U8"
        scale = scales if scale_code == "F32" else RawEncoded(encoded_scales, scale_code)
    tensors = {name: RawEncoded(payload, payload_code), scale_name: scale}
    mapping = {
        "schema_version": 2,
        "rules": [_rule("quant", [name], ["decoder.quant.weight"])],
        "quantization": {"mxfp4": [name] if kind == "mxfp4" else []},
    }
    return tensors, config, mapping, expected


@pytest.mark.parametrize(
    "kind,scale_code,payload_code",
    [
        ("fp8", "F32", "F8_E4M3"),
        ("fp8", "F32", "F8_E4M3FN"),
        ("mxfp4", "F32", "U8"),
        ("mxfp4", "F8_E8M0", "U8"),
        ("mxfp4", "F8_E8M0FNU", "I8"),
        ("mxfp4", "U8", "U8"),
    ],
)
def test_quantized_software_decode_and_dense_roundtrip(tmp_path, kind, scale_code, payload_code):
    tensors, config, mapping, expected = _quantized_case(kind, scale_code, payload_code)
    source = _write_hf(tmp_path / "source", tensors, config)
    reader = SafetensorReader(source)
    torch.testing.assert_close(reader.get_bytes("quant.weight"), tensors["quant.weight"].tensor)
    precision = PrecisionSource(reader, config, mxfp4=lambda name: kind == "mxfp4")
    assert precision.specs["quant.weight"].shape == tuple(expected.shape)
    assert precision.low_precision_kinds == {kind}
    assert precision.keys == {"quant.weight"}
    _assert_tensors(
        {"quant.weight": precision.get_tensor("quant.weight")}, {"quant.weight": expected}
    )
    precision.validate_consumed()
    c = SimpleNamespace(source=source, mapping=_json(tmp_path / "mapping.json", mapping))
    output = _import(c, tmp_path / "mcore")
    metadata = FileSystemReader(output / "iter_0000000").read_metadata()
    assert metadata.state_dict_metadata["decoder.quant.weight"].properties.dtype == torch.float32
    exported = tmp_path / "hf"
    assert convert.main(_argv("mcore-to-hf", output, exported, reference=source)) == 0
    _assert_tensors(_read_hf(exported), {"quant.weight": expected})
    exported_config = json.loads((exported / "config.json").read_text())
    assert "quantization_config" not in exported_config
    if kind == "mxfp4":
        assert exported_config["expert_dtype"] == "fp32"


@pytest.mark.parametrize(
    "defect,match",
    [
        ("missing_scale", "exactly one scale"),
        ("scale_shape", "Scale shape mismatch"),
        ("zero_scale", "finite and positive"),
        ("nan_scale", "finite and positive"),
        ("nan_payload", "Non-finite/overflowing"),
        ("missing_recipe", "requires quantization_config"),
    ],
)
def test_fp8_rejects_invalid_storage(tmp_path, defect, match):
    tensors, config, _, _ = _quantized_case("fp8")
    if defect == "missing_scale":
        tensors.pop("quant.weight_scale_inv")
    elif defect == "scale_shape":
        tensors["quant.weight_scale_inv"] = torch.ones(1, 2)
    elif defect in ("zero_scale", "nan_scale"):
        tensors["quant.weight_scale_inv"][0, 0] = 0 if defect == "zero_scale" else float("nan")
    elif defect == "nan_payload":
        tensors["quant.weight"].tensor[0, 0] = 127
    else:
        config = {}
    source = _write_hf(tmp_path / "source", tensors, config)
    with pytest.raises(PrecisionError, match=match):
        PrecisionSource(SafetensorReader(source), config).get_tensor("quant.weight")


@pytest.mark.parametrize("scale_code", ["F8_E8M0", "U8"])
def test_mxfp4_rejects_e8m0_nan_scale(tmp_path, scale_code):
    tensors, config, _, _ = _quantized_case("mxfp4", scale_code)
    tensors["quant.scale"].tensor[0, 0] = 255
    source = _write_hf(tmp_path / "source", tensors, config)
    precision = PrecisionSource(SafetensorReader(source), config, mxfp4=lambda name: True)
    with pytest.raises(PrecisionError, match="E8M0 NaN scale"):
        precision.get_tensor("quant.weight")


def test_uint8_is_not_implicitly_treated_as_mxfp4(tmp_path):
    tensors, config, _, _ = _quantized_case("mxfp4")
    source = _write_hf(tmp_path / "source", tensors, config)
    with pytest.raises(PrecisionError, match="not declared MXFP4"):
        PrecisionSource(SafetensorReader(source), config)


@pytest.mark.parametrize("side", ["hf", "mcore"])
def test_unknown_source_tensor_is_strict(tmp_path, dense_checkpoint, capsys, side):
    c = dense_checkpoint
    if side == "hf":
        source = _write_hf(tmp_path / "unknown", {**c.tensors, "rogue.weight": torch.ones(2)})
        args = _argv("hf-to-mcore", source, tmp_path / "output", c.mapping)
        name = "rogue.weight"
    else:
        source = _import(c, tmp_path / "mcore")
        mapping = _mapping()
        mapping["rules"] = [rule for rule in mapping["rules"] if rule["id"] != "head"]
        path = _json(tmp_path / "missing_head.json", mapping)
        args = _argv("mcore-to-hf", source, tmp_path / "output", path, reference=c.source)
        name = "output_layer.weight"
    assert convert.main(args) == 2
    error = capsys.readouterr().err
    assert "Unmapped source tensors" in error and name in error
    assert not (tmp_path / "output").exists()


def test_unknown_dcp_bytes_are_not_silently_ignored(tmp_path, dense_checkpoint, monkeypatch):
    output = _import(dense_checkpoint, tmp_path / "mcore")
    args = convert.build_parser().parse_args(
        _argv("mcore-to-hf", output, tmp_path / "hf", reference=dense_checkpoint.source)
    )
    context = convert.prepare(args)
    metadata = deepcopy(context.reader.metadata)
    metadata.state_dict_metadata["rogue_object"] = BytesStorageMetadata()
    monkeypatch.setattr(FileSystemReader, "read_metadata", lambda self: metadata)
    with pytest.raises(MappingError, match="DCP schema differs.*rogue_object"):
        StreamingCheckpointReader(output, context.profile)


@pytest.mark.parametrize("location", ["document", "rule"])
def test_unknown_mapping_fields_are_strict(location):
    mapping = _mapping()
    if location == "document":
        mapping["typo"] = True
        with pytest.raises(MappingError, match="Unknown mapping fields.*typo"):
            compose_mapping(mapping)
    else:
        mapping["rules"][0]["typo"] = True
        from tools.checkpoint.hf_mcore_dcp.schema.mapping import expand_rules

        with pytest.raises(MappingError, match="Unknown fields in rule embedding.*typo"):
            list(expand_rules(compose_mapping(mapping), _dense_tensors().keys(), {}, True))


@pytest.mark.parametrize("relation", ["same", "child", "parent", "symlink"])
def test_output_cannot_overlap_source(tmp_path, dense_checkpoint, capsys, relation):
    c = dense_checkpoint
    output = {"same": c.source, "child": c.source / "child", "parent": tmp_path}.get(relation)
    if relation == "symlink":
        output = tmp_path / "alias"
        output.symlink_to(c.source, target_is_directory=True)
    before = {path.name: path.read_bytes() for path in c.source.iterdir()}
    assert convert.main(_argv("hf-to-mcore", c.source, output, c.mapping, overwrite=True)) == 2
    assert "Output overlaps an input" in capsys.readouterr().err
    assert {path.name: path.read_bytes() for path in c.source.iterdir()} == before
    assert not list(tmp_path.glob(".*.incomplete-*"))


def test_export_output_cannot_overlap_hf_reference(tmp_path, dense_checkpoint, capsys):
    c = dense_checkpoint
    mcore = _import(c, tmp_path / "mcore")
    assert (
        convert.main(_argv("mcore-to-hf", mcore, c.source, reference=c.source, overwrite=True)) == 2
    )
    assert "Output overlaps an input" in capsys.readouterr().err


@pytest.mark.parametrize("dry_run", [False, True])
def test_hf_reference_required_even_with_saved_assets(tmp_path, dense_checkpoint, capsys, dry_run):
    mcore = _import(dense_checkpoint, tmp_path / "mcore")
    options = {"dry_run": True} if dry_run else {}
    assert convert.main(_argv("mcore-to-hf", mcore, tmp_path / "hf", **options)) == 2
    assert "requires --hf-reference" in capsys.readouterr().err
    assert not (tmp_path / "hf").exists()


@pytest.mark.parametrize("direction", ["hf-to-mcore", "mcore-to-hf"])
def test_dry_run_reads_only_metadata_and_writes_nothing(
    tmp_path, dense_checkpoint, monkeypatch, capsys, direction
):
    c = dense_checkpoint
    source = c.source if direction == "hf-to-mcore" else _import(c, tmp_path / "mcore")
    capsys.readouterr()
    before = {
        str(path.relative_to(tmp_path)): path.read_bytes()
        for path in tmp_path.rglob("*")
        if path.is_file()
    }

    def forbidden(*args, **kwargs):
        pytest.fail("dry-run must not read tensor payloads or execute conversion")

    monkeypatch.setattr(SafetensorReader, "get_tensor", forbidden)
    monkeypatch.setattr(SafetensorReader, "get_bytes", forbidden)
    monkeypatch.setattr(StreamingCheckpointReader, "_read_piece", forbidden)
    monkeypatch.setattr(convert, "execute", forbidden)
    output = tmp_path / "not-created" / "output"
    args = _argv(
        direction,
        source,
        output,
        c.mapping,
        reference=c.source if direction == "mcore-to-hf" else None,
        dry_run=True,
    )
    assert convert.main(args) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["schema_version"] == 2
    assert report["direction"] == direction
    assert report["checkpoint_content"] == "model_only"
    assert not report["model_semantics_validated"]
    assert report["precision"]["device"] == "cpu"
    assert not output.parent.exists()
    assert {
        str(path.relative_to(tmp_path)): path.read_bytes()
        for path in tmp_path.rglob("*")
        if path.is_file()
    } == before


def test_multi_shard_roundtrip_intersects_unaligned_physical_chunks(tmp_path):
    # Physical DCP chunks cross the logical gate/up boundary in BOTH dimensions.
    # Reading must use metadata intersections, not assume mapping-aligned shards.
    weight = torch.arange(24, dtype=torch.float32).reshape(6, 4)
    key = "decoder.mlp.linear_fc1.weight"
    boxes = [((0, 0), (2, 1)), ((0, 1), (2, 3)), ((2, 0), (4, 1)), ((2, 1), (4, 3))]
    physical = Profile(
        [Piece("physical", key, shape, offset, (6, 4), offset, shape) for offset, shape in boxes],
        {"physical": (6, 4)},
    )
    consumed = set()

    def get_tensor(name):
        consumed.add(name)
        return weight

    def validate_consumed():
        assert consumed == {"physical"}

    source = SimpleNamespace(
        specs={"physical": TensorSpec("physical", (6, 4), "F32")},
        get_tensor=get_tensor,
        validate_consumed=validate_consumed,
    )
    mcore = tmp_path / "mcore"
    details = save_streaming_checkpoint(
        source,
        physical,
        PrecisionPolicy("fp32", "cpu", "synthetic"),
        {},
        mcore,
        model_args={},
        max_shard_size=1,
    )
    assert details["storage_file_count"] == 4
    assert details["stored_tensor_count"] == 1
    assert details["stored_chunk_count"] == 4
    metadata = FileSystemReader(mcore / "iter_0000000").read_metadata()
    entry = metadata.state_dict_metadata[key]
    assert [(tuple(chunk.offsets), tuple(chunk.sizes)) for chunk in entry.chunks] == boxes
    assert len({info.relative_path for info in metadata.storage_data.values()}) == 4
    mapping = {
        "schema_version": 2,
        "rules": [_rule("gate_up", ["gate.weight", "up.weight"], [key], op="swiglu")],
    }
    mapping_path = _json(tmp_path / "mapping.json", mapping)
    reference = tmp_path / "reference"
    reference.mkdir()
    _json(reference / "config.json", {})
    output = tmp_path / "hf"
    args = _argv("mcore-to-hf", mcore, output, mapping_path, reference=reference)
    context = convert.prepare(convert.build_parser().parse_args(args))
    logical = dict(context.reader.tensors())
    expected = {"gate.weight": weight[:3], "up.weight": weight[3:]}
    _assert_tensors(logical, expected)
    convert.execute(context)
    _assert_tensors(_read_hf(output), expected)
    # Re-import creates different (mapping-aligned) chunks; re-export remains exact.
    c = SimpleNamespace(source=output, mapping=mapping_path)
    imported = _import(c, tmp_path / "reimported", max_shard_size="1B")
    final = tmp_path / "final"
    assert convert.main(_argv("mcore-to-hf", imported, final, reference=reference)) == 0
    _assert_tensors(_read_hf(final), expected)


def _physical_snapshot(directory):
    """Compare tensor headers/payloads, not shard filenames or JSON formatting."""
    index = json.loads((directory / "model.safetensors.index.json").read_text())
    result = {}
    for filename in set(index["weight_map"].values()):
        with (directory / filename).open("rb") as stream:
            length = struct.unpack("<Q", stream.read(8))[0]
            header = json.loads(stream.read(length))
            payload = stream.read()
        for name, item in header.items():
            if name != "__metadata__":
                begin, end = item["data_offsets"]
                result[name] = (item["dtype"], tuple(item["shape"]), payload[begin:end])
    assert result.keys() == index["weight_map"].keys()
    return result


@pytest.fixture
def preserved_checkpoint(tmp_path):
    tensors = _dense_tensors()
    mapping = _mapping()
    config = {
        "hidden_size": 4,
        "vocab_size": 7,
        "num_hidden_layers": 1,
        "quantization_config": {"quant_method": "fp8", "scale_fmt": "ue8m0"},
        "expert_dtype": "fp4",
    }
    for kind, prefix, scale_code in (("fp8", "fp8", "F32"), ("mxfp4", "expert", "F8_E8M0")):
        quantized, _, _, _ = _quantized_case(kind, scale_code)
        tensors.update(
            {name.replace("quant.", prefix + "."): value for name, value in quantized.items()}
        )
        mapping["rules"].append(
            _rule(prefix, [prefix + ".weight"], ["decoder." + prefix + ".weight"])
        )
    # Even unsupported unmapped byte tensors must be archived, not fed to layouts.
    tensors.update(
        {
            "auxiliary.bytes": torch.tensor([0, 255, 17], dtype=torch.uint8),
            "auxiliary.scale": torch.tensor([1.000013], dtype=torch.float32),
        }
    )
    mapping["quantization"] = {"mxfp4": ["expert.weight"]}
    mapping["ignore"] = {"hf": ["auxiliary.*"]}
    source = _write_hf(tmp_path / "original", tensors, config)
    c = SimpleNamespace(source=source, mapping=_json(tmp_path / "preserve_mapping.json", mapping))
    mcore = _import(c, tmp_path / "preserved", dtype="preserve", max_shard_size="512B")
    return SimpleNamespace(source=source, mcore=mcore, mapping=c.mapping)


def test_preserve_restore_is_byte_exact_including_quantization_and_excluded_tensors(
    tmp_path, preserved_checkpoint
):
    c = preserved_checkpoint
    iteration = c.mcore / "iter_0000000"
    archive = iteration / "hf_source"
    snapshot = _physical_snapshot(c.source)
    assert _physical_snapshot(archive) == snapshot
    manifest = json.loads((iteration / "source_archive.json").read_text())
    assert manifest["physical_tensor_count"] == len(snapshot)
    assert manifest["physical_digests"].keys() == snapshot.keys()
    assert manifest["restoration_requires_unchanged_mapped_values"]
    assert not any(name.startswith("auxiliary.") for name in manifest["logical_tensors"])
    metadata = FileSystemReader(iteration).read_metadata()
    assert metadata.state_dict_metadata["decoder.fp8.weight"].properties.dtype == torch.float32
    assert metadata.state_dict_metadata["decoder.expert.weight"].properties.dtype == torch.float32
    assert metadata.state_dict_metadata["embedding.weight"].properties.dtype == torch.bfloat16
    assert (
        metadata.state_dict_metadata["decoder.final_layernorm.weight"].properties.dtype
        == torch.float32
    )
    assert metadata.state_dict_metadata["decoder.routing.table"].properties.dtype == torch.int32
    assert metadata.state_dict_metadata["decoder.position_ids"].properties.dtype == torch.int64
    reference = iteration / "hf_assets"
    assert not list(reference.glob("*.safetensors"))
    output = tmp_path / "restored"
    assert (
        convert.main(
            _argv(
                "mcore-to-hf",
                c.mcore,
                output,
                reference=reference,
                restore_source=True,
                max_shard_size="128B",
            )
        )
        == 0
    )
    assert _physical_snapshot(output) == snapshot
    for name in ("config.json", "tokenizer_config.json", "chat_template.jinja"):
        assert (output / name).read_bytes() == (c.source / name).read_bytes()
    report = json.loads((output / "conversion_report.json").read_text())
    assert report["source_restoration"]["physical_bytes_identical"]
    assert report["source_restoration"]["mapped_value_checks"] == len(manifest["logical_tensors"])


@pytest.mark.parametrize(
    "key",
    [
        "embedding.weight",
        "output_layer.weight",
        "decoder.final_layernorm.weight",
        "decoder.layers.0.mlp.linear_fc1.weight",
        "decoder.layers.0.mlp.linear_fc2.weight",
        "decoder.layers.0.proj_a.weight",
        "decoder.layers.0.proj_b.weight",
        "decoder.routing.table",
        "decoder.position_ids",
        "decoder.fp8.weight",
        "decoder.expert.weight",
    ],
)
def test_restore_rejects_any_modified_mapped_dcp_tensor(
    tmp_path, preserved_checkpoint, capsys, key
):
    c = preserved_checkpoint
    iteration = c.mcore / "iter_0000000"
    metadata = FileSystemReader(iteration).read_metadata()
    state = {
        name: torch.empty(tuple(item.size), dtype=item.properties.dtype)
        for name, item in metadata.state_dict_metadata.items()
        if isinstance(item, TensorStorageMetadata)
    }
    # A real CPU DCP rewrite, not a mock of the converter's value check.
    dcp.load(state, checkpoint_id=iteration, no_dist=True)
    state[key].reshape(-1)[0] += 1
    dcp.save(state, checkpoint_id=iteration, no_dist=True)
    output = tmp_path / "rejected"
    assert (
        convert.main(_argv("mcore-to-hf", c.mcore, output, reference=c.source, restore_source=True))
        == 2
    )
    assert "mapped tensor changed" in capsys.readouterr().err
    assert not output.exists()
    assert not list(tmp_path.glob(".*.incomplete-*"))


def test_restore_rejects_corrupt_excluded_archive_payload(tmp_path, preserved_checkpoint, capsys):
    c = preserved_checkpoint
    archive = c.mcore / "iter_0000000" / "hf_source"
    index = json.loads((archive / "model.safetensors.index.json").read_text())
    path = archive / index["weight_map"]["auxiliary.bytes"]
    with path.open("r+b") as stream:
        length = struct.unpack("<Q", stream.read(8))[0]
        header = json.loads(stream.read(length))
        begin = header["auxiliary.bytes"]["data_offsets"][0]
        stream.seek(8 + length + begin)
        byte = stream.read(1)
        stream.seek(8 + length + begin)
        stream.write(bytes([byte[0] ^ 1]))
    output = tmp_path / "rejected"
    assert (
        convert.main(_argv("mcore-to-hf", c.mcore, output, reference=c.source, restore_source=True))
        == 2
    )
    assert "Corrupted source archive tensor: auxiliary.bytes" in capsys.readouterr().err
    assert not output.exists()
    assert not list(tmp_path.glob(".*.incomplete-*"))


@pytest.mark.parametrize("mode", ["no_archive", "override", "import"])
def test_restore_source_rejects_invalid_modes(tmp_path, dense_checkpoint, capsys, mode):
    c = dense_checkpoint
    output = tmp_path / "rejected"
    if mode == "import":
        args = _argv("hf-to-mcore", c.source, output, c.mapping, restore_source=True)
        message = "only valid for mcore-to-hf"
    else:
        mcore = _import(c, tmp_path / "mcore", dtype="preserve" if mode == "override" else "auto")
        args = _argv(
            "mcore-to-hf",
            mcore,
            output,
            reference=c.source,
            dtype="fp16" if mode == "override" else None,
            restore_source=True,
        )
        message = "requires --dtype auto" if mode == "override" else "created with --dtype preserve"
    assert convert.main(args) == 2
    assert message in capsys.readouterr().err
    assert not output.exists()


@pytest.mark.parametrize("direction", ["hf-to-mcore", "mcore-to-hf"])
@pytest.mark.parametrize("dry_run", [False, True])
def test_fp8_conversion_requires_cuda_before_creating_output(
    tmp_path, dense_checkpoint, monkeypatch, capsys, direction, dry_run
):
    c = dense_checkpoint
    source = c.source if direction == "hf-to-mcore" else _import(c, tmp_path / "mcore")

    def forbidden(*args, **kwargs):
        pytest.fail("CPU rejection must not allocate accelerator tensors")

    monkeypatch.setattr(torch.cuda, "_lazy_init", forbidden)
    output = tmp_path / "not-created" / "output"
    options = {"dry_run": True} if dry_run else {}
    assert (
        convert.main(
            _argv(
                direction,
                source,
                output,
                c.mapping,
                reference=c.source if direction == "mcore-to-hf" else None,
                dtype="fp8",
                **options,
            )
        )
        == 2
    )
    assert "--dtype fp8 requires --device cuda" in capsys.readouterr().err
    assert not output.parent.exists()
