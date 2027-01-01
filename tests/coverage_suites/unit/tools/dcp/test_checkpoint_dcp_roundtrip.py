# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Exercise the streaming checkpoint CLI and read its physical shards with PyTorch."""

import json
import shutil
from types import SimpleNamespace

import pytest
import torch
import torch.distributed.checkpoint as dcp
from safetensors.torch import save_file

from tools.checkpoint.hf_mcore_dcp import convert
from tools.checkpoint.hf_mcore_dcp.storage import dcp as dcp_storage
from tools.checkpoint.hf_mcore_dcp.storage.hf import SafetensorReader
from tools.checkpoint.hf_mcore_dcp.storage.metadata import read_mcore_artifacts


@pytest.fixture
def checkpoint(tmp_path, monkeypatch):
    # torchrun launches separate pytest workers. Each uses a private directory
    # and the converter runs serially, without initializing a process group.
    for key in ("WORLD_SIZE", "LOCAL_WORLD_SIZE", "RANK", "LOCAL_RANK"):
        monkeypatch.delenv(key, raising=False)
    source, target = tmp_path / "hf", tmp_path / "mcore"
    source.mkdir()
    (source / "config.json").write_text(json.dumps({"num_attention_heads": 4}))
    (source / "tokenizer.json").write_text('{"version":"1.0"}')
    values = torch.arange(24, dtype=torch.bfloat16).reshape(8, 3)
    weights = {
        "q": values[:4],
        "k": values[4:6],
        "v": values[6:],
        "proj": torch.arange(12, dtype=torch.float32).reshape(3, 4),
        "ids": torch.tensor([1, 7, 5], dtype=torch.int32),
        "bias": torch.zeros(2),
        "unused": torch.tensor([13.0]),
    }
    save_file(weights, source / "model.safetensors")
    mapping = {
        "schema_version": 2,
        "config_map": {"num_attention_heads": "num_attention_heads"},
        "ignore": {"hf": ["unused"]},
        "zero_checks": {"hf": ["bias"]},
        "rules": [
            dict(
                id="qkv",
                hf=["q", "k", "v"],
                mcore=["attention.qkv.weight"],
                op="qkv",
                params={"heads": "$hf.num_attention_heads", "groups": 2},
                extra_state=["attention.qkv._extra_state"],
            ),
            dict(
                id="proj",
                hf=["proj"],
                mcore=["projection.weight"],
                op="permute",
                params={"dims": [1, 0]},
            ),
            dict(id="ids", hf=["ids"], mcore=["token_ids"]),
            dict(
                id="bias",
                hf=["bias"],
                mcore=[],
                generate={"shape": [2], "dtype": "F32", "value": 0},
            ),
        ],
    }
    path = tmp_path / "mapping.json"
    path.write_text(json.dumps(mapping))
    return SimpleNamespace(source=source, target=target, weights=weights, mapping=path)


def to_mcore(checkpoint, *flags, output=None):
    return convert.main(
        [
            "hf-to-mcore",
            "--source",
            str(checkpoint.source),
            "--mapping",
            str(checkpoint.mapping),
            "--max-shard-size",
            "20B",
            "--output",
            str(output or checkpoint.target),
            *flags,
        ]
    )


def to_hf(source, reference, output, *flags):
    return convert.main(
        [
            "mcore-to-hf",
            "--source",
            str(source),
            "--hf-reference",
            str(reference),
            "--max-shard-size",
            "20B",
            "--output",
            str(output),
            *flags,
        ]
    )


def read_hf(path):
    reader = SafetensorReader(path)
    return {k: reader.get_tensor(k) for k in reader.keys}


def test_legacy_dcp_writer_uses_native_default_for_bytes_and_tensors(tmp_path, monkeypatch):
    # Older PyTorch uses an optional safe_tensors flag instead of a serialization format.
    writer = dcp.FileSystemWriter(tmp_path)
    monkeypatch.delattr(writer, "serialization_format", raising=False)
    byte_item = SimpleNamespace(type=dcp_storage.WriteItemType.BYTE_IO)
    tensor_item = SimpleNamespace(type=dcp_storage.WriteItemType.SHARD)
    plan = SimpleNamespace(items=[tensor_item, byte_item], storage_data=SimpleNamespace(prefix="p"))
    resolver = SimpleNamespace(
        resolve_data=lambda item: b"state" if item is byte_item else torch.ones(1)
    )

    def legacy_write(transforms, stream, data, item, storage_key, safe_tensors=False):
        assert safe_tensors is False
        return item.type

    monkeypatch.setattr(dcp_storage, "_write_item", legacy_write)
    assert dcp_storage._write_bucket(writer, plan, resolver) == [byte_item.type, tensor_item.type]


def test_fused_chunks_load_in_pytorch_and_export_without_original_weights(checkpoint, tmp_path):
    c = checkpoint
    assert to_mcore(c, "--dtype", "auto") == 0
    iteration = c.target / "iter_0000000"
    report = json.loads((c.target / "conversion_report.json").read_text())
    stats = report["storage"]
    assert stats["stored_tensor_count"] == 3
    assert stats["stored_chunk_count"] > stats["stored_tensor_count"]
    assert stats["extra_state_count"] == 1
    assert stats["storage_file_count"] == len(list(iteration.glob("*.distcp"))) > 1
    metadata = read_mcore_artifacts(c.target)
    assert metadata["args"]["num_attention_heads"] == 4
    assert metadata["args"]["world_size"] == 1
    assert metadata["args"]["no_save_optim"]
    # A native DCP reader combines multiple physical chunks for each QKV group.
    expected = {
        "attention.qkv.weight": torch.arange(24, dtype=torch.bfloat16).reshape(8, 3)[
            [0, 1, 4, 6, 2, 3, 5, 7]
        ],
        "projection.weight": c.weights["proj"].T,
        "token_ids": c.weights["ids"],
    }
    tensors = {key: torch.empty_like(value).contiguous() for key, value in expected.items()}
    dcp.load(tensors, checkpoint_id=iteration, no_dist=True)
    torch.testing.assert_close(tensors, expected)
    exported = tmp_path / "export"
    reference = iteration / "hf_assets"
    assert not list(reference.glob("*.safetensors"))
    assert to_hf(c.target, reference, exported) == 0
    torch.testing.assert_close(
        read_hf(exported), {k: v for k, v in c.weights.items() if k != "unused"}
    )
    assert (exported / "tokenizer.json").read_bytes() == (c.source / "tokenizer.json").read_bytes()


def test_preserved_archive_restores_excluded_weights_but_rejects_changed_model(
    checkpoint, tmp_path, capsys
):
    c = checkpoint
    assert to_mcore(c, "--dtype", "preserve") == 0
    restored = tmp_path / "restored"
    assert to_hf(c.target, c.source, restored, "--restore-source") == 0
    torch.testing.assert_close(read_hf(restored), c.weights, rtol=0, atol=0)
    # Create a second real checkpoint with updated queries, keeping the old
    # archive beside it as would happen after training.
    updated = tmp_path / "updated"
    save_file({**c.weights, "q": c.weights["q"] + 1}, c.source / "model.safetensors")
    assert to_mcore(c, "--dtype", "auto", output=updated) == 0
    old, new = c.target / "iter_0000000", updated / "iter_0000000"
    shutil.copytree(old / "hf_source", new / "hf_source")
    shutil.copy(old / "source_archive.json", new)
    failed = tmp_path / "invalid"
    assert to_hf(updated, c.source, failed, "--restore-source") == 2
    assert "mapped tensor changed: q" in capsys.readouterr().err
    assert not failed.exists()


def test_plan_checks_shapes_before_rejecting_nonzero_omitted_bias(checkpoint, capsys):
    c = checkpoint
    save_file({**c.weights, "bias": torch.ones(2)}, c.source / "model.safetensors")
    assert to_mcore(c, "--dry-run") == 0
    assert json.loads(capsys.readouterr().out)["value_checks_pending"] == ["bias"]
    assert not c.target.exists()
    assert to_mcore(c) == 2
    assert "Cannot omit a nonzero tensor: bias" in capsys.readouterr().err
    assert not c.target.exists()


def test_rejects_multi_rank_conversion_before_writing(checkpoint, monkeypatch, capsys):
    monkeypatch.setenv("WORLD_SIZE", "2")
    assert to_mcore(checkpoint) == 2
    assert "WORLD_SIZE=2" in capsys.readouterr().err
    assert not checkpoint.target.exists()


def test_truncated_tensor_shard_is_rejected_before_export(checkpoint, tmp_path, capsys):
    c = checkpoint
    assert to_mcore(c) == 0
    iteration = c.target / "iter_0000000"
    metadata = dcp.FileSystemReader(iteration).read_metadata()
    storage = next(
        info for index, info in metadata.storage_data.items() if index.fqn == "projection.weight"
    )
    with (iteration / storage.relative_path).open("r+b") as shard:
        shard.truncate(storage.offset + storage.length - 1)
    output = tmp_path / "export"
    assert to_hf(c.target, c.source, output) == 2
    assert "Invalid DCP byte range" in capsys.readouterr().err
    assert not output.exists()


def test_nonfinite_projection_never_replaces_previous_checkpoint(checkpoint, capsys):
    c = checkpoint
    c.target.mkdir()
    sentinel = c.target / "prior"
    sentinel.write_text("intact")
    c.weights["proj"][0, 0] = torch.inf
    save_file(c.weights, c.source / "model.safetensors")
    assert to_mcore(c, "--overwrite") == 2
    assert "Non-finite or overflowing tensor: proj" in capsys.readouterr().err
    assert sentinel.read_text() == "intact"
    assert not list(c.target.parent.glob(".mcore.incomplete-*"))
