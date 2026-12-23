# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.
"""Lossless source archive beside a *dense*, natively loadable MCore checkpoint.

MXFP4 is not TE NVFP4. Keeping its physical bytes out of the model state avoids
inventing an incompatible quantized parameter schema. Restoration checks all
mapped values before using the archive; it must never overwrite trained weights
with a stale copy of the original HF model.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

from .. import MappingError
from .hf import RawEncoded, SafetensorReader, ShardedSafetensorWriter, copy_hf_assets
from .precision import PrecisionSource

ARCHIVE = "hf_source"
MANIFEST = "source_archive.json"


def tensor_digest(tensor):
    """Include shape and dtype; hash raw bytes, not a lossy floating cast."""
    tensor = tensor.detach().to("cpu").contiguous()
    digest = hashlib.sha256()
    digest.update(str(tensor.dtype).encode())
    digest.update(json.dumps(list(tensor.shape)).encode())
    data = tensor.reshape(-1).view(torch.uint8)
    for start in range(0, data.numel(), 8 * 1024**2):
        digest.update(data[start : start + 8 * 1024**2].numpy().tobytes())
    return digest.hexdigest()


def archive_source(reference, iteration_dir, source, *, max_shard_size):
    """Stream every original physical tensor, including explicitly excluded ones."""
    directory = Path(iteration_dir) / ARCHIVE
    reader = SafetensorReader(reference)
    writer = ShardedSafetensorWriter(directory, max_shard_size)
    codes = reader.tensor_dtypes()
    digests = {}
    for name in sorted(reader.keys):
        code = codes[name]
        if code in {"BF16", "F16", "F32", "I32", "I64", "I8", "U8"}:
            tensor = reader.get_tensor(name)
            writer.add(name, tensor)
        else:
            tensor = reader.get_bytes(name)
            writer.add(name, RawEncoded(tensor, code))
        digests[name] = tensor_digest(tensor)
    writer.finish()
    copy_hf_assets(reference, directory)
    manifest = {
        "schema_version": 1,
        "storage_mode": "dense_dcp_with_original_hf_archive",
        "physical_tensor_count": len(codes),
        "physical_digests": digests,
        "logical_tensors": {
            name: {
                "name": spec.name,
                "shape": list(spec.shape),
                "dtype": spec.dtype,
                "kind": spec.kind,
                "scale": spec.scale,
                "scale_dtype": spec.scale_dtype,
            }
            for name, spec in source.specs.items()
        },
        "restoration_requires_unchanged_mapped_values": True,
    }
    (Path(iteration_dir) / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n")
    return {
        "directory": ARCHIVE,
        "physical_tensor_count": len(codes),
        "preserves_excluded_tensors": True,
        "model_storage": "dense",
    }


def restore_source(context, output):
    """Validate the current MCore values and archive before byte-exact HF export."""
    c = context
    if c.args.dtype != "auto":
        raise MappingError("--restore-source requires --dtype auto (no precision override)")
    iteration = c.reader.directory
    manifest_path = iteration / MANIFEST
    if not manifest_path.is_file():
        raise MappingError("--restore-source requires a checkpoint created with --dtype preserve")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("schema_version") != 1:
        raise MappingError("Unsupported HF source archive schema")
    archive = iteration / ARCHIVE
    reader = SafetensorReader(archive)
    config = json.loads((archive / "config.json").read_text())
    logical = manifest["logical_tensors"]
    physical_names = {n for s in logical.values() for n in (s["name"], s["scale"]) if n}
    canonical_names = {s["name"]: key for key, s in logical.items()}
    mxfp4_names = {s["name"] for s in logical.values() if s["kind"] == "mxfp4"}
    original = PrecisionSource(
        reader,
        config,
        dtype=torch.float32,
        skip=lambda name: name not in physical_names,
        normalize=lambda name: canonical_names.get(name, name),
        mxfp4=lambda name: name in mxfp4_names,
    )
    if set(logical) != set(c.profile.shapes):
        raise MappingError("Source archive and current mapping have different logical coverage")
    checked = set()
    for name, tensor in c.reader.tensors():
        restored = original.get_tensor(name)
        # Apply the exact import transform to the archived value, rather than
        # assuming a BF16 +/-1 inverse is bit-exact.
        if c.adapter and hasattr(c.adapter, "tensor_transforms"):
            transforms = c.adapter.tensor_transforms({"hf": config, "mcore": c.mc}, [name], True)
            if name in transforms:
                restored = transforms[name](restored)
        if tensor_digest(tensor) != tensor_digest(restored):
            raise MappingError(
                f"Cannot restore original HF bytes: mapped tensor changed: {name}; "
                "export trained weights without --restore-source"
            )
        checked.add(name)
    if checked != set(logical):
        raise MappingError("Incomplete source restoration value checks")
    writer = ShardedSafetensorWriter(output, c.shard_size)
    codes = reader.tensor_dtypes()
    if set(codes) != set(manifest["physical_digests"]):
        raise MappingError("Source archive physical coverage changed")
    for name in sorted(reader.keys):
        code = codes[name]
        raw = code not in {"BF16", "F16", "F32", "I32", "I64", "I8", "U8"}
        tensor = reader.get_bytes(name) if raw else reader.get_tensor(name)
        if tensor_digest(tensor) != manifest["physical_digests"][name]:
            raise MappingError(f"Corrupted source archive tensor: {name}")
        writer.add(name, RawEncoded(tensor, code) if raw else tensor)
    writer.finish()
    copy_hf_assets(archive, output)
    c.report["source_restoration"] = {
        "mapped_value_checks": len(checked),
        "physical_tensor_count": len(codes),
        "physical_bytes_identical": True,
    }
