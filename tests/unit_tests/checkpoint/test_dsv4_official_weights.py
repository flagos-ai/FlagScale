# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.
"""Opt-in real official tensor tests driven through the public conversion CLI.

Samples whole tensors at layers 0/21/42; never constructs the full model, modifies
source shards, or uses a GPU. Sampled expert fusion uses the same expert_swiglu
layout as the DSv4 profile but is not a full architecture compatibility test.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from tools.checkpoint.hf_mcore_dcp.storage.hf import (
    RawEncoded,
    SafetensorReader,
    ShardedSafetensorWriter,
)
from tools.checkpoint.hf_mcore_dcp.storage.preserved import tensor_digest

ROOT = Path(__file__).resolve().parents[3]
OFFICIAL = os.environ.get("FLAGSCALE_DSV4_REAL_WEIGHTS_DIR")
pytestmark = pytest.mark.skipif(not OFFICIAL, reason="opt-in real official weight samples")


def _independent_decode(reader, name):
    """Independent torch E4M3 decoding and E2M1 nibble/scale arithmetic."""
    codes = reader.tensor_dtypes()
    code = codes[name]
    if code not in {"F8_E4M3", "F8_E4M3FN", "I8", "U8"}:
        return reader.get_tensor(name)
    data = reader.get_bytes(name)
    scale_name = name.removesuffix(".weight") + ".scale"
    scale_code = codes[scale_name]
    if scale_code in {"F8_E8M0", "F8_E8M0FNU", "U8"}:
        encoded = reader.get_bytes(scale_name)
        assert not (encoded == 255).any(), scale_name
        scale = torch.exp2(encoded.float() - 127)
    else:
        scale = reader.get_tensor(scale_name).float()
    if code in {"F8_E4M3", "F8_E4M3FN"}:
        value = data.view(torch.float8_e4m3fn).float()
        multiplier = scale.repeat_interleave(128, 0).repeat_interleave(128, 1)
        return value * multiplier[: value.shape[0], : value.shape[1]]
    # E2M1 bit fields: sign bit, exponent/mantissa encoded by positive LUT.
    unsigned = torch.stack((data & 15, data >> 4), -1).reshape(data.shape[0], -1)
    positive = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    value = positive[(unsigned & 7).long()]
    value = torch.where((unsigned & 8) != 0, -value, value)
    return value * scale.repeat_interleave(32, 1)


def _run(arguments):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4")
    env["PYTHONPATH"] = str(ROOT)
    result = subprocess.run(
        [sys.executable, "-m", "tools.checkpoint.hf_mcore_dcp.convert", *map(str, arguments)],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=240,
    )
    assert result.returncode == 0, result.stdout + "\n" + result.stderr
    return result.stdout


@pytest.fixture(scope="module")
def official_samples(tmp_path_factory):
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "", "Real weight checks must hide all GPUs"
    assert not torch.cuda.is_initialized()
    root = tmp_path_factory.mktemp("dsv4-official-real")
    original = SafetensorReader(OFFICIAL)
    codes = original.tensor_dtypes()
    selected, rules = [], []
    for layer in (0, 21, 42):
        prefix = f"layers.{layer}."
        attention = prefix + "attn.wkv.weight"
        norm = prefix + "attn_norm.weight"
        hc = prefix + "hc_attn_scale"
        selected += [attention, norm, hc]
        for name, target in (
            (attention, f"decoder.layers.{layer}.self_attention.linear_kv_proj.weight"),
            (norm, f"decoder.layers.{layer}.input_layernorm.weight"),
        ):
            rules.append({"id": name, "hf": [name], "mcore": [target]})
        rules.append(
            {
                "id": hc,
                "hf": [hc],
                "mcore": [
                    f"decoder.layers.{layer}.self_attention_hyper_connection.alpha_{part}"
                    for part in ("pre", "post", "res")
                ],
                "op": "split",
                "params": {"axis": 0, "sizes": [1, 1, 1]},
            }
        )
        expert = prefix + "ffn.experts.0."
        selected += [expert + part + ".weight" for part in ("w1", "w3", "w2")]
        rules.append(
            {
                "id": expert + "fc1",
                "hf": [expert + "w1.weight", expert + "w3.weight"],
                "mcore": [f"decoder.layers.{layer}.mlp.experts.experts.linear_fc1.weight"],
                "op": "expert_swiglu",
            }
        )
        rules.append(
            {
                "id": expert + "fc2",
                "hf": [expert + "w2.weight"],
                "mcore": [f"decoder.layers.{layer}.mlp.experts.experts.linear_fc2.weight"],
                "op": "stack",
                "params": {"axis": 0},
            }
        )
    for name, target in (
        ("hc_head_base", "decoder.hc_head_base"),
        ("layers.0.ffn.gate.tid2eid", "decoder.layers.0.mlp.router.tid2eid"),
    ):
        selected.append(name)
        rules.append({"id": name, "hf": [name], "mcore": [target]})
    # Real excluded DSpark tensor: archive restores it but it is not trained.
    auxiliary = "mtp.2.confidence_head.proj.weight"
    selected.append(auxiliary)
    physical = set(selected)
    for name in selected:
        if codes[name] in {"I8", "U8", "F8_E4M3", "F8_E4M3FN"}:
            physical.add(name.removesuffix(".weight") + ".scale")
    source = root / "sample-hf"
    source.mkdir()
    config = json.loads((Path(OFFICIAL) / "config.json").read_text())
    (source / "config.json").write_text(json.dumps(config))
    writer = ShardedSafetensorWriter(source, "32MB")
    physical_hashes = {}
    for name in sorted(physical):
        raw = codes[name] not in {"BF16", "F16", "F32", "I32", "I64", "I8", "U8"}
        tensor = original.get_bytes(name) if raw else original.get_tensor(name)
        physical_hashes[name] = {
            "dtype": codes[name],
            "shape": list(tensor.shape),
            "sha256": tensor_digest(tensor),
        }
        writer.add(name, RawEncoded(tensor, codes[name]) if raw else tensor)
    writer.finish()
    mapping = root / "sample-mapping.json"
    mapping.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "profile": "dsv4-real-sampled",
                "rules": rules,
                "ignore": {"hf": ["mtp.*"]},
                "quantization": {"mxfp4": ["layers.*.ffn.experts.*.w*.weight"]},
            }
        )
    )
    return root, source, mapping, selected, physical_hashes


@pytest.mark.parametrize("mode", ["auto", "fp32", "bf16", "preserve"])
def test_real_tensor_cli_roundtrip(official_samples, mode):
    root, source, mapping, selected, physical_hashes = official_samples
    mcore, exported = root / f"mcore-{mode}", root / f"hf-{mode}"
    _run(
        [
            "hf-to-mcore",
            "--mapping",
            mapping,
            "--source",
            source,
            "--output",
            mcore,
            "--dtype",
            mode,
            "--max-shard-size",
            "32MB",
        ]
    )
    _run(["mcore-to-hf", "--source", mcore, "--hf-reference", source, "--output", exported])
    reference, actual = SafetensorReader(source), SafetensorReader(exported)
    checks = []
    for name in selected:
        if name.startswith("mtp."):
            assert name not in actual.keys
            continue
        expected = _independent_decode(reference, name)
        if mode == "fp32" and expected.dtype in {torch.bfloat16, torch.float16}:
            expected = expected.float()
        elif (
            mode == "bf16"
            and reference.tensor_dtypes()[name] != "F32"
            and expected.is_floating_point()
        ):
            expected = expected.bfloat16()
        value = actual.get_tensor(name)
        assert tensor_digest(value) == tensor_digest(expected), name
        checks.append(
            {
                "name": name,
                "source_dtype": reference.tensor_dtypes()[name],
                "output_dtype": str(value.dtype),
                "shape": list(value.shape),
                "bit_exact_to_independent_decode": True,
                "max_absolute_error_to_fp32": float(
                    (value.float() - _independent_decode(reference, name).float()).abs().max()
                )
                if value.is_floating_point()
                else 0.0,
            }
        )
    report = {
        "mode": mode,
        "logical_value_checks": checks,
        "physical_tensor_count": len(physical_hashes),
    }
    if mode == "preserve":
        restored = root / "hf-restored"
        _run(
            [
                "mcore-to-hf",
                "--source",
                mcore,
                "--hf-reference",
                source,
                "--output",
                restored,
                "--restore-source",
            ]
        )
        restored_reader = SafetensorReader(restored)
        assert restored_reader.keys == set(physical_hashes)
        for name, expected in physical_hashes.items():
            code = restored_reader.tensor_dtypes()[name]
            raw = code not in {"BF16", "F16", "F32", "I32", "I64", "I8", "U8"}
            value = restored_reader.get_bytes(name) if raw else restored_reader.get_tensor(name)
            assert code == expected["dtype"], name
            assert list(value.shape) == expected["shape"], name
            assert tensor_digest(value) == expected["sha256"], name
        report["restored_physical_bytes_identical"] = True
    (root / f"validation-{mode}.json").write_text(json.dumps(report, indent=2))
    print(
        f"{mode}: {len(checks)} real tensor checks passed; report {root / f'validation-{mode}.json'}"
    )
