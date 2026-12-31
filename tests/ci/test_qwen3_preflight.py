# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.
"""CPU checks for the Qwen3 training and benchmark preflight."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
RUNNERS = ROOT / "tests/test_utils/runners"
sys.path.insert(0, str(RUNNERS))
from qwen3_preflight import check_resources


@pytest.fixture
def data(tmp_path):
    tokenizer = tmp_path / "tokenizer"
    tokenizer.mkdir()
    for name in ("qwen.tiktoken", "tokenization_qwen.py", "tokenizer_config.json"):
        (tokenizer / name).write_bytes(b"tokenizer")
    (tmp_path / "data.v1.idx").write_bytes(b"index")
    (tmp_path / "data.v1.bin").write_bytes(b"tokens")
    return {
        "tokenizer": {"tokenizer_path": str(tokenizer)},
        "data_path": str(tmp_path / "data.v1"),
        "data_cache_path": str(tmp_path / "cache" / "indices"),
    }


def test_creates_writable_cache_and_removes_probe(data):
    check_resources(data)
    assert list(Path(data["data_cache_path"]).iterdir()) == []


@pytest.mark.parametrize(
    "asset",
    [
        "tokenizer/qwen.tiktoken",
        "tokenizer/tokenization_qwen.py",
        "tokenizer/tokenizer_config.json",
        "data.v1.idx",
        "data.v1.bin",
    ],
)
def test_missing_asset_reports_path_before_creating_cache(tmp_path, data, asset):
    missing = tmp_path / asset
    missing.unlink()
    with pytest.raises(ValueError, match="mounts") as error:
        check_resources(data)
    assert str(missing) in str(error.value)
    assert not Path(data["data_cache_path"]).exists()


def test_reports_both_missing_mounts(tmp_path, data):
    shutil.rmtree(tmp_path / "tokenizer")
    (tmp_path / "data.v1.idx").unlink()
    with pytest.raises(ValueError, match="mounts") as error:
        check_resources(data)
    assert "tokenizer_config.json" in str(error.value)
    assert "data.v1.idx" in str(error.value)
    assert not Path(data["data_cache_path"]).exists()


def test_empty_input(tmp_path, data):
    (tmp_path / "data.v1.bin").write_bytes(b"")
    with pytest.raises(ValueError, match="data.v1.bin: empty file"):
        check_resources(data)


def test_requires_explicit_cache_path(data):
    del data["data_cache_path"]
    with pytest.raises(ValueError, match="data_cache_path"):
        check_resources(data)


def test_unusable_cache(tmp_path, data):
    (tmp_path / "cache").write_bytes(b"not a directory")
    with pytest.raises(ValueError, match="data_cache_path must be writable") as error:
        check_resources(data)
    assert data["data_cache_path"] in str(error.value)


@pytest.mark.parametrize(
    ("platform", "task", "case", "preflight", "enabled"),
    [
        ("ppu", "train", "0_6b_ppu", True, True),
        ("ppu", "train", "0_6b_ppu", False, False),
        ("ppu", "benchmark", "ppu0_6b_tp1_pp1-reference", True, True),
        ("ppu", "train", "other_case", False, True),
        ("hygon", "train", "0_6b_hygon", True, True),
        ("hygon", "benchmark", "hygon0_6b_tp1_pp1-flagos", True, True),
        ("hygon", "benchmark", "hygon0_6b_tp1_pp1-flagos", True, False),
        ("hygon", "benchmark", "other_case", False, True),
        ("cuda", "train", "0_6b_ppu", False, True),
    ],
)
def test_runner_stops_before_device_wait_for_qwen3_cases(
    tmp_path, platform, task, case, preflight, enabled
):
    runners = tmp_path / "tests/test_utils/runners"
    shutil.copytree(RUNNERS, runners)
    scripts = tmp_path / ".github/scripts"
    scripts.mkdir(parents=True)
    shutil.copy(ROOT / ".github/scripts/set_env_common.sh", scripts)
    platforms = runners.parent / "config/platforms"
    platforms.mkdir(parents=True)
    (platforms / f"{platform}.yaml").write_text(
        f"device_types: [dev]\ndev:\n  tests:\n    functional:\n      {task}:\n        qwen3: [{case}]\n"
    )
    conf = tmp_path / "tests/functional_tests" / task / "qwen3/conf"
    conf.mkdir(parents=True)
    (conf / f"{case}.yaml").write_text("{}")
    # Stop here on every platform; never inspect hardware or launch FlagScale.
    with (runners / "utils.sh").open("a") as stream:
        stream.write('\nwait_for_gpu() { echo "device wait" >&2; return 1; }\n')
    result = subprocess.run(
        [
            "bash",
            str(runners / "run_functional_tests.sh"),
            "--platform",
            platform,
            "--device",
            "dev",
            "--task",
            task,
        ],
        cwd=tmp_path,
        env={
            **os.environ,
            "CI_PYTHON_BIN": sys.executable,
            "HF_HOME": str(tmp_path),
            "FLAGSCALE_PPU_PREFLIGHT": "" if enabled else "0",
            "GITHUB_ENV": "",
        },
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode != 0
    assert ("Qwen3 preflight" in result.stderr) == preflight, result.stderr
    assert ("device wait" in result.stderr) != preflight, result.stderr
