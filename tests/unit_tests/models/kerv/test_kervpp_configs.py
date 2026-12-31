# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.

"""Check the FlagScale-to-model argument boundary without accelerator SDKs."""

import runpy
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from flagscale.models.kerv.entrypoint import load_kerv_task_config, run_kerv_entrypoint

EXAMPLES = Path(__file__).resolve().parents[4] / "examples" / "kerv"


def _arguments(tmp_path, monkeypatch, model, platform=None):
    checkpoint = tmp_path / "test checkpoint"
    if platform is None:
        monkeypatch.delenv("FS_PLATFORM", raising=False)
    else:
        monkeypatch.setenv("FS_PLATFORM", platform)
    for key, value in {
        "KERV_MODEL": model,
        "KERV_EXAMPLE_ROOT": str(EXAMPLES),
        "KERV_DEVICE_INDEX": "2",
        "KERV_BASE_CHECKPOINT": str(checkpoint),
        "KERV_MAX_EPISODE_STEPS": "6",
        "KERV_OUTPUT_ROOT": str(tmp_path),
        "KERV_SEED": "7",
    }.items():
        monkeypatch.setenv(key, value)
    with initialize_config_dir(version_base=None, config_dir=str(EXAMPLES / "conf")):
        config = compose(config_name="kervpp")
        OmegaConf.resolve(config)
    assert config.experiment.task.entrypoint == "flagscale/inference/inference_kerv.py"
    assert config.experiment.envs.FS_PLATFORM == (platform or "")
    # FlagScale writes just the inference section to the per-worker config.
    path = tmp_path / "worker.yaml"
    OmegaConf.save(config.inference, path)
    task = load_kerv_task_config(path)
    assert task.entrypoint == f"run_{model}.py"
    argv = run_kerv_entrypoint(task, dry_run=True)
    assert "--platform" not in argv
    parse = runpy.run_path(str(EXAMPLES / task.entrypoint))["parse_args"]
    return parse(argv)


@pytest.mark.parametrize("platform", ["npu", "cuda", "musa", None])
@pytest.mark.parametrize("model", ["openvla", "univla"])
def test_kervpp_model_and_platform(tmp_path, monkeypatch, model, platform):
    args = _arguments(tmp_path, monkeypatch, model, platform)
    assert (args.device_index, args.seed) == (2, 7)
    assert args.output_dir == tmp_path / f"kervpp_{model}_{platform or 'auto'}" / "rollout"
    if model == "univla":
        assert args.checkpoint == tmp_path / "test checkpoint"
        assert args.max_steps == 6
    else:
        assert Path(args.pretrained_checkpoint) == tmp_path / "test checkpoint"
        assert args.max_episode_steps == 6


def test_univla_options_reach_worker_with_auto_detection(tmp_path, monkeypatch):
    monkeypatch.setenv("KERV_METAX_FOLDED_GQA", "true")
    monkeypatch.setenv("KERV_METAX_FUSED_SWIGLU", "true")
    monkeypatch.setenv("KERV_METAX_W8A16", "true")
    actual = _arguments(tmp_path, monkeypatch, "univla")
    assert actual.metax_folded_gqa and actual.metax_fused_swiglu and actual.metax_w8a16


def test_openvla_options_reach_worker_with_auto_detection(tmp_path, monkeypatch):
    monkeypatch.setenv("KERV_MUSA_VISION_GRAPH", "true")
    monkeypatch.setenv("KERV_MUSA_RESIDENT_KV", "true")
    actual = _arguments(tmp_path, monkeypatch, "openvla")
    assert actual.musa_vision_graph and actual.musa_resident_kv
