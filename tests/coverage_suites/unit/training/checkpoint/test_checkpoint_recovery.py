# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.
"""Exercise pre-initialization checkpoint discovery and restoration from local files."""

from argparse import Namespace
from pathlib import Path

import pytest
import torch

from megatron.training import checkpointing as ckpt


@pytest.fixture
def load_args(tmp_path, monkeypatch):
    # test_spiky_loss_detector leaves torchrun's default group alive. Metadata
    # lookup before process-group setup must never call a collective on it.
    if torch.distributed.is_initialized():
        monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
    previous = ckpt.get_loaded_iteration()
    try:
        yield Namespace(
            load=str(tmp_path),
            non_persistent_ckpt_type=None,
            non_persistent_global_ckpt_dir=None,
            exit_on_missing_checkpoint=False,
            use_mp_args_from_checkpoint_args=True,
            use_tokenizer_model_from_checkpoint_args=False,
        )
    finally:
        ckpt.set_loaded_iteration(previous)


def write_tracker(root, value):
    root.mkdir(exist_ok=True)
    (root / "latest_checkpointed_iteration.txt").write_text(f"{value}\n")


def test_absent_tracker_only_allows_optional_resume(tmp_path, load_args):
    assert not ckpt.checkpoint_exists(None)
    assert not ckpt.checkpoint_exists(tmp_path)
    original = vars(load_args).copy()
    assert ckpt.load_args_from_checkpoint(load_args) is load_args
    assert vars(load_args) == original
    load_args.exit_on_missing_checkpoint = True
    with pytest.raises(SystemExit):
        ckpt.load_args_from_checkpoint(load_args)


@pytest.mark.parametrize("value", ["", "42x", "Release"])
def test_malformed_tracker_must_not_restart_training(tmp_path, load_args, value):
    write_tracker(tmp_path, value)
    with pytest.raises(SystemExit):
        ckpt.load_args_from_checkpoint(load_args)


def test_negative_iteration_is_invalid(tmp_path, load_args):
    write_tracker(tmp_path, -1)
    with pytest.raises(AssertionError, match="error parsing metadata file"):
        ckpt.load_args_from_checkpoint(load_args)


def test_missing_or_unrecognized_iteration_is_not_a_fresh_start(tmp_path, load_args):
    write_tracker(tmp_path, 17)
    with pytest.raises(FileNotFoundError, match="iter_0000017"):
        ckpt.load_args_from_checkpoint(load_args)
    (tmp_path / "iter_0000017").mkdir()
    with pytest.raises(NotImplementedError, match="unknown checkpoint format"):
        ckpt.load_args_from_checkpoint(load_args)


@pytest.mark.parametrize("shard", ["mp_rank_00", "mp_rank_00_000", "mp_rank_00_000_000"])
def test_release_discovers_parallel_shards(tmp_path, load_args, shard):
    write_tracker(tmp_path, "release")
    assert ckpt.checkpoint_exists(tmp_path)
    assert Path(ckpt.get_load_checkpoint_path_by_args(load_args)) == tmp_path / "release"
    payload = tmp_path / "release" / shard / "model_optim_rng.pt"
    payload.parent.mkdir(parents=True)
    torch.save({"weights": torch.tensor([1.0, 2.0])}, payload)
    state, path, release, kind = ckpt._load_base_checkpoint(str(tmp_path), load_args, rank0=True)
    assert release and kind == ckpt.CheckpointType.LEGACY
    assert Path(path) == payload
    torch.testing.assert_close(state["weights"], torch.tensor([1.0, 2.0]))
    assert Path(ckpt.get_distributed_optimizer_checkpoint_name(path)) == payload.with_name(
        "distrib_optim.pt"
    )


def test_corrupted_model_shard_aborts_load(tmp_path, load_args):
    write_tracker(tmp_path, 12)
    payload = tmp_path / "iter_0000012/mp_rank_00/model_optim_rng.pt"
    payload.parent.mkdir(parents=True)
    payload.write_bytes(b"incomplete model")
    with pytest.raises(SystemExit):
        ckpt.load_args_from_checkpoint(load_args)


@pytest.mark.parametrize("version", [2.0, 3.0])
def test_explicit_step_restores_model_and_legacy_arguments(tmp_path, load_args, version):
    write_tracker(tmp_path, 20)
    load_args.ckpt_step = 7
    load_args.tokenizer_model = "local-tokenizer"
    load_args.hidden_size = 512
    load_args.tensor_model_parallel_size = None
    saved = Namespace(
        num_layers=8,
        hidden_size=256,
        disable_bias_linear=True,
        apply_layernorm_rms=True,
        tokenizer_model="previous-cluster-tokenizer",
    )
    if version < 3:
        saved.model_parallel_size = 2
    else:
        saved.tensor_model_parallel_size = 2
        saved.pipeline_model_parallel_size = 4
        saved.expert_model_parallel_size = 2
        saved.num_experts = 8
        saved.moe_ffn_hidden_size = 1024
    payload = tmp_path / "iter_0000007/mp_rank_00/model_optim_rng.pt"
    payload.parent.mkdir(parents=True)
    torch.save({"iteration": 7, "checkpoint_version": version, "args": saved}, payload)
    assert Path(ckpt.get_load_checkpoint_path_by_args(load_args)) == payload.parents[1]
    # Only this test's own file contains an argparse.Namespace, required by
    # historical checkpoints under PyTorch's weights-only loader.
    allowed = [] if Namespace in torch.serialization.get_safe_globals() else [Namespace]
    with torch.serialization.safe_globals(allowed):
        restored, _ = ckpt.load_args_from_checkpoint(load_args)
    assert restored.iteration == ckpt.get_loaded_iteration() == 7
    assert restored.num_layers == 8 and restored.hidden_size == 512
    assert restored.tokenizer_model == "local-tokenizer"
    assert restored.normalization == "RMSNorm" and restored.add_bias_linear is False
    assert restored.tensor_model_parallel_size == 2
    if version < 3:
        assert restored.moe_ffn_hidden_size is None
    else:
        assert restored.pipeline_model_parallel_size == 4
        assert restored.expert_model_parallel_size == 2
        assert restored.moe_ffn_hidden_size == 1024


def test_non_persistent_tracker_cannot_point_to_release(tmp_path, load_args):
    load_args.non_persistent_ckpt_type = "global"
    scratch = tmp_path / "non_persistent"
    assert ckpt._get_non_persistent_iteration(scratch, load_args) == -1
    write_tracker(scratch, 5)
    assert ckpt._get_non_persistent_iteration(scratch, load_args) == 5
    write_tracker(scratch, "release")
    with pytest.raises(RuntimeError, match="release checkpoint"):
        ckpt._get_non_persistent_iteration(scratch, load_args)


def test_retention_keeps_latest_numeric_iterations_and_release(tmp_path, load_args):
    for name in ("iter_1", "iter_2", "iter_10", "iter_11", "release"):
        (tmp_path / name).mkdir()
    write_tracker(tmp_path, 11)
    ckpt.cleanup_old_non_persistent_checkpoint(tmp_path, leave_ckpt_num=2)
    assert {path.name for path in tmp_path.iterdir()} == {
        "iter_10",
        "iter_11",
        "release",
        "latest_checkpointed_iteration.txt",
    }
