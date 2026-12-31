# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Check the legacy training entry points against files made in this test."""

from argparse import Namespace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from megatron.training import checkpointing as ckpt


@pytest.fixture(name="local_checkpoint")
def local_checkpoint_fixture(monkeypatch, tmp_path):
    args = Namespace(
        save=str(tmp_path),
        load=str(tmp_path),
        async_save=False,
        log_progress=False,
        ckpt_format="torch",
        use_dist_ckpt=False,
        auto_detect_ckpt_format=True,
        use_distributed_optimizer=False,
        data_parallel_random_init=False,
        no_save_optim=False,
        no_save_rng=True,
        no_load_optim=False,
        no_load_rng=True,
        non_persistent_ckpt_type=None,
        non_persistent_global_ckpt_dir=None,
        exit_on_missing_checkpoint=False,
        finetune=False,
        fp16=False,
        bf16=False,
        num_layers=1,
        hidden_size=2,
        num_attention_heads=1,
        add_position_embedding=True,
        vocab_file=None,
        phase_transition_iterations=None,
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=1,
        consumed_train_samples=24,
        consumed_valid_samples=4,
        skipped_train_samples=2,
    )
    groups = SimpleNamespace(
        get_tensor_model_parallel_rank=lambda: 0,
        get_pipeline_model_parallel_rank=lambda: 0,
        get_expert_model_parallel_rank=lambda: 0,
        get_tensor_model_parallel_world_size=lambda: 1,
        get_pipeline_model_parallel_world_size=lambda: 1,
        get_expert_model_parallel_world_size=lambda: 1,
        get_data_parallel_rank=lambda: 0,
        get_expert_data_parallel_rank=lambda: 0,
        get_data_parallel_group=lambda: "data",
        get_tensor_model_parallel_group=lambda: "tensor",
        get_pipeline_model_parallel_group=lambda: "pipeline",
        is_pipeline_first_stage=lambda ignore_virtual: True,
    )
    monkeypatch.setattr(ckpt, "get_args", lambda: args)
    monkeypatch.setattr(ckpt, "mpu", groups)
    monkeypatch.setattr(ckpt, "_CHECKPOINT_VERSION", None)
    monkeypatch.setattr(ckpt, "_LOADED_ITERATION", None)
    monkeypatch.setattr(ckpt, "has_nvidia_modelopt", False)
    monkeypatch.setattr(
        ckpt,
        "cur_platform",
        SimpleNamespace(get_rng_state=torch.get_rng_state, empty_cache=lambda: None),
    )
    monkeypatch.setattr(
        ckpt,
        "tensor_parallel",
        SimpleNamespace(get_cuda_rng_tracker=lambda: SimpleNamespace(get_states=dict)),
    )
    monkeypatch.setattr(
        ckpt, "get_rerun_state_machine", lambda: SimpleNamespace(state_dict=lambda **kwargs: {})
    )
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
    for name in (
        "ft_integration",
        "wandb_utils",
        "on_save_checkpoint_start",
        "on_save_checkpoint_success",
        "update_num_microbatches",
    ):
        monkeypatch.setattr(ckpt, name, Mock())
    return args


class Linear(torch.nn.Linear):
    state_dict_for_save_checkpoint = torch.nn.Linear.state_dict


@pytest.mark.parametrize("legacy_names", [True, False])
def test_restart_restores_optimizer_clock_and_training_progress(
    tmp_path, local_checkpoint, legacy_names
):
    args = local_checkpoint
    model = Linear(2, 1, bias=False)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.2, momentum=0.9)
    optimizer.is_stub_optimizer = False
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 1, gamma=0.5)
    model(torch.tensor([[1.0, -2.0]])).sum().backward()
    optimizer.step()
    scheduler.step()
    saved_weight = model.weight.detach().clone()
    ckpt.save_checkpoint(6, [model], optimizer, scheduler, 8192)
    assert (tmp_path / "latest_checkpointed_iteration.txt").read_text().strip() == "6"
    path = tmp_path / "iter_0000006/mp_rank_00/model_optim_rng.pt"
    assert path.is_file()
    ckpt.wandb_utils.on_save_checkpoint_success.assert_called_once()
    if legacy_names:
        data = torch.load(path, weights_only=False, map_location="cpu")
        data["total_iters"] = data.pop("iteration")
        data["lr_scheduler"] = data.pop("opt_param_scheduler")
        torch.save(data, path)
    with torch.no_grad():
        model.weight.zero_()
    optimizer.state.clear()
    scheduler.last_epoch = 0
    args.consumed_train_samples = args.consumed_valid_samples = args.skipped_train_samples = 0
    allowed = [] if Namespace in torch.serialization.get_safe_globals() else [Namespace]
    with torch.serialization.safe_globals(allowed):
        assert ckpt.load_checkpoint([model], optimizer, scheduler) == (6, 8192)
    torch.testing.assert_close(model.weight, saved_weight)
    torch.testing.assert_close(
        optimizer.state[model.weight]["momentum_buffer"], torch.tensor([[1.0, -2.0]])
    )
    assert optimizer.param_groups[0]["default_config"]
    assert scheduler.last_epoch == 1
    assert (
        args.consumed_train_samples,
        args.consumed_valid_samples,
        args.skipped_train_samples,
    ) == (24, 4, 2)
    ckpt.update_num_microbatches.assert_called_once_with(consumed_samples=24, verbose=True)
    ckpt.ft_integration.on_checkpoint_loaded.assert_called_once_with(is_local_chkpt=False)


def test_pretrained_fallback_loads_nonempty_pipeline_chunks_without_resuming(
    tmp_path, local_checkpoint
):
    args = local_checkpoint
    args.load = str(tmp_path / "missing")
    chunks = [Linear(2, 1, bias=False) for _ in range(3)]
    assert ckpt.load_checkpoint(chunks, None, None) == (0, 0)
    args.pretrained_checkpoint = str(tmp_path)
    with pytest.raises(FileNotFoundError, match="pretrained directory"):
        ckpt.load_checkpoint(chunks, None, None)
    untouched = chunks[1].weight.detach().clone()
    path = tmp_path / "iter_0000012/mp_rank_00/model_optim_rng.pt"
    path.parent.mkdir(parents=True)
    (tmp_path / "latest_checkpointed_iteration.txt").write_text("12")
    data = {
        "iteration": 12,
        "checkpoint_version": 3.0,
        "model0": {"weight": torch.ones(1, 2)},
        "model2": {"weight": torch.zeros(1, 2)},
    }
    torch.save(data, path)
    assert ckpt.load_checkpoint(chunks, None, None) == (0, 0)
    assert args.finetune
    torch.testing.assert_close(chunks[0].weight, torch.ones(1, 2))
    torch.testing.assert_close(chunks[1].weight, untouched)
    torch.testing.assert_close(chunks[2].weight, torch.zeros(1, 2))
    ckpt.update_num_microbatches.assert_not_called()


def test_dataloader_checkpoint_has_one_writer_per_data_rank(
    tmp_path, local_checkpoint, monkeypatch
):
    barrier = Mock()
    monkeypatch.setattr(torch.distributed, "barrier", barrier)
    iterator = SimpleNamespace(iterable=iter([]))
    with pytest.raises(RuntimeError, match="save_state"):
        ckpt.maybe_save_dataloader_state(iterator, 8, str(tmp_path))
    save = Mock(return_value={"offset": 23})
    iterator.iterable = SimpleNamespace(save_state=save)
    ckpt.mpu.get_tensor_model_parallel_rank = lambda: 1
    ckpt.maybe_save_dataloader_state(iterator, 8, str(tmp_path))
    save.assert_not_called()
    ckpt.mpu.get_tensor_model_parallel_rank = lambda: 0
    for rank in [0, 2]:
        ckpt.mpu.get_data_parallel_rank = lambda rank=rank: rank
        ckpt.maybe_save_dataloader_state(iterator, 8, str(tmp_path))
        path = tmp_path / f"iter_0000008/mp_rank_00/train_dataloader_dprank{rank:03d}.pt"
        assert torch.load(path, weights_only=True) == {"dataloader_state_dict": {"offset": 23}}
    assert barrier.call_count == 4 and save.call_count == 2


def test_expert_gradient_file_is_written_only_by_first_replica(tmp_path, local_checkpoint):
    ckpt.mpu.get_pipeline_model_parallel_world_size = lambda: 2
    ckpt.mpu.get_expert_model_parallel_world_size = lambda: 4
    ckpt.mpu.get_pipeline_model_parallel_rank = lambda: 1
    ckpt.mpu.get_expert_model_parallel_rank = lambda: 3
    grads = {"weight": torch.tensor([2.0, 3.0])}
    ckpt.mpu.get_expert_data_parallel_rank = lambda: 1
    ckpt.save_grads(tmp_path, grads, 9, "wgrads")
    assert not list(tmp_path.iterdir())
    ckpt.mpu.get_expert_data_parallel_rank = lambda: 0
    ckpt.save_grads(tmp_path, grads, 9, "wgrads")
    path = tmp_path / "wgrads/iter_0000009/mp_rank_00_001_003.pth"
    torch.testing.assert_close(torch.load(path, weights_only=True), grads)


@pytest.mark.parametrize(
    "fmt,full,expected",
    [
        ("torch_dist", False, "dp_reshardable"),
        ("torch_dist", True, "fully_reshardable"),
        ("fsdp_dtensor", True, "fsdp_dtensor"),
    ],
)
def test_layer_wise_optimizer_uses_distributed_sharding_metadata(fmt, full, expected):
    args = Namespace(
        ckpt_format=fmt,
        use_distributed_optimizer=False,
        use_layer_wise_distributed_optimizer=True,
        dist_ckpt_optim_fully_reshardable=full,
        distrib_optim_fully_reshardable_mem_efficient=True,
    )
    group = object()
    metadata = ckpt._build_sharded_state_dict_metadata(args, dp_cp_group=group)
    assert metadata["dp_cp_group"] is group
    assert metadata["distrib_optim_sharding_type"] == expected
    assert metadata.get("distrib_optim_fully_reshardable_mem_efficient", False) == (
        expected == "fully_reshardable"
    )
    args.use_layer_wise_distributed_optimizer = False
    assert "distrib_optim_sharding_type" not in ckpt._build_sharded_state_dict_metadata(
        args, dp_cp_group=group
    )
