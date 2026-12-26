# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Replay the source rank's CPU broadcasts on a second tensor-parallel rank."""

from collections import deque
from types import SimpleNamespace

import pytest
import torch

from megatron.training.utils import common_utils as utils


@pytest.mark.parametrize(
    "stage,packed,omitted",
    [
        ("single", False, set()),
        ("first", True, {"labels", "loss_mask"}),
        ("dual", True, set()),
        ("last", True, {"tokens", "position_ids", "cu_seqlens", "max_seqlen"}),
        ("mtp", True, set()),
        ("hybrid", True, set()),
    ],
)
def test_pipeline_stage_receives_only_required_batch_fields(monkeypatch, stage, packed, omitted):
    hybrid = stage == "hybrid"
    args = SimpleNamespace(
        micro_batch_size=1,
        seq_length=4,
        pipeline_model_parallel_size=1 if stage in ("single", "hybrid") else 2,
        hybrid_context_parallel=hybrid,
        create_attention_mask_in_dataloader=not hybrid,
        sft=packed,
    )
    rank = 0
    messages = deque()
    tp_group = object()

    def broadcast(tensor, src, group):
        assert src == 0 and group is tp_group
        if rank == 0:
            messages.append(tensor.clone())
        else:
            source = messages.popleft()
            assert tensor.shape == source.shape and tensor.dtype == source.dtype
            tensor.copy_(source)

    monkeypatch.setattr(utils, "get_args", lambda: args)
    monkeypatch.setattr(utils, "cur_platform", SimpleNamespace(device=lambda: "cpu"))
    monkeypatch.setattr(
        utils,
        "mpu",
        SimpleNamespace(
            get_tensor_model_parallel_rank=lambda: rank,
            get_tensor_model_parallel_src_rank=lambda: 0,
            get_tensor_model_parallel_group=lambda: tp_group,
            is_pipeline_first_stage=lambda: stage in ("first", "dual"),
            is_pipeline_last_stage=lambda: stage in ("last", "mtp"),
            get_dualpipev_pipeline_model_parallel_world_size=lambda: 1 if stage == "dual" else None,
        ),
    )
    monkeypatch.setattr(torch.distributed, "broadcast", broadcast)
    data = {
        "tokens": torch.tensor([[2, 5, 3, 1]]),
        "labels": torch.tensor([[5, 3, 1, 0]]),
        "loss_mask": torch.tensor([[1.0, 0.0, 1.0, 0.0]]),
        "position_ids": torch.tensor([[0, 1, 0, 1]]),
    }
    if hybrid:
        data = {key: value.flatten() for key, value in data.items()}
        data["local_cp_size"] = torch.tensor([2], dtype=torch.int32)
    else:
        data["attention_mask"] = torch.ones((1, 1, 4, 4), dtype=torch.bool).triu(1)
    if packed:
        data["cu_seqlens"] = torch.tensor([[0, 2, 4]], dtype=torch.int32)
        data["max_seqlen"] = torch.tensor([2], dtype=torch.int32)
    sent = utils.get_batch_on_this_tp_rank(iter([data]), mtp_on_this_rank=stage == "mtp")
    rank = 1
    received = utils.get_batch_on_this_tp_rank(None, mtp_on_this_rank=stage == "mtp")
    assert not messages
    assert sent.keys() == received.keys()
    assert {key for key, value in received.items() if value is not None} == data.keys() - omitted
    for key, tensor in data.items():
        torch.testing.assert_close(sent[key], tensor)
        if key not in omitted:
            torch.testing.assert_close(received[key], tensor)


@pytest.fixture
def cpu_reductions(monkeypatch):
    monkeypatch.setattr(utils, "get_device_type_for_comm", lambda group: "cpu")
    monkeypatch.setattr(
        utils, "cur_platform", SimpleNamespace(device=lambda: "cpu", device_name=lambda: "cpu")
    )
    groups = SimpleNamespace(
        get_model_parallel_group=lambda: "dense",
        get_expert_tensor_model_pipeline_parallel_group=lambda: "expert",
        get_engram_model_parallel_group=lambda: "engram",
        get_data_parallel_group=lambda with_context_parallel: (
            "shards" if with_context_parallel else None
        ),
    )
    monkeypatch.setattr(utils, "mpu", groups)
    return groups


@pytest.mark.parametrize("use_master,shared_group", [(False, True), (True, False), (True, True)])
def test_norm_counts_shared_parameters_once_and_reduces_each_shard(
    monkeypatch, cpu_reductions, use_master, shared_group
):
    model = torch.nn.ParameterDict()
    for key, value in (("dense", 1), ("expert", 2), ("engram", 3), ("partition", 4), ("tied", 100)):
        param = torch.nn.Parameter(torch.tensor([value], dtype=torch.bfloat16))
        param.tensor_model_parallel = True
        model[key] = param
    model["tied"].shared = True
    model["expert"].allreduce = model["engram"].allreduce = False
    model["engram"].is_engram_embedding = True
    model["dense"].main_param = torch.tensor([5.0])
    model["expert"].main_param = torch.tensor([6.0])
    model["partition"].main_param = torch.tensor([7.0])
    model["partition"].main_param_sharded = True

    def cpu_norm(kernel, overflow, inputs, per_tensor):
        return torch.linalg.vector_norm(torch.cat(inputs[0])).reshape(1), None

    contributions = {}

    def reduce(tensor, op, group):
        assert op == torch.distributed.ReduceOp.SUM
        contributions[group] = tensor.item()
        if group == "shards":
            tensor.add_(8**2)

    ranks = {"dense": [0, 1], "expert": [0, 1] if shared_group else [0, 2]}
    monkeypatch.setattr(torch.distributed, "get_process_group_ranks", ranks.__getitem__)
    monkeypatch.setattr(torch.distributed, "all_reduce", reduce)
    monkeypatch.setattr(utils, "get_args", lambda: SimpleNamespace(bf16=True))
    monkeypatch.setattr(utils, "multi_tensor_applier", cpu_norm)
    norm = utils.calc_params_l2_norm(model, force_create_fp32_copy=not use_master)
    dense, expert, partition = (5, 6, 7) if use_master else (1, 2, 4)
    assert norm**2 == pytest.approx(dense**2 + expert**2 + partition**2 + 3**2 + 8**2)
    assert contributions["shards"] == (partition**2 if use_master else 0)
    assert contributions["engram"] == 3**2
    if shared_group:
        assert "expert" not in contributions
    else:
        assert contributions["expert"] == expert**2


@pytest.mark.parametrize("groups", [["stage", "bridge"], "stage"])
def test_optimizer_statistics_propagate_across_pipeline_groups(monkeypatch, cpu_reductions, groups):
    cpu_reductions.get_model_parallel_group = lambda: groups
    peer = {"stage": -1, "bridge": -1}

    def reduce(tensor, op, group):
        if op == torch.distributed.ReduceOp.MAX:
            tensor.clamp_min_(peer[group])
        else:
            assert op == torch.distributed.ReduceOp.MIN
            tensor.clamp_max_(peer[group])

    monkeypatch.setattr(torch.distributed, "all_reduce", reduce)
    assert utils.reduce_max_stat_across_model_parallel_group(None) is None
    peer.update(stage=1, bridge=1)
    assert utils.logical_and_across_model_parallel_group(True)
    assert not utils.logical_and_across_model_parallel_group(False)
    target = "bridge" if isinstance(groups, list) else "stage"
    peer[target] = 0
    assert not utils.logical_and_across_model_parallel_group(True)
    peer[target] = 9
    assert utils.reduce_max_stat_across_model_parallel_group(None) == 9
    assert utils.reduce_max_stat_across_model_parallel_group(12) == 12
