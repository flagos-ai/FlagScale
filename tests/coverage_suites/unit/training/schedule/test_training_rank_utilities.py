# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Verify CPU reductions, rank ownership and instrumentation across pipeline layouts."""

from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
import torch
from torch.distributed.tensor import Partial, Replicate, Shard

from megatron.training.utils import common_utils as utils


def test_sharded_norm_reduces_only_partitioned_axes_including_empty_shards(monkeypatch):
    class MeshSpec:
        def __init__(self, placements):
            self.placements = placements
            self.device_mesh = SimpleNamespace(get_all_groups=lambda: ("rows", "columns"))

        def local(self, values):
            return SimpleNamespace(
                _spec=self, _local_tensor=torch.tensor(values, dtype=torch.float)
            )

    def cpu_norm(kernel, overflow, inputs, per_tensor):
        assert all(t.numel() > 0 for t in inputs[0])
        return torch.linalg.vector_norm(torch.cat(inputs[0])).reshape(1), None

    calls = []

    def reduce(value, op, group):
        assert op == torch.distributed.ReduceOp.SUM
        calls.append((group, value.item()))
        value.add_({"rows": 12**2, "columns": 5**2}[group])

    monkeypatch.setattr(utils, "cur_platform", SimpleNamespace(device_name=lambda: "cpu"))
    monkeypatch.setattr(utils, "multi_tensor_applier", cpu_norm)
    monkeypatch.setattr(torch.distributed, "all_reduce", reduce)
    rows = MeshSpec([Shard(0), Replicate()])
    columns = MeshSpec([Replicate(), Shard(0)])
    replicas = MeshSpec([Replicate(), Replicate()])
    local = [
        rows.local([3]),
        rows.local([4]),
        rows.local([]),
        columns.local([]),
        replicas.local([2]),
    ]
    norm = utils.calc_dtensor_params_l2_norm(local)
    assert norm**2 == pytest.approx(3**2 + 4**2 + 12**2 + 5**2 + 2**2)
    assert calls == [("rows", 25), ("columns", 0)]
    with pytest.raises(RuntimeError, match="Unsupported placement"):
        utils.calc_dtensor_params_l2_norm([MeshSpec([Partial(), Replicate()]).local([1])])


def test_fsdp_rejects_unsharded_parameters_after_stopping_communication(monkeypatch):
    model = torch.nn.Linear(2, 2)
    model.stop_communication = Mock()
    monkeypatch.setattr(utils, "get_args", lambda: SimpleNamespace(use_megatron_fsdp=True))
    with pytest.raises(RuntimeError, match="weight is not a DTensor"):
        utils.calc_params_l2_norm(model)
    model.stop_communication.assert_called_once_with()


def test_data_parallel_mean_is_detached_without_changing_local_gradients(monkeypatch):
    peers = SimpleNamespace(size=lambda: 3)
    monkeypatch.setattr(utils, "mpu", SimpleNamespace(get_data_parallel_group=lambda: peers))

    def reduce(tensor, group):
        assert group is peers and not tensor.requires_grad
        tensor.add_(torch.tensor([8.0, 11.0]))

    monkeypatch.setattr(torch.distributed, "all_reduce", reduce)
    x = torch.tensor(2.0, requires_grad=True)
    losses = [x.square(), x + 5]
    averaged = utils.average_losses_across_data_parallel_group(losses)
    torch.testing.assert_close(averaged, torch.tensor([4.0, 6.0]))
    assert not averaged.requires_grad
    sum(losses).backward()
    assert x.grad.item() == 5 and losses[1].item() == 7


@pytest.mark.parametrize("pipeline,dual,owner", [(1, None, 7), (2, None, 5), (2, 1, 2)])
def test_only_designated_output_rank_prints_pipeline_results(
    monkeypatch, capsys, pipeline, dual, owner
):
    groups = SimpleNamespace(
        get_pipeline_model_parallel_world_size=lambda: pipeline,
        get_dualpipev_pipeline_model_parallel_world_size=lambda: dual,
        get_last_rank_when_using_pipeline=lambda: 5,
        is_pipeline_first_stage=lambda ignore_virtual: ignore_virtual and rank == 2,
    )
    monkeypatch.setattr(utils, "mpu", groups)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_backend", lambda: "gloo")
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 8)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: rank)
    for rank in range(8):
        utils.print_rank_last(f"output {rank}")
    assert capsys.readouterr().out.splitlines() == [f"output {owner}"]


@pytest.mark.parametrize("vp,dual", [(None, None), (1, None), (None, 0), (1, 0)])
def test_pipeline_boundary_respects_explicit_virtual_and_dual_stages(monkeypatch, vp, dual):
    groups = Mock()
    groups.is_pipeline_first_stage.return_value = False
    groups.is_pipeline_last_stage.return_value = True
    monkeypatch.setattr(utils, "mpu", groups)
    assert utils.is_first_or_last_pipeline_stage(vp, dual)
    for probe in (groups.is_pipeline_first_stage, groups.is_pipeline_last_stage):
        probe.assert_called_once_with(
            ignore_virtual=vp is None,
            vp_stage=vp,
            ignore_dualpipev=dual is None,
            dualpipev_stage=dual,
        )


def test_parameter_report_preserves_group_order_and_parallel_flags(monkeypatch, capsys):
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 3)
    weights = torch.nn.Parameter(torch.tensor([-3.0, 4.0]))
    bias = torch.nn.Parameter(torch.tensor([-2.0]))
    weights.tensor_model_parallel = True
    bias.tensor_model_parallel = False
    optimizer = torch.optim.SGD([{"params": [weights]}, {"params": [bias]}], lr=0.1)
    utils.print_params_min_max_norm(SimpleNamespace(optimizer=optimizer), iteration=11)
    rows = capsys.readouterr().out.strip().splitlines()[1:]
    assert [[float(x) for x in row.split(",")] for row in rows] == [
        [11, 3, 1, 1, -3, 4, 5],
        [11, 3, 2, 0, -2, -2, 2],
    ]


def test_nested_profiling_unwinds_timers_on_failed_batch(monkeypatch):
    events = Mock()
    monkeypatch.setattr(utils, "cur_platform", events)
    monkeypatch.setattr(utils, "get_timers", lambda: events.timers)
    profile = utils.get_nvtx_range()
    with (
        pytest.raises(ValueError, match="empty batch"),
        profile("train", time=True, log_level=2),
        profile("batch"),
    ):
        raise ValueError("empty batch")
    assert events.mock_calls == [
        call.timers("train", log_level=2),
        call.timers().start(),
        call.range_push("train"),
        call.range_push("batch"),
        call.range_pop(),
        call.range_pop(),
        call.timers("train", log_level=2),
        call.timers().stop(),
    ]
