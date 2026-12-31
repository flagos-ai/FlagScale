# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Check rank layouts, communication validation, and hardware thresholds on CPU."""

import sys
from copy import deepcopy
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from flagscale.runner.elastic import gpu_health_check as health


@pytest.fixture
def dist(monkeypatch):
    group = Mock()
    group.get_backend.return_value = "nccl"
    group.get_rank.return_value = 0
    group.get_world_size.return_value = 1
    group.is_initialized.return_value = True
    group.new_group.side_effect = lambda ranks, backend: (backend, tuple(ranks))
    monkeypatch.setattr(health, "dist", group)
    monkeypatch.setattr(health, "_PARALLEL_STATE", deepcopy(health._PARALLEL_STATE))
    monkeypatch.setattr(health, "_CHECK_RESULTS", deepcopy(health._CHECK_RESULTS))
    monkeypatch.setattr(
        health,
        "_GLOBAL_ARGS",
        SimpleNamespace(
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=1,
            local_rank=0,
            rank=0,
            world_size=1,
            distributed_backend="nccl",
            distributed_timeout_minutes=5,
        ),
    )
    # Keep real tensor operations and comparisons while routing CUDA allocations to CPU.
    monkeypatch.setattr(
        health,
        "torch",
        SimpleNamespace(
            cuda=Mock(),
            device=lambda name: torch.device("cpu"),
            tensor=torch.tensor,
            float32=torch.float32,
            allclose=torch.allclose,
            zeros=torch.zeros,
        ),
    )
    return group


@pytest.mark.parametrize("rank, embedding", [(1, True), (5, False), (9, True)])
def test_parallel_groups_follow_pipeline_stage_and_replica(dist, rank, embedding):
    dist.get_world_size.return_value = 12
    dist.get_rank.return_value = rank
    health.initialize_model_parallel(2, 3)
    state = health._PARALLEL_STATE
    for name, ranks in {
        "data": (rank, rank + 2),
        "tensor": (rank - 1, rank),
        "pipeline": (1, 5, 9),
    }.items():
        assert state[name]["global_ranks"] == list(ranks)
        for backend in ("nccl", "gloo"):
            assert state[name][backend] == (backend, ranks)
    assert state["model"]["nccl"] == ("nccl", (0, 1, 4, 5, 8, 9))
    for backend in ("nccl", "gloo"):
        assert state["embedding"][backend] == ((backend, (1, 9)) if embedding else None)


def test_invalid_topology_fails_before_creating_groups(dist):
    dist.get_world_size.return_value = 10
    with pytest.raises(RuntimeError, match="not divisible"):
        health.initialize_model_parallel(2, 3)
    dist.new_group.assert_not_called()


def test_singleton_groups_require_no_collectives(dist):
    dist.is_initialized.return_value = False
    health.initialize_distributed(0, 1)
    dist.init_process_group.assert_called_once_with(
        backend="nccl",
        world_size=1,
        rank=0,
        timeout=timedelta(minutes=5),
        init_method="env://",
    )
    dist.new_group.assert_called_once_with(ranks=[0], backend="gloo")
    dist.is_initialized.return_value = True
    health.check_communication()
    dist.monitored_barrier.assert_called_with(group=("gloo", (0,)), timeout=timedelta(seconds=60))
    dist.all_reduce.assert_not_called()
    dist.batch_isend_irecv.assert_not_called()
    for key in ("tensor_parallel", "data_parallel", "pipeline_parallel"):
        assert health._CHECK_RESULTS[key]["status"] == "passed"


@pytest.mark.parametrize("failure", [None, "wrong sum", "timeout"])
def test_communication_continues_to_data_and_pipeline_after_tensor_failure(dist, failure):
    dist.get_world_size.return_value = 4
    health._GLOBAL_ARGS.tensor_model_parallel_size = 2
    health.initialize_model_parallel(2, 1)

    def reduce(tensor, op, group):
        if group == ("nccl", (0, 1)):
            if failure == "timeout":
                raise TimeoutError("collective timeout")
            tensor.fill_(0 if failure else 1)
        elif group == ("nccl", (0, 2)):
            tensor.fill_(2)

    dist.all_reduce.side_effect = reduce
    health.check_communication()
    results = health._CHECK_RESULTS
    assert results["data_parallel"]["status"] == "passed"
    assert results["pipeline_parallel"]["status"] == "passed"
    result = results["tensor_parallel"]
    if failure:
        assert result["status"] == "failed"
        assert ("collective timeout" if failure == "timeout" else "TP all_reduce wrong") in result[
            "error"
        ]
    else:
        assert result == {"status": "passed", "error": None}


@pytest.mark.parametrize("bad_peer", [None, 1, 5])
def test_pipeline_validates_global_rank_and_stage_in_both_directions(dist, bad_peer):
    dist.get_world_size.return_value = 6
    dist.get_rank.return_value = 3
    health._GLOBAL_ARGS.pipeline_model_parallel_size = 3
    health.initialize_model_parallel(1, 3)
    dist.P2POp.side_effect = lambda op, tensor, peer, group: (op, tensor, peer, group)
    peers = []

    def exchange(ops):
        received, sent = ops
        op, tensor, peer, group = received
        assert op == dist.irecv and group == ("nccl", (1, 3, 5))
        assert sent[0] == dist.isend and sent[1].tolist() == [3, 1] and sent[3] == group
        peers.append((peer, sent[2]))
        tensor[:] = torch.tensor([peer, -1 if peer == bad_peer else {1: 0, 5: 2}[peer]])
        return [Mock(), Mock()]

    dist.batch_isend_irecv.side_effect = exchange
    if bad_peer is None:
        health.check_pipeline_parallel_group()
    else:
        direction = "forward" if bad_peer == 1 else "backward"
        with pytest.raises(AssertionError, match=f"PP {direction} wrong"):
            health.check_pipeline_parallel_group()
    assert peers == ([(1, 5)] if bad_peer == 1 else [(1, 5), (5, 1)])


@pytest.mark.parametrize("hot, full", [(False, False), (True, False), (False, True), (True, True)])
def test_hardware_thresholds_and_summary(dist, monkeypatch, capsys, hot, full):
    nvml = Mock()
    nvml.nvmlDeviceGetCount.return_value = 2
    nvml.nvmlDeviceGetHandleByIndex.side_effect = lambda index: index
    nvml.nvmlDeviceGetTemperature.side_effect = [90 if hot else 89, 70]
    nvml.nvmlDeviceGetPowerUsage.return_value = 95000
    nvml.nvmlDeviceGetEnforcedPowerLimit.return_value = 100000
    nvml.nvmlDeviceGetMemoryInfo.side_effect = [
        SimpleNamespace(used=10, total=100),
        SimpleNamespace(used=98 if full else 97, total=100),
    ]
    monkeypatch.setitem(sys.modules, "pynvml", nvml)
    health.check_hardware()
    nvml.nvmlShutdown.assert_called_once_with()
    result = health._CHECK_RESULTS["gpu_hardware"]
    assert result["status"] == ("failed" if hot or full else "passed")
    error = result["error"] or ""
    assert ("GPU 0 overheat" in error) is hot
    assert ("GPU 1 memory almost full" in error) is full
    health.log_check_result("gpu_computation", "passed")
    health.print_check_summary()
    output = capsys.readouterr().out
    assert "95.00W / 100.00W" in output
    assert "Tensor Parallel" not in output
    assert ("1 passed, 1 failed" if hot or full else "2 passed, 0 failed") in output


@pytest.mark.parametrize(
    "result",
    [
        1.0,
        float("nan"),
        float("inf"),
        torch.cuda.OutOfMemoryError("oom"),
        RuntimeError("GPU lost"),
        RuntimeError("invalid stride"),
        ValueError("invalid"),
    ],
)
def test_ecc_probe_stops_on_first_invalid_matrix(dist, result):
    ops = health.torch
    ops.cuda.OutOfMemoryError = torch.cuda.OutOfMemoryError
    ops.randn = Mock(return_value=torch.eye(2))
    ops.any, ops.isnan, ops.isinf = torch.any, torch.isnan, torch.isinf
    if isinstance(result, Exception):
        ops.matmul = Mock(side_effect=result)
    else:
        ops.matmul = Mock(side_effect=lambda a, b: (a @ b) * result)
    passed = result == 1.0
    assert health.check_ecc_error() is passed
    assert ops.matmul.call_count == (5 if passed else 1)
    assert ops.cuda.empty_cache.call_count == (5 if passed else 0)


@pytest.mark.parametrize(
    "outcomes", [(True,) * 5, (False, True, True, True, True), (True, True, True, False, False)]
)
def test_computation_requires_all_precisions_and_stress_checks(dist, monkeypatch, outcomes):
    health.torch.double, health.torch.half = torch.double, torch.half
    checks = Mock(side_effect=outcomes[:3])
    monkeypatch.setattr(health, "check_computation_for_different_dtype", checks)
    monkeypatch.setattr(health, "check_computation_endurance", lambda: outcomes[3])
    monkeypatch.setattr(health, "check_ecc_error", lambda: outcomes[4])
    log = Mock()
    monkeypatch.setattr(health, "log_check_result", log)
    assert health.check_computation_single() is all(outcomes)
    assert [c.kwargs["dtype"] for c in checks.call_args_list] == [
        torch.float32,
        torch.double,
        torch.half,
    ]
    log.assert_called_once_with("gpu_computation", "passed" if all(outcomes) else "failed")


def test_sampler_ecc_baseline_survives_failed_query(monkeypatch):
    from flagscale.runner.heartbeat import gpu_health

    def row(corrected, uncorrected):
        return SimpleNamespace(
            stdout=f"0, GPU-A, 01, 535, 40, 15, 100, 512, 60, 100, No, {corrected}, {uncorrected}, No, No, No, None\n"
        )

    query = Mock(side_effect=[row(2, 0), OSError("unavailable"), row(5, 0), row(5, 1)])
    monkeypatch.setattr(gpu_health.subprocess, "run", query)
    sampler = gpu_health.NvidiaSmiHealthSampler(4)
    assert sampler.sample("train", 1)["status"] == "healthy"
    failure = sampler.sample("train", 1)
    assert failure["status"] == "unavailable" and not failure["gpus"]
    assert "OSError" in failure["error"]
    next_sample = sampler.sample("train", 1)
    assert next_sample["status"] == "warning"
    assert next_sample["gpus"][0]["volatile_corrected_ecc_delta"] == 3
    assert sampler.sample("train", 1)["status"] == "unhealthy"
    assert query.call_args.kwargs["timeout"] == 4


def test_collector_writes_last_snapshot_on_termination(monkeypatch, tmp_path):
    import json

    from flagscale.runner.heartbeat import gpu_health

    out = tmp_path / "nested" / "health.json"
    handlers = {}
    monkeypatch.setattr(gpu_health.signal, "signal", handlers.__setitem__)

    def stop_and_sample(self, run_id, node_rank):
        handlers[gpu_health.signal.SIGTERM](None, None)
        return dict(run_id=run_id, node_rank=node_rank, status="healthy")

    monkeypatch.setattr(gpu_health.NvidiaSmiHealthSampler, "sample", stop_and_sample)
    argv = [
        "collector",
        "--output-file",
        str(out),
        "--run-id",
        "job",
        "--node-rank",
        "2",
        "--nice",
        "0",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(gpu_health.logging, "basicConfig", Mock())
    assert gpu_health.main() == 0
    assert json.loads(out.read_text()) == dict(run_id="job", node_rank=2, status="healthy")
    assert list(out.parent.iterdir()) == [out]
    argv.extend(["--interval", "0"])
    with pytest.raises(SystemExit, match="greater than zero"):
        gpu_health.main()
