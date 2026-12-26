# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Check topology and numerical decisions with synthetic per-rank measurements."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from megatron.training import global_vars, gpu_sniff_test as sniff


@pytest.mark.parametrize(
    "values,flag",
    [
        ([100.0, 100.0, 100.0, 110.0], False),
        ([100.0, 100.0, 100.0, 111.0], True),
        ([100.0, float("nan"), 100.0, 80.0], True),
        ([float("nan")] * 4, False),
        ([100.0, 120.0, 80.0, 100.0], True),
    ],
)
def test_outlier_threshold_and_rank_mapping(monkeypatch, values, flag):
    def gather(out, item):
        assert item.dtype == torch.float64
        for target, value in zip(out, values, strict=True):
            target.fill_(value)

    log = Mock()
    monkeypatch.setattr(sniff, "logger", log)
    monkeypatch.setattr(
        sniff,
        "dist",
        SimpleNamespace(get_rank=lambda: 0, get_world_size=lambda: 4, all_gather=gather),
    )
    monkeypatch.setattr(
        sniff,
        "torch",
        SimpleNamespace(
            tensor=lambda x, dtype, device: torch.tensor(x, dtype=dtype),
            zeros=lambda n, dtype, device: torch.zeros(n, dtype=dtype),
            float64=torch.float64,
        ),
    )
    assert sniff._gather_and_check("throughput", values[0], ["a", "b", "c", "d"]) == flag
    assert log.warning.called == flag
    if values[-1] == 80.0:
        assert "rank 3 (d)" in log.warning.call_args.args[0]


@pytest.mark.parametrize("rank", range(8))
def test_group_partitions_are_disjoint_and_cover_every_rank(monkeypatch, rank):
    group = Mock(side_effect=tuple)
    monkeypatch.setattr(
        sniff,
        "dist",
        SimpleNamespace(get_rank=lambda: rank, get_world_size=lambda: 8, new_group=group),
    )
    for create, stride in [
        (sniff._create_tp_groups, 1),
        (sniff._create_ep_groups, 1),
        (sniff._create_dp_groups, 4),
    ]:
        group.reset_mock()
        mine = create(4)
        assert rank in mine and mine[1] - mine[0] == stride
        assert sorted(i for c in group.call_args_list for i in c.args[0]) == list(range(8))
        with pytest.raises(AssertionError):
            create(3)


@pytest.mark.parametrize("gating", [{}, {"swiglu": True}, {"gated_linear_unit": True}])
def test_rank_local_feed_forward_gemm_dimensions(monkeypatch, gating):
    settings = SimpleNamespace(
        hidden_size=64,
        ffn_hidden_size=160,
        tensor_model_parallel_size=4,
        micro_batch_size=3,
        seq_length=16,
        **gating,
    )
    monkeypatch.setattr(global_vars, "_GLOBAL_ARGS", settings)
    assert sniff._get_ffn_gemm_shapes() == [
        (48, 80 if gating else 40, 64, "up-proj/fc1"),
        (48, 64, 40, "down-proj/fc2"),
    ]
    settings.hidden_size = None
    assert sniff._get_ffn_gemm_shapes() == []


@pytest.fixture
def clocked(monkeypatch):
    """Report arithmetic only. The event pair always spans 4 ms for two calls."""
    events = [Mock(), Mock()]
    events[0].elapsed_time.return_value = 4.0
    cuda = Mock()
    cuda.Event.side_effect = lambda **options: events[(cuda.Event.call_count - 1) % 2]
    dist = Mock()

    def allocate(*shape, device, dtype):
        assert device == "cuda"
        return torch.ones(*shape, dtype=dtype)

    monkeypatch.setattr(
        sniff,
        "torch",
        SimpleNamespace(
            cuda=cuda,
            randn=allocate,
            empty=allocate,
            empty_like=torch.empty_like,
            mm=torch.mm,
            bfloat16=torch.bfloat16,
        ),
    )
    monkeypatch.setattr(sniff, "dist", dist)
    monkeypatch.setattr(sniff, "WARMUP_ITERS", 1)
    monkeypatch.setattr(sniff, "BENCH_ITERS", 2)
    monkeypatch.setattr(sniff, "MSG_SIZES", [34])
    monkeypatch.setattr(sniff, "STANDARD_GEMM_SHAPES", [(2, 4, 8)])
    return dist


def test_traffic_accounting_truncates_only_sharded_buffers(clocked):
    group = Mock()
    group.size.return_value = 4
    for benchmark, op, wire_bytes, expected in [
        (sniff.bench_all_reduce, clocked.all_reduce, 51, [17]),
        (sniff.bench_reduce_scatter, clocked.reduce_scatter_tensor, 24, [4, 16]),
        (sniff.bench_all_to_all, clocked.all_to_all_single, 24, [16, 16]),
    ]:
        assert benchmark(None) == []
        [(name, gbps)] = benchmark(group)
        assert op.call_count == 3
        assert [t.numel() for t in op.call_args.args] == expected
        assert op.call_args.kwargs == {"group": group}
        assert "size=4" in name
        assert gbps == pytest.approx(wire_bytes / 0.002 / 1e9, abs=1e-15)
    a, b = sniff.bench_gemms([(4, 3, 2, "ffn")])
    assert "ffn" in b[0]
    assert [a[1], b[1]] == pytest.approx([128 / 0.002 / 1e12, 48 / 0.002 / 1e12], abs=1e-16)


@pytest.mark.parametrize("size,rank,partners", [(3, 2, []), (4, 1, [0, 3]), (32, 0, [1, 4, 16])])
def test_pair_selection_uses_global_rank_map_and_waits_for_both_requests(
    clocked, size, rank, partners
):
    import math

    group = Mock()
    group.size.return_value = size
    group.rank.return_value = rank
    clocked.get_process_group_ranks.return_value = list(range(20, 20 + size))
    send, recv = Mock(), Mock()
    clocked.batch_isend_irecv.return_value = [send, recv]
    assert sniff.bench_sendrecv(None) == []
    results = sniff.bench_sendrecv(group)
    if not partners:
        assert len(results) == 1 and math.isnan(results[0][1])
    else:
        assert [v for _, v in results] == pytest.approx([34 / 0.002 / 1e9] * len(partners))
    assert [op.args[2] for op in clocked.P2POp.call_args_list] == [
        20 + i for i in partners for _ in range(6)
    ]
    assert send.wait.call_count == recv.wait.call_count == len(partners) * 3


def test_outlier_in_first_metric_survives_later_normal_values(monkeypatch):
    dist = Mock()
    dist.get_world_size.return_value = 2
    dist.get_rank.return_value = 0
    monkeypatch.setattr(sniff, "dist", dist)
    logger = Mock()
    monkeypatch.setattr(sniff, "logger", logger)
    seen = []

    def check(name, v, hosts):
        assert len(hosts) == 2
        seen.append(name)
        return v < 0

    monkeypatch.setattr(sniff, "_gather_and_check", check)
    metrics = ["gemms", "all_reduce", "reduce_scatter", "all_to_all", "sendrecv"]
    for i, name in enumerate(metrics):
        monkeypatch.setattr(sniff, "bench_" + name, Mock(return_value=[(name, i - 1)]))
    sniff.run_sniff_tests("ep", "dp", "ar", "tp", tag="iteration 7")
    assert seen == metrics
    assert "OUTLIERS DETECTED" in logger.warning.call_args.args[0]
    dist.barrier.assert_called_once_with()
