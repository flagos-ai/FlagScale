# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Run bounded communication diagnostics without asserting a hardware throughput floor."""

import math
import os
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("FLAGSCALE_TEST_PLATFORM") != "ppu" or os.environ.get("WORLD_SIZE") != "2",
    reason="PPU pair required",
)


def test_two_rank_benchmark_reports_and_ffn_dimensions(monkeypatch):
    import torch.distributed as dist

    from megatron.training import global_vars, gpu_sniff_test as sniff
    from tests.unit_tests.test_utilities import Utils

    for key in ("NVTE_FLASH_ATTN", "NVTE_FUSED_ATTN", "NVTE_UNFUSED_ATTN"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(
        global_vars,
        "_GLOBAL_ARGS",
        SimpleNamespace(
            hidden_size=256,
            ffn_hidden_size=512,
            tensor_model_parallel_size=2,
            swiglu=True,
            micro_batch_size=2,
            seq_length=128,
        ),
    )
    monkeypatch.setattr(sniff, "STANDARD_GEMM_SHAPES", [(256, 256, 256)])
    monkeypatch.setattr(sniff, "MSG_SIZES", [1024 * 1024])
    monkeypatch.setattr(sniff, "WARMUP_ITERS", 2)
    monkeypatch.setattr(sniff, "BENCH_ITERS", 4)
    shapes = sniff._get_ffn_gemm_shapes()
    assert [s[:3] for s in shapes] == [(256, 512, 256), (256, 256, 256)]
    Utils.initialize_model_parallel()
    try:
        group = dist.group.WORLD
        hosts = sniff._gather_hostnames()
        assert hosts == ([os.uname().nodename] * 2 if dist.get_rank() == 0 else None)
        assert not sniff._gather_and_check("no samples", float("nan"))
        assert not sniff._gather_and_check("same value", 2.0)
        measures = sniff.bench_gemms(shapes)
        for operation in (
            sniff.bench_all_reduce,
            sniff.bench_reduce_scatter,
            sniff.bench_all_to_all,
            sniff.bench_sendrecv,
        ):
            assert operation(None) == []
            measures.extend(operation(group))
        sniff.run_sniff_tests(group, group, group, group, extra_gemm_shapes=shapes, tag="tiny")
        assert len(measures) >= 7
        assert all(name and math.isfinite(value) and value > 0 for name, value in measures)
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.parametrize("tp,pp,active", [(2, 1, "tensor"), (1, 2, "pipeline"), (1, 1, "data")])
def test_parallel_health_on_isolated_subgroups(tp, pp, active, monkeypatch):
    from copy import deepcopy

    import torch.distributed as dist

    from tests.unit_tests.test_utilities import Utils

    from flagscale.runner.elastic import gpu_health_check as checks

    Utils.initialize_model_parallel()
    state = deepcopy(checks._PARALLEL_STATE)
    monkeypatch.setattr(checks, "_PARALLEL_STATE", state)
    monkeypatch.setattr(checks, "_CHECK_RESULTS", deepcopy(checks._CHECK_RESULTS))
    monkeypatch.setattr(
        checks,
        "_GLOBAL_ARGS",
        SimpleNamespace(
            local_rank=int(os.environ["LOCAL_RANK"]),
            tensor_model_parallel_size=tp,
            pipeline_model_parallel_size=pp,
        ),
    )
    try:
        state["gloo_world"] = dist.new_group(backend="gloo")
        with pytest.raises(RuntimeError, match="not divisible"):
            checks.initialize_model_parallel(2, 2)
        checks.initialize_model_parallel(tp, pp)
        checks.check_communication()
        assert list(state[active]["global_ranks"]) == [0, 1]
        assert dist.get_world_size(state[active]["nccl"]) == 2
        for name in ("tensor_parallel", "data_parallel", "pipeline_parallel"):
            report = checks._CHECK_RESULTS[name]
            assert not report["error"], report
            if dist.get_rank() == 0:
                assert report["status"] == "passed"
    finally:
        for name in ("embedding", "pipeline", "tensor", "model", "data"):
            for key in ("gloo", "nccl"):
                group = state[name].get(key)
                if group is not None:
                    dist.destroy_process_group(group)
        if state["gloo_world"] is not None:
            dist.destroy_process_group(state["gloo_world"])
        Utils.destroy_model_parallel()
