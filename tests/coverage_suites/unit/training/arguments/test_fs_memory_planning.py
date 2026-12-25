# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.
"""Verify FlagScale capacity estimates against counts and recomputation schedules."""

from types import SimpleNamespace

import pytest

from megatron.training import fs_theoretical_memory_usage as fs


def config(**kwargs):
    values = dict(
        num_layers=8,
        hidden_size=256,
        ffn_hidden_size=1024,
        kv_channels=32,
        num_attention_heads=8,
        num_query_groups=8,
        padded_vocab_size=2048,
        group_query_attention=False,
        multi_latent_attention=False,
        swiglu=False,
        qk_layernorm=False,
        qk_layernorm_hidden_dim=False,
        num_experts=None,
        moe_ffn_hidden_size=512,
        moe_layer_freq=2,
        moe_router_topk=2,
        moe_shared_expert_intermediate_size=None,
        mtp_num_layers=None,
        untie_embeddings_and_output_weights=False,
        use_distributed_optimizer=False,
        tensor_model_parallel_size=1,
        expert_tensor_parallel_size=None,
        expert_model_parallel_size=1,
        pipeline_model_parallel_size=1,
        virtual_pipeline_model_parallel_size=None,
        data_parallel_size=4,
        world_size=4,
        micro_batch_size=2,
        seq_length=128,
        sequence_parallel=False,
        context_parallel_size=1,
        recompute_granularity=None,
        recompute_method=None,
        recompute_num_layers=None,
    )
    return SimpleNamespace(**(values | kwargs))


@pytest.mark.parametrize("sharded,bytes_per_param", [(False, 18), (True, 9)])
def test_dense_parameter_count_includes_biases_of_each_layer_norm(sharded, bytes_per_param):
    args = config(use_distributed_optimizer=sharded)
    # Four square attention projections, two MLP matrices and two affine norms.
    block = 4 * 256**2 + 2 * 256 * 1024 + 4 * 256
    params = 8 * block + 2 * 256 + 2048 * 256
    assert fs.compute_weight_and_optimizer_memory(args) == params * bytes_per_param
    args.untie_embeddings_and_output_weights = True
    assert fs.compute_weight_and_optimizer_memory(args) == (params + 2048 * 256) * bytes_per_param


@pytest.mark.parametrize("pp", [1, 2])
def test_recompute_boundary_and_context_partition(pp):
    args = config(pipeline_model_parallel_size=pp, data_parallel_size=4 // pp)
    baseline = fs.compute_activation_memory(args, 8)
    args.recompute_granularity = "full"
    args.recompute_method = "block"
    args.recompute_num_layers = 8 // pp
    block = fs.compute_activation_memory(args, 8)
    args.recompute_method = "uniform"
    args.recompute_num_layers = 1
    assert block == fs.compute_activation_memory(args, 8) < baseline
    args.recompute_num_layers = 2
    coarser = fs.compute_activation_memory(args, 8)
    assert 0 < coarser < block
    args.context_parallel_size = 2
    assert fs.compute_activation_memory(args, 8) == coarser / 2


@pytest.mark.parametrize("q_rank", [None, 64])
def test_mla_moe_routing_changes_activation_cost_without_adding_expert_weights(q_rank, capsys):
    args = config(
        multi_latent_attention=True,
        q_lora_rank=q_rank,
        kv_lora_rank=64,
        qk_pos_emb_head_dim=16,
        qk_head_dim=32,
        v_head_dim=32,
        qk_layernorm=True,
        num_experts=8,
        moe_shared_expert_intermediate_size=128,
        swiglu=True,
        moe_layer_freq=[0, 1] * 4,
        mtp_num_layers=1,
        moe_router_topk=1,
    )
    params = fs.compute_weight_and_optimizer_memory(args)
    activation = fs.compute_activation_memory(args, 8)
    args.moe_router_topk = 2
    assert fs.compute_weight_and_optimizer_memory(args) == params
    routed = fs.compute_activation_memory(args, 8)
    assert routed > activation
    assert fs.report_theoretical_memory(args, 8, verbose=True) == int((params + routed) / 1024**2)
    report = capsys.readouterr().out
    assert (
        "activated parameters" in report and f"total={(params + routed) / 1024**2:.2f} MB" in report
    )


def test_sequence_parallel_and_gqa_reduce_different_allocations():
    args = config(
        tensor_model_parallel_size=2,
        data_parallel_size=2,
        group_query_attention=True,
        num_query_groups=2,
        qk_layernorm=True,
        recompute_granularity="selective",
    )
    weight = fs.compute_weight_and_optimizer_memory(args)
    activation = fs.compute_activation_memory(args, 8)
    args.sequence_parallel = True
    assert fs.compute_activation_memory(args, 8) < activation
    assert fs.compute_weight_and_optimizer_memory(args) == weight
    args.num_query_groups = 8
    assert (
        fs.compute_weight_and_optimizer_memory(args) - weight == 8 * 2 * 256 * (8 - 2) * 32 * 18 / 2
    )


def test_invalid_expert_schedule_cannot_be_used_to_size_a_job():
    args = config(num_experts=8, moe_layer_freq=[1, 0])
    with pytest.raises(AssertionError):
        fs.compute_weight_and_optimizer_memory(args)
    args.moe_layer_freq = "alternating"
    with pytest.raises(RuntimeError, match="moe-layer-freq"):
        fs.compute_activated_weight_number(args)
