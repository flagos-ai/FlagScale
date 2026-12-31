# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.
"""Check memory budgeting against independent parameter counts and schedule invariants."""

from types import SimpleNamespace

import pytest

from megatron.training.theoretical_memory_usage import (
    compute_activation_memory,
    compute_activation_memory_without_sp,
    compute_weight_and_optimizer_memory,
)


def model(**overrides):
    args = dict(
        num_layers=4,
        hidden_size=64,
        ffn_hidden_size=256,
        padded_vocab_size=512,
        kv_channels=16,
        num_attention_heads=4,
        group_query_attention=False,
        normalization="RMSNorm",
        swiglu=False,
        multi_latent_attention=False,
        num_experts=None,
        moe_shared_expert_intermediate_size=None,
        mtp_num_layers=None,
        untie_embeddings_and_output_weights=False,
        use_distributed_optimizer=False,
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=1,
        expert_tensor_parallel_size=None,
        expert_model_parallel_size=1,
        world_size=4,
        data_parallel_size=4,
        virtual_pipeline_model_parallel_size=None,
        seq_length=128,
        micro_batch_size=2,
    )
    args.update(overrides)
    return SimpleNamespace(**args)


@pytest.mark.parametrize("distributed,bytes_per_weight", [(False, 18), (True, 9)])
def test_dense_training_budget_counts_norms_and_optional_lm_head(distributed, bytes_per_weight):
    # Per block: Q/K/V/out projections, up/down projections, two RMSNorm scales.
    block = 4 * 64**2 + 2 * 64 * 256 + 2 * 64
    embedding = 512 * 64
    count = 4 * block + 64 + embedding
    args = model(use_distributed_optimizer=distributed)
    assert compute_weight_and_optimizer_memory(args) == count * bytes_per_weight
    args.untie_embeddings_and_output_weights = True
    assert compute_weight_and_optimizer_memory(args) == (count + embedding) * bytes_per_weight


def test_grouped_queries_only_shrink_key_and_value_projections():
    dense = compute_weight_and_optimizer_memory(model())
    gqa = compute_weight_and_optimizer_memory(model(group_query_attention=True, num_query_groups=2))
    assert dense - gqa == 4 * 2 * 64 * (4 - 2) * 16 * 18


def test_moe_schedule_and_expert_partition_only_shard_routed_weights():
    args = model(
        num_experts=4,
        moe_layer_freq=2,
        moe_ffn_hidden_size=128,
        moe_router_topk=2,
        swiglu=True,
        add_bias_linear=False,
        moe_shared_expert_intermediate_size=64,
        moe_shared_expert_gate=True,
        mtp_num_layers=1,
    )
    first = compute_weight_and_optimizer_memory(args)
    args.moe_layer_freq = [1, 0, 1, 0]
    assert compute_weight_and_optimizer_memory(args) == first
    args.expert_model_parallel_size = 2
    # Two MoE layers; each rank now holds two fewer experts with gate, up and down weights.
    assert first - compute_weight_and_optimizer_memory(args) == 2 * 2 * 3 * 64 * 128 * 18
    args.moe_layer_freq = [1, 0]
    with pytest.raises(AssertionError, match="Invalid length"):
        compute_weight_and_optimizer_memory(args)


@pytest.mark.parametrize(
    "estimate", [compute_activation_memory, compute_activation_memory_without_sp]
)
def test_pipeline_fill_saturates_and_interleaving_increases_peak(estimate, capsys):
    args = model(pipeline_model_parallel_size=2, data_parallel_size=2)
    peak = estimate(args, None)
    assert estimate(args, 1) == pytest.approx(peak / 2)
    assert estimate(args, 2) == estimate(args, 8) == peak
    args.virtual_pipeline_model_parallel_size = 2
    assert estimate(args, 8, verbose=True) == pytest.approx(peak * 1.25)
    assert "Number of in-flight microbatches: 3" in capsys.readouterr().out


@pytest.mark.parametrize("linear_layers", [0, 2, 4])
def test_ragged_sequence_cost_excludes_padding_and_cross_document_attention(linear_layers):
    from megatron.training.training import num_floating_point_operations as flops

    args = model(
        hybrid_layer_pattern=None,
        moe_ffn_hidden_size=None,
        moe_latent_size=None,
        experimental_attention_variant="gated_delta_net" if linear_layers else None,
        attention_output_gate=False,
        linear_attention_freq=[1] * linear_layers + [0] * (4 - linear_layers),
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=4,
        linear_num_value_heads=4,
        linear_conv_kernel_dim=4,
    )
    full = flops(args, 1)
    assert full == flops(args, 1, 128**2, 128)
    packed = flops(args, 1, 2 * 64**2, 128)
    # Two 64-token documents cannot attend to each other. Only quadratic
    # attention loses FLOPs; linear layers still process the same 128 tokens.
    assert full - packed == (4 - linear_layers) * 6 * 64 * (128**2 - 2 * 64**2)
    assert packed == 2 * flops(args, 1, 64**2, 64)
    if linear_layers == 2:
        args.linear_attention_freq = 2
        assert flops(args, 1) == full
        args.linear_attention_freq = None
        with pytest.raises(ValueError, match="linear_attention_freq"):
            flops(args, 1)
