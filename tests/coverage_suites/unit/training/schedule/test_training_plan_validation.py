# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Validate rollout, hybrid pipeline and restart plans without building a model."""

from types import SimpleNamespace

import pytest
import torch

from megatron.training import arguments
from tests.coverage_suites.unit.training.arguments.test_parallel_arguments import (
    parse_fixture as parse_fixture,
)


@pytest.fixture
def plan(parse, monkeypatch):
    monkeypatch.setattr(
        arguments,
        "MultiStorageClientFeature",
        SimpleNamespace(disable=lambda: None, is_enabled=lambda: False),
    )
    monkeypatch.setattr(arguments, "get_device_arch_version", lambda: None)
    monkeypatch.setattr(arguments, "cur_platform", SimpleNamespace(device_name=lambda: "cpu"))

    def configure(world=2, defaults=None, **changes):
        args = parse(world)
        vars(args).update(changes)
        return arguments.validate_args(args, defaults=defaults or {})

    return configure


@pytest.fixture
def rollout(plan):
    def build(**changes):
        settings = dict(
            perform_rl_step=True,
            grpo_group_size=4,
            grpo_prompts_per_step=6,
            grpo_iterations=2,
            rl_partial_rollouts=True,
            inference_dynamic_batching_unified_memory_level=0,
            rl_parallel_generation_tasks=None,
            rl_num_parallel_generations=None,
            rl_num_parallel_generation_batches=None,
            rl_generation_batch_size=None,
            rl_kv_cache_management_mode="persist",
            rl_offload_inference_model_weights_when_idle=False,
            rl_persist_cuda_graphs=False,
            rl_training_cuda_graphs=False,
            rl_use_sequence_packing=False,
            global_batch_size=8,
            save_interval=6,
            exit_interval=12,
        )
        return plan(**(settings | changes))

    return build


@pytest.mark.parametrize(
    "options,tasks,batch",
    [
        ({"rl_num_parallel_generations": 12}, 3, 1),
        ({"rl_parallel_generation_tasks": 3}, 3, 1),
        ({"rl_num_parallel_generation_batches": 3}, 18, 6),
        ({"rl_num_parallel_generation_batches": 3, "rl_generation_batch_size": 2}, 6, 2),
        ({}, 512, 1),
    ],
)
def test_rollout_concurrency_resolves_prompt_groups_and_order(rollout, options, tasks, batch):
    args = rollout(**options)
    assert args.rl_parallel_generation_tasks == tasks
    assert args.rl_generation_batch_size == batch
    assert args.rl_enforce_generation_order == (batch > 1)
    assert args.grpo_samples_per_iteration == 24


@pytest.mark.parametrize(
    "changes,message",
    [
        ({"rl_num_parallel_generations": 5}, "divisible by --grpo-group-size"),
        (
            {"rl_num_parallel_generations": 8, "rl_partial_rollouts": False},
            "requires --rl-partial-rollouts",
        ),
        (
            {"rl_num_parallel_generations": 8, "rl_num_parallel_generation_batches": 1},
            "mutually exclusive",
        ),
        ({"rl_use_sequence_packing": True}, "micro_batch_size must be 1"),
        ({"save_interval": 5}, "save_interval should be divisible"),
        ({"exit_interval": 7}, "exit_interval should be divisible"),
        ({"global_batch_size": 20}, "divisible by global_batch_size"),
        ({"rl_kv_cache_management_mode": "offload"}, "requires --rl-persist-cuda-graphs"),
    ],
)
def test_rollout_rejects_incomplete_groups_and_unsafe_restart_boundaries(rollout, changes, message):
    with pytest.raises(AssertionError, match=message):
        rollout(**changes)


@pytest.mark.parametrize("depth", [None, 1, 2])
def test_hybrid_pipeline_derives_layer_and_prediction_depths_from_pattern(plan, depth):
    args = plan(
        pipeline_model_parallel_size=2,
        hybrid_layer_pattern="M|D|M|D/MM/MM",
        mtp_num_layers=depth,
        position_embedding_type="rope",
        overlap_p2p_comm=True,
    )
    assert args.multi_latent_attention
    assert args.num_layers == args.encoder_num_layers == 4
    assert args.virtual_pipeline_model_parallel_size == 2
    assert args.mtp_num_layers == 2


def test_legacy_hybrid_prediction_pattern_is_expanded_per_depth(plan):
    args = plan(
        pipeline_model_parallel_size=2,
        hybrid_override_pattern="M*M*",
        mtp_hybrid_override_pattern="MM",
        mtp_num_layers=2,
        position_embedding_type="rope",
    )
    assert args.hybrid_layer_pattern == "M*M*/MM/MM"
    assert args.mtp_hybrid_override_pattern is None
    assert args.num_layers == 4
    assert args.virtual_pipeline_model_parallel_size is None


def test_hybrid_segments_reject_competing_pipeline_layouts(plan):
    with pytest.raises(AssertionError, match="evenly divisible"):
        plan(pipeline_model_parallel_size=2, hybrid_layer_pattern="M|D|M")
    with pytest.raises(AssertionError, match="pipeline layout is explicitly defined"):
        plan(
            pipeline_model_parallel_size=2,
            hybrid_layer_pattern="M|D",
            decoder_first_pipeline_num_layers=1,
        )


def test_sample_schedule_sorts_transitions_and_rounds_swiglu_after_scaling(plan):
    args = plan(
        defaults={"multiple_of": 64, "hidden_dim_multiplier": 1.5, "hidden_size": 256},
        train_iters=None,
        train_samples=128,
        lr_warmup_iters=0,
        lr_warmup_samples=0,
        lr_warmup_fraction=0.25,
        phase_transition_iterations="12, 4,8",
        swiglu=True,
        data_path=["local-corpus"],
        split=None,
        sequence_parallel=True,
        recompute_activations=True,
        fp16=True,
        loss_scale=None,
        no_weight_decay_cond_type="apply_wd_to_qk_layernorm",
    )
    assert args.hidden_size == 128 and args.ffn_hidden_size == 512
    assert args.phase_transition_iterations == [4, 8, 12]
    assert args.split == "969, 30, 1"
    assert not args.sequence_parallel and args.recompute_granularity == "selective"
    assert args.params_dtype == torch.float16 and not args.check_for_nan_in_loss_and_grad
    assert args.apply_wd_to_qk_layernorm and args.no_weight_decay_cond_type is None


def test_checkpoint_conversion_and_moe_upcycling_drop_obsolete_state(plan, tmp_path):
    args = plan(
        ckpt_convert_format="torch_dist",
        ckpt_convert_save=str(tmp_path / "converted"),
        load=str(tmp_path / "dense"),
        save=str(tmp_path / "moe"),
        save_interval=2,
        save_retain_interval=4,
        ckpt_format="torch_dist",
        async_save=True,
        use_persistent_ckpt_worker=False,
        moe_use_upcycling=True,
        no_load_optim=False,
        no_load_rng=False,
        num_experts=4,
        moe_router_load_balancing_type=["aux_loss"],
        moe_aux_loss_coeff=[0.02],
    )
    assert args.exit_on_missing_checkpoint and args.no_load_optim and args.no_load_rng
    assert not args.async_save and args.async_strategy == "mcore"
    assert args.moe_router_load_balancing_type == "aux_loss"
    assert args.moe_aux_loss_coeff == 0.02


@pytest.mark.parametrize("optimizer,distributed", [("muon", True), ("dist_muon", False)])
def test_distributed_muon_uses_layer_wise_checkpoint_layout(plan, optimizer, distributed):
    args = plan(
        optimizer=optimizer,
        use_distributed_optimizer=distributed,
        ckpt_format="torch_dist",
        overlap_grad_reduce=True,
        overlap_param_gather=True,
        bf16=True,
        grad_reduce_in_bf16=True,
    )
    assert args.optimizer == "muon" and args.use_layer_wise_distributed_optimizer
    assert not args.use_distributed_optimizer
    assert args.megatron_fsdp_grad_comm_dtype == torch.bfloat16
    assert not args.accumulate_allreduce_grads_in_fp32


def test_megatron_fsdp_requires_shards_for_meta_initialization(plan, monkeypatch):
    monkeypatch.delenv("CUDA_DEVICE_MAX_CONNECTIONS", raising=False)
    settings = dict(
        use_megatron_fsdp=True,
        ckpt_format="fsdp_dtensor",
        init_model_with_meta_device=True,
        use_distributed_optimizer=False,
        nccl_ub=True,
        optimizer="adam",
        check_weight_hash_across_dp_replicas_interval=None,
        use_gloo_process_groups=True,
    )
    with pytest.raises(ValueError, match="no_shard"):
        plan(**settings, data_parallel_sharding_strategy="no_shard")
    args = plan(**settings, data_parallel_sharding_strategy="optim_grads_params")
    assert args.use_distributed_optimizer and args.use_custom_fsdp
    assert args.fsdp_manual_registration and not args.reuse_grad_buf_for_mxfp8_param_ag


@pytest.mark.parametrize(
    "scope,impl,expected_impl,inference",
    [
        ("full", "none", "none", "none"),
        ("full_iteration_inference", "none", "none", "none"),
        ("full_iteration_inference", "local", "local", "block"),
        ("full_iteration", "local", "full_iteration", "none"),
    ],
)
def test_deprecated_graph_scopes_preserve_inference_intent(
    plan, scope, impl, expected_impl, inference
):
    args = plan(
        cuda_graph_scope_deprecated=[arguments._parse_cuda_graph_modules_arg(scope)],
        cuda_graph_modules=[],
        cuda_graph_impl=impl,
        inference_cuda_graph_scope=None,
        inference_dynamic_batching_num_cuda_graphs=-1,
        check_for_nan_in_loss_and_grad=False,
    )
    assert args.cuda_graph_impl == expected_impl
    assert args.inference_cuda_graph_scope.name == inference
    assert args.cuda_graph_modules == []


def test_fim_requires_distinct_source_and_complete_token_configuration(plan):
    settings = dict(
        fim_data=True,
        fim_rate=0.4,
        fim_spm_rate=0.5,
        fim_prefix_token="<prefix>",
        fim_middle_token="<middle>",
        fim_suffix_token="<suffix>",
        fim_pad_token="<pad>",
        fim_eod_token="<eod>",
    )
    with pytest.raises(AssertionError, match="Mock dataset"):
        plan(**settings, mock_data=True)
    with pytest.raises(AssertionError, match="extra tokens"):
        plan(**(settings | {"fim_pad_token": None}))
    args = plan(**settings, train_data_path=["train"], valid_data_path=["valid"])
    assert args.fim_pad_token == "<pad>" and args.fim_rate == 0.4
