# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Exercise Megatron's configuration path without creating process groups or a model."""

import sys

import pytest
import torch
import yaml

from megatron.training import arguments, yaml_arguments
from megatron.training.arguments_fs import FSTrainArguments


@pytest.fixture(name="parse")
def parse_fixture(monkeypatch):
    # These are launcher inputs, not the topology of the pytest process group.
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("CUDA_DEVICE_MAX_CONNECTIONS", "1")

    def read(world, *options):
        monkeypatch.setenv("WORLD_SIZE", str(world))
        argv = (
            "train_gpt.py --num-layers 8 --hidden-size 128 --num-attention-heads 4 "
            "--seq-length 128 --max-position-embeddings 128 --micro-batch-size 2 "
            "--train-iters 10 --lr 0.0001 --tokenizer-type NullTokenizer --vocab-size 1024"
        ).split()
        monkeypatch.setattr(sys, "argv", [*argv, *options])
        return arguments.parse_args()

    return read


@pytest.mark.parametrize(
    "world,tp,pp,cp,dp",
    [(1, 1, 1, 1, 1), (2, 1, 1, 1, 2), (2, 2, 1, 1, 1), (2, 1, 2, 1, 1), (16, 2, 2, 2, 2)],
)
def test_batch_defaults_follow_data_parallel_replicas(parse, world, tp, pp, cp, dp):
    args = parse(
        world,
        "--tensor-model-parallel-size",
        str(tp),
        "--pipeline-model-parallel-size",
        str(pp),
        "--context-parallel-size",
        str(cp),
    )
    arguments.validate_args(args)
    assert args.data_parallel_size == dp
    assert args.transformer_pipeline_model_parallel_size == pp
    assert args.expert_tensor_parallel_size == tp
    assert args.global_batch_size == args.eval_global_batch_size == 2 * dp
    assert args.eval_micro_batch_size == 2
    assert not args.overlap_p2p_comm


@pytest.mark.parametrize(
    "world,options,error",
    [
        (2, "--tensor-model-parallel-size 2 --pipeline-model-parallel-size 2", "world size"),
        (2, "--eval-global-batch-size 6", "eval_global_batch_size"),
        (2, "--context-parallel-size 2 --seq-length 126", "seq-length should be a multiple"),
        (2, "--pipeline-model-parallel-size 2 --num-layers 7", "Number of layers"),
        (
            2,
            "--pipeline-model-parallel-size 2 --num-layers-per-virtual-pipeline-stage 3",
            "layers per pipeline stage",
        ),
        (2, "--expert-model-parallel-size 2 --num-experts 3", "Number of experts"),
        (2, "--train-samples 32", "expected iteration-based training"),
    ],
)
def test_invalid_parallel_and_training_inputs(parse, world, options, error):
    args = parse(world, *options.split())
    with pytest.raises(AssertionError, match=error):
        arguments.validate_args(args)


def test_interleaved_schedule_has_one_recompute_row_per_virtual_stage(parse):
    args = parse(
        4,
        "--pipeline-model-parallel-size",
        "2",
        "--num-layers-per-virtual-pipeline-stage",
        "2",
        "--global-batch-size",
        "16",
        "--recompute-granularity",
        "full",
        "--recompute-method",
        "block",
        "--recompute-num-layers",
        "2",
        "--recompute-granularity-per-stage-micro-batch",
        "[2,1,0,3,1]",
        "[2,4,0]",
        "--recompute-method-per-stage-micro-batch",
        "[4,4,1]",
        "--recompute-num-layers-per-stage-micro-batch",
        "[4,2,1,2,2]",
    )
    arguments.validate_args(args)
    assert args.virtual_pipeline_model_parallel_size == 2
    FSTrainArguments(args).post_validate_args()
    assert args.recompute_granularity_per_stage_micro_batch == [[0, 1, 1, 1]] * 2 + [[0] * 4] * 2
    assert args.recompute_method_per_stage_micro_batch == [[1] * 4] * 4
    assert args.recompute_num_layers_per_stage_micro_batch == [[1, 1, 2, 2]] * 4


@pytest.mark.parametrize(
    "plan,error",
    [("[2,3,0]", "nums_micro_batch"), ("[1,4,1]", "sum of axis 0"), ("[2,4,2]", "config-flag")],
)
def test_recompute_plan_requires_valid_flags_and_complete_schedule(parse, plan, error):
    args = parse(
        4,
        "--pipeline-model-parallel-size",
        "2",
        "--global-batch-size",
        "16",
        "--recompute-method-per-stage-micro-batch",
        plan,
    )
    arguments.validate_args(args)
    with pytest.raises(AssertionError, match=error):
        FSTrainArguments(args).post_validate_args()


@pytest.fixture
def yaml_config(tmp_path):
    # A small GPT with two data replicas and two pipeline stages. Use a real
    # YAML file since explicit vs inferred global batches differ in the parser.
    config = {
        "rank": 0,
        "world_size": 4,
        "data_path": "0.7 corpus-a 0.3 corpus-b",
        "model_parallel": {
            "tensor_model_parallel_size": 1,
            "pipeline_model_parallel_size": 2,
            "context_parallel_size": 1,
            "expert_model_parallel_size": 1,
            "tp_comm_overlap": False,
            "sequence_parallel": False,
            "fp16": False,
            "bf16": True,
        },
        "language_model": {
            "num_layers": 8,
            "hidden_size": 128,
            "num_attention_heads": 4,
            "ffn_hidden_size": None,
            "kv_channels": None,
            "activation_func": "swiglu",
            "fp32_residual_connection": True,
            "moe_grouped_gemm": False,
            "num_moe_experts": None,
            "distribute_saved_activations": False,
            "recompute_granularity": None,
        },
        "account_for_embedding_in_pipeline_split": False,
        "micro_batch_size": 2,
        "global_batch_size": None,
        "step_batch_size_schedule": None,
        "num_layers_per_virtual_pipeline_stage": None,
        "overlap_param_gather": False,
        "accumulate_allreduce_grads_in_fp32": False,
        "dataloader_type": None,
        "train_iters": 10,
        "train_samples": None,
        "lr_decay_samples": None,
        "lr_warmup_samples": 0,
        "lr_warmup_fraction": None,
        "encoder_num_layers": None,
        "seq_length": 128,
        "encoder_seq_length": None,
        "decoder_seq_length": None,
        "max_position_embeddings": 128,
        "lr": 0.0001,
        "min_lr": 0.0,
        "save": None,
        "fp16_lm_cross_entropy": False,
        "weight_decay_incr_style": "constant",
        "start_weight_decay": None,
        "end_weight_decay": None,
        "weight_decay": 0.01,
    }

    def load(**updates):
        path = tmp_path / "train.yaml"
        path.write_text(yaml.safe_dump({**config, **updates}))
        return yaml_arguments.load_yaml(path)

    return load


def test_yaml_training_and_eval_defaults(yaml_config):
    args = yaml_arguments.validate_yaml(yaml_config())
    assert args.data_parallel_size == 2
    assert args.global_batch_size == args.eval_global_batch_size == 4
    assert args.eval_micro_batch_size == 2
    assert args.data_path == ["0.7", "corpus-a", "0.3", "corpus-b"]
    assert args.params_dtype == torch.bfloat16
    assert args.accumulate_allreduce_grads_in_fp32
    assert args.ffn_hidden_size == 320
    assert args.kv_channels == 32
    assert args.start_weight_decay == args.end_weight_decay == 0.01


def test_yaml_rejects_ambiguous_batch_schedule(yaml_config):
    args = yaml_config(global_batch_size=8, step_batch_size_schedule=[4, 32, 8])
    with pytest.raises(ValueError, match="step-batch-size-schedule and --global-batch-size"):
        yaml_arguments.validate_yaml(args)


def test_yaml_eval_batch_must_fit_all_replicas(yaml_config):
    args = yaml_config(eval_global_batch_size=6, eval_micro_batch_size=2)
    with pytest.raises(AssertionError, match="eval_global_batch_size"):
        yaml_arguments.validate_yaml(args)
