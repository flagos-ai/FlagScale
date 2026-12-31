# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Run both sides of MCore's checkpoint queue with a CPU-only Megatron runtime."""

import argparse
import importlib
import sys
from queue import Queue
from types import SimpleNamespace as Namespace
from unittest.mock import Mock

import pytest
import torch

from tests.coverage_suites.unit.common.conversion.test_checkpoint_layers import (
    linear,
    norm,
    plugin_fixture as plugin_fixture,
)
from tools.checkpoint import saver_mcore


def model(tp, layers, pre, post):
    blocks = [
        Namespace(
            self_attention=Namespace(
                linear_qkv=linear(16 // tp, 8), linear_proj=linear(8, 8 // tp)
            ),
            mlp=Namespace(linear_fc1=linear(12 // tp, 8), linear_fc2=linear(8, 6 // tp)),
        )
        for _ in range(layers)
    ]
    result = Namespace(decoder=Namespace(layers=blocks))
    if pre:
        result.embedding = Namespace(word_embeddings=linear(10 // tp, 8))
    if post:
        result.decoder.final_layernorm = norm()
        result.output_layer = linear(10 // tp, 8)
    return result


def write_shards(root):
    # Two physical stages with two interleaved virtual stages each. The queue
    # must visit global layers 0,1,2,3 rather than the on-disk order 0,2,1,3.
    for pp in range(2):
        for tp in range(2):
            chunks = []
            for vp in range(2):
                layer = 2 * vp + pp
                chunk = model(2, 1, layer == 0, layer == 3)
                if layer == 0:
                    chunk.embedding.word_embeddings.weight.fill_(tp + 1)
                if layer == 3:
                    chunk.output_layer.weight.fill_(tp + 3)
                    chunk.decoder.final_layernorm.weight.fill_(7)
                block = chunk.decoder.layers[0]
                base = layer * 10
                block.self_attention.linear_qkv.weight.fill_(base + tp + 1)
                block.self_attention.linear_proj.weight.fill_(base + tp + 3)
                block.mlp.linear_fc1.weight[:3].fill_(base + tp + 5)
                block.mlp.linear_fc1.weight[3:].fill_(base + tp + 7)
                block.mlp.linear_fc2.weight.fill_(base + tp + 9)
                chunks.append(chunk)
            torch.save(chunks, root / f"source-{pp}-{tp}.pt")


@pytest.fixture
def runtime(tmp_path, monkeypatch, plugin):
    # Keep the actual CLI plugins and tensor copy functions. Replace the
    # external framework's process, GPU, and distributed checkpoint boundaries.
    plugin("llama")
    loader = importlib.import_module("tools.checkpoint.loader_mcore")
    monkeypatch.setattr(sys, "argv", list(sys.argv))
    for key in ("WORLD_SIZE", "MASTER_PORT", "MASTER_ADDR", "CUDA_DEVICE_MAX_CONNECTIONS"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(torch.distributed, "init_process_group", Mock())
    monkeypatch.setattr(torch.cuda, "manual_seed", Mock())
    source = Namespace(
        tensor_model_parallel_size=2,
        expert_model_parallel_size=1,
        expert_tensor_parallel_size=2,
        pipeline_model_parallel_size=2,
        virtual_pipeline_model_parallel_size=2,
        context_parallel_size=1,
        num_layers=4,
        hidden_size=8,
        num_attention_heads=4,
        seq_length=16,
        max_position_embeddings=32,
        tokenizer_type="NullTokenizer",
        position_embedding_type="rope",
        iteration=17,
        fp16=False,
        bf16=False,
        params_dtype=torch.float32,
        bert_binary_head=False,
        swiglu=True,
        normalization="RMSNorm",
        untie_embeddings_and_output_weights=True,
        add_bias_linear=False,
        add_qkv_bias=False,
        num_experts=None,
        make_vocab_size_divisible_by=1,
        sequence_parallel=False,
        apply_query_key_layer_scaling=False,
        qk_layernorm=False,
        mtp_num_layers=0,
    )
    mpu = Mock()
    state = Namespace(args=None, pp=0, tp=0, vp=0)
    mpu.set_pipeline_model_parallel_rank.side_effect = lambda rank: setattr(state, "pp", rank)
    mpu.set_tensor_model_parallel_rank.side_effect = lambda rank: setattr(state, "tp", rank)
    mpu.set_virtual_pipeline_model_parallel_rank.side_effect = lambda rank: setattr(
        state, "vp", rank
    )
    mpu.is_pipeline_first_stage.side_effect = lambda: state.pp == 0 and state.vp == 0
    mpu.is_pipeline_last_stage.side_effect = lambda: (
        state.pp == 1 and state.vp == (state.args.virtual_pipeline_model_parallel_size or 1) - 1
    )

    def parse_args():
        if "--load" in sys.argv:
            return Namespace(**vars(source))
        parser = argparse.ArgumentParser()
        for option in ("tensor", "pipeline", "expert", "expert-tensor", "context"):
            flag = option + "-model" if option in ("tensor", "pipeline", "expert") else option
            parser.add_argument(f"--{flag}-parallel-size", type=int)
        parser.add_argument("--num-experts", type=int)
        args, _ = parser.parse_known_args()
        args.virtual_pipeline_model_parallel_size = None
        args.data_parallel_size = 1
        args.mtp_num_layers = 0
        return args

    def set_args(args, build_tokenizer):
        state.args = args
        state.vp = 0

    def build(dtype, pre, post):
        tp = state.args.tensor_model_parallel_size
        count = 1 if state.args.virtual_pipeline_model_parallel_size else 2
        return model(tp, count, pre, post)

    def load(chunks, optimizer, scheduler):
        path = tmp_path / f"source-{state.pp}-{state.tp}.pt"
        stored = torch.load(path, weights_only=False)
        for target, original in zip(chunks, stored, strict=True):
            assert hasattr(target, "embedding") == hasattr(original, "embedding")
            assert hasattr(target, "output_layer") == hasattr(original, "output_layer")
            vars(target).update(vars(original))
        state.args.consumed_train_samples = 128
        state.args.consumed_valid_samples = 16

    def save(iteration, models, optimizer, scheduler, *, pipeline_rank, tensor_rank, **kwargs):
        assert (state.pp, state.tp) == (pipeline_rank, tensor_rank)
        torch.save(models[0], tmp_path / f"output-{iteration}-{pipeline_rank}-{tensor_rank}.pt")

    modules = {
        "llama.model": Namespace(model_type="decoder", get_mg_model=build),
        "megatron.training.arguments": Namespace(
            parse_args=parse_args, validate_args=lambda args: args
        ),
        "megatron.training.global_vars": Namespace(
            set_global_variables=set_args, get_args=lambda: state.args
        ),
        "megatron.training.checkpointing": Namespace(
            load_args_from_checkpoint=lambda args: (args, source),
            load_checkpoint=load,
            save_checkpoint=save,
            get_checkpoint_name=lambda path, iteration: path,
        ),
        "megatron.training.tokenizer.tokenizer": Namespace(
            vocab_size_with_padding=lambda size, args: size
        ),
        "megatron.legacy.model": Namespace(module=Namespace(MegatronModule=Namespace())),
        "megatron.core": Namespace(mpu=mpu),
        "megatron.core.tensor_parallel.random": Namespace(
            get_cuda_rng_tracker=Mock(),
            _DATA_PARALLEL_RNG_TRACKER_NAME="data",
            _EXPERT_PARALLEL_RNG_TRACKER_NAME="expert",
            _MODEL_PARALLEL_RNG_TRACKER_NAME="model",
        ),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    parser = argparse.ArgumentParser()
    loader.add_arguments(parser)
    args = parser.parse_args(["--true-vocab-size", "10"])
    args.model_type = "llama"
    args.load_dir = str(tmp_path)
    return Namespace(loader=loader, args=args, state=state)


def test_virtual_pipeline_queue_merges_tensor_shards(runtime, tmp_path):
    write_shards(tmp_path)
    queue = Queue()
    runtime.loader.load_checkpoint(queue, runtime.args)
    parser = argparse.ArgumentParser()
    saver_mcore.add_arguments(parser)
    args = parser.parse_args(
        ["--target-tensor-parallel-size", "1", "--target-expert-tensor-parallel-size", "1"]
    )
    args.model_type = "llama"
    args.save_dir = str(tmp_path)
    saver_mcore.save_checkpoint(queue, args)
    assert queue.empty()
    assert args.target_pipeline_parallel_size == 2
    assert runtime.state.args.consumed_train_samples == 128
    assert runtime.state.args.consumed_valid_samples == 16
    first, last = [
        torch.load(tmp_path / f"output-17-{pp}-0.pt", weights_only=False) for pp in range(2)
    ]
    assert first.embedding.word_embeddings.weight[:, 0].tolist() == [1] * 5 + [2] * 5
    assert last.output_layer.weight[:, 0].tolist() == [3] * 5 + [4] * 5
    torch.testing.assert_close(last.decoder.final_layernorm.weight, torch.full((8,), 7.0))
    for index, block in enumerate(first.decoder.layers + last.decoder.layers):
        base = index * 10
        assert (
            block.self_attention.linear_qkv.weight[:, 0].tolist() == [base + 1] * 8 + [base + 2] * 8
        )
        assert (
            block.self_attention.linear_proj.weight[0].tolist() == [base + 3] * 4 + [base + 4] * 4
        )
        assert block.mlp.linear_fc1.weight[:, 0].tolist() == [
            base + x for x in (5, 6, 7, 8) for _ in range(3)
        ]
        assert block.mlp.linear_fc2.weight[0].tolist() == [base + 9] * 3 + [base + 10] * 3


def test_loader_signals_exit_before_sending_partial_model(runtime):
    queue = Queue()
    with pytest.raises(FileNotFoundError, match="source-0-0"):
        runtime.loader.load_checkpoint(queue, runtime.args)
    assert queue.get_nowait() == "exit"
    assert queue.empty()
