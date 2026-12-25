# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Exercise the Transformers checkpoint message protocol on a tiny local Llama."""

import argparse
import importlib
import json
import sys
from queue import Queue
from types import SimpleNamespace

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from tests.coverage_suites.unit.common.conversion.test_checkpoint_layers import (
    plugin_fixture as plugin_fixture,
)
from tools.checkpoint import saver_transformers


def parse_args():
    # The Megatron CLI normally supplies these defaults and fills in derived
    # training settings. Parse the conversion flags without a training runtime.
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--load")
    parser.add_argument("--num-layers", type=int)
    parser.add_argument("--num-experts", type=int)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--position-embedding-type", default="rope")
    for axis in ("tensor", "pipeline", "expert"):
        parser.add_argument(f"--{axis}-model-parallel-size", type=int, default=1)
    defaults = """
        decoder_first_pipeline_num_layers virtual_pipeline_model_parallel_size kv_channels
        hidden_size num_attention_heads ffn_hidden_size num_query_groups init_method_std
        max_position_embeddings norm_epsilon rotary_base rotary_seq_len_interpolation_factor
        attention_dropout hidden_dropout global_batch_size make_vocab_size_divisible_by
        end_weight_decay lr lr_decay_style min_lr norm_init_weight seed split start_weight_decay
        weight_decay_incr_style
    """
    parser.set_defaults(**dict.fromkeys(defaults.split()))
    parser.set_defaults(
        bert_binary_head=False,
        sequence_parallel=False,
        apply_query_key_layer_scaling=False,
        bias_dropout_fusion=False,
        masked_softmax_fusion=False,
        perform_initialization=False,
        reset_attention_mask=False,
        reset_position_ids=False,
        use_flash_attn=False,
        swiglu=False,
        group_query_attention=False,
        untie_embeddings_and_output_weights=False,
        add_qkv_bias=False,
        mtp_num_layers=0,
    )
    return parser.parse_known_args()[0]


def validate_args(args):
    args.encoder_num_layers = args.num_layers
    args.params_dtype = (
        torch.bfloat16 if args.bf16 else torch.float16 if args.fp16 else torch.float32
    )
    return args


def build_model(dtype, model_path=None, config=None):
    if model_path:
        return LlamaForCausalLM.from_pretrained(model_path, local_files_only=True, dtype=dtype)
    return LlamaForCausalLM(config).to(dtype)


@pytest.fixture
def local_loader(plugin, monkeypatch):
    plugin("llama")
    monkeypatch.setattr(sys, "argv", list(sys.argv))
    for key in ("WORLD_SIZE", "CUDA_DEVICE_MAX_CONNECTIONS"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setitem(
        sys.modules,
        "megatron.training.arguments",
        SimpleNamespace(parse_args=parse_args, validate_args=validate_args),
    )
    monkeypatch.setitem(
        sys.modules,
        "megatron.training.tokenizer.tokenizer",
        SimpleNamespace(vocab_size_with_padding=lambda size, args: 64),
    )
    monkeypatch.setitem(sys.modules, "llama.model", SimpleNamespace(get_hf_model=build_model))
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(41)
        yield importlib.import_module("tools.checkpoint.loader_transformers")


@pytest.mark.parametrize(
    ("precision", "dtype"),
    [("fp32", torch.float32), ("fp16", torch.float16), ("bf16", torch.bfloat16)],
)
def test_loader_saver_preserves_grouped_attention_and_crops_vocabulary(
    local_loader, tmp_path, precision, dtype
):
    source, target = tmp_path / "input", tmp_path / "output"
    model = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=16,
            hidden_size=8,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            intermediate_size=12,
            max_position_embeddings=32,
        )
    )
    model.save_pretrained(source)
    # The converter consumes the legacy torch_dtype spelling and an explicit
    # null rotary scaling setting.
    path = source / "config.json"
    config = json.loads(path.read_text())
    config.update(torch_dtype="float32", rope_scaling=None)
    path.write_text(json.dumps(config))
    parser = argparse.ArgumentParser()
    local_loader.add_arguments(parser)
    args = parser.parse_args(["--true-vocab-size", "13"])
    args.model_type = "llama"
    args.load_dir = str(source)
    queue = Queue()
    local_loader.load_checkpoint(queue, args)
    parser = argparse.ArgumentParser()
    saver_transformers.add_arguments(parser)
    args = parser.parse_args(["--target-params-dtype", precision])
    args.model_type = "llama"
    args.save_dir = str(target)
    saver_transformers.save_checkpoint(queue, args)
    assert queue.get_nowait() == "done" and queue.empty()
    restored = LlamaForCausalLM.from_pretrained(target, local_files_only=True, dtype="auto")
    assert restored.config.vocab_size == 13
    expected = {key: value.to(dtype) for key, value in model.state_dict().items()}
    for key in ("model.embed_tokens.weight", "lm_head.weight"):
        expected[key] = expected[key][:13]
    torch.testing.assert_close(restored.state_dict(), expected, atol=0, rtol=0)
