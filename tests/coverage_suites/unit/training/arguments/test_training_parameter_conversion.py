# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Translate launcher settings into model, optimizer and checkpoint configs."""

import json
import sys
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from megatron.training import argument_utils, arguments, training
from megatron.training.vocab_utils import calculate_padded_vocab_size


@pytest.fixture(name="parsed")
def parsed_fixture(monkeypatch):
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("CUDA_DEVICE_MAX_CONNECTIONS", "1")
    argv = (
        "train_gpt.py --num-layers 4 --hidden-size 128 --num-attention-heads 4 "
        "--seq-length 64 --max-position-embeddings 128 --micro-batch-size 2 "
        "--global-batch-size 8 --train-iters 20 --lr 0.0003 --lr-warmup-iters 2 "
        "--tokenizer-type NullTokenizer --vocab-size 1001 --swiglu "
        "--group-query-attention --num-query-groups 2 "
        "--untie-embeddings-and-output-weights --no-save-optim --no-load-rng "
        "--ddp-bucket-size 4096"
    ).split()
    monkeypatch.setattr(sys, "argv", argv)
    args = arguments.parse_args()
    arguments.validate_args(args)
    args.padded_vocab_size = calculate_padded_vocab_size(args.vocab_size, 128, 1)
    return args


def test_pretrain_container_preserves_model_and_independent_checkpoint_policies(parsed):
    model = argument_utils.hybrid_config_from_args(parsed)
    assert model.seq_length == 128
    assert model.vocab_size == 1024
    assert not model.share_embeddings_and_output_weights
    assert not model.should_pad_vocab
    core = model.transformer
    assert core.actual_vocab_size == 1024
    assert core.num_query_groups == 2 and core.num_attention_heads == 4
    assert core.gated_linear_unit
    x = torch.tensor([-2.0, 0.0, 1.0])
    torch.testing.assert_close(core.activation_func(x), x * x.sigmoid())

    config = argument_utils.pretrain_cfg_container_from_args(parsed, model)
    assert config.model is model
    assert config.train.global_batch_size == 8 and config.train.train_iters == 20
    assert config.scheduler.lr_warmup_iters == 2
    assert config.optimizer.lr == pytest.approx(0.0003)
    assert config.ddp.bucket_size == 4096
    assert not config.checkpoint.save_optim and config.checkpoint.load_optim
    assert config.checkpoint.save_rng and not config.checkpoint.load_rng
    saved = config.to_dict()
    assert saved["model"]["transformer"]["hidden_size"] == 128
    assert saved["checkpoint"]["save_rng"]
    assert not saved["checkpoint"]["load_rng"]
    resumed = deepcopy(config)
    resumed.model.transformer.hidden_size = 256
    resumed.train.train_iters += 10
    assert config.model.transformer.hidden_size == 128
    assert config.train.train_iters == 20


def test_unpadded_vocab_and_ungated_activation(parsed):
    parsed.padded_vocab_size = None
    parsed.group_query_attention = False
    parsed.swiglu = False
    parsed.squared_relu = True
    parsed.bias_gelu_fusion = False
    core = argument_utils.core_transformer_config_from_args(parsed)
    assert core.num_query_groups == 4
    assert not core.gated_linear_unit
    x = torch.tensor([-2.0, 0.0, 3.0])
    torch.testing.assert_close(core.activation_func(x), torch.tensor([0.0, 0.0, 9.0]))
    model = argument_utils.hybrid_config_from_args(parsed, config=core)
    assert model.vocab_size == 1001 and model.should_pad_vocab
    parsed.vocab_size = None
    with pytest.raises(AssertionError, match="vocab-size"):
        argument_utils.hybrid_config_from_args(parsed, config=core)


@pytest.mark.parametrize("graph_mode,gather_at_start", [("local", True), ("full_iteration", False)])
def test_fsdp_avoids_early_parameter_gather_for_full_iteration_graphs(
    parsed, graph_mode, gather_at_start
):
    parsed.use_megatron_fsdp = True
    parsed.cuda_graph_impl = graph_mode
    config = training.get_megatron_ddp_config(parsed)
    assert config.megatron_fsdp_cuda_graph_mode
    assert config.fsdp_all_gather_in_start_param_sync is gather_at_start


def test_heterogeneous_file_reuses_encoded_config_and_reports_mismatches(tmp_path):
    path = tmp_path / "layers.json"
    source = dict(
        hidden_act="silu",
        block_configs=[{"attention": {"n_heads_in_group": n}} for n in (2, None, 2)],
        num_hidden_layers=3,
        hidden_size=128,
        num_attention_heads=4,
        tie_word_embeddings=False,
        rope_theta=10000,
        rope_scaling={"factor": 2.0},
    )
    path.write_text(json.dumps(source))
    args = SimpleNamespace(
        heterogeneous_layers_config_path=str(path),
        heterogeneous_layers_config_encoded_json=None,
        swiglu=True,
        normalization="RMSNorm",
        group_query_attention=True,
        position_embedding_type="rope",
        rotary_percent=1.0,
        use_rope_scaling=True,
        use_rotary_position_embeddings=True,
        num_layers=3,
        hidden_size=128,
        num_attention_heads=4,
        untie_embeddings_and_output_weights=True,
        rotary_base=10000,
        rope_scaling_factor=2.0,
        num_query_groups=2,
    )
    validate = arguments.validate_model_config_args_from_heterogeneous_config
    validate(args)
    assert json.loads(args.heterogeneous_layers_config_encoded_json) == source
    args.heterogeneous_layers_config_path = None
    args.hidden_size = 256
    args.num_query_groups = 4
    with pytest.raises(ValueError, match=r"hidden_size: 256.*128.*num_query_groups: 4.*2"):
        validate(args)
    source["block_configs"][1]["attention"]["n_heads_in_group"] = 4
    args.heterogeneous_layers_config_encoded_json = json.dumps(source)
    with pytest.raises(AssertionError, match="consistent across all layers"):
        validate(args)


@pytest.mark.parametrize(
    "vocab,block,tp,expected", [(512, 128, 4, 512), (513, 128, 4, 1024), (513, 128, 2, 768)]
)
def test_vocabulary_padding_across_tensor_shards(vocab, block, tp, expected):
    assert calculate_padded_vocab_size(vocab, block, tp) == expected


@pytest.mark.parametrize("inputs", [(0, 128, 1), (513, -1, 2), (513, 128, 0)])
def test_vocabulary_rejects_empty_or_invalid_shards(inputs):
    with pytest.raises(ValueError, match="must be positive"):
        calculate_padded_vocab_size(*inputs)
