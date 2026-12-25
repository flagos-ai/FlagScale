# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Two iterations through Megatron's trainer on deterministic, rank-distinct token streams."""

import os
import random
import sys
import warnings
from functools import partial
from pathlib import Path

import numpy as np
import pytest
import torch

from megatron.core import num_microbatches_calculator, rerun_state_machine
from megatron.core.enums import ModelType
from megatron.core.tensor_parallel import random as parallel_random
from megatron.training import arguments, checkpointing, global_vars, training
from megatron.training.initialize import _set_random_seed


@pytest.fixture
def tiny_gpt(monkeypatch, tmp_path):
    from tests.unit_tests.test_utilities import Utils

    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[5] / "flagscale/train/megatron")
    )
    with warnings.catch_warnings():
        from flagscale.train.megatron import train_gpt

    for key in ("NVTE_FLASH_ATTN", "NVTE_FUSED_ATTN", "NVTE_UNFUSED_ATTN"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("CUDA_DEVICE_MAX_CONNECTIONS", "1")
    monkeypatch.setattr(
        sys,
        "argv",
        (
            "train_gpt.py --num-layers 1 --hidden-size 128 --num-attention-heads 4 "
            "--seq-length 16 --max-position-embeddings 16 --micro-batch-size 1 "
            "--global-batch-size 4 --train-iters 2 --eval-interval 2 --eval-iters 1 "
            "--lr 0.0003 --tokenizer-type NullTokenizer --vocab-size 128 "
            "--hidden-dropout 0 --attention-dropout 0 --log-interval 1 "
            "--ckpt-format torch_dist --save-interval 2 "
            "--normalization RMSNorm --swiglu --position-embedding-type rope --no-rope-fusion "
            "--disable-bias-linear --no-masked-softmax-fusion --no-gradient-accumulation-fusion"
        ).split(),
    )
    args = arguments.parse_args()
    arguments.validate_args(args)
    for name in ("_GLOBAL_ARGS", "_GLOBAL_TOKENIZER", "_GLOBAL_TIMERS", "_GLOBAL_ENERGY_MONITOR"):
        monkeypatch.setattr(global_vars, name, None)
    monkeypatch.setattr(num_microbatches_calculator, "_GLOBAL_NUM_MICROBATCHES_CALCULATOR", None)
    monkeypatch.setattr(rerun_state_machine, "_GLOBAL_RERUN_STATE_MACHINE", None)
    monkeypatch.setattr(parallel_random, "_CUDA_RNG_STATE_TRACKER", None)
    monkeypatch.setattr(parallel_random, "_CUDA_RNG_STATE_TRACKER_INITIALIZED", False)
    monkeypatch.setattr(checkpointing, "_CHECKPOINT_VERSION", None)
    monkeypatch.setattr(checkpointing, "_LOADED_ITERATION", None)
    state, numpy_state = random.getstate(), np.random.get_state()
    Utils.initialize_model_parallel()
    try:
        # torchrun workers have separate pytest temp directories on this single node.
        paths = [str(tmp_path / "checkpoint")]
        torch.distributed.broadcast_object_list(paths, src=0)
        args.save = paths[0]
        with torch.random.fork_rng():
            global_vars.set_global_variables(args)
            _set_random_seed(541)
            yield train_gpt, args
    finally:
        random.setstate(state)
        np.random.set_state(numpy_state)
        Utils.destroy_model_parallel()


def stream(rank):
    positions = torch.arange(16).view(1, 16)
    for index in range(4):
        tokens = positions + index + 32 * rank
        yield dict(
            tokens=tokens,
            labels=tokens + 1,
            loss_mask=torch.ones_like(tokens).float(),
            attention_mask=torch.ones(1, 1, 16, 16, dtype=torch.bool).triu(1),
            position_ids=positions,
        )


@pytest.mark.skipif(
    os.environ.get("FLAGSCALE_TEST_PLATFORM") != "ppu" or os.environ.get("WORLD_SIZE") != "2",
    reason="Uses the PPU image and two data-parallel workers",
)
def test_accumulated_updates_and_validation_keep_replicas_in_sync(tiny_gpt):
    gpt, args = tiny_gpt
    rank = torch.distributed.get_rank()
    model, optimizer, scheduler = training.setup_model_and_optimizer(
        partial(gpt.model_provider, gpt.gpt_builder), ModelType.encoder_or_decoder
    )
    config = training.get_model_config(model[0])
    parameter = next(p for p in model[0].parameters() if p.requires_grad and p.ndim == 2)
    initial = parameter.detach().clone()
    args.do_valid = True
    args.do_train = True
    args.do_test = False
    step, flops = training.train(
        gpt.forward_step,
        model,
        optimizer,
        scheduler,
        rerun_state_machine.RerunDataIterator(stream(rank)),
        rerun_state_machine.RerunDataIterator(stream(rank)),
        None,
        config,
        {},
        None,
    )
    reference = parameter.detach().clone()
    torch.distributed.broadcast(reference, src=0)
    assert step == 2 and flops > 0
    assert args.consumed_train_samples == scheduler.num_steps == 8
    assert args.consumed_valid_samples == 4
    assert torch.isfinite(parameter).all() and not torch.equal(parameter, initial)
    torch.testing.assert_close(parameter, reference, rtol=0, atol=0)

    # Rebuild rather than loading over live tensors: an omitted restore would otherwise pass.
    args.load = args.save
    args.consumed_train_samples = args.consumed_valid_samples = 0
    restored, new_optimizer, new_scheduler = training.setup_model_and_optimizer(
        partial(gpt.model_provider, gpt.gpt_builder), ModelType.encoder_or_decoder
    )
    assert args.iteration == step and args.num_floating_point_operations_so_far == flops
    assert args.consumed_train_samples == new_scheduler.num_steps == 8
    assert args.consumed_valid_samples == 4
    for before, after in zip(model[0].parameters(), restored[0].parameters(), strict=True):
        torch.testing.assert_close(before, after, rtol=0, atol=0)
    old_state = optimizer.state_dict()
    assert old_state["state"]
    torch.testing.assert_close(
        old_state["state"], new_optimizer.state_dict()["state"], rtol=0, atol=0
    )
