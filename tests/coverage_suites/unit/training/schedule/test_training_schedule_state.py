# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Sample accounting, optimizer schedules and restart boundaries."""

from datetime import datetime
from types import SimpleNamespace

import pytest
import torch

from megatron.training import checkpointing, global_vars, training


@pytest.fixture
def args():
    previous = global_vars._GLOBAL_ARGS
    options = SimpleNamespace(
        global_batch_size=4,
        train_iters=10,
        train_samples=None,
        step_batch_size_schedule=None,
        lr_decay_iters=None,
        lr_decay_samples=None,
        lr_wsd_decay_iters=None,
        lr_wsd_decay_samples=None,
        lr_warmup_fraction=None,
        lr_warmup_iters=2,
        lr_warmup_samples=8,
        lr_warmup_init=0.0,
        lr=0.1,
        min_lr=0.02,
        lr_decay_style="linear",
        lr_wsd_decay_style="linear",
        start_weight_decay=0.0,
        end_weight_decay=0.2,
        weight_decay_incr_style="linear",
        use_checkpoint_opt_param_scheduler=True,
        override_opt_param_scheduler=False,
        eval_iters=3,
        eval_interval=2,
        full_validation=False,
        skip_train=False,
        start_eval_at_iter=None,
        phase_transition_iterations=None,
    )
    global_vars.set_args(options)
    try:
        yield options
    finally:
        global_vars.set_args(previous)


@pytest.mark.parametrize("by_sample", [False, True])
@pytest.mark.parametrize("fraction", [None, 0.2])
def test_linear_schedule_and_sgd_resume_at_same_sample(args, by_sample, fraction):
    if by_sample:
        args.train_samples, args.train_iters = 40, None
    args.lr_warmup_fraction = fraction
    weight = torch.nn.Parameter(torch.tensor([2.0]))
    optimizer = torch.optim.SGD([weight], lr=1.0)
    group = optimizer.param_groups[0]
    schedule = training.get_optimizer_param_scheduler(optimizer)
    assert args.train_iters == 10
    assert group["lr"] == 0
    schedule.step(8)
    assert group["lr"] == pytest.approx(0.1)
    schedule.step(16)
    assert group["lr"] == pytest.approx(0.06)
    assert group["weight_decay"] == pytest.approx(0.12)
    weight.square().sum().backward()
    optimizer.step()
    torch.testing.assert_close(weight, torch.tensor([2 - 0.06 * (4 + 0.12 * 2)]))

    saved = schedule.state_dict()
    resumed = training.get_optimizer_param_scheduler(optimizer)
    resumed.load_state_dict(saved)
    assert group["lr"] == pytest.approx(0.06)
    resumed.step(16)
    assert group["lr"] == pytest.approx(0.02)
    assert group["weight_decay"] == pytest.approx(0.2)


@pytest.mark.parametrize("by_sample", [False, True])
def test_wsd_plateau_runs_until_last_two_batches(args, by_sample):
    args.lr_decay_style = "WSD"
    if by_sample:
        args.train_samples, args.train_iters = 40, None
        args.lr_wsd_decay_samples = 8
    else:
        args.lr_wsd_decay_iters = 2
    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.ones(1))], lr=1.0)
    schedule = training.get_optimizer_param_scheduler(optimizer)
    for increment, expected in [(4, 0.05), (28, 0.1), (4, 0.06), (4, 0.02)]:
        schedule.step(increment)
        assert optimizer.param_groups[0]["lr"] == pytest.approx(expected)


def test_stablelm2_cosine_inverse_root_and_linear_tail(args):
    args.lr_decay_style = "stablelm2-scheduler"
    args.lr_warmup_iters = 0
    args.lr_decay_stablelm2_cosine_samples = 8
    args.lr_decay_stablelm2_cosine_period_samples = 32
    args.lr_decay_stablelm2_cosine_max_lr = 0.1
    args.lr_decay_stablelm2_rsqrt_samples = 8
    args.lr_decay_stablelm2_alpha = 0.12
    args.lr_decay_stablelm2_beta = 0.0
    args.lr_decay_stablelm2_decay_samples = 16
    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.ones(1))], lr=1.0)
    schedule = training.get_optimizer_param_scheduler(optimizer)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.1)
    # Quarter cosine period, fourth batch, half decay, floor and beyond.
    for expected in [0.055, 0.06, 0.04, 0.02, 0.02]:
        schedule.step(8)
        assert optimizer.param_groups[0]["lr"] == pytest.approx(expected)


def test_batch_schedule_iteration_count_resets_before_first_step():
    options = SimpleNamespace(
        train_iters=None,
        train_samples=32,
        rank=0,
        global_batch_size=8,
        micro_batch_size=2,
        data_parallel_size=1,
        decrease_batch_size_if_needed=False,
        step_batch_size_schedule="0:2 64:4 256:8",
        seq_length=16,
        adlr_autoresume=False,
        timing_log_level=0,
        timing_log_option="max",
        enable_experimental=False,
        exit_signal_handler=False,
        exit_signal_handler_for_training=False,
        disable_jit_fuser=False,
    )
    try:
        global_vars.set_global_variables(options, build_tokenizer=False)
        training.update_train_iters(options)
        # Samples [0,4), [4,16), [16,32) take two, three and two steps.
        assert options.train_iters == 7
        assert training.get_current_global_batch_size() == 2
        training.update_num_microbatches(16, consistency_check=True)
        assert training.get_current_global_batch_size() == 8
    finally:
        global_vars.unset_global_variables()
    with pytest.raises(AssertionError, match="args is not initialized"):
        global_vars.get_args()


@pytest.mark.parametrize("iteration,phase_samples", [(0, 8), (1, 8), (2, 20), (6, 20), (7, 12)])
def test_phase_boundaries_and_delayed_validation(args, iteration, phase_samples):
    args.iteration = iteration
    args.phase_transition_iterations = [2, 7]
    args.train_samples = 40
    args.eval_global_batch_size = 6
    args.start_eval_at_iter = 4
    # Four evaluation points, three batches of six each.
    assert training.get_train_valid_test_num_samples() == (phase_samples, 72, 18)


@pytest.mark.parametrize(
    "options,validation",
    [
        ({}, 72),
        ({"skip_train": True}, 12),
        ({"full_validation": True}, None),
        ({"start_eval_at_iter": 20}, 0),
    ],
)
def test_validation_limits_leave_test_split_size_unchanged(args, options, validation):
    vars(args).update(options)
    assert training.get_train_valid_test_num_samples() == (40, validation, 12)


@pytest.mark.parametrize("commit,expected_flops", [(False, 100), (True, 250)])
def test_restart_counts_only_committed_work_before_world_size_change(
    args, tmp_path, commit, expected_flops
):
    args.save = str(tmp_path)
    args.world_size = 4
    events = [
        (4, "Starting job", 0),
        (2, "Saved checkpoint", 100),
        (2, "Saved async checkpoint", 0),
        (2, "Saving async checkpoint", 250),
    ]
    if commit:
        events.append((2, "Saved async checkpoint", 0))
    first = len(events)
    events.extend([(4, "Starting job", 0), (4, "Saved checkpoint", 400), (4, "Starting job", 0)])
    path = tmp_path / "progress.txt"
    path.write_text(
        "".join(
            f"2026-01-01 00:00:{i:02d}\tJob ID: {i}\tWorld size: {size}\t{event}\t"
            f"Iteration: 1\tJob throughput: 1\tCumulative throughput: 1\tFloating-point operations: {flops}\n"
            for i, (size, event, flops) in enumerate(events)
        )
    )
    assert training.get_start_time_from_progress_log() == (
        datetime(2026, 1, 1, 0, 0, first),
        expected_flops,
    )
    args.world_size = 8
    with pytest.raises(AssertionError, match="Starting job"):
        training.get_start_time_from_progress_log()


@pytest.mark.parametrize("version,distributed", [(2.0, False), (3.0, False), (3.0, True)])
def test_restore_validates_architecture_and_allows_only_reshardable_changes(
    args, version, distributed
):
    args.num_layers = 4
    args.hidden_size = 128
    args.num_attention_heads = 4
    args.add_position_embedding = True
    args.vocab_file = "vocab.json"
    args.max_position_embeddings = 512
    args.make_vocab_size_divisible_by = 128
    args.padded_vocab_size = 1024
    args.tokenizer_type = "NullTokenizer"
    args.use_dist_ckpt = distributed
    args.data_parallel_random_init = True
    args.phase_transition_iterations = [2]
    args.tensor_model_parallel_size = 2
    args.pipeline_model_parallel_size = 2
    saved = SimpleNamespace(**vars(args))
    del saved.add_position_embedding
    if version < 3:
        saved.model_parallel_size = saved.tensor_model_parallel_size
        del saved.tensor_model_parallel_size
    if distributed:
        saved.tensor_model_parallel_size = saved.pipeline_model_parallel_size = 1
        saved.padded_vocab_size = 896
    previous = checkpointing.get_checkpoint_version()
    try:
        checkpointing._CHECKPOINT_VERSION = version
        checkpointing.check_checkpoint_args(saved)
        fixed = ["hidden_size", "global_batch_size", "max_position_embeddings"]
        if not distributed:
            fixed += ["tensor_model_parallel_size", "padded_vocab_size"]
        for field in fixed:
            value = getattr(args, field)
            setattr(args, field, value * 2)
            with pytest.raises(AssertionError, match=field):
                checkpointing.check_checkpoint_args(saved)
            setattr(args, field, value)
    finally:
        checkpointing._CHECKPOINT_VERSION = previous
