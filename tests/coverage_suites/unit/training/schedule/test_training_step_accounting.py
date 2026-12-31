# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Exercise step, evaluation and reporting with an actual scalar regression model."""

import math
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from megatron.training import checkpointing, training
from megatron.training.utils import common_utils


class ScalarModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor([2.0]))

    def forward(self, values):
        return values * self.weight

    def zero_grad_buffer(self):
        self.weight.main_grad = None


class StepSGD(torch.optim.SGD):
    """Expose the optimizer protocol used by Megatron's training loop."""

    def step(self):
        grad = self.param_groups[0]["params"][0].grad
        if not torch.isfinite(grad).all():
            return False, float("inf"), 0
        super().step()
        return True, grad.norm().item(), (grad == 0).sum().item()


def microbatches():
    # One valid token in the first microbatch, three in the second.
    return [(torch.ones(2, 2), 1), (torch.full((2, 2), 2.0), 3)]


def forward(data_iterator, model):
    inputs, count = next(data_iterator)
    values = model(inputs).square().flatten()
    return values[:count].sum(), count, values.mean()


def run_microbatches(
    *,
    forward_step_func,
    data_iterator,
    model,
    num_microbatches,
    micro_batch_size,
    forward_only,
    force_all_reduce=False,
    **kwargs,
):
    assert (num_microbatches, micro_batch_size) == (2, 2)
    (layer,) = model
    assert layer.training == torch.is_grad_enabled() == (not forward_only)
    reports = []
    for _ in range(num_microbatches):
        total, count, mean = forward_step_func(data_iterator, layer)
        if not forward_only:
            assert layer.force_all_reduce == force_all_reduce
            (total / 4).backward()
        reports.append(
            {
                "lm loss": torch.stack([total.detach(), total.new_tensor(count)]),
                "aux": mean.detach(),
            }
        )
    if not forward_only:
        layer.weight.main_grad = layer.weight.grad.detach().clone()
    return reports


@pytest.fixture(name="step")
def step_fixture(monkeypatch, tmp_path):
    args = SimpleNamespace(
        seq_length=2,
        decoder_seq_length=None,
        micro_batch_size=2,
        data_parallel_size=2,
        save=str(tmp_path),
        save_params_interval=None,
        save_wgrads_interval=None,
        save_activations_interval=None,
        save_tokens_per_expert_interval=None,
        save_dgrads_interval=None,
        reuse_grad_buf_for_mxfp8_param_ag=False,
        auto_skip_spiky_loss=False,
        empty_unused_memory_level=0,
        vision_pretraining=False,
        barrier_with_L1_time=False,
        qk_clip=False,
        log_max_attention_logit=False,
        log_num_zeros_in_grad=True,
        use_dualpipev=False,
        eval_iters=1,
        eval_micro_batch_size=2,
        eval_global_batch_size=8,
        consumed_valid_samples=16,
        cuda_graph_impl="none",
        moe_expert_rank_capacity_factor=None,
        exit_duration_in_mins=None,
        sft=False,
        straggler_enable_gpu_profile=False,
    )
    groups = SimpleNamespace(
        get_model_parallel_group=lambda: "model",
        get_data_parallel_group=lambda with_context_parallel: (
            "dp_cp" if with_context_parallel else "dp"
        ),
        is_pipeline_last_stage=lambda ignore_virtual: True,
        is_pipeline_first_stage=lambda ignore_virtual: False,
        get_tensor_model_parallel_rank=lambda: 0,
        get_pipeline_model_parallel_rank=lambda: 0,
        get_expert_model_parallel_rank=lambda: 0,
        get_expert_data_parallel_rank=lambda: 0,
        get_pipeline_model_parallel_world_size=lambda: 1,
        get_expert_model_parallel_world_size=lambda: 1,
    )

    def reduce(tensor, group, op=None):
        if group == "model":
            assert op in (torch.distributed.ReduceOp.MAX, torch.distributed.ReduceOp.MIN)
            return
        assert group == "dp_cp"
        # Remote rank reports a loss of 12 over one token.
        if tensor.ndim == 0:
            tensor.add_(12)
        else:
            tensor.add_(torch.tensor([12.0, 1.0]))

    for module in (training, common_utils, checkpointing):
        monkeypatch.setattr(module, "mpu", groups)
    monkeypatch.setattr(common_utils, "get_device_type_for_comm", lambda group: "cpu")
    monkeypatch.setattr(torch.distributed, "all_reduce", reduce)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 2)
    monkeypatch.setattr(torch.distributed, "broadcast", lambda tensor, src: None)
    monkeypatch.setattr(
        training, "cur_platform", SimpleNamespace(device=lambda: "cpu", device_name=lambda: "cpu")
    )
    monkeypatch.setattr(training, "has_nvidia_modelopt", False)
    monkeypatch.setattr(training, "_fs_straggler_detector", None)
    monkeypatch.setattr(training, "ft_integration", Mock())
    monkeypatch.setattr(training, "get_args", lambda: args)
    monkeypatch.setattr(training, "get_num_microbatches", lambda: 2)
    monkeypatch.setattr(training, "get_forward_backward_func", lambda: run_microbatches)
    monkeypatch.setattr(training, "is_last_rank", lambda: True)
    monkeypatch.setattr(training, "print_rank_last", Mock())
    timers = Mock()
    machine = Mock()
    machine.should_run_forward_backward.side_effect = [True, False]
    machine.should_checkpoint_and_exit.return_value = (False, False, 0)
    machine.get_mode.return_value = training.RerunMode.VALIDATE_RESULTS
    monkeypatch.setattr(training, "get_rerun_state_machine", lambda: machine)
    monkeypatch.setattr(training, "get_timers", lambda: timers)
    model = ScalarModel()
    optimizer = StepSGD(model.parameters(), lr=0.1)
    scheduler = Mock()

    def advance(data):
        return training.train_step(
            forward,
            iter(data),
            [model],
            optimizer,
            scheduler,
            SimpleNamespace(),
            run_microbatches,
            iteration=3,
        )

    return SimpleNamespace(
        args=args,
        groups=groups,
        timers=timers,
        machine=machine,
        model=model,
        scheduler=scheduler,
        advance=advance,
    )


def test_rerun_discards_first_gradient_and_saves_pre_and_post_update_values(step, tmp_path):
    step.args.save_wgrads_interval = step.args.save_params_interval = 4
    step.machine.should_run_forward_backward.side_effect = [True, True, False]
    discarded = [(torch.full((2, 2), 5.0), 2)] * 2
    losses, skipped, checkpoint, exiting, code, norm, zeros, logit = step.advance(
        discarded + microbatches()
    )
    # d/dw (w^2 + 3 * (2w)^2) / 4 at w=2 is 13.
    assert (skipped, checkpoint, exiting, code, norm, zeros, logit) == (
        0,
        False,
        False,
        0,
        13,
        0,
        0,
    )
    assert step.model.weight.item() == pytest.approx(0.7)
    assert not step.model.force_all_reduce
    step.scheduler.step.assert_called_once_with(increment=8)
    assert losses["lm loss"].item() == pytest.approx((4 + 48 + 12) / 5)
    assert losses["aux"].item() == 10
    for key, expected in (("wgrads", 13), ("params", 0.7)):
        path = tmp_path / key / "iter_0000004/mp_rank_00.pth"
        state = torch.load(path, weights_only=True, map_location="cpu")
        assert state["model_chunk0"]["weight"].item() == pytest.approx(expected)


@pytest.mark.parametrize("exit_requested", [True, False])
def test_rejected_step_preserves_parameters_and_scheduler(step, exit_requested):
    data = microbatches()
    if exit_requested:
        step.machine.should_checkpoint_and_exit.return_value = (True, True, 17)
    else:
        data[0][0].fill_(float("inf"))
    losses, skipped, checkpoint, exiting, code, norm, zeros, logit = step.advance(data)
    assert skipped and step.model.weight.item() == 2
    step.scheduler.step.assert_not_called()
    if exit_requested:
        assert (losses, checkpoint, exiting, code, norm, zeros, logit) == (
            {},
            True,
            True,
            17,
            None,
            None,
            0,
        )
    else:
        assert math.isinf(norm) and torch.isinf(losses["lm loss"])
        assert not checkpoint and not exiting


@pytest.mark.parametrize("dual", [True, False])
def test_first_pipeline_stage_reports_loss_only_for_dualpipe(step, dual):
    step.args.use_dualpipev = dual
    step.groups.is_pipeline_first_stage = lambda ignore_virtual: True
    step.groups.is_pipeline_last_stage = lambda ignore_virtual: False
    losses, skipped, *_ = step.advance(microbatches())
    assert bool(losses) == dual and not skipped
    step.scheduler.step.assert_called_once_with(increment=8)


@pytest.mark.parametrize(
    "sft,empty,expected", [(False, False, 12.8), (True, False, 11), (True, True, 10)]
)
def test_validation_distinguishes_token_and_microbatch_means_and_restores_mode(
    step, sft, empty, expected
):
    step.args.sft = sft
    step.args.extra_eval_iters_list = [1, 2]
    data = microbatches()
    if empty:
        data[0] = (data[0][0], 0)
    config = SimpleNamespace()
    losses, output, timed_out = training.evaluate(
        forward,
        iter(data * 2),
        [step.model],
        None,
        config,
        extra_valid_index=1,
        non_loss_data_func=lambda model: model[0](torch.ones(1)),
    )
    assert not timed_out and output.item() == 2 and not output.requires_grad
    assert losses["lm loss"].item() == pytest.approx(expected)
    assert losses["aux"].item() == 10
    assert step.args.consumed_valid_samples == 32
    assert step.model.training and step.model.weight.grad is None and config.timers is step.timers
    assert [call.args[0] for call in step.machine.set_mode.call_args_list] == [
        training.RerunMode.DISABLED,
        training.RerunMode.VALIDATE_RESULTS,
    ]


def test_named_full_validation_logs_by_iteration_and_consumed_samples(step, monkeypatch):
    args = step.args
    args.multiple_validation_sets = args.full_validation = (
        args.log_validation_ppl_to_tensorboard
    ) = True
    args.eval_iters = [1, 2]
    args.validation_set_names = ["short", "long"]
    args.consumed_train_samples = 80
    writer, wandb = Mock(), Mock()
    monkeypatch.setattr(training, "get_tensorboard_writer", lambda: writer)
    monkeypatch.setattr(training, "get_wandb_writer", lambda: wandb)
    data = [iter(microbatches()), iter([(torch.ones(2, 2), 2)] * 4)]
    training.evaluate_and_print_results(
        "epoch", forward, data, [step.model], 10, None, SimpleNamespace()
    )
    assert args.consumed_valid_samples == 40
    for name, value in (("short", 10.0), ("long", 4.0)):
        tag = f"aux validation-{name}"
        writer.add_scalar.assert_any_call(tag, value, 10)
        writer.add_scalar.assert_any_call(tag + " vs samples", value, 80)
        writer.add_scalar.assert_any_call(tag + " ppl", pytest.approx(math.exp(value)), 10)
        wandb.log.assert_any_call({tag: value}, 10)


def test_first_iteration_keeps_interval_counters_and_skips_exclude_nonfinite_losses(
    step, monkeypatch
):
    args = step.args
    vars(args).update(
        timing_log_level=2,
        world_size=2,
        tensorboard_log_interval=3,
        log_interval=3,
        train_iters=12,
        skipped_train_samples=0,
        rl_use_sequence_packing=False,
        log_loss_scale_to_tensorboard=True,
        log_world_size_to_tensorboard=True,
        perform_rl_step=False,
        log_memory_to_tensorboard=False,
        log_max_attention_logit=True,
        num_experts=None,
        mtp_num_layers=None,
        dsa_indexer_loss_coeff=None,
        record_memory_history=False,
        log_throughput=True,
        mfu_peak_tflops=100,
        log_timers_to_tensorboard=True,
        log_energy=True,
        log_memory_interval=None,
        auto_tune=False,
    )
    writer, wandb = Mock(), Mock()
    monkeypatch.setattr(training, "get_tensorboard_writer", lambda: writer)
    monkeypatch.setattr(training, "get_wandb_writer", lambda: wandb)
    monkeypatch.setattr(training, "get_one_logger", lambda: None)
    monkeypatch.setattr(training, "one_logger_utils", Mock())
    monkeypatch.setattr(training, "get_energy_monitor", lambda: SimpleNamespace(lap=lambda: 240))
    step.timers.return_value.elapsed.return_value = 6
    totals = {}

    def report(index, loss, skipped=False):
        args.consumed_train_samples = index * 8
        if skipped:
            args.skipped_train_samples += 8
        training.training_log(
            loss_dict={"lm loss": torch.tensor(loss)},
            total_loss_dict=totals,
            learning_rate=0.125,
            iteration=index,
            loss_scale=16,
            report_memory_flag=False,
            skipped_iter=int(skipped),
            grad_norm=2,
            params_norm=3,
            num_zeros_in_grad=4,
            max_attention_logit=5,
            is_first_iteration=index == 1,
            interval_model_flops=36e12,
        )

    report(1, 4.0)
    assert totals["advanced iterations"] == 1
    assert totals["lm loss"].item() == 4
    step.timers.return_value.elapsed.assert_called_once_with(barrier=True, reset=False)
    report(2, float("nan"), skipped=True)
    assert totals["nan iterations"] == totals["skipped iterations"] == 1
    assert totals["lm loss"].item() == 4
    report(3, 8.0)
    # The mean uses two accepted updates. Time, throughput and energy include all attempts.
    line = training.print_rank_last.call_args.args[0]
    assert "lm loss: 6.000000E+00" in line
    assert "MFU (%): 3.0000" in line
    assert all(value == 0 for value in totals.values())
    step.timers.return_value.elapsed.assert_called_with(barrier=True, reset=True)
    for tag, value in [
        ("throughput", 3.0),
        ("iteration-time", 2),
        ("iter-energy/gpu", 40),
        ("power/gpu", 20),
        ("skipped-train-samples", 8),
        ("batch-size", 8),
        ("num-zeros", 4),
        ("max_attention_logit", 5),
    ]:
        writer.add_scalar.assert_any_call(tag, value, 3)
        wandb.log.assert_any_call({tag: value}, 3)
    writer.add_scalar.assert_any_call("learning-rate vs samples", 0.125, 24)
    wandb.log.assert_any_call({"consumed-tokens": pytest.approx(48e-9)}, 3)
