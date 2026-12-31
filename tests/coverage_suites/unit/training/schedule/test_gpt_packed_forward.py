# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Check packed GPT training inputs through the real forward and loss entry points."""

import json
import os
import warnings
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
import torch

from megatron.training import training
from megatron.training.utils import common_utils
from tests.coverage_suites.unit.training.arguments.test_training_parameter_conversion import (
    parsed_fixture as parsed_fixture,
)


@pytest.fixture
def gpt(parsed, monkeypatch):
    root = Path(__file__).resolve().parents[5]
    monkeypatch.syspath_prepend(str(root / "flagscale/train/megatron"))
    with warnings.catch_warnings():
        from flagscale.train.megatron import train_gpt as entry

    parsed.sft = True
    parsed.sft_data_backend = "swift"
    parsed.sft_loss_scale = "agentflan"
    parsed.micro_batch_size = 1
    parsed.seq_length = 8
    parsed.create_attention_mask_in_dataloader = False
    parsed.check_for_nan_in_loss_and_grad = parsed.check_for_spiky_loss = True
    parsed.sft_online_packing = False
    parsed.variable_seq_lengths = False
    # Ascend Megatron rejects allgather when packing enables variable lengths.
    if os.environ.get("FLAGSCALE_TEST_PLATFORM") == "ascend":
        parsed.moe_token_dispatcher_type = "alltoall"
    parsed.experimental_attention_variant = None
    cpu = SimpleNamespace(device=lambda: "cpu")
    groups = SimpleNamespace(
        get_tensor_model_parallel_rank=lambda: 0,
        get_tensor_model_parallel_src_rank=lambda: 0,
        get_tensor_model_parallel_world_size=lambda: 2,
        get_tensor_model_parallel_group=lambda: "tp",
        get_data_parallel_rank=lambda: 0,
        get_data_parallel_world_size=lambda: 1,
        is_pipeline_first_stage=lambda **kwargs: True,
        is_pipeline_last_stage=lambda **kwargs: True,
        get_dualpipev_pipeline_model_parallel_world_size=lambda: None,
    )
    monkeypatch.setattr(entry, "get_args", lambda: parsed)
    monkeypatch.setattr(entry, "get_timers", Mock())
    monkeypatch.setattr(entry, "get_rerun_state_machine", Mock())
    monkeypatch.setattr(entry, "stimer", MagicMock())
    monkeypatch.setattr(entry, "mpu", groups)
    monkeypatch.setattr(common_utils, "mpu", groups)
    monkeypatch.setattr(entry, "cur_platform", cpu)
    monkeypatch.setattr(entry, "mtp_on_this_rank_func", lambda **kwargs: False)
    monkeypatch.setattr(entry, "get_context_parallel_group", lambda: None)
    monkeypatch.setattr(entry, "get_batch_on_this_tp_rank", lambda batch, **kwargs: batch)
    monkeypatch.setattr(entry, "get_batch_on_this_cp_rank", lambda batch, **kwargs: batch)
    monkeypatch.setattr(training, "_seqlen_stats_active", False)
    monkeypatch.setattr(training, "_seqlen_stats_in_iteration", torch.zeros(2, dtype=torch.float64))
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.distributed, "broadcast", Mock())
    return entry


def packed():
    return dict(
        tokens=torch.tensor([[1, 2, 3, 4, 5]]),
        labels=torch.tensor([[2, 3, 0, 5, 0]]),
        loss_mask=torch.tensor([[1, 1, 0, 1, 0]]),
        loss_scale=torch.tensor([[1.0, 0.5, 0.0, 2.0, 0.0]]),
        position_ids=torch.tensor([[0, 1, 2, 0, 1]]),
        cu_seqlens=torch.tensor([[0, 3, 5]], dtype=torch.int32),
        max_seqlen=torch.tensor([3], dtype=torch.int32),
        dataset_id=15,
    )


class Decoder(torch.nn.Module):
    vp_stage = 0
    dualpipev_stage = None

    def forward(
        self,
        tokens,
        positions,
        attention,
        *,
        labels,
        loss_mask,
        packed_seq_params,
        padding_mask=None,
    ):
        self.positions = positions
        self.packed = packed_seq_params
        self.padding = padding_mask
        return tokens.float().square().requires_grad_()

    def build_schedule_plan(self, *args, **kwargs):
        return lambda: self(*args, **kwargs)


@pytest.mark.parametrize("variable", [True, False])
def test_swift_batch_padding_preserves_weighted_gradients_and_real_length_stats(gpt, variable):
    args = gpt.get_args()
    args.sft_online_packing = args.variable_seq_lengths = variable
    model = Decoder()
    output, compute = gpt.forward_step(iter([packed()]), model)
    width = 5 if variable else 8
    assert output.shape == (1, width)
    assert model.packed.qkv_format == "thd"
    assert model.packed.cu_seqlens_q.tolist() == ([0, 3, 5] if variable else [0, 3, 5, 8])
    assert model.packed.max_seqlen_q == 3
    assert training.consume_seqlen_stats_in_iteration() == (5, 13)
    assert training.consume_seqlen_stats_in_iteration() == (None, None)
    loss, count, report = compute(output)
    assert count.item() == 3 and report["lm loss"].tolist() == [35, 3]
    loss.backward()
    assert output.grad.tolist() == [[1, 0.5, 0, 2, 0] + [0] * (width - 5)]
    assert torch.distributed.broadcast.call_count == (2 if variable else 1)
    assert gpt.get_rerun_state_machine.return_value.validate_result.call_count == 3


def test_middle_stage_only_receives_packed_boundaries_and_skips_plain_data(gpt):
    gpt.mpu.is_pipeline_first_stage = gpt.mpu.is_pipeline_last_stage = lambda **kwargs: False
    batch = gpt.get_batch(iter([packed()]))
    assert len(batch) == 10 and [i for i, t in enumerate(batch) if t is not None] == [1, 2, 7]
    assert batch[1].tolist() == [[0, 3, 5, 5]]
    assert batch[2].tolist() == [[0, 3, 5, 8]]
    gpt.get_args().sft = False
    assert gpt.get_batch(iter([])) == [None] * 10


def test_prepared_schedule_plan_passes_padding_and_weights(gpt):
    model = Decoder()
    data = packed()
    padding = data["tokens"].eq(0)
    batch = (
        data["tokens"],
        data["labels"],
        data["loss_mask"],
        None,
        data["position_ids"],
        None,
        padding,
        data["loss_scale"],
    )

    def provide(iterator, vp, dual):
        return next(iterator)

    gpt.get_args().overlap_moe_expert_parallel_comm = False
    with pytest.raises(AssertionError, match="overlap_moe"):
        gpt.forward_step(iter([batch]), model, True, provide)
    gpt.get_args().overlap_moe_expert_parallel_comm = True
    plan, compute = gpt.forward_step(iter([batch]), model, True, provide)
    output = plan()
    assert model.padding is padding
    loss, count, _ = compute(output)
    assert loss.item() == 35 and count.item() == 3


def test_online_packing_builds_only_requested_splits_and_keeps_document_boundaries(
    gpt, tmp_path, monkeypatch
):
    args = gpt.get_args()
    args.sft_online_packing = args.variable_seq_lengths = True
    args.sft_packing_window_size = 2
    args.sft_data_backend = "megatron"
    source = tmp_path / "train.jsonl"
    messages = [{"role": "user", "content": "question"}, {"role": "assistant", "content": "answer"}]
    source.write_text((json.dumps({"messages": messages}) + "\n") * 2)
    tokenizer = SimpleNamespace(
        pad=0, tokenize_conversation=lambda chat, **kw: ([1, 2, 3], [-100, 2, 3])
    )
    config = SimpleNamespace(
        tokenizer=tokenizer,
        create_attention_mask=False,
        reset_attention_mask=False,
        reset_position_ids=False,
        blend=None,
        blend_per_split=[([str(source)], None), None, None],
        random_seed=1,
        sequence_length=8,
    )
    monkeypatch.setattr(
        gpt, "get_parallel_context", lambda: SimpleNamespace(get_dataset_config=lambda: config)
    )
    train, valid, test = gpt.train_valid_test_datasets_provider((2, 0, 0))
    assert valid is test is None
    row = next(iter(train))
    assert row["cu_seqlens"].flatten().tolist() == [0, 3, 6]
    assert row["loss_mask"].flatten().tolist() == [1, 1, 0, 1, 1, 0]
    config.reset_position_ids = True
    with pytest.raises(ValueError, match="THD boundaries"):
        gpt.train_valid_test_datasets_provider((2, 0, 0))
