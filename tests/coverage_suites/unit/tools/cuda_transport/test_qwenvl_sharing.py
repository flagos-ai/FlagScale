# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Check matching sender/receiver tensor contracts without creating process groups."""

import os
from collections import deque
from types import SimpleNamespace

import pytest
import torch

from tools.datasets.qwenvl.data import utils


@pytest.fixture
def transport(monkeypatch):
    topology = SimpleNamespace(rank=0, stage="all")
    config = SimpleNamespace(
        seq_length=4,
        micro_batch_size=1,
        reset_position_ids=False,
        reset_attention_mask=False,
        create_attention_mask_in_dataloader=True,
        eod_mask_loss=True,
        pipeline_model_parallel_size=1,
        mtp_num_layers=None,
    )
    queue = deque()

    def broadcast(value, src, group):
        assert src == 0 and group == "tp"
        if topology.rank == 0:
            queue.append(value.clone())
        else:
            sent = queue.popleft()
            assert (sent.shape, sent.dtype) == (value.shape, value.dtype)
            value.copy_(sent)

    monkeypatch.setattr(utils, "get_args", lambda: config)
    monkeypatch.setattr(utils, "get_tokenizer", lambda: SimpleNamespace(pad_token_id=0, eod=7))
    monkeypatch.setattr(
        utils,
        "mpu",
        SimpleNamespace(
            get_tensor_model_parallel_rank=lambda: topology.rank,
            get_tensor_model_parallel_src_rank=lambda: 0,
            get_tensor_model_parallel_group=lambda: "tp",
            is_pipeline_first_stage=lambda: topology.stage == "first",
            is_pipeline_last_stage=lambda: topology.stage == "last",
        ),
    )
    monkeypatch.setattr(torch.distributed, "broadcast", broadcast)
    with torch.cuda.device(int(os.environ["LOCAL_RANK"])):
        yield topology, config, queue


@pytest.mark.parametrize(
    "stage,mtp", [("all", False), ("first", False), ("last", False), ("last", True)]
)
@pytest.mark.parametrize("kind", ["original", "index", "packed"])
def test_stage_consumes_only_shared_fields(transport, stage, mtp, kind):
    topology, args, queue = transport
    topology.stage = stage
    args.pipeline_model_parallel_size = 1 if stage == "all" else 2
    args.mtp_num_layers = 1 if mtp else None
    args.reset_position_ids = kind == "packed"
    args.create_attention_mask_in_dataloader = kind != "packed"
    if kind == "original":
        send = utils.get_batch_on_this_tp_rank_original
        data = {
            "input_ids": torch.tensor([[1, -8, 2, 3, 4]]),
            "labels": torch.tensor([[1, 0, 2, 3, -8]]),
        }
    else:
        send = utils.get_batch_on_this_tp_rank_idxmap_sft
        data = {"tokens": torch.tensor([[1, -8, 2, -4, -100, 2, 3, 7]])}
    source = send(iter([data]), per_seq_average=True)
    assert source["tokens"].tolist() == [[1, 7, 2, 3]]
    assert source["labels"].tolist() == [[-100, 2, 3, 7]]
    packed = kind == "packed"
    assert source["position_ids"].tolist() == ([[0, 1, 0, 1]] if packed else [[0, 1, 2, 3]])
    assert source["num_seqs"].item() == (2 if packed else 1)
    assert source["loss_mask"][0].tolist() == pytest.approx(
        [0.0, 1.0, 0.5, 0.5] if packed else [0.0, 1 / 3, 1 / 3, 1 / 3]
    )
    topology.rank = 1
    received = send(None, per_seq_average=True)
    assert not queue
    for key, val in source.items():
        omitted = (stage == "first" and key in {"labels", "num_seqs", "loss_mask"}) or (
            stage == "last"
            and not mtp
            and (key == "tokens" or (key == "position_ids" and kind == "original"))
        )
        if omitted or val is None:
            assert received[key] is None
        else:
            torch.testing.assert_close(received[key], val)


def test_packed_positions_are_sent_without_labels(transport):
    topology, _, queue = transport
    get = utils.get_position_id_on_this_tp_rank_idxmap_sft_packing
    sent = get({"tokens": torch.tensor([[2, -4, 5, -7, 22, 23, 24, 25]])})
    assert sent.tolist() == [[0, 1, 0, 1]]
    topology.rank = 1
    torch.testing.assert_close(get(None), sent)
    assert not queue
