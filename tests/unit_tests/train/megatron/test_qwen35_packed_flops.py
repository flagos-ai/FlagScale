# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from megatron.training import training

from flagscale.train import megatron


@pytest.mark.parametrize("chunks", [[None], [0], [0, 1], [2, 0, 1]])
def test_packed_length_stats_count_each_microbatch_once(monkeypatch, chunks):
    # Match the script directory on sys.path when train_qwen35.py runs as an entry point.
    monkeypatch.syspath_prepend(str(Path(megatron.__file__).parent))
    from flagscale.train.megatron import train_qwen35

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(training, "_seqlen_stats_in_iteration", None)
    monkeypatch.setattr(training, "_seqlen_stats_active", False)

    # get_batch_text now calls get_args / core_transformer_config_from_args /
    # mpu / is_first_or_last_pipeline_stage at the top.  Stub them so the test
    # stays in the non-mRoPE else branch.
    _fake_args = SimpleNamespace(context_parallel_size=1, position_embedding_type=None)
    _fake_config = SimpleNamespace(pipeline_model_parallel_layout=None, mtp_num_layers=0)
    monkeypatch.setattr(train_qwen35, "get_args", lambda: _fake_args)
    monkeypatch.setattr(train_qwen35, "core_transformer_config_from_args", lambda _: _fake_config)
    monkeypatch.setattr(
        train_qwen35, "mpu", SimpleNamespace(get_tensor_model_parallel_rank=lambda: 0)
    )
    monkeypatch.setattr(train_qwen35, "is_first_or_last_pipeline_stage", lambda *a: True)

    def get_batch(iterator, vp_stage):
        boundaries = next(iterator).unsqueeze(0)
        position_ids = torch.arange(int(boundaries[0, -1])).unsqueeze(0)
        return (
            None,
            boundaries,
            None,
            None,
            None,
            None,
            None,
            boundaries.diff().max(),
            position_ids,
            None,
        )

    monkeypatch.setattr(train_qwen35, "get_batch_gpt", get_batch)
    boundaries = [torch.tensor([0, 3, 8]), torch.tensor([0, 2, 6])]
    streams = {chunk: iter(boundaries) for chunk in chunks}
    for expected in boundaries:
        for chunk in chunks:
            *_, params = train_qwen35.get_batch_text(streams[chunk], chunk)
            assert torch.equal(params.cu_seqlens_q, expected)

    assert training.consume_seqlen_stats_in_iteration() == (14, 54)
    assert training.consume_seqlen_stats_in_iteration() == (None, None)
