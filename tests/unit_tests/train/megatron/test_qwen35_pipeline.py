# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from megatron.core.transformer.cuda_graphs import set_current_microbatch

from flagscale.models.megatron.qwen3_vl import language_transformer_block as language_block
from flagscale.models.megatron.qwen35.qwen35_model import Qwen35Model


@pytest.mark.parametrize("mtp", [False, True])
def test_qwen35_pipeline_microbatch_tracking(mtp):
    """The scheduler checks for an MTP attribute, while HybridEP checks mtp_process."""
    model = Qwen35Model.__new__(Qwen35Model)
    torch.nn.Module.__init__(model)
    model.language_model = torch.nn.Module()
    model.language_model.mtp_process = mtp
    model.language_model.decoder = SimpleNamespace(layers=[SimpleNamespace()])
    if mtp:
        model.language_model.mtp = SimpleNamespace(
            layers=[SimpleNamespace(mtp_model_layer=SimpleNamespace())]
        )
    assert model.mtp_process is mtp
    assert hasattr(model, "mtp") is mtp
    set_current_microbatch(model, 5)
    assert model.decoder.layers[0].current_microbatch == 5
    if mtp:
        assert model.mtp.layers[0].mtp_model_layer.current_microbatch == 5


@pytest.mark.parametrize(
    ("method", "microbatch", "expected"),
    [("uniform", 0, [0, 2, 3]), ("block", 0, [0, 2]), ("block", 1, [0])],
)
def test_retention_with_microbatch_recompute(monkeypatch, method, microbatch, expected):
    """The retention policy skips full checkpoints and preserves the layer order."""
    calls = []
    checkpoints = []

    def checkpoint(forward, distribute, *args):
        checkpoints.append(len(calls))
        return forward(*args)

    def forward(hidden_states, **kwargs):
        calls.append(hidden_states.item())
        return hidden_states + 1, None

    monkeypatch.setattr(language_block.tensor_parallel, "checkpoint", checkpoint)
    monkeypatch.setattr(
        language_block.parallel_state, "get_pipeline_model_parallel_rank", lambda: 1
    )
    layers = [Mock(side_effect=forward, current_microbatch=microbatch) for _ in range(4)]
    block = SimpleNamespace(
        config=SimpleNamespace(
            fp8=None,
            fp4=None,
            recompute_method=method,
            recompute_num_layers=1,
            pipeline_model_parallel_size=2,
            recompute_num_layers_per_stage_micro_batch=[[4, 4], [3, 1]],
            distribute_saved_activations=False,
        ),
        layers=layers,
        vp_stage=None,
        num_layers_per_pipeline_rank=len(layers),
        retained_attention_layers={1},
        _get_layer=layers.__getitem__,
    )
    result = language_block.LanguageTransformerBlock._checkpointed_forward(
        block, torch.tensor(0), None, None, None, None, None, None, False
    )
    assert result.item() == 4
    assert calls == [0, 1, 2, 3]
    assert checkpoints == expected
