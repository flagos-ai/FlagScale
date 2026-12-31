# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Verify that diagnostic hooks persist matching activations and input gradients."""

import json

import torch
from torch import nn

from megatron.training import activation_logging as activations, dgrad_logging as gradients
from tests.coverage_suites.unit.training.checkpoint.test_training_checkpoint_io import (
    local_checkpoint_fixture as local_checkpoint_fixture,
)


def test_forward_and_backward_snapshots_match_last_microbatch_and_hooks_detach(
    local_checkpoint, monkeypatch, tmp_path
):
    for module in (activations, gradients):
        monkeypatch.setattr(module, "_LOGGER", None)
    model = nn.Sequential(nn.Linear(2, 1, bias=False))
    with torch.no_grad():
        model[0].weight.copy_(torch.tensor([[2.0, -1.0]]))
    activations.enable_activation_logging([model], str(tmp_path))
    gradients.enable_dgrad_logging([model], str(tmp_path))
    for row in [[1.0, 0.0], [3.0, 1.0]]:
        x = torch.tensor([row], requires_grad=True)
        model(x).square().sum().backward()
    activations.save_activations(4)
    gradients.save_dgrads(4)
    activations.disable_activation_logging()
    gradients.disable_dgrad_logging()
    model(torch.ones(1, 2, requires_grad=True)).sum().backward()
    activations.save_activations(5)
    gradients.save_dgrads(5)

    def read(kind):
        assert not (tmp_path / kind / "iter_0000005").exists()
        path = tmp_path / kind / "iter_0000004/mp_rank_00.pth"
        return torch.load(path, weights_only=True, map_location="cpu")["model_chunk0"]

    values = read("activations")
    grads = read("dgrads")
    torch.testing.assert_close(values["0/input0"], x.detach())
    torch.testing.assert_close(values["0/output0"], torch.tensor([[5.0]]))
    torch.testing.assert_close(grads["0/output0"], torch.tensor([[10.0]]))
    torch.testing.assert_close(grads["0/input0"], torch.tensor([[20.0, -10.0]]))
    assert not any(value.requires_grad for value in values.values())


class ExpertProjection(nn.Linear):
    def forward(self, x, counts, scale=1):
        return super().forward(x) * scale, None


def test_token_counts_append_by_block_and_depth_without_duplicate_microbatches(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(activations, "_LOGGER", None)
    monkeypatch.setattr(activations, "_GROUPED_LINEAR_TYPES", (ExpertProjection,))
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
    model = nn.Module()

    def projection(path):
        parent = model
        for part in path.split("."):
            child = nn.Module()
            parent.add_module(part, child)
            parent = child
        parent.linear_fc1 = ExpertProjection(2, 1)
        return parent.linear_fc1

    decoder = projection("decoder.layers.3.mlp.experts")
    prediction = projection("mtp.layers.1.mtp_model_layer.layers.2.mlp.experts")
    ignored = projection("other")
    activations.enable_tokens_per_expert_logging([model], str(tmp_path))
    x = torch.ones(4, 2)
    decoder(x, [1, 3])
    decoder(x, [2, 2])
    prediction(x, [0, 4])
    ignored(x, [4, 0])
    activations.save_tokens_per_expert(6)
    activations.save_tokens_per_expert(7)
    decoder(x, [4, 0])
    activations.save_tokens_per_expert(8)
    activations.disable_tokens_per_expert_logging()
    decoder(x, [0, 4])
    activations.save_tokens_per_expert(9)
    rows = (tmp_path / "tokens_per_expert/rank0.jsonl").read_text().splitlines()
    assert [json.loads(row) for row in rows] == [
        {"iter": 6, "block": "decoder", "layer": 3, "tpe": [[1, 3], [2, 2]]},
        {"iter": 6, "block": "mtp", "layer": 2, "mtp_idx": 1, "tpe": [[0, 4]]},
        {"iter": 8, "block": "decoder", "layer": 3, "tpe": [[4, 0]]},
    ]
