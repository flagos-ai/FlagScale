# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Check recomputation and loss chunking against dense forward/backward references."""

from copy import deepcopy

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from flagscale.train.train_config import ActivationCheckpointConfig
from flagscale.train.utils.chunked_cross_entropy import chunked_cross_entropy_loss


@pytest.mark.parametrize("chunk", [0, 1, 3, 10])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_uneven_chunks_weight_unmasked_tokens_once(dtype, chunk):
    # An entire first chunk is padding; the last chunk is shorter.
    values = (
        torch.linspace(-2, 2, 2 * 7 * 5).reshape(2, 5, 7).transpose(1, 2).to(dtype).requires_grad_()
    )
    labels = torch.tensor([[-1, -1, -1, 0, 1, 2, 4], [-1, -1, -1, -1, 2, -1, 3]])
    loss = chunked_cross_entropy_loss(values, labels, chunk_tokens=chunk, ignore_index=-1)
    valid = labels != -1
    ref = F.cross_entropy(values[valid].float(), labels[valid])
    torch.testing.assert_close(loss, ref)
    torch.testing.assert_close(
        torch.autograd.grad(loss, values)[0], torch.autograd.grad(ref, values)[0]
    )
    assert chunked_cross_entropy_loss(values, torch.full_like(labels, -100), 3).item() == 0


@pytest.mark.parametrize(
    "mode,option,wrapped",
    [
        ("none", "2", []),
        ("full", "2", [0, 1]),
        ("selective", "2", [1]),
        ("selective", "op", [0, 1]),
    ],
)
@pytest.mark.parametrize("pattern", [False, True])
def test_checkpoint_policy_preserves_gradients(mode, option, wrapped, pattern):
    from flagscale.train.utils.activation_checkpoint import apply_activation_checkpointing

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(87)
        plain = nn.Sequential(
            *(
                nn.Sequential(nn.Linear(8, 8, bias=False), nn.SiLU(), nn.Linear(8, 8, bias=False))
                for _ in range(2)
            )
        )
        model = deepcopy(plain)
        original = list(model)
        cfg = ActivationCheckpointConfig(
            mode=mode,
            selective_ac_option=option,
            checkpoint_patterns=["^[01]$"] if pattern else None,
        )
        apply_activation_checkpointing(model, cfg, units=original)
        assert [i for i in range(2) if model[i] is not original[i]] == wrapped
        x = torch.randn(4, 8, requires_grad=True)
        y = x.detach().clone().requires_grad_()
        ref, actual = plain(x), model(y)
        torch.testing.assert_close(ref, actual)
        ref.square().sum().backward()
        actual.square().sum().backward()
        torch.testing.assert_close(x.grad, y.grad)
        for a, b in zip(plain.parameters(), model.parameters(), strict=True):
            assert b.grad is not None
            torch.testing.assert_close(a.grad, b.grad)


def test_memory_budget_requires_compile():
    from flagscale.train.utils.activation_checkpoint import apply_activation_checkpointing

    with pytest.raises(AssertionError, match="torch.compile"):
        apply_activation_checkpointing(
            nn.Identity(), ActivationCheckpointConfig(mode="memory_budget")
        )
