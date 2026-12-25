# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.
"""Verify legacy projection layouts and numerical restart of an optimizer step."""

from argparse import Namespace

import pytest
import torch
from torch import nn

from megatron.training.checkpointing import fix_query_key_value_ordering, generate_state_dict


@pytest.mark.parametrize("version", [0, 1.0, 2.0])
def test_attention_checkpoint_restores_per_head_qkv_and_kv_weights_and_biases(version):
    # Two heads, two features per head. Each row has an independent identity.
    attention = nn.Module()
    attention.hidden_size_per_attention_head = 2
    attention.num_attention_heads_per_partition = 2
    attention.query_key_value = nn.Linear(4, 12)
    attention.key_value = nn.Linear(4, 8)
    layer = nn.Module()
    layer.self_attention = attention
    model = nn.Module()
    model.language_model = nn.Module()
    model.language_model.encoder = nn.Module()
    model.language_model.encoder.layers = nn.ModuleList([layer])
    projections = [attention.query_key_value, attention.key_value]
    for proj in projections:
        names = [
            (h, part, d)
            for h in range(2)
            for part in range(proj.out_features // 4)
            for d in range(2)
        ]
        if version == 0:
            order = sorted(range(len(names)), key=lambda i: names[i][1])
        elif version == 1:
            order = sorted(range(len(names)), key=lambda i: (names[i][0], names[i][2]))
        else:
            order = list(range(len(names)))
        with torch.no_grad():
            proj.bias.copy_(torch.tensor(order))
            proj.weight.copy_(torch.tensor(order)[:, None] + torch.arange(4))

    fix_query_key_value_ordering([model], version)
    for proj in projections:
        rows = torch.arange(proj.out_features, dtype=proj.bias.dtype)
        torch.testing.assert_close(proj.bias, rows)
        torch.testing.assert_close(proj.weight, rows[:, None] + torch.arange(4))


class _CheckpointLinear(nn.Linear):
    state_dict_for_save_checkpoint = nn.Linear.state_dict


class _TrainingSGD(torch.optim.SGD):
    is_stub_optimizer = False


def test_serialized_momentum_and_schedule_reproduce_next_update(tmp_path):
    def setup():
        model = _CheckpointLinear(2, 1)
        optimizer = _TrainingSGD(model.parameters(), lr=0.1, momentum=0.9)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.5)
        return model, optimizer, scheduler

    def step(model, optimizer, scheduler):
        optimizer.zero_grad()
        model(torch.tensor([[1.0, 2.0]])).sum().backward()
        optimizer.step()
        scheduler.step()

    original = setup()
    step(*original)
    model, optimizer, scheduler = original
    args = Namespace(ckpt_format="torch", no_save_rng=False, no_save_optim=False)
    rng = torch.get_rng_state()
    checkpoint = generate_state_dict(
        args, [model], optimizer, scheduler, [rng], iteration=1, rerun_state={"step": 1}
    )
    path = tmp_path / "train.pt"
    torch.save(checkpoint, path)
    step(*original)
    saved = torch.load(path, map_location="cpu", weights_only=False)
    assert saved["iteration"] == saved["rerun_state_machine"]["step"] == 1
    assert torch.equal(saved["rng_state"][0], rng)
    restored = setup()
    for target, key in zip(restored, ["model", "optimizer", "opt_param_scheduler"], strict=True):
        target.load_state_dict(saved[key])
    step(*restored)
    assert restored[2].get_last_lr() == scheduler.get_last_lr()
    torch.testing.assert_close(restored[0].state_dict(), model.state_dict())

    args.no_save_rng = args.no_save_optim = True
    model_only = generate_state_dict(args, [model, restored[0]], optimizer, scheduler, [rng])
    assert set(model_only) == {"model0", "model1", "args", "checkpoint_version"}
