# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Validate training plans and resume boundaries without remote datasets."""

from types import SimpleNamespace

import pytest
import torch

from tests.coverage_suites.helpers.training import plan


@pytest.mark.parametrize("steps", [6, 12])
def test_short_schedule_reaches_floor_and_does_not_restart(steps):
    from flagscale.train.utils.optim_setup import CosineDecayWithWarmupSchedulerConfig

    cfg = CosineDecayWithWarmupSchedulerConfig(
        num_warmup_steps=4, num_decay_steps=12, peak_lr=0.1, decay_lr=0.01
    )
    parameter = torch.nn.Parameter(torch.ones(()))
    optimizer = torch.optim.SGD([parameter], lr=cfg.peak_lr)
    schedule = cfg.build(optimizer, num_training_steps=steps)
    rates = []
    for _ in range(steps + 3):
        rates.append(optimizer.param_groups[0]["lr"])
        parameter.grad = torch.ones_like(parameter)
        optimizer.step()
        schedule.step()
    assert rates[0] == pytest.approx(0.1 / (1 + steps // 3))
    assert rates[1] > rates[0]
    assert rates[steps // 2] == pytest.approx(0.055)
    assert rates[steps:] == pytest.approx([0.01] * 3)
    assert parameter.item() == pytest.approx(1 - sum(rates))
    assert cfg.num_warmup_steps == 4 and cfg.num_decay_steps == 12


def test_checkpoint_markers_disambiguate_legacy_and_sharded_layouts(tmp_path):
    from megatron.training.checkpointing import _get_checkpoint_format

    flags = SimpleNamespace(use_megatron_fsdp=False)
    with pytest.raises(NotImplementedError, match="unknown checkpoint"):
        _get_checkpoint_format(str(tmp_path), flags)
    (tmp_path / ".metadata").touch()
    assert _get_checkpoint_format(str(tmp_path), flags) == "torch_dcp"
    flags.use_megatron_fsdp = True
    assert _get_checkpoint_format(str(tmp_path), flags) == "fsdp_dtensor"
    (tmp_path / "mp_rank_00").mkdir()
    assert _get_checkpoint_format(str(tmp_path), flags) == "torch"


def test_compressed_attention_cost_saturates_at_available_keys():
    from megatron.training.training import _dsv4_hybrid_self_attention_flops as cost

    args = dict(
        hidden_size=64,
        num_attention_heads=4,
        v_head_dim=16,
        q_lora_rank=8,
        o_groups=2,
        o_lora_rank=8,
        csa_window_size=8,
        seq_length=128,
        n_layers_r0=1,
        n_layers_r4=1,
        n_layers_r128=1,
        dsa_indexer_n_heads=2,
        dsa_indexer_head_dim=8,
        dsa_indexer_topk=32,
    )
    full = cost(**args)
    assert full == cost(**dict(args, dsa_indexer_topk=1000))
    assert cost(**dict(args, dsa_indexer_topk=1))[0] < full[0]
    assert full[1] == pytest.approx(4.5)
    assert cost(**args, csa_dense_mode=True)[1] == pytest.approx(16.5)
    for key in ("dsa_indexer_n_heads", "dsa_indexer_head_dim", "dsa_indexer_topk"):
        with pytest.raises(AssertionError, match=key):
            cost(**dict(args, **{key: None}))


def test_indexer_statistics_account_for_shared_and_repeated_mtp_layers():
    from megatron.training.training import _get_indexer_logging_layer_counts as counts

    args = SimpleNamespace(
        num_layers=4,
        mtp_num_layers=2,
        experimental_attention_variant="dsa",
        indexer_types=["full", "share", "full", "shared"],
    )
    assert counts(args) == (6, 3)
    args.mtp_use_repeated_layer = True
    assert counts(args) == (6, 4)
    args.experimental_attention_variant = None
    assert counts(args) == (6, None)


def test_two_chunk_pipeline_with_asymmetric_edge_stages():
    valid = plan(use_dualpipev=True)
    valid.post_validate_args()
    assert valid.dualpipev_pipeline_model_parallel_size == 2
    for key, value, reason in [
        ("decoder_first_pipeline_num_layers", 3, "first pipeline"),
        ("decoder_last_pipeline_num_layers", 5, "last pipeline"),
        ("num_layers", 14, "middle pipeline"),
        ("overlap_grad_reduce", True, "overlap_grad_reduce"),
        ("mtp_num_layers", 1, "multi-token"),
        ("untie_embeddings_and_output_weights", False, "shared embedding"),
    ]:
        with pytest.raises(AssertionError, match=reason):
            plan(use_dualpipev=True, **{key: value}).post_validate_args()


def test_peft_and_engram_checkpoint_constraints():
    plan(peft_type="lora").post_validate_args()
    with pytest.raises(AssertionError, match="torch format"):
        plan(peft_type="lora", ckpt_format="torch_dist").post_validate_args()
    with pytest.raises(AssertionError, match="MoE"):
        plan(peft_type="lora", num_experts=2).post_validate_args()
    plan(use_engram=True).post_validate_args()
    with pytest.raises(AssertionError, match="distributed_optimizer"):
        plan(use_engram=True, use_distributed_optimizer=False).post_validate_args()
    with pytest.raises(AssertionError, match="parallel size"):
        plan(use_engram=True, engram_embedding_parallel_size=None).post_validate_args()
    with pytest.raises(ValueError, match="Invalid embedding"):
        plan(use_engram=True, engram_embedding_parallel_method="invalid").post_validate_args()
