# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import sys

from megatron.training import arguments


def test_packed_training_cli(monkeypatch):
    """The dataclass parser must expose the same options as the training YAML."""
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_qwen35.py",
            "--gqa-kv-only",
            "--moe-shared-expert-sequence-local",
            "--retained-attention-layers-per-stage",
            "3",
            "5",
            "--chunked-cross-entropy",
            "--cross-entropy-chunk-size",
            "4096",
            "--cross-entropy-loss-fusion",
            "--cross-entropy-fusion-impl",
            "native",
            "--moe-hybridep-max-tokens-per-rank",
            "8192",
            "--moe-hybridep-pad-uneven-dispatch-inputs",
        ],
    )
    args = arguments.parse_args()
    assert args.gqa_kv_only and args.moe_shared_expert_sequence_local
    assert args.retained_attention_layers_per_stage == [3, 5]
    assert args.chunked_cross_entropy and args.cross_entropy_chunk_size == 4096
    assert args.cross_entropy_loss_fusion and args.cross_entropy_fusion_impl == "native"
    assert args.moe_hybridep_max_tokens_per_rank == 8192
    assert args.moe_hybridep_pad_uneven_dispatch_inputs
