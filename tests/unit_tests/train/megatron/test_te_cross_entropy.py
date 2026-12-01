# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import sys

import pytest

from megatron.training import arguments


@pytest.mark.parametrize(
    ("fusion", "implementation", "te_supported", "allowed"),
    [
        (True, "te", True, True),
        (True, "te", False, False),
        (True, "te", None, False),
        (True, "native", None, True),
        (False, "te", None, True),
    ],
)
def test_validate_cross_entropy_fusion(monkeypatch, fusion, implementation, te_supported, allowed):
    monkeypatch.setattr(sys, "argv", ["train_gpt.py"])
    args = arguments.parse_args()
    args.num_layers = 2
    args.hidden_size = 128
    args.num_attention_heads = 4
    args.seq_length = args.max_position_embeddings = 128
    args.micro_batch_size = args.train_iters = 1
    args.lr = 1e-4
    args.tokenizer_type = "NullTokenizer"
    args.vocab_size = 1024
    args.cross_entropy_loss_fusion = fusion
    args.cross_entropy_fusion_impl = implementation

    if te_supported is None:
        monkeypatch.delattr(arguments.mcore_utils, "is_te_cross_entropy_supported", raising=False)
    else:
        monkeypatch.setattr(
            arguments.mcore_utils,
            "is_te_cross_entropy_supported",
            lambda: te_supported,
            raising=False,
        )

    if allowed:
        validated = arguments.validate_args(args)
        assert validated.cross_entropy_loss_fusion == fusion
        assert validated.cross_entropy_fusion_impl == implementation
    else:
        with pytest.raises(AssertionError, match="TE fused cross entropy requires"):
            arguments.validate_args(args)
