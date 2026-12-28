# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch

from megatron.training.datasets.qwenvl_packing import pack_vl_batch

from flagscale.models.megatron.qwen2_5_vl.language_module import QwenVLLanguageModelEmbedding


@pytest.mark.parametrize("alignment", [1, 4])
def test_pack_vl_batch(alignment):
    # Two images plus text-only and video samples, with pre-shifted assistant targets.
    tokens = torch.tensor([[4, 8, 8, 3], [6, 8, 0, 0], [7, 5, 0, 0], [9, 9, 4, 0]])
    labels = torch.tensor(
        [[8, -100, 3, -100], [8, -100, -100, -100], [5, -100, -100, -100], [-100, 4, -100, -100]]
    )
    pos = torch.arange(48).reshape(3, 4, 4)
    loss = labels.ne(-100).float()
    lengths = torch.tensor([4, 2, 2, 3])
    packed = pack_vl_batch(
        tokens, labels, loss, pos, tokens == 8, tokens == 9, lengths, 0, alignment
    )
    ids, targets, mask, positions, image, video, actual, params = packed
    keep = tokens.ne(0)
    n = keep.sum().item()
    total = n + (-n % alignment)
    assert ids.shape == (1, total)
    assert positions.shape == (3, 1, total)
    assert torch.equal(positions[:, 0, :n], pos[:, keep])
    for source, result, fill in (
        (tokens, ids, 0),
        (labels, targets, -100),
        (loss, mask, 0),
        (tokens == 8, image, False),
        (tokens == 9, video, False),
    ):
        assert torch.equal(result[0, :n], source[keep])
        assert (result[0, n:] == fill).all()
    assert actual.tolist() == [0, 4, 6, 8, n]
    assert params.qkv_format == "thd"
    assert params.cu_seqlens_q.dtype == torch.int32
    assert params.cu_seqlens_q.tolist() == [0, 4, 6, 8, total]
    assert torch.equal(params.cu_seqlens_q, params.cu_seqlens_kv)
    assert params.max_seqlen_q == params.max_seqlen_kv == 4


def test_multimodal_embeddings_respect_sample_order():
    module = SimpleNamespace(
        config=SimpleNamespace(sequence_parallel=False, fp32_residual_connection=False),
        reduce_scatter_embeddings=False,
        word_embeddings=lambda x: torch.zeros((*x.shape, 1)),
        add_position_embedding=False,
        tokentype_embeddings=None,
        embedding_dropout=torch.nn.Identity(),
    )
    ids = torch.tensor([[1, 8, 8, 9], [8, 9, 8, 1]])
    features = torch.tensor([[11.0], [12.0], [21.0], [22.0]], requires_grad=True)
    out = QwenVLLanguageModelEmbedding.forward(
        module,
        ids,
        None,
        image_input_mask=ids.T == 8,
        image_embeds=features,
        video_input_mask=ids.T == 9,
        video_embeds=torch.tensor([[13.0], [23.0]]),
    )
    dense = out.squeeze(-1).T
    assert dense.tolist() == [[0, 11, 12, 13], [21, 23, 22, 0]]
    dense[0].sum().backward()
    assert features.grad.flatten().tolist() == [1, 1, 0, 0]
