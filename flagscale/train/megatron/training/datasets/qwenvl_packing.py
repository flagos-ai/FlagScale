"""Qwen text and multimodal packed batches. Keep sample order for vision features."""

import torch

from megatron.core.packed_seq_params import PackedSeqParams


def packed_params(boundaries, padded, max_seqlen, local_cp_size=None, cp_group=None):
    """Use the same physical THD offsets for attention, GDN and MTP."""
    offsets = padded if padded is not None else boundaries
    return PackedSeqParams(
        qkv_format="thd",
        cu_seqlens_q=offsets,
        cu_seqlens_kv=offsets,
        cu_seqlens_q_padded=padded,
        cu_seqlens_kv_padded=padded,
        max_seqlen_q=max_seqlen,
        max_seqlen_kv=max_seqlen,
        local_cp_size=local_cp_size,
        cp_group=cp_group,
    )


def pack_vl_batch(tokens, labels, loss_mask, position_ids, image_mask, video_mask,
                  lengths, pad_id, alignment, ignore_index=-100):
    """Compact a fixed number of Energon samples into [1,T], retaining 3-D mRoPE.

    VL targets already predict the next token. Never shift them a second time.
    Only the last segment gets alignment padding, which carries no loss.
    """
    if lengths.shape != (tokens.size(0),) or alignment < 1:
        raise ValueError("Expected one length per sample and a positive alignment")
    keep = torch.arange(tokens.size(1), device=tokens.device)[None, :] < lengths[:, None]
    idx = keep.flatten().nonzero().flatten()
    if idx.numel() == 0:
        raise ValueError("Empty multimodal batch")
    extra = -idx.numel() % alignment
    offsets = torch.nn.functional.pad(lengths.cumsum(0, dtype=torch.int32), (1, 0))
    padded = offsets.clone()
    padded[-1] += extra

    def compact(tensor, fill):
        rows = tensor.flatten(-2).index_select(-1, idx)
        return torch.nn.functional.pad(rows, (0, extra), value=fill).unsqueeze(-2)

    return (
        compact(tokens, pad_id),
        compact(labels, ignore_index),
        compact(loss_mask, 0),
        compact(position_ids, 0),
        compact(image_mask, False),
        compact(video_mask, False),
        offsets,
        packed_params(offsets, padded, int(padded.diff().max().item())),
    )
