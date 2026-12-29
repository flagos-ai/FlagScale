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

def _pack_count(lengths, limit):
    """Fewest contiguous nonempty packs for positive lengths bounded by limit."""
    count, used = 1, 0
    for length in lengths:
        if used + length > limit:
            count += 1
            used = 0
        used += length
    return count


def vl_pack_ranges(lengths, limit, count):
    """Minimize the longest pack while preserving the input order and pack count."""
    if not lengths or min(lengths) <= 0 or max(lengths) > limit:
        raise ValueError("Each VL sample must fit the token budget")
    if not _pack_count(lengths, limit) <= count <= len(lengths):
        raise ValueError("Infeasible VL pack count")
    if count == 1:
        return [(0, len(lengths))]
    low, high = max(lengths), limit
    while low < high:
        mid = (low + high) // 2
        if _pack_count(lengths, mid) <= count:
            high = mid
        else:
            low = mid + 1
    ranges = []
    start, used = 0, 0
    for i, length in enumerate(lengths):
        # Reserve one sample per remaining pack even if this rank needs fewer splits.
        if used + length > low or len(lengths) - i == count - len(ranges) - 1:
            ranges.append((start, i))
            start, used = i, 0
        used += length
    ranges.append((start, len(lengths)))
    return ranges


def split_vl_batch(batch, ranges):
    """Slice CPU tensors before TP broadcast. Media rows are concatenated across samples."""
    if len(ranges) == 1:
        yield batch
        return
    counts = batch["media_counts"]
    media_offsets = torch.nn.functional.pad(counts.cumsum(0), (0, 0, 1, 0)).tolist()
    patches = {}
    for kind in ("image", "video"):
        grids = batch[kind + "_thw_grids"].reshape(-1, 3)
        patches[kind] = [0] + grids.prod(-1).cumsum(0).tolist()

    for start, stop in ranges:
        part = {k: batch[k][start:stop] for k in ("__keys__", "seq_lengths", "media_counts")}
        width = int(part["seq_lengths"].max())
        for key in ("text", "target", "image_input_mask", "video_input_mask"):
            part[key] = batch[key][start:stop, :width].contiguous()
        for column, (kind, key) in enumerate((("image", "imgs"), ("video", "videos"))):
            first, last = media_offsets[start][column], media_offsets[stop][column]
            grid_key = kind + "_thw_grids"
            part[grid_key] = batch[grid_key][first:last]
            part[key] = batch[key][patches[kind][first]:patches[kind][last]]
            if kind == "video":
                part["second_per_grid_ts"] = batch["second_per_grid_ts"][first:last]
        yield part


def _has_unsupervised_sample(batch):
    target = batch["target"]
    lengths = batch["seq_lengths"].to(device=target.device)
    valid = torch.arange(target.size(1), device=target.device)[None, :] < lengths[:, None]
    return (~(valid & (target != -100)).any(dim=1)).any().item()


def prepare_vl_microbatches(iterator, num_batches, limit, is_reader, device):
    """Synchronize split counts across TP and DP without changing the sample stream."""
    batches = [next(iterator) for _ in range(num_batches)] if is_reader else []
    lengths = [batch["seq_lengths"].tolist() for batch in batches]
    counts = [_pack_count(row, limit) for row in lengths] if is_reader else [0] * num_batches
    # Never let get_batch silently advance to the next pack after truncating all targets.
    invalid = any(_has_unsupervised_sample(batch) for batch in batches)
    plan = torch.tensor([int(invalid), *counts], dtype=torch.int32, device=device)
    torch.distributed.all_reduce(plan, op=torch.distributed.ReduceOp.MAX)
    invalid, *counts = plan.tolist()
    if invalid:
        raise ValueError("A VL sample has no supervised tokens after truncation")
    if not is_reader:
        return None, sum(counts)
    parts = (
        part
        for batch, row, count in zip(batches, lengths, counts)
        for part in split_vl_batch(batch, vl_pack_ranges(row, limit, count))
    )
    return parts, sum(counts)
