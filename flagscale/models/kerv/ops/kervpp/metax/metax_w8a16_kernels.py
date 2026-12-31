# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Adapted from KERV (MIT, Copyright (c) 2025 PineTreeWss).
"""Single-row W8A16 linear for MACA with no global BF16 weight workspace."""

import torch
import triton
import triton.language as tl


@triton.jit
def _decode_partials(
    X,
    Q,
    S,
    OUT,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    split = tl.program_id(1)
    columns = split * BLOCK_K + tl.arange(0, BLOCK_K)
    groups = split * (BLOCK_K // 32) + tl.arange(0, BLOCK_K // 32)

    weight_offsets = rows[:, None] * K + columns[None, :]
    weight_mask = (rows[:, None] < N) & (columns[None, :] < K)
    q = tl.load(Q + weight_offsets, weight_mask, other=0).to(tl.float32)
    scale_offsets = rows[:, None] * (K // 32) + groups[None, :]
    scale_mask = (rows[:, None] < N) & (groups[None, :] < K // 32)
    scales = tl.load(S + scale_offsets, scale_mask, other=0).to(tl.float32)
    scales = tl.broadcast_to(scales[:, :, None], (BLOCK_N, BLOCK_K // 32, 32))
    weight = (q * tl.reshape(scales, (BLOCK_N, BLOCK_K))).to(tl.bfloat16)
    x = tl.load(X + columns, columns < K, other=0).to(tl.float32)
    partial = tl.sum(weight.to(tl.float32) * x[None, :], axis=1)
    tl.store(OUT + split * N + rows, partial, rows < N)


@triton.jit
def _sum_partials(
    PARTIAL,
    OUT,
    N: tl.constexpr,
    SPLITS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_SPLITS: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    splits = tl.arange(0, BLOCK_SPLITS)
    values = tl.load(
        PARTIAL + splits[:, None] * N + rows[None, :],
        (splits[:, None] < SPLITS) & (rows[None, :] < N),
        other=0,
    )
    tl.store(OUT + rows, tl.sum(values, axis=0), rows < N)


def _launch_decode(value, qweight, scales, output, block_n, block_k, num_warps):
    n, k = qweight.shape
    splits = triton.cdiv(k, block_k)
    if splits == 1:
        partials = output
    else:
        partials = torch.empty((splits, n), dtype=torch.float32, device=value.device)
    _decode_partials[(triton.cdiv(n, block_n), splits)](
        value,
        qweight,
        scales,
        partials,
        n,
        k,
        block_n,
        block_k,
        num_warps=num_warps,
        enable_fp_fusion=False,
    )
    if splits > 1:
        _sum_partials[(triton.cdiv(n, 128),)](
            partials,
            output,
            n,
            splits,
            128,
            triton.next_power_of_2(splits),
            num_warps=4,
        )


def decode_w8a16(value, qweight, scales):
    """Multiply one BF16 activation row with contiguous group-32 INT8 weights."""
    n, k = qweight.shape
    if value.ndim == 0 or value.shape[-1] != k or value.numel() != k or k == 0 or n == 0 or k % 32:
        raise ValueError("Expected one activation row and a nonempty group-32 weight matrix")
    if value.requires_grad:
        raise ValueError("W8A16 decode is inference-only")
    if (
        value.device.type != "cuda"
        or value.dtype != torch.bfloat16
        or qweight.dtype != torch.int8
        or scales.dtype != torch.bfloat16
        or value.device != qweight.device
        or value.device != scales.device
    ):
        raise ValueError("Expected colocated MACA BF16 activations and scales, and INT8 weights")
    if not qweight.is_contiguous() or not scales.is_contiguous() or scales.numel() != n * (k // 32):
        raise ValueError("Expected contiguous [N, K] weights and [N, K/32] scales")
    output = torch.empty((*value.shape[:-1], n), dtype=torch.bfloat16, device=value.device)
    # Gate/up fit one output reduction. The longer down projection uses split-K.
    block_n, block_k = {(14336, 4096): (4, 4096), (4096, 14336): (32, 512)}.get((n, k), (8, 1024))
    _launch_decode(value.contiguous(), qweight, scales, output, block_n, block_k, 4)
    return output
