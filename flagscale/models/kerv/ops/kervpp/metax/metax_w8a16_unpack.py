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
"""Exact group-32 weight reconstruction for the existing MACA BF16 linear."""

import triton
import triton.language as tl


@triton.jit
def _unpack_group32(QUANTIZED, SCALES, WEIGHT, GROUPS: tl.constexpr):
    groups = tl.program_id(0) * 64 + tl.arange(0, 64)
    offsets = groups[:, None] * 32 + tl.arange(0, 32)[None, :]
    valid = groups < GROUPS
    quantized = tl.load(QUANTIZED + offsets, valid[:, None], other=0).to(tl.float32)
    scale = tl.load(SCALES + groups, valid, other=0).to(tl.float32)
    tl.store(WEIGHT + offsets, quantized * scale[:, None], valid[:, None])


@triton.jit
def _decode(Q, S, W, N: tl.constexpr, GROUP: tl.constexpr, BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    q = tl.load(Q + index, index < N, other=0).to(tl.float32)
    scale = tl.load(S + index // GROUP, index < N, other=0).to(tl.float32)
    tl.store(W + index, q * scale, index < N)


def unpack_w8a16(quantized, scales, workspace, *, grouped=True):
    """Read each BF16 scale once per group, producing the original BF16 weight bits."""
    groups = scales.numel()
    if quantized.numel() != groups * 32 or workspace.numel() != quantized.numel():
        raise ValueError("Invalid group-32 weight layout")
    if grouped:
        _unpack_group32[(triton.cdiv(groups, 64),)](
            quantized, scales, workspace, groups, num_warps=4
        )
    else:
        count = quantized.numel()
        _decode[(triton.cdiv(count, 1024),)](quantized, scales, workspace, count, 32, 1024)
