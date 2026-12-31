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
"""MetaX RMSNorm and RoPE preserving the original BF16 rounding boundaries."""

import torch
import triton
import triton.language as tl


@triton.jit
def _tail(X, W, I, Y, D: tl.constexpr):
    row = tl.program_id(0)
    d = tl.arange(0, D)
    x = tl.load(X + row * D + d).to(tl.float32)
    normalized = (x * tl.load(I + row)).to(tl.bfloat16)
    tl.store(Y + row * D + d, normalized * tl.load(W + d))


def rms_native(x, weight, eps):
    """Keep the MACA reduction order and round to BF16 before applying weight."""
    inverse = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps)
    y = torch.empty_like(x)
    _tail[(x.numel() // 4096,)](x, weight, inverse, y, 4096, num_warps=4, enable_fp_fusion=False)
    return y


@triton.jit(do_not_specialize=["N"])
def _rope(
    Q,
    K,
    C,
    S,
    OQ,
    OK,
    N,
    H: tl.constexpr,
    D: tl.constexpr,
    QS1: tl.constexpr,
    QS2: tl.constexpr,
    KS1: tl.constexpr,
    KS2: tl.constexpr,
    OS1: tl.constexpr,
    OS2: tl.constexpr,
    KT1: tl.constexpr,
    KT2: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < N
    d = i % D
    h = (i // D) % H
    t = i // (D * H)
    r = (d + D // 2) % D
    sign = tl.where(d < D // 2, -1.0, 1.0)
    c = tl.load(C + t * D + d, valid, other=0).to(tl.float32)
    s = tl.load(S + t * D + d, valid, other=0).to(tl.float32)
    q = tl.load(Q + h * QS1 + t * QS2 + d, valid, other=0).to(tl.float32)
    qr = tl.load(Q + h * QS1 + t * QS2 + r, valid, other=0).to(tl.float32) * sign
    k = tl.load(K + h * KS1 + t * KS2 + d, valid, other=0).to(tl.float32)
    kr = tl.load(K + h * KS1 + t * KS2 + r, valid, other=0).to(tl.float32) * sign
    # Round both products before addition to match the eager BF16 path.
    a = (q * c).to(tl.bfloat16).to(tl.float32)
    b = (qr * s).to(tl.bfloat16).to(tl.float32)
    ka = (k * c).to(tl.bfloat16).to(tl.float32)
    kb = (kr * s).to(tl.bfloat16).to(tl.float32)
    tl.store(OQ + h * OS1 + t * OS2 + d, a + b, valid)
    tl.store(OK + h * KT1 + t * KT2 + d, ka + kb, valid)


def rope(q, k, cos, sin):
    """Rotate verified batch-one inputs using pre-indexed HF cosine and sine."""
    oq = torch.empty_like(q)
    ok = torch.empty_like(k)
    _rope[(triton.cdiv(q.numel(), 256),)](
        q,
        k,
        cos.contiguous(),
        sin.contiguous(),
        oq,
        ok,
        q.numel(),
        q.shape[1],
        128,
        *q.stride()[1:3],
        *k.stride()[1:3],
        *oq.stride()[1:3],
        *ok.stride()[1:3],
        256,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return oq, ok
