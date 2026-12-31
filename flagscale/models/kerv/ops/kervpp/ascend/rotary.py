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

# Adapted from the KERVRuntimeOptimization Ascend backend (Apache-2.0).
"""Ascend RoPE tiles all heads of a token together on the AI Core."""

import torch
import triton
import triton.language as tl


@triton.jit
def _rotary(
    q,
    k,
    cos,
    sin,
    oq,
    ok,
    qh: tl.constexpr,
    qt: tl.constexpr,
    qd: tl.constexpr,
    kh: tl.constexpr,
    kt: tl.constexpr,
    kd: tl.constexpr,
    oh: tl.constexpr,
    output_stride: tl.constexpr,
    od: tl.constexpr,
    ph: tl.constexpr,
    pt: tl.constexpr,
    pd: tl.constexpr,
    ct: tl.constexpr,
    cd: tl.constexpr,
    st: tl.constexpr,
    sd: tl.constexpr,
    HEADS_Q: tl.constexpr,
    HEADS_K: tl.constexpr,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
):
    token = tl.program_id(0)
    offsets = tl.arange(0, BLOCK)
    head = offsets // D
    dim = offsets % D
    partner = (dim + D // 2) % D
    sign = tl.where(dim < D // 2, -1.0, 1.0)
    small = tl.arange(0, D)
    c = tl.gather(tl.load(cos + token * ct + small * cd).to(tl.float32), dim, 0)
    s = tl.gather(tl.load(sin + token * st + small * sd).to(tl.float32), dim, 0)
    x = tl.load(q + head * qh + token * qt + dim * qd, head < HEADS_Q, 0).to(tl.float32)
    r = tl.gather(x, head * D + partner, 0) * sign
    y = (x * c).to(q.dtype.element_ty).to(tl.float32) + (r * s).to(q.dtype.element_ty).to(
        tl.float32
    )
    tl.store(oq + head * oh + token * output_stride + dim * od, y, head < HEADS_Q)
    xk = tl.load(k + head * kh + token * kt + dim * kd, head < HEADS_K, 0).to(tl.float32)
    rk = tl.gather(xk, head * D + partner, 0) * sign
    yk = (xk * c).to(k.dtype.element_ty).to(tl.float32) + (rk * s).to(k.dtype.element_ty).to(
        tl.float32
    )
    tl.store(ok + head * ph + token * pt + dim * pd, yk, head < HEADS_K)


def fused_rotary(query, key, cos, sin):
    if query.shape[0] != 1 or key.shape[0] != 1:
        raise ValueError("Ascend RoPE requires batch=1")
    d = query.shape[-1]
    cos = cos.reshape(-1, d)
    sin = sin.reshape(-1, d)
    oq = torch.empty(
        (1, query.shape[2], query.shape[1], d), device=query.device, dtype=query.dtype
    ).transpose(1, 2)
    ok = torch.empty(
        (1, key.shape[2], key.shape[1], d), device=key.device, dtype=key.dtype
    ).transpose(1, 2)
    _rotary[(query.shape[2],)](
        query,
        key,
        cos,
        sin,
        oq,
        ok,
        *query.stride()[1:],
        *key.stride()[1:],
        *oq.stride()[1:],
        *ok.stride()[1:],
        *cos.stride(),
        *sin.stride(),
        HEADS_Q=query.shape[1],
        HEADS_K=key.shape[1],
        D=d,
        BLOCK=triton.next_power_of_2(max(query.shape[1], key.shape[1]) * d),
        num_warps=4,
        enable_fp_fusion=False,
    )
    return oq, ok
