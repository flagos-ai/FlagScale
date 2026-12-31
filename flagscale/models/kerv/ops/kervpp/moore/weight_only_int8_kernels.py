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

# Adapted from the KERVRuntimeOptimization MUSA backend (Apache-2.0).
"""Single-allocation W8 dequantization; native MUSA/CUDA GEMM follows it."""

import torch
import triton
import triton.language as tl


@triton.jit
def _dequantize(
    Q,
    S,
    O,
    K: tl.constexpr,
    TOTAL: tl.constexpr,
    GROUP: tl.constexpr,
    GROUPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = index < TOTAL
    scale_index = (index // K) * GROUPS + (index % K) // GROUP
    q = tl.load(Q + index, mask=valid, other=0).to(tl.float32)
    scale = tl.load(S + scale_index, mask=valid, other=0)
    tl.store(O + index, q * scale, mask=valid)


def dequantize(qweight, scales, group_size, dtype):
    output = torch.empty(qweight.shape, device=qweight.device, dtype=dtype)
    _dequantize[(triton.cdiv(qweight.numel(), 1024),)](
        qweight,
        scales,
        output,
        qweight.shape[1],
        qweight.numel(),
        group_size,
        scales.shape[1],
        1024,
        num_warps=4,
    )
    return output
