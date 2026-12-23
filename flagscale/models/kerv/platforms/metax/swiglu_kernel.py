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
"""MACA BF16 SwiGLU kernel for validated runtime versions."""

import triton
import triton.language as tl


@triton.jit
def _rounded_swiglu(GATE, UP, OUTPUT, count, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < count
    gate = tl.load(GATE + offsets, mask, other=0).to(tl.float32)
    up = tl.load(UP + offsets, mask, other=0).to(tl.float32)
    silu = gate / (1.0 + tl.exp(-gate))
    # MACA 3.8.1 PyTorch SiLU differs at one BF16 rounding midpoint and
    # saturates three additional finite inputs to negative zero.
    negative_zero = tl.full((), 0x80000000, tl.uint32).to(tl.float32, bitcast=True)
    silu = tl.where((gate <= -87.5) & (gate > -float("inf")), negative_zero, silu)
    silu = tl.where(gate == 5.9375, gate, silu).to(tl.bfloat16).to(tl.float32)
    result = (silu * up).to(tl.bfloat16)
    # Preserve native multiply's sign when it rounds to zero.
    product_sign = (silu.to(tl.uint32, bitcast=True) ^ up.to(tl.uint32, bitcast=True)) >> 16
    bits = result.to(tl.uint16, bitcast=True)
    bits = tl.where((bits & 0x7FFF) == 0, product_sign.to(tl.uint16) & 0x8000, bits)
    tl.store(OUTPUT + offsets, bits.to(tl.bfloat16, bitcast=True), mask)
