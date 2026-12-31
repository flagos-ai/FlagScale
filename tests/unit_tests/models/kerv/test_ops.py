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

import importlib
import os
import subprocess
import sys

import pytest
import torch

from flagscale.models.kerv.ops import (
    bundled_runtime_path,
    configure_kerv_ops,
    kerv_action_projection_select,
    kerv_action_verify_accept,
    kerv_add_rms_norm,
    kerv_down_proj_residual_rms_norm,
    kerv_draft_action_topk,
    kerv_kv_accept_commit,
    kerv_kv_commit,
    kerv_logical_kv_commit,
    kerv_o_proj_residual_rms_norm,
    kerv_rope_kv_store,
    kerv_silu_mul,
    kerv_static_tree_pack,
    kerv_tree_embed_pack,
    kerv_value_cache_store,
    kerv_verify_accept_control,
    kerv_vision_add_layer_norm,
    kerv_vision_bias_gelu,
    load_embodied_ops,
    static_tree_attention,
    static_tree_attention_reference,
)


def test_complete_runtime_imports_without_triton():
    modules = (
        "adaptive_linear_fusion",
        "adaptive_rms_norm",
        "adaptive_rotary_fusion",
        "embodied_ops",
        "fused_logsoftmax_topk",
        "rotary_cache",
        "tree_attention_mask",
    )
    script = (
        "import importlib, sys; "
        "sys.modules['triton'] = None; "
        f"modules = {modules!r}; "
        "[importlib.import_module('KERVRuntimeOptimization.' + name) for name in modules]"
    )
    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.pathsep.join(
        (str(bundled_runtime_path()), environment.get("PYTHONPATH", ""))
    )

    subprocess.run(
        [sys.executable, "-c", script],
        check=True,
        env=environment,
        capture_output=True,
        text=True,
    )


def test_public_namespace_and_cpu_fallbacks():
    gate = torch.randn(2, 8)
    up = torch.randn_like(gate)
    expected = torch.nn.functional.silu(gate.clone()) * up
    result = kerv_silu_mul(gate, up)
    torch.testing.assert_close(result, expected)

    hidden = torch.randn(2, 8)
    residual = torch.randn_like(hidden)
    weight = torch.randn(8)
    expected = torch.nn.functional.rms_norm(hidden + residual, (8,), weight, 1e-6)
    result = kerv_add_rms_norm(hidden, residual, weight, 1e-6)
    torch.testing.assert_close(result, expected)

    logits = torch.randn(3, 5, 17)
    candidates = torch.randint(0, 17, (3, 5))
    best, length = kerv_verify_accept_control(logits, candidates, 0.0, 0)
    predicted = logits[:, :-1].argmax(-1)
    accepted = torch.cumprod((candidates[:, 1:] == predicted).int(), dim=1).sum(dim=1)
    assert torch.equal(best, accepted.argmax())
    assert torch.equal(length, accepted.max())

    draft = torch.arange(12).reshape(1, 12)
    kept = torch.tensor([0, 3, 7])
    packed = kerv_static_tree_pack(draft, kept, 5)
    assert packed.tolist() == [[0, 3, 7, 0, 0]]

    hidden = torch.randn(2, 8)
    weight = torch.randn(11, 8)
    expected_ids = torch.nn.functional.linear(hidden, weight).argmax(dim=-1) + 100
    torch.testing.assert_close(kerv_action_projection_select(hidden, weight, 100), expected_ids)

    destination = torch.zeros(1, 2, 8, 4)
    source = torch.ones(1, 2, 3, 4)
    kerv_kv_commit(destination, source, 2)
    assert torch.equal(destination[..., 2:5, :], source)

    cache = torch.zeros(1, 2, 8, 4)
    kerv_value_cache_store(cache, source, 1)
    assert torch.equal(cache[..., 1:4, :], source)


def test_static_tree_attention_cpu_reference():
    query = torch.randn(1, 2, 3, 4)
    key = torch.randn(1, 2, 5, 4)
    value = torch.randn(1, 2, 5, 4)
    ancestors = torch.tensor([[0, 1], [0, 2], [0, 4]])
    result = static_tree_attention(query, key, value, ancestors, 2)
    expected = static_tree_attention_reference(query, key, value, ancestors, 2)
    torch.testing.assert_close(result, expected)


def test_phase2_public_interfaces_cpu_native():
    """Exercise every phase-two schema without requiring CUDA/Triton."""
    configure_kerv_ops(
        enabled=True,
        backend="native",
        include=(
            "kerv_tree_embed_pack,kerv_rope_kv_store,kerv_action_verify_accept,"
            "kerv_draft_action_topk,kerv_kv_accept_commit,kerv_vision_add_layer_norm,"
            "kerv_vision_bias_gelu,kerv_o_proj_residual_rms_norm,"
            "kerv_down_proj_residual_rms_norm,kerv_logical_kv_commit"
        ),
    )

    tokens = torch.tensor([[2, 5, 7, 11]])
    keep = torch.tensor([0, 2])
    embedding = torch.randn(16, 8)
    packed = kerv_tree_embed_pack(tokens, keep, embedding, 3)
    expected_ids = torch.tensor([[2, 7, 2]])
    torch.testing.assert_close(packed, embedding[expected_ids])

    query = torch.randn(1, 2, 3, 128)
    key = torch.randn_like(query)
    value = torch.randn_like(query)
    cos = torch.randn(1, 3, 128)
    sin = torch.randn_like(cos)
    key_cache = torch.zeros(1, 2, 12, 128)
    value_cache = torch.zeros_like(key_cache)
    rotated = kerv_rope_kv_store(
        query, key, value, cos, sin, torch.empty(0, dtype=torch.long), key_cache, value_cache, 4
    )
    assert rotated.shape == query.shape
    torch.testing.assert_close(value_cache[:, :, 4:7], value)

    hidden = torch.randn(6, 8)
    action_weight = torch.randn(32, 8)
    candidates = torch.randint(0, 32, (2, 3))
    best, length, next_token = kerv_action_verify_accept(hidden, action_weight, candidates, 0.0, 0)
    logits = torch.nn.functional.linear(hidden, action_weight).reshape(2, 3, 32)
    predicted = logits.argmax(-1)
    accepted = torch.cumprod((predicted[:, :-1] == candidates[:, 1:]).to(torch.int32), dim=1).sum(
        -1
    )
    assert torch.equal(best, accepted.argmax())
    assert torch.equal(length, accepted[best])
    assert torch.equal(next_token, predicted[best, length.clamp_max(2)])

    values, indices = kerv_draft_action_topk(hidden, action_weight, 100, 4)
    ref_values, ref_indices = torch.sort(
        torch.nn.functional.log_softmax(logits.reshape(-1, 32)[0].float(), dim=-1),
        dim=-1,
        descending=True,
        stable=True,
    )
    torch.testing.assert_close(values[0], ref_values[:4].to(values.dtype))
    assert torch.equal(indices[0], ref_indices[:4] + 100)

    storage = torch.zeros(2, 2, 1, 2, 16, 4)
    source = torch.randn_like(storage[..., :3, :])
    storage[..., 6:9, :].copy_(source)
    indices = torch.tensor([2, 0, 1])
    expected = storage[..., 6 + indices, :].clone()
    scratch = torch.empty_like(expected)
    kerv_kv_accept_commit(storage, indices, 6, scratch=scratch)
    torch.testing.assert_close(storage[..., 6:9, :], expected)

    x = torch.randn(4, 8)
    residual = torch.randn_like(x)
    norm_weight = torch.randn(8)
    bias = torch.randn(8)
    norm = kerv_vision_add_layer_norm(x, residual, norm_weight, bias, 1e-5)
    expected_norm = torch.nn.functional.layer_norm(x + residual, (8,), norm_weight, bias, 1e-5)
    torch.testing.assert_close(norm, expected_norm)
    gelu = kerv_vision_bias_gelu(x, bias)
    torch.testing.assert_close(gelu, torch.nn.functional.gelu(x + bias, approximate="none"))

    proj = torch.randn(8, 8)
    rms = torch.randn(8)
    for op in (kerv_o_proj_residual_rms_norm, kerv_down_proj_residual_rms_norm):
        value = op(x, proj, residual, rms, 1e-5, bias)
        expected_value = torch.nn.functional.rms_norm(
            torch.nn.functional.linear(x, proj, bias) + residual,
            (8,),
            rms,
            1e-5,
        )
        torch.testing.assert_close(value, expected_value)

    logical = torch.zeros(12, dtype=torch.long)
    result = kerv_logical_kv_commit(logical, torch.tensor([8, 4]), 3)
    assert result.tolist() == [0, 0, 0, 8, 4, 0, 0, 0, 0, 0, 0, 0]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_verify_accept_cuda_matches_aten():
    logits = torch.randn(49, 9, 256, device="cuda", dtype=torch.bfloat16)
    candidates = torch.randint(0, 256, (49, 9), device="cuda")
    result = kerv_verify_accept_control(logits, candidates, 0.0, 0)
    predicted = logits[:, :-1].argmax(-1)
    accepted = torch.cumprod((candidates[:, 1:] == predicted).int(), dim=1).sum(dim=1)
    assert torch.equal(result[0], accepted.argmax())
    assert torch.equal(result[1], accepted.max())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_static_tree_attention_cuda_matches_reference():
    # Build a duplicate-free binary ancestor chain for the tree portion.  The
    # production KERV templates have the same invariant.
    from flagscale.models.kerv.ops import configure_kerv_ops

    configure_kerv_ops(
        enabled=True,
        include="kerv_static_tree_attention",
        backend="triton",
    )
    for depth in (4, 5, 8):
        query = torch.randn(1, 2, 64, 128, device="cuda", dtype=torch.bfloat16)
        key = torch.randn_like(query)
        value = torch.randn_like(query)
        ancestors = torch.full((64, depth), -1, device="cuda", dtype=torch.long)
        for row in range(32, 64):
            chain = []
            node = row
            while node >= 32 and len(chain) < depth:
                chain.append(node)
                node = 32 + (node - 33) // 2 if node >= 33 else -1
            ancestors[row, : len(chain)] = torch.tensor(chain, device="cuda")
        result = static_tree_attention(query, key, value, ancestors, 32)
        expected = static_tree_attention_reference(query, key, value, ancestors, 32)
        torch.testing.assert_close(result, expected, rtol=2e-2, atol=2e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_static_tree_attention_fixed_prefix_gap_matches_reference():
    """Unused fixed-prefix slots must never participate in tree attention."""
    configure_kerv_ops(
        enabled=True,
        include="kerv_static_tree_attention",
        backend="triton",
    )
    tree_start, valid_prefix, tree_nodes = 288, 279, 64
    query = torch.randn(1, 2, tree_nodes, 128, device="cuda", dtype=torch.bfloat16)
    key = torch.randn(
        1,
        2,
        tree_start + tree_nodes,
        128,
        device="cuda",
        dtype=torch.bfloat16,
    )
    value = torch.randn_like(key)
    ancestors = torch.full((tree_nodes, 8), -1, device="cuda", dtype=torch.long)
    for row in range(tree_nodes):
        start = max(0, row - 7)
        nodes = torch.arange(start, row + 1, device="cuda") + tree_start
        ancestors[row, : nodes.numel()] = nodes
    valid_prefix_tensor = torch.tensor(valid_prefix, device="cuda", dtype=torch.int32)
    result = static_tree_attention(
        query,
        key,
        value,
        ancestors,
        tree_start,
        valid_prefix_tokens=valid_prefix_tensor,
    )
    expected = static_tree_attention_reference(
        query,
        key,
        value,
        ancestors,
        tree_start,
        valid_prefix_tokens=valid_prefix_tensor,
    )
    torch.testing.assert_close(result, expected, rtol=2e-2, atol=2e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("depth", [4, 5, 8])
def test_static_tree_attention_zero_valid_prefix_with_ancestors_cuda(dtype, depth):
    """valid_prefix_tokens == 0 must not poison tree ancestor attention with NaN."""
    load_embodied_ops()
    sta_mod = importlib.import_module("KERVRuntimeOptimization.embodied_ops.static_tree_attention")
    configure_kerv_ops(
        enabled=True,
        include="kerv_static_tree_attention",
        backend="triton",
    )

    torch.manual_seed(0)
    prefix_tokens, query_tokens = 128, 19
    query = torch.randn(1, 2, query_tokens, 128, device="cuda", dtype=dtype)
    key = torch.randn(1, 2, prefix_tokens + query_tokens, 128, device="cuda", dtype=dtype)
    value = torch.randn_like(key)
    ancestors = torch.full((query_tokens, depth), -1, device="cuda", dtype=torch.int32)
    for row in range(query_tokens):
        start = max(0, row - (depth - 1))
        nodes = torch.arange(start, row + 1, device="cuda", dtype=torch.int32) + prefix_tokens
        ancestors[row, : nodes.numel()] = nodes

    vp_dtype = torch.int64 if depth == 8 else torch.int32
    valid_prefix_zero = torch.tensor([0], device="cuda", dtype=vp_dtype)
    assert sta_mod.is_supported(query, key, value, ancestors, prefix_tokens, valid_prefix_zero)

    result = static_tree_attention(
        query,
        key,
        value,
        ancestors,
        prefix_tokens,
        valid_prefix_tokens=valid_prefix_zero,
    )
    op_result = torch.ops.flagos_embodied.kerv_static_tree_attention(
        query,
        key,
        value,
        ancestors,
        prefix_tokens,
        None,
        valid_prefix_zero,
    )
    expected = static_tree_attention_reference(
        query,
        key,
        value,
        ancestors,
        prefix_tokens,
        valid_prefix_tokens=valid_prefix_zero,
    )

    assert not torch.isnan(result).any()
    assert not torch.isnan(op_result).any()
    assert torch.equal(result, op_result)
    tol = 2e-3 if dtype == torch.float16 else 2e-2
    torch.testing.assert_close(result, expected, rtol=tol, atol=tol)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_static_tree_attention_invalid_ancestors_and_empty_rows_cuda(dtype):
    """All-invalid ancestors with partial or zero valid prefix must match reference without NaN."""
    load_embodied_ops()
    sta_mod = importlib.import_module("KERVRuntimeOptimization.embodied_ops.static_tree_attention")
    configure_kerv_ops(
        enabled=True,
        include="kerv_static_tree_attention",
        backend="triton",
    )

    torch.manual_seed(1)
    prefix_tokens, query_tokens = 128, 16
    query = torch.randn(1, 2, query_tokens, 128, device="cuda", dtype=dtype)
    key = torch.randn(1, 2, prefix_tokens + query_tokens, 128, device="cuda", dtype=dtype)
    value = torch.randn_like(key)
    all_invalid_ancestors = torch.full((query_tokens, 4), -1, device="cuda", dtype=torch.int32)

    # 1. Partial valid_prefix_tokens with all-invalid ancestors (anc == -1).
    vp_partial = torch.tensor([5], device="cuda", dtype=torch.int32)
    assert sta_mod.is_supported(query, key, value, all_invalid_ancestors, prefix_tokens, vp_partial)
    partial_out = static_tree_attention(
        query,
        key,
        value,
        all_invalid_ancestors,
        prefix_tokens,
        valid_prefix_tokens=vp_partial,
    )
    partial_ref = static_tree_attention_reference(
        query,
        key,
        value,
        all_invalid_ancestors,
        prefix_tokens,
        valid_prefix_tokens=vp_partial,
    )
    assert not torch.isnan(partial_out).any()
    tol = 2e-3 if dtype == torch.float16 else 2e-2
    torch.testing.assert_close(partial_out, partial_ref, rtol=tol, atol=tol)

    # 2. valid_prefix_tokens == 0 with all-invalid ancestors (anc == -1): 0 visible keys.
    vp_zero = torch.tensor([0], device="cuda", dtype=torch.int32)
    empty_out = static_tree_attention(
        query,
        key,
        value,
        all_invalid_ancestors,
        prefix_tokens,
        valid_prefix_tokens=vp_zero,
    )
    empty_op = torch.ops.flagos_embodied.kerv_static_tree_attention(
        query,
        key,
        value,
        all_invalid_ancestors,
        prefix_tokens,
        None,
        vp_zero,
    )
    empty_ref = static_tree_attention_reference(
        query,
        key,
        value,
        all_invalid_ancestors,
        prefix_tokens,
        valid_prefix_tokens=vp_zero,
    )
    assert not torch.isnan(empty_out).any()
    assert not torch.isnan(empty_ref).any()
    assert torch.count_nonzero(empty_out).item() == 0
    assert torch.equal(empty_out, empty_op)
    assert torch.equal(empty_out, empty_ref)

    # 3. Mixed rows in the same tile: even rows have valid ancestors, odd rows have 0 visible keys.
    mixed_ancestors = all_invalid_ancestors.clone()
    even_rows = torch.arange(0, query_tokens, 2, device="cuda", dtype=torch.int32)
    mixed_ancestors[0::2, 0] = prefix_tokens + even_rows
    mixed_out = static_tree_attention(
        query,
        key,
        value,
        mixed_ancestors,
        prefix_tokens,
        valid_prefix_tokens=vp_zero,
    )
    mixed_ref = static_tree_attention_reference(
        query,
        key,
        value,
        mixed_ancestors,
        prefix_tokens,
        valid_prefix_tokens=vp_zero,
    )
    assert not torch.isnan(mixed_out).any()
    assert torch.count_nonzero(mixed_out[:, :, 1::2, :]).item() == 0
    torch.testing.assert_close(mixed_out, mixed_ref, rtol=tol, atol=tol)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_static_tree_attention_fp16_large_ancestor_dot_product_cuda():
    """FP16 ancestor dot products exceeding 65504 before scaling must accumulate in FP32."""
    load_embodied_ops()
    sta_mod = importlib.import_module("KERVRuntimeOptimization.embodied_ops.static_tree_attention")
    configure_kerv_ops(
        enabled=True,
        include="kerv_static_tree_attention",
        backend="triton",
    )

    prefix_tokens, query_tokens = 64, 16
    ancestors = torch.full((query_tokens, 4), -1, device="cuda", dtype=torch.int32)
    ancestors[:, 0] = prefix_tokens + torch.arange(query_tokens, device="cuda", dtype=torch.int32)

    # 1. Uniform large FP16 q = k = 25.0 (unscaled dot product = 128 * 625 = 80000 > 65504).
    q_uniform = torch.full((1, 2, query_tokens, 128), 25.0, device="cuda", dtype=torch.float16)
    k_uniform = torch.full(
        (1, 2, prefix_tokens + query_tokens, 128), 25.0, device="cuda", dtype=torch.float16
    )
    v_uniform = torch.full_like(k_uniform, 1.5)
    vp4 = torch.tensor([4], device="cuda", dtype=torch.int32)
    assert sta_mod.is_supported(q_uniform, k_uniform, v_uniform, ancestors, prefix_tokens, vp4)

    out_uniform = static_tree_attention(
        q_uniform,
        k_uniform,
        v_uniform,
        ancestors,
        prefix_tokens,
        valid_prefix_tokens=vp4,
    )
    op_uniform = torch.ops.flagos_embodied.kerv_static_tree_attention(
        q_uniform,
        k_uniform,
        v_uniform,
        ancestors,
        prefix_tokens,
        None,
        vp4,
    )
    ref_uniform = static_tree_attention_reference(
        q_uniform,
        k_uniform,
        v_uniform,
        ancestors,
        prefix_tokens,
        valid_prefix_tokens=vp4,
    )
    assert not torch.isnan(out_uniform).any()
    assert torch.equal(out_uniform, op_uniform)
    torch.testing.assert_close(out_uniform, ref_uniform, rtol=1e-3, atol=1e-3)

    # 2. Non-uniform positive & negative FP16 dot products (> 65504 and < -65504) with distinct V.
    torch.manual_seed(2)
    q_signed = torch.full((1, 2, query_tokens, 128), 25.0, device="cuda", dtype=torch.float16)
    q_signed[:, :, 8:, :] = -25.0
    k_varied = torch.full(
        (1, 2, prefix_tokens + query_tokens, 128), 25.0, device="cuda", dtype=torch.float16
    )
    # Odd tree nodes have unscaled dot +-79987.5 vs even tree nodes +-80000.0 (diff ~1.10 after scale).
    k_varied[:, :, prefix_tokens + 1 :: 2, 0] = 24.5
    v_varied = torch.randn_like(k_varied)

    anc_pair = torch.full((query_tokens, 4), -1, device="cuda", dtype=torch.int32)
    for row in range(query_tokens):
        anc_pair[row, 0] = prefix_tokens + (row // 2) * 2
        anc_pair[row, 1] = prefix_tokens + (row // 2) * 2 + 1
    vp0 = torch.tensor([0], device="cuda", dtype=torch.int32)

    out_varied = static_tree_attention(
        q_signed,
        k_varied,
        v_varied,
        anc_pair,
        prefix_tokens,
        valid_prefix_tokens=vp0,
    )
    ref_varied = static_tree_attention_reference(
        q_signed,
        k_varied,
        v_varied,
        anc_pair,
        prefix_tokens,
        valid_prefix_tokens=vp0,
    )
    assert not torch.isnan(out_varied).any()
    torch.testing.assert_close(out_varied, ref_varied, rtol=2e-3, atol=2e-3)
