# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.
"""KERV inference optimizations must preserve small decoder outputs and cache contents."""

import json
from copy import deepcopy
from importlib import import_module

import pytest
import torch
from torch import nn

from flagscale.models.kerv.ops import load_embodied_ops

load_embodied_ops()
linear = import_module("KERVRuntimeOptimization.adaptive_linear_fusion")
rms = import_module("KERVRuntimeOptimization.adaptive_rms_norm")
rotary = import_module("KERVRuntimeOptimization.adaptive_rotary_fusion")
cache = import_module("KERVRuntimeOptimization.rotary_cache")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@pytest.fixture
def require_cuda_kernel():
    if DEVICE == "cpu":
        pytest.skip("KERV Triton kernels require CUDA")
    # transfer_to_npu can redirect CUDA allocations even when is_available() is true.
    if torch.empty(0, device=DEVICE).device.type == "npu":
        pytest.skip("KERV CUDA Triton kernels cannot run on redirected NPU tensors")


class _FrequencyTable(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.register_buffer("inv_freq", 10000 ** (-torch.arange(0, width, 2) / width))

    def forward(self, value, position_ids):
        phase = (position_ids.unsqueeze(-1) * self.inv_freq).repeat(1, 1, 2)
        return phase.cos().to(value), phase.sin().to(value)


def _rotate(x, cos, sin):
    left, right = x.chunk(2, -1)
    return x * cos + torch.cat((-right, left), -1) * sin


class _Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(16, 16)
        self.k_proj = nn.Linear(16, 16, bias=False)
        self.v_proj = nn.Linear(16, 16)
        self.rotary_emb = _FrequencyTable(16)

    def forward(self, hidden_states, position_ids):
        q, k, v = (proj(hidden_states) for proj in (self.q_proj, self.k_proj, self.v_proj))
        cos, sin = self.rotary_emb(q, position_ids)
        q = _rotate(q, cos, sin)
        k = _rotate(k, cos, sin)
        scores = q @ k.transpose(-1, -2) / 4
        causal = torch.ones_like(scores, dtype=torch.bool).tril()
        weights = scores.masked_fill(~causal, -torch.inf).softmax(-1)
        return weights @ v, weights, (k, v)


class _SwiGLU(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_proj = nn.Linear(16, 32, bias=False)
        self.up_proj = nn.Linear(16, 32, bias=False)
        self.act_fn = nn.SiLU()
        self.down_proj = nn.Linear(32, 16, bias=False)

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class _Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = _Attention()
        self.input_layernorm = nn.RMSNorm(16, eps=1e-6)
        self.post_attention_layernorm = nn.RMSNorm(16, eps=1e-6)
        self.mlp = _SwiGLU()

    def forward(self, x, position_ids):
        context, scores, kv = self.self_attn(self.input_layernorm(x), position_ids)
        residual = x + context
        return residual + self.mlp(self.post_attention_layernorm(residual)), scores, kv


class _Stack(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.ModuleDict({"layers": nn.ModuleList([_Decoder() for _ in range(3)])})

    def model_forward(self, x, positions):
        for layer in self.model.layers:
            x = layer(x, positions)[0]
        return x


@pytest.fixture
def decoder():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(402)
        return _Decoder().to(DEVICE).eval()


@torch.inference_mode()
def test_decoder_fusion_preserves_residual_attention_and_kv_on_allowed_and_fallback_rows(
    decoder, tmp_path
):
    original = deepcopy(decoder)
    # Device shims may redirect a "cuda" request to a native accelerator.
    # The fusion installer checks the actual weight type.
    cuda_weights = decoder.self_attn.q_proj.weight.device.type == "cuda"
    log, manifest = tmp_path / "hits.jsonl", tmp_path / "manifest.json"
    try:
        installed = linear.enable_linear_fusion(
            decoder,
            enabled=True,
            qkv_rows="2,4,2",
            gate_up_rows="4",
            qkv_input_sizes="16",
            gate_up_input_sizes="16",
            swiglu_rows="4",
            swiglu_input_sizes="16",
            swiglu_backend="native_inplace",
            add_rms_norm_rows="4",
            add_rms_norm_input_sizes="16",
            add_rms_norm_backend="native_inplace",
            record=True,
            record_once=True,
            log_path=str(log),
            manifest_path=str(manifest),
        )
        assert json.loads(manifest.read_text()) == installed
        assert installed["qkv_fused_rows"] == [2, 4]
        assert installed["swiglu_modules"] == ["mlp"]
        expected_hits = {"silu_and_mul"}
        if cuda_weights:
            assert installed["qkv_modules"] == ["self_attn"]
            assert installed["gate_up_modules"] == ["mlp"]
            assert installed["add_rms_norm_modules"] == [""]
            assert installed["packed_weight_bytes"] == (48 * 17 + 64 * 16) * 4
            expected_hits.update({"qkv_linear", "gate_up_linear", "fused_add_rms_norm"})
        else:
            assert installed["total_group_count"] == installed["add_rms_norm_module_count"] == 0

        for length in (4, 3, 4):
            x = torch.arange(16 * length, device=DEVICE).float().cos().view(1, length, 16)
            positions = torch.arange(length, device=DEVICE)[None]
            reference = original(x, positions)
            saved = x.clone()
            if cuda_weights:
                result = decoder(x, position_ids=positions, output_attentions=True, use_cache=True)
            else:
                result = decoder(x, positions)
            torch.testing.assert_close(result, reference, rtol=2e-4, atol=1e-5)
            torch.testing.assert_close(x, saved)
        hits = [json.loads(line) for line in log.read_text().splitlines()]
        assert sorted(hit["operator"] for hit in hits) == sorted(expected_hits)
        assert all(hit["shape"][:2] == [1, 4] for hit in hits)
    finally:
        linear.configure_linear_fusion_recording(None, False)


def test_packed_projections_reject_stale_views_and_preserve_input_gradients(decoder):
    attention = decoder.self_attn
    reference = deepcopy(attention)
    names = ("q_proj", "k_proj", "v_proj")
    linear._replace_group(attention, names, "qkv_linear", [4])
    assert attention.k_proj.bias.eq(0).all()
    for length in (4, 3):
        x = torch.linspace(-1, 1, length * 16, device=DEVICE).view(length, 16).requires_grad_()
        projections = [getattr(attention, name) for name in names]
        projections[0](x)
        with pytest.raises(RuntimeError, match="same tensor"):
            projections[1](x.clone())
        actual = torch.cat([proj(x) for proj in projections], -1)
        expected = torch.cat([getattr(reference, name)(x) for name in names], -1)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(
            torch.autograd.grad(actual.square().sum(), x),
            torch.autograd.grad(expected.square().sum(), x),
        )
        with pytest.raises(RuntimeError, match="same tensor"):
            projections[-1](x)


@torch.inference_mode()
def test_rotary_cache_validates_layers_and_invalidates_on_each_forward(tmp_path):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(45)
        stack = _Stack()
    # Same shape and dtype, but the last layer uses a different frequency scale.
    stack.model.layers[-1].self_attn.rotary_emb.inv_freq.mul_(2)
    native = deepcopy(stack)
    log = tmp_path / "rotary.jsonl"
    state = cache._ForwardRotaryCache(str(log), record=True, record_once=True)
    assert cache._install_on_language_model(stack, state) == 3
    x = torch.linspace(-1, 1, 64).reshape(1, 4, 16)
    positions = torch.arange(4)[None]
    for _ in range(2):
        torch.testing.assert_close(
            stack.model_forward(x, positions), native.model_forward(x, positions)
        )
        positions[0, -1] += 5
    assert state.hits == state.misses == 2
    assert len(state.validated) == len(state.rejected) == 1
    assert json.loads(log.read_text())["bitwise_validated"]
    with pytest.raises(RuntimeError, match="already installed"):
        cache._install_on_language_model(stack, state)


@pytest.mark.usefixtures("require_cuda_kernel")
@pytest.mark.parametrize("length", [3, 12])
def test_rotary_gathers_nonmonotonic_positions_and_writes_only_resident_key_slice(length):
    q = torch.arange(length * 4 * 128, device=DEVICE).float().sin().bfloat16()
    q = q.view(1, length, 4, 128).transpose(1, 2)
    k = q[:, ::2]
    table = _FrequencyTable(128).to(DEVICE)
    cos, sin = table(q, torch.arange(length + 2, device=DEVICE)[None])
    positions = torch.arange(length, device=DEVICE).roll(1)[None]
    selected_cos, selected_sin = cos[:, positions[0]], sin[:, positions[0]]
    expected = tuple(_rotate(x, selected_cos[:, None], selected_sin[:, None]) for x in (q, k))
    indexed = rotary.fused_rotary_qk(q, k, cos[:, None], sin[:, None], positions)
    storage = torch.full((1, 2, length + 2, 128), -9, device=DEVICE, dtype=k.dtype)
    target = storage[:, :, 1:-1]
    direct = rotary.fused_rotary_qk_direct(q, k, selected_cos, selected_sin, output_key=target)
    for result in (direct, indexed):
        torch.testing.assert_close(result, expected, atol=0.02, rtol=0.02)
    assert direct[1].data_ptr() == target.data_ptr()
    assert storage[:, :, [0, -1]].eq(-9).all()
    with pytest.raises(ValueError, match="destination"):
        rotary.fused_rotary_qk_direct(q, k, selected_cos, selected_sin, output_key=storage)


@pytest.mark.usefixtures("require_cuda_kernel")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_residual_rms_preserves_alias_and_rounds_before_weight(dtype, tmp_path):
    x = torch.linspace(-2, 2, 384, device=DEVICE, dtype=dtype).view(3, 128)
    residual = x.flip(0).square()
    snapshot = residual.clone()
    weight = torch.linspace(0.1, 1.7, 128, device=DEVICE, dtype=dtype)
    summed = x + residual
    normalized = summed.float() * torch.rsqrt(summed.float().square().mean(-1, keepdim=True) + 1e-5)
    actual, alias = rms.add_rms_norm_inference(x, residual, (128,), weight, 1e-5)
    torch.testing.assert_close(actual, normalized.to(dtype) * weight, atol=0.02, rtol=0.02)
    torch.testing.assert_close(alias, summed)
    assert alias.data_ptr() == x.data_ptr()
    torch.testing.assert_close(residual, snapshot)
    log = tmp_path / "norm.jsonl"
    try:
        rms.configure_adaptive_recording(str(log), record=True)
        assert rms.is_supported_rms_norm(x, (128,), weight)
        assert not rms.is_supported_rms_norm(x.T, (3,), weight[:3])
        for _ in range(2):
            fused = rms.rms_norm_aten_inference(x, (128,), weight, 1e-5)
            torch.testing.assert_close(fused, (normalized * weight).to(dtype), atol=0.02, rtol=0.02)
        assert json.loads(log.read_text())["normalized_elements"] == 128
    finally:
        rms.configure_adaptive_recording(None, False)
