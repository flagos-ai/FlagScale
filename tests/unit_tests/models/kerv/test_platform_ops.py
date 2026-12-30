# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.

"""Backend state transitions and numerical contracts independent of vendor SDKs."""

import json
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from flagscale.models.kerv.ops.kervpp import ascend, load_worker_ops, metax, moore
from flagscale.models.kerv.ops.kervpp.bindings import install_rotary
from flagscale.models.kerv.ops.kervpp.metax.metax_weight_quantization import apply_metax_w8a16
from flagscale.models.kerv.ops.kervpp.moore.weight_only_int8 import Int8WeightOnlyLinear


def _openvla(layers=1, dim=32):
    language = nn.Module()
    language.config = SimpleNamespace(pretraining_tp=1)
    language.model = nn.Module()
    language.model.layers = nn.ModuleList()
    for _ in range(layers):
        block = nn.Module()
        block.mlp = nn.Module()
        for name in ("gate_proj", "up_proj", "down_proj"):
            setattr(block.mlp, name, nn.Linear(dim, dim, bias=False, dtype=torch.bfloat16))
        block.self_attn = nn.Module()
        block.self_attn.q_proj = nn.Linear(dim, dim)
        language.model.layers.append(block)
    return SimpleNamespace(language_model=language.eval())


def apply_rotary_pos_emb(q, k, cos, sin):
    return q, k


def test_rotary_is_instance_local_and_falls_back_for_unsupported_shapes():
    class Attention(nn.Module):
        def forward(self, q, k, cos, sin):
            return apply_rotary_pos_emb(q, k, cos, sin)

    model = _openvla().language_model
    attention = Attention()
    model.model.layers[0].self_attn = attention
    stats = {"rotary_layers": 0, "rotary_calls": 0}
    install_rotary(model, "cpu", lambda q, k, cos, sin: (q * 2, k * 3), stats)
    q = torch.ones(1, 2, 3, 128, dtype=torch.bfloat16)
    cos = q[:, 0]
    with torch.no_grad():
        assert torch.equal(attention(q, q, cos, cos)[0], q * 2)
        assert torch.equal(Attention()(q, q, cos, cos)[0], q)
        assert torch.equal(attention(q, q[:, :1], cos, cos)[0], q)
    assert torch.equal(attention(q, q, cos, cos)[0], q)
    assert stats == {"rotary_layers": 1, "rotary_calls": 1}


def test_ascend_draft_indices_and_no_grad_isolation():
    class Draft(nn.Module):
        @torch.no_grad()
        def topK_genrate(self, scores, parents):
            return torch.searchsorted(scores, parents, right=False), torch.is_grad_enabled()

    scores = torch.tensor([0, 1, 4, 4, 7])
    parents = torch.tensor([-1, 0, 4, 5, 7, 11])
    draft = Draft()
    original = torch.searchsorted
    assert ascend.configure_draft(draft)
    actual, has_grad = draft.topK_genrate(scores, parents)
    assert torch.equal(actual, original(scores, parents))
    assert not has_grad
    assert torch.searchsorted is original
    assert Draft().topK_genrate.__func__ is Draft.topK_genrate


def test_ascend_tree_mask_keeps_prefix_and_masks_siblings_and_future_tokens():
    model = _openvla()
    language = model.language_model
    language._update_causal_mask = lambda *args: "fallback"
    stats = ascend.configure_openvla(model)
    language.tree_mask = torch.tensor([[[[1, 1, 0], [1, 1, 0], [1, 0, 1]]]])
    inputs = torch.zeros(1, 3, 2, dtype=torch.bfloat16)
    positions = torch.arange(2, 5)
    output = language._update_causal_mask(None, inputs, positions, 2)
    expected = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 0], [1, 1, 1, 0, 1]], dtype=torch.bool)
    assert output.shape == (1, 1, 3, 5)
    assert torch.equal(output[0, 0].eq(0), expected)
    assert output.min() == torch.finfo(torch.bfloat16).min
    assert language._update_causal_mask(torch.ones(1, 3), inputs, positions, 2) == "fallback"
    assert stats["mask_calls"] == 1


@pytest.mark.parametrize("platform", [ascend, metax, moore])
def test_pre_transfer_quantization_respects_model_boundaries(platform, monkeypatch):
    if platform is metax:
        monkeypatch.setattr(torch.version, "maca", "mock", raising=False)
    model = _openvla(layers=32 if platform is metax else 1, dim=256 if platform is ascend else 32)
    layers = model.language_model.model.layers
    first = 7 if platform is metax else 0
    original = layers[first].mlp.gate_proj.weight.clone()
    q_proj = layers[first].self_attn.q_proj
    stats = platform.configure_openvla(model, quantize=True)
    json.dumps(stats)
    assert layers[first].self_attn.q_proj is q_proj
    projection = layers[first].mlp.gate_proj
    assert stats["quantization"]["module_count"] == (50 if platform is metax else 3)
    if platform is metax:
        assert isinstance(layers[15].mlp.down_proj, nn.Linear)
        assert isinstance(layers[6].mlp.up_proj, nn.Linear)
        storage = model.language_model._metax_packed_storage
        assert storage.qweight.numel() == 50 * 32 * 32
        assert storage.workspace.numel() == 32 * 32
        assert projection.storage is layers[24].mlp.down_proj.storage
        recovered = storage.qweight[: 32 * 32].view(32, 32).float() * storage.scales[:32, None]
    elif platform is ascend:
        recovered = projection.qweight.float() * projection.antiquant_scale.repeat_interleave(
            128, dim=1
        )
    else:
        recovered = projection.dequantize(torch.float32)
    torch.testing.assert_close(recovered, original.float(), atol=0.002, rtol=0.0)


def test_metax_checks_maca_before_packing_either_model(monkeypatch):
    monkeypatch.delattr(torch.version, "maca", raising=False)
    model = _openvla(layers=32)
    language = model.language_model
    with pytest.raises(RuntimeError, match="MACA"):
        metax.configure_openvla(model, quantize=True)
    with pytest.raises(RuntimeError, match="MACA"):
        apply_metax_w8a16(language)
    assert isinstance(language.model.layers[7].mlp.gate_proj, nn.Linear)
    assert not hasattr(language, "_metax_packed_storage")


def test_metax_quantization_rejects_incompatible_late_projection_before_mutation(monkeypatch):
    monkeypatch.setattr(torch.version, "maca", "mock", raising=False)
    model = _openvla(layers=32).language_model
    model.model.layers[24].mlp.down_proj = nn.Linear(32, 32)
    with pytest.raises(ValueError, match="model.layers.24.mlp.down_proj"):
        apply_metax_w8a16(model, execution="grouped")
    assert isinstance(model.model.layers[7].mlp.gate_proj, nn.Linear)
    assert not hasattr(model, "_metax_packed_storage")


def test_moore_weight_only_matches_explicit_partial_group_reconstruction():
    linear = nn.Linear(129, 8)
    with torch.no_grad():
        linear.weight[0].zero_()
    projection = Int8WeightOnlyLinear.from_linear(linear)
    x = torch.randn(2, 3, 129)
    expected = projection.qweight.float() * projection.scales.repeat_interleave(128, dim=1)[:, :129]
    assert torch.equal(projection(x), nn.functional.linear(x, expected, linear.bias))
    assert projection.qweight[0].count_nonzero() == 0
    with pytest.raises(RuntimeError, match="inference-only"):
        projection(x.requires_grad_())


@pytest.mark.parametrize("start", [2, 6])
def test_moore_resident_mask_reuse_and_overlapping_kv_commit(start):
    storage = torch.arange(2 * 2 * 1 * 2 * 10 * 4).reshape(2, 2, 1, 2, 10, 4)
    cache = SimpleNamespace(
        storage=storage,
        device=storage.device,
        _mask_buffers={},
        tree_length=4,
        tree_mode=True,
        tree_workspace_start=start,
        prefix_capacity=6,
        prefix_length=2,
        prefix_length_tensor=torch.tensor(2),
        mask_buffer_allocations=0,
        mask_buffer_reuses=0,
        mask_materializations=0,
        _commit_scratch=torch.empty_like(storage[..., :8, :]),
        commit_scratch_hits=0,
        commit_count=0,
    )
    moore.configure_cache(cache)
    tree = torch.eye(4)
    mask = cache.build_tree_attention_mask(tree, dtype=torch.float32)
    assert mask.shape == (1, 1, 4, start + 4)
    assert mask[..., :2].eq(0).all()
    assert mask[..., 2:start].lt(0).all()
    assert torch.equal(mask[0, 0, :, start:].eq(0), tree.bool())
    tree[:, 0] = 1
    assert cache.build_tree_attention_mask(tree, dtype=torch.float32) is mask
    assert mask[..., start].eq(0).all()
    assert cache.mask_buffer_allocations == cache.mask_buffer_reuses == 1
    before = storage.clone()
    indices = torch.tensor([3, 0, 1])
    cache.commit_tree(indices, 2)
    assert torch.equal(storage[..., 2:5, :], before.index_select(-2, indices + start))
    assert cache.prefix_length == cache.prefix_length_tensor.item() == 5
    assert cache.commit_count == cache.commit_scratch_hits == 1
    assert not cache.tree_mode
    with pytest.raises(ValueError, match="active tree"):
        cache.commit_tree(indices, 2)


def test_metax_folded_attention_matches_explicit_head_repetition():
    from flagscale.models.kerv.ops.kervpp.metax.metax_folded_gqa import folded_attention

    query = torch.randn(1, 8, 1, 16)
    key = torch.randn(1, 2, 13, 16)
    value = torch.randn_like(key)
    expected = nn.functional.scaled_dot_product_attention(
        query, key.repeat_interleave(4, dim=1), value.repeat_interleave(4, dim=1)
    )
    actual = folded_attention(query, key, value, groups=4)
    torch.testing.assert_close(actual, expected.reshape(1, 1, -1))


def test_moore_vision_graph_is_opt_in_and_falls_back_for_cpu():
    from flagscale.models.kerv.ops.kervpp.moore.vision_graph import VisionReplay

    model = _openvla()
    model.vision_backbone = nn.Identity().eval()
    original = model.vision_backbone.forward
    moore.configure_openvla(model)
    assert model.vision_backbone.forward == original
    stats = moore.configure_openvla(model, vision_graph=True)
    assert isinstance(model.vision_backbone.forward, VisionReplay)
    with torch.no_grad():
        image = torch.randn(1, 3, 8, 8)
        assert model.vision_backbone(image) is image
    assert stats["vision_captures"] == stats["vision_replays"] == 0


@pytest.mark.parametrize("mismatch", [False, True])
def test_moore_vision_capture_requires_eager_parity(mismatch):
    from contextlib import nullcontext
    from unittest.mock import Mock

    from flagscale.models.kerv.ops.kervpp.moore.vision_graph import VisionReplay

    stats = {"vision_captures": 0}
    stage = VisionReplay(nn.Identity().eval(), stats)
    image = torch.arange(8).float()
    graph = Mock()
    runtime = Mock()
    runtime.MUSAGraph.return_value = graph
    runtime.graph.return_value = nullcontext()
    runtime.stream.return_value = nullcontext()
    stage._capture(runtime, image, image + int(mismatch))
    assert stage.disabled == mismatch
    assert stats["vision_captures"] == int(not mismatch)
    graph.replay.assert_called_once_with()
    if not mismatch:
        assert stage.inputs.data_ptr() != image.data_ptr()


def test_requested_backend_numerics():
    """Opt in to device numerics on the accelerator selected by FlagScale."""
    import os

    if os.environ.get("KERV_TEST_DEVICE") != "1":
        pytest.skip("Set KERV_TEST_DEVICE=1 to run device numerics")
    device, backend = load_worker_ops(0)
    name = backend.NAME
    width = 256
    first = 7 if name == "metax" else 0
    model = _openvla(layers=32 if name == "metax" else 1, dim=width)
    mlp = model.language_model.model.layers[first].mlp
    backend.configure_openvla(model, quantize=True)
    model.language_model.to(device)
    projection = mlp.gate_proj
    if name == "metax":
        storage = model.language_model._metax_packed_storage
        qweight = storage.qweight[: width**2].reshape(width, width)
        scales = storage.scales[: width**2 // 32].reshape(width, -1)
    else:
        qweight = projection.qweight
        scales = projection.antiquant_scale if name == "ascend" else projection.scales
    weight = qweight.float() * scales.float().repeat_interleave(width // scales.shape[1], dim=1)
    x = torch.randn(1, width, dtype=torch.bfloat16, device=device)
    with torch.inference_mode():
        reference = nn.functional.linear(x, weight.bfloat16())
        torch.testing.assert_close(projection(x), reference, rtol=0.02, atol=0.015)
        if name == "metax":
            for mode in ("grouped", "fused"):
                projection.execution = mode
                torch.testing.assert_close(projection(x), reference, rtol=0.02, atol=0.015)
            from flagscale.models.kerv.ops.kervpp.metax.pointwise import rms_native

            hidden = torch.randn(1, 4, 4096, dtype=torch.bfloat16, device=device)
            scale = torch.randn(4096, dtype=torch.bfloat16, device=device)
            inverse = torch.rsqrt(hidden.float().pow(2).mean(-1, keepdim=True) + 1e-6)
            expected = (hidden.float() * inverse).bfloat16() * scale
            assert torch.equal(rms_native(hidden, scale, 1e-6), expected)
        if name in ("ascend", "metax"):
            q, k = (
                torch.randn(1, 17, 32, 128, dtype=torch.bfloat16, device=device).transpose(1, 2)
                for _ in range(2)
            )
            angles = torch.randn(1, 17, 128, device=device)
            cos, sin = angles.cos().bfloat16(), angles.sin().bfloat16()
            for source, result in zip((q, k), backend._rotary(q, k, cos, sin)):
                half = torch.cat((-source[..., 64:], source[..., :64]), dim=-1)
                assert torch.equal(result, source * cos + half * sin)


def test_moore_preserves_ancestors_at_draft_boundary():
    class Draft:
        total_tokens = 3
        top_k = 2

        @torch.no_grad()
        def topK_genrate(self, scores):
            return torch.topk(scores, self.total_tokens, dim=-1), torch.topk(
                scores, self.top_k, dim=-1
            )

    scores = torch.tensor([1, 1, 1, 1, 1], dtype=torch.bfloat16)
    draft = Draft()
    original = torch.topk
    assert moore.configure_draft(draft)
    selected, beam = draft.topK_genrate(scores)
    assert selected.indices.tolist() == [0, 1, 2]
    assert torch.equal(beam.indices, original(scores, 2).indices)
    assert torch.topk is original
