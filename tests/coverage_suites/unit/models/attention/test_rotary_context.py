# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Rotary adapter lifetimes and per-call persistent cache isolation."""

import json
import sys
from importlib.util import find_spec, module_from_spec
from types import ModuleType
from unittest.mock import Mock

import pytest
import torch
from torch import nn

from flagscale.models.kerv.ops import load_embodied_ops


@pytest.fixture
def rotary():
    load_embodied_ops()
    spec = find_spec("KERVRuntimeOptimization.adaptive_rotary_fusion")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    try:
        yield module
    finally:
        module._restore()


@pytest.mark.parametrize("instance", [False, True])
def test_exception_never_leaks_resident_slots_to_the_next_request(rotary, instance):
    class Layer(nn.Module):
        layer_idx = 5

        def __init__(self):
            super().__init__()
            self.v_proj = nn.Identity()

        def forward(self, x, *args, **kwargs):
            value = self.v_proj(x)
            if kwargs.get("fail"):
                raise ArithmeticError
            return (
                rotary._ROTARY_KEY_DESTINATION.get(),
                rotary._ROTARY_VALUE_DESTINATION.get(),
                rotary._ROTARY_VALUE_SOURCE.get(),
                rotary._ROTARY_CACHE_CONTEXT.get(),
                value,
            )

    rotary._RESIDENT_KEY_WRITE_ENABLED = True
    attention = Layer()
    cache = Mock(_flagos_persistent_tree_cache=True)
    cache.rotary_key_destination.return_value = "key"
    cache.rotary_value_destination.return_value = "value"
    x = torch.ones(2, 3, 8)
    for _ in range(2):
        if instance:
            rotary._install_resident_kv_instance(attention)
        else:
            rotary._install_resident_key_context(Layer)
    key, value, source, context, projected = attention(x, None, None, cache)
    cache.rotary_key_destination.assert_called_once_with(5, 3)
    assert key == "key"
    if instance:
        assert source is projected and value == "value" and context == (cache, 5, 3)
    else:
        assert source is value is context is None
    with pytest.raises(ArithmeticError):
        attention(x, past_key_value=cache, fail=True)
    for var in (
        rotary._ROTARY_KEY_DESTINATION,
        rotary._ROTARY_VALUE_DESTINATION,
        rotary._ROTARY_VALUE_SOURCE,
        rotary._ROTARY_CACHE_CONTEXT,
    ):
        assert var.get() is None
    assert attention(x)[:4] == (None,) * 4
    rotary._restore()
    assert not attention.v_proj._forward_hooks
    assert attention(x, past_key_value=cache)[:4] == (None,) * 4


def test_switch_preserves_native_cpu_rotary_and_restores_module_functions(
    rotary, tmp_path, monkeypatch
):
    from transformers.models.llama import modeling_llama

    verifier = ModuleType("verifier")
    drafter = ModuleType("drafter")
    native = Mock(return_value="reference")
    for m in (verifier, drafter):
        m.apply_rotary_pos_emb = native
    verifier.apply_rotary_pos_emb_L31 = native
    package = ModuleType("openvla.specdecoding.model")
    package.cnets = drafter
    package.modeling_llama_kv = verifier
    monkeypatch.setitem(sys.modules, package.__name__, package)
    monkeypatch.setattr(modeling_llama, "apply_rotary_pos_emb", native)
    path = tmp_path / "logs" / "events.jsonl"
    record = tmp_path / "manifest.json"
    with pytest.raises(ValueError, match="log_path"):
        rotary.enable_rotary_fusion(True)
    manifest = rotary.enable_rotary_fusion(True, log_path=str(path), manifest_path=str(record))
    assert manifest["scopes"] == ["verifier", "drafter"]
    assert json.loads(record.read_text())["native_fallback"]
    q = torch.ones(1, 2, 3, 8)
    k = q[:, :1]
    cos = q[:, 0]
    for fn in (
        verifier.apply_rotary_pos_emb,
        verifier.apply_rotary_pos_emb_L31,
        drafter.apply_rotary_pos_emb,
        modeling_llama.apply_rotary_pos_emb,
    ):
        assert fn is not native
        assert fn(q, k, cos, cos, None) == "reference"
    assert path.read_text() == ""
    for scope in ["drafter", "drafter", "verifier"]:
        rotary._record(scope, q, k)
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert [r["scope"] for r in records] == ["drafter", "verifier"]
    assert all(r["key_shape"] == [1, 1, 3, 8] for r in records)
    assert not rotary.enable_rotary_fusion(False)["enabled"]
    assert verifier.apply_rotary_pos_emb is drafter.apply_rotary_pos_emb is native
    assert verifier.apply_rotary_pos_emb_L31 is modeling_llama.apply_rotary_pos_emb is native
