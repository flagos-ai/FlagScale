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

"""CPU tests with a deterministic in-memory verifier and draft."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from flagscale.models.kerv.openvla import ActionTokens, OpenVLAPolicy, use_verified_suffix


@pytest.mark.parametrize("accepted", [0, 2, 6])
def test_action_keeps_target_root_before_accepted_drafts(accepted):
    prefix = list(range(10, 11 + accepted))
    prediction = list(range(20, 27))
    result = ActionTokens.complete(
        prefix, [accepted], vocabulary=range(10, 27), prediction=prediction
    )
    assert result.tokens == tuple(prefix + prediction[accepted + 1 :])
    assert result.predicted == 6 - accepted
    assert result.draft_accepts == (accepted,)


def test_invalid_prefix_or_missing_history_is_not_filled_with_padding():
    with pytest.raises(ValueError, match="target root"):
        ActionTokens.complete([], [0], vocabulary=range(10, 27))
    with pytest.raises(ValueError, match="Kalman prediction"):
        ActionTokens.complete([10], [0], vocabulary=range(10, 27), prediction=[20])
    with pytest.raises(ValueError, match="action vocabulary"):
        ActionTokens.complete([10, 11, 12, 13, 14, 15, -1], [6], vocabulary=range(10, 27))


def test_suffix_schedule_disables_itself_without_history():
    assert [use_verified_suffix(i, 3, has_history=True) for i in range(5)] == [
        False,
        True,
        True,
        True,
        False,
    ]
    assert not use_verified_suffix(1, 3, has_history=False)
    assert not use_verified_suffix(1, 0, has_history=True)
    with pytest.raises(ValueError):
        use_verified_suffix(1, -1, has_history=True)


class TinyModel:
    vocab_size = 32
    bin_centers = np.linspace(-1, 1, 22)

    def __init__(self):
        self.ea_layer = SimpleNamespace(reset_kv=lambda: None)
        self.base_model = SimpleNamespace(
            language_model=SimpleNamespace(),
            prepare_inputs_for_generation=lambda ids, **kwargs: {"input_ids": ids, **kwargs},
        )

    def start_rollout(self, **kwargs):
        self._token_history = []

    def get_action_dim(self):
        return 7

    def get_action_stats(self):
        return {"q01": [-1] * 7, "q99": [1] * 7}

    def set_step_context(self, step, history):
        assert step == len(history) == len(self._token_history)

    def set_dynamic_threshold(self, threshold):
        self.threshold = threshold

    def kelman_predict_tokens(self):
        assert self._token_history
        return list(range(20, 27))


class TinyTree:
    def reset_tree_mode(self, draft):
        self.rounds = 0

    def initialize_tree(self, inputs, model, processor):
        assert inputs["input_ids"][0, -1] == 29871
        assert model.base_model.language_model.tree_mask is None
        return (
            torch.tensor([[10, 11, 12, 19]]),
            torch.arange(4)[None],
            torch.ones(4, 4),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )

    def tree_decoding(self, model, embeds, draft, attention, past, positions, paths):
        logits = torch.zeros(1, 4, 32)
        # First round accepts two draft tokens. Its correction is the second root.
        logits[0, torch.arange(4), torch.arange(4) + 11 + self.rounds * 3] = 100
        self.rounds += 1
        return logits, None, None, None, None

    def update_inference_inputs(
        self, embeds, ids, offset, candidates, row, accepted, paths, *args, **kwargs
    ):
        assert row == 0 and accepted == 2 and kwargs["precomputed_token"].item() == 13
        return (
            ids,
            torch.tensor([[13, 14, 15, 16]]),
            paths,
            torch.ones(4, 4),
            None,
            None,
            None,
            None,
            None,
            False,
        )


def test_full_decode_then_one_round_only_after_execution():
    inputs = {
        "input_ids": torch.tensor([[1, 2]]),
        "attention_mask": torch.ones(1, 2),
        "pixel_values": None,
    }
    tree = TinyTree()
    model = TinyModel()
    policy = OpenVLAPolicy(model, tree)
    initial = policy.decode(inputs, threshold=0)
    assert initial.tokens == tuple(range(10, 17))
    assert initial.draft_accepts == (2, 3)
    assert initial.predicted == 0 and tree.rounds == 2
    assert model._token_history == []
    policy.record_executed(initial)
    result = policy.decode(inputs, threshold=0)
    assert tree.rounds == 1
    assert result.tokens == (10, 11, 12, 23, 24, 25, 26)
    assert result.predicted == 4
    assert len(model._token_history) == 1
    policy.reset()
    assert policy.decode(inputs, threshold=0) == initial


def test_openvla_respects_flagscale_selection_before_loading(monkeypatch):
    from flagscale.models.kerv.openvla.adapter import load_policy
    from flagscale.platforms import platform_manager

    monkeypatch.setattr(platform_manager, "_current_platform", None)
    monkeypatch.setenv("FS_PLATFORM", "unavailable")
    with pytest.raises(ValueError, match="FS_PLATFORM"):
        load_policy(
            "base",
            "draft",
            "libero_goal",
            device_index=0,
            suffix_steps=3,
            quantize=False,
            musa_vision_graph=True,
        )


@pytest.mark.parametrize("raise_during_load", [False, True])
def test_draft_staging_preserves_source_and_cleans_up(tmp_path, raise_during_load):
    from pathlib import Path

    from flagscale.models.kerv.openvla.adapter import _load_speculative_model

    (tmp_path / "config.json").write_text("{}")
    state = {"embed_tokens.weight": torch.zeros(32, 16), "fc.weight": torch.ones(2, 2)}
    original = tmp_path / "pytorch_model.bin"
    torch.save(state, original)
    contents = original.read_bytes()
    observed = []

    def constructor(base, checkpoint, path):
        staged = Path(path)
        observed.append(staged)
        assert staged != tmp_path and (staged / "config.json").read_text() == "{}"
        cpu = torch.load(staged / "pytorch_model.bin", weights_only=True)
        assert list(cpu) == ["fc.weight"]
        assert cpu["fc.weight"].device.type == "cpu"
        assert torch.equal(cpu["fc.weight"], state["fc.weight"])
        if raise_during_load:
            raise RuntimeError("invalid draft")
        return base

    if raise_during_load:
        with pytest.raises(RuntimeError, match="invalid draft"):
            _load_speculative_model(constructor, "base", "checkpoint", tmp_path)
    else:
        assert _load_speculative_model(constructor, "base", "checkpoint", tmp_path) == "base"
    assert not observed[0].exists()
    assert original.read_bytes() == contents
