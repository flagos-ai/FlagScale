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

"""Offline checks for UniVLA FAST decoding. No model assets or simulator required."""

from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from flagscale.models.kerv.univla.draft import (
    ReferenceDraftConfig,
    build_reference_draft,
    load_reference_draft,
)
from flagscale.models.kerv.univla.embedding import HotColdEmbedding
from flagscale.models.kerv.univla.fast import FastPrefixCompleter
from flagscale.models.kerv.univla.generator import FastKervGenerator
from flagscale.models.kerv.univla.policy import EOA_TOKEN_ID, completed_action_token_ids
from flagscale.models.kerv.univla.projection import RestrictedVerification
from flagscale.models.kerv.univla.protocol import strict_decode
from flagscale.models.kerv.univla.verification import ReferenceSpeculativeGenerator


def _action_tokenizer():
    tokenizers = pytest.importorskip("tokenizers")
    # 'a' decodes to a zero coefficient, 'b' to one. The last two bytes
    # together form U+00A2, but the first is an incomplete UTF-8 prefix.
    vocab = {"a": 0, "b": 1, "Â": 2, "¢": 3, "Z": 4, "aaaaa": 5}
    tokenizer = tokenizers.Tokenizer(tokenizers.models.BPE(vocab, []))
    tokenizer.decoder = tokenizers.decoders.ByteLevel()
    bpe = SimpleNamespace(
        backend_tokenizer=tokenizer,
        get_vocab=tokenizer.get_vocab,
        all_special_ids=[],
        clean_up_tokenization_spaces=False,
    )
    return SimpleNamespace(bpe_tokenizer=bpe, vocab_size=6, scale=10.0, min_token=-97)


def test_fast_prefix_completion_preserves_verified_coefficients_and_gripper():
    fast = FastPrefixCompleter(
        _action_tokenizer(),
        last_vocab_id=100,
        action_low=[-1] * 7,
        action_high=[1] * 7,
        device="cpu",
    )
    history = [[0.0] * 6 + [-1.0], [0.1] * 6 + [-1.0]]
    prefix = fast.parse([99] + [100] * 48)
    result = fast.complete(prefix, history)
    assert result.actions.shape == (10, 7)
    assert result.compensated_coefficients == 21
    assert result.actions[:, -1].eq(-1).all()
    verified = (fast.forward_basis @ result.normalized_actions).flatten()[:49] * fast.scale
    torch.testing.assert_close(
        verified, torch.tensor(prefix.coefficients, dtype=torch.float32), atol=1e-5, rtol=0
    )
    partial = fast.parse([100] * 49 + [98])
    full = fast.complete(fast.parse([100] * 70))
    assert full.compensated_coefficients == 0 and full.method == "verified_coefficients"
    assert full.actions[:, -1].eq(-1).all()
    assert partial.pending_bytes == bytes([0xC2])
    with pytest.raises(ValueError, match="UTF-8"):
        fast.complete(partial, history)
    assert fast.parse([98, 97]).coefficients == (65,)
    with pytest.raises(ValueError, match="UTF-8"):
        fast.parse([98, EOA_TOKEN_ID])
    with pytest.raises(ValueError, match="after EOA"):
        fast.parse([100, EOA_TOKEN_ID, 100])
    with pytest.raises(ValueError, match="finish with EOA"):
        completed_action_token_ids([100])


def test_motion_acceptance_does_not_swallow_eoa_or_count_completion():
    committed = []
    verifier = SimpleNamespace(
        start=lambda _: 1,
        verify=lambda *_: [2, 4, 9, 10],
        commit=lambda prefix: committed.extend(prefix),
    )
    draft = SimpleNamespace(propose=lambda *_: [3, 4, EOA_TOKEN_ID])
    result = strict_decode(
        [0],
        verifier,
        draft,
        lookahead=3,
        max_new_tokens=8,
        eos_token_id=EOA_TOKEN_ID,
        accept_motion=lambda *_: True,
        complete=lambda *_: "actions",
    )
    assert committed == [0, 1, 3, 4, 9]
    assert result.stats.accepted_relaxed_action_tokens == 1
    assert result.stats.accepted_draft_tokens == 2
    assert result.stats.target_correction_tokens == 1
    assert result.completion == "actions" and not result.stats.stopped_on_eos


@pytest.mark.parametrize("grip", [-1.0, 1.0])
def test_kerv_refuses_to_override_gripper_change_and_resets(grip):
    policy = SimpleNamespace(
        action_tokenizer=_action_tokenizer(),
        last_vocab_id=100,
        device=torch.device("cpu"),
        action_low=[-1] * 7,
        action_high=[1] * 7,
    )
    generator = FastKervGenerator(
        None,
        policy,
        mode="kerv",
        lookahead=2,
        completion_round=1,
        min_coefficients=7,
        base_tolerance=0.025,
        max_tolerance=0.05,
        history_size=8,
        offload_full_head=False,
        preallocate_verifier_cache=False,
        offload_cold_embeddings=False,
    )
    for _ in range(2):
        generator.record_executed_action([0.0] * 6 + [grip])
    # A negative DC term on the gripper dimension predicts a closed gripper.
    verifier = SimpleNamespace(
        start=lambda _: 100,
        verify=lambda prefix, _: [96 if len(prefix) == 7 else 100],
        commit=lambda _: None,
    )
    draft = SimpleNamespace(propose=lambda *_: [])
    result = generator._decode([0], verifier, draft, max_new_tokens=7, eos_token_id=EOA_TOKEN_ID)
    assert (result.completion is not None) == (grip < 0)
    assert bool(generator.completion_rejections) == (grip > 0)
    generator.reset_episode()
    assert not generator.history


def test_cold_embeddings_preserve_both_lookup_paths():
    original = nn.Embedding(16, 8).eval()
    split = HotColdEmbedding(original, 7).eval()
    for tokens in ([0, 9, 0, 15], [8, 7, 14]):
        with split.input_ids_on_cpu(tokens) as ids:
            torch.testing.assert_close(split(ids), original(ids))
        torch.testing.assert_close(split(ids.clone()), original(ids))
    with pytest.raises(IndexError):
        split(torch.tensor([16]))


def _tiny_models():
    transformers = pytest.importorskip("transformers")
    config = transformers.LlamaConfig(
        vocab_size=48,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        pad_token_id=0,
        tie_word_embeddings=False,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(23)
        target = transformers.LlamaForCausalLM(config).eval()
        target._univla_target_identity = {"model": "test"}
        draft = build_reference_draft(
            target,
            ReferenceDraftConfig(
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=1,
                num_attention_heads=4,
                num_key_value_heads=2,
                max_position_embeddings=64,
                vocab_size=48,
            ),
        ).eval()
    return target, draft


def test_draft_requires_trained_matching_weights(tmp_path):
    target, draft = _tiny_models()
    checkpoint = tmp_path / "draft.pt"
    payload = {
        "format": "univla_reference_draft_v1",
        "config": asdict(draft.config),
        "provenance": draft._speculative_provenance,
        "state_dict": {
            name: value
            for name, value in draft.state_dict().items()
            if name not in {"embed_tokens.weight", "lm_head.weight"}
        },
    }
    torch.save(payload, checkpoint)
    with pytest.raises(ValueError, match="trained"):
        load_reference_draft(target, checkpoint)
    payload["provenance"]["trained"] = True
    torch.save(payload, checkpoint)
    loaded = load_reference_draft(target, checkpoint)
    torch.testing.assert_close(loaded.fc.weight, draft.fc.weight)
    assert loaded.embed_tokens.weight.data_ptr() == target.get_input_embeddings().weight.data_ptr()
    target._univla_target_identity = {"model": "other"}
    with pytest.raises(ValueError, match="identity"):
        load_reference_draft(target, checkpoint)


@torch.inference_mode()
def test_feature_speculation_matches_greedy_across_rejections():
    target, draft = _tiny_models()
    ids = torch.tensor([[1, 3, 4]])
    allowed = list(range(12, 28))
    eos = 47
    with torch.no_grad():
        target.lm_head.weight[allowed] = torch.cat((torch.eye(8, 16), -torch.eye(8, 16)))
        target.lm_head.weight[eos].zero_()
    projection = RestrictedVerification(target, [eos, *allowed])
    head = projection.offload_full_head()
    assert head.weight.device.type == "cpu"
    expected = ids
    for _ in range(8):
        hidden = target.get_decoder()(input_ids=expected).last_hidden_state[:, -1:]
        logits = target.get_output_embeddings()(hidden)
        all_ids = torch.tensor([*allowed, eos])
        greedy = all_ids[logits.index_select(-1, all_ids).argmax(-1)]
        torch.testing.assert_close(projection.next_ids(hidden), greedy)
        expected = torch.cat((expected, greedy), dim=1)
        if greedy.item() == eos:
            break
    result = ReferenceSpeculativeGenerator(draft, lookahead=4)(
        target_model=target,
        input_ids=ids,
        attention_mask=torch.ones_like(ids),
        allowed_token_ids=allowed,
        eos_token_id=eos,
        max_new_tokens=8,
    )
    torch.testing.assert_close(result["sequences"], expected)
    assert result["stats"]["target_correction_tokens"] > 0
    assert result["stats"]["draft_feature_rebases"] > 0
    assert result["stats"]["target_feature_rows_kept"] == expected.shape[1] - 1


def test_rollout_records_only_executed_actions():
    from examples.kerv.run_univla import _episode

    observation = {
        "agentview_image": np.zeros((2, 2, 3)),
        "robot0_eye_in_hand_image": np.zeros((2, 2, 3)),
    }
    sent = []

    def step(action):
        sent.append(action)
        return observation, 0.0, len(sent) == 2, {}

    env = SimpleNamespace(reset=lambda: None, set_init_state=lambda _: observation, step=step)
    recorded = [None]
    generator = SimpleNamespace(
        reset_episode=recorded.clear, record_executed_action=recorded.append
    )
    actions = np.arange(70).reshape(10, 7)
    policy = SimpleNamespace(act=lambda *_: (actions, {}))
    result = _episode(
        SimpleNamespace(settle_steps=0, max_steps=10),
        env,
        policy,
        generator,
        np.zeros(4),
        "task",
        0,
        lambda _: None,
    )
    assert result["success"] and result["control_steps"] == 2
    np.testing.assert_array_equal(recorded, sent)


def test_cli_bool_and_mode_boundaries():
    from examples.kerv.run_univla import parse_args

    argv = [
        "--platform",
        "ascend",
        "--source_root",
        "UniVLA",
        "--checkpoint",
        "weights",
        "--vision_tokenizer",
        "vision",
        "--draft_checkpoint",
        "draft.pt",
        "--output_dir",
        "out",
        "--mode",
        "strict",
        "--offload_full_head",
        "False",
    ]
    args = parse_args(argv)
    assert args.offload_full_head is False
    assert args.device_index == 0 and args.max_steps == 300
    with pytest.raises(SystemExit):
        parse_args([*argv, "--offload_cold_embeddings", "True"])
    with pytest.raises(SystemExit):
        parse_args([*argv, "--completion_round", "-1"])
    with pytest.raises(SystemExit):
        parse_args([*argv, "--metax_w8a16", "not-a-bool"])


@torch.inference_mode()
def test_kervpp_feature_verification_completes_real_coefficient_block(monkeypatch):
    # A compact vocabulary keeps the full target, draft, projection and
    # action reconstruction in the CPU test. Token 41 encodes five coefficients.
    target, draft = _tiny_models()
    monkeypatch.setattr("flagscale.models.kerv.univla.generator.EOA_TOKEN_ID", 47)
    allowed = list(range(41, 48))
    target.lm_head.weight[allowed] = 0  # deterministic lowest-ID tie break
    policy = SimpleNamespace(
        model=target,
        action_tokenizer=_action_tokenizer(),
        tokenizer=SimpleNamespace(special_tokens={"eoa": 47}),
        last_vocab_id=46,
        allowed_token_ids=allowed,
        device=torch.device("cpu"),
        action_low=[-1] * 7,
        action_high=[1] * 7,
    )
    generator = FastKervGenerator(
        draft,
        policy,
        mode="kerv++",
        lookahead=4,
        completion_round=1,
        min_coefficients=49,
        base_tolerance=0.025,
        max_tolerance=0.05,
        history_size=8,
        offload_full_head=True,
        preallocate_verifier_cache=False,
        offload_cold_embeddings=True,
    )
    for value in [0.0, 0.1]:
        generator.record_executed_action([value] * 6 + [-1.0])
    ids = torch.tensor([[1, 3, 4]])
    result = generator(
        target_model=target,
        input_ids=ids,
        attention_mask=torch.ones_like(ids),
        allowed_token_ids=allowed,
        eos_token_id=47,
        max_new_tokens=20,
    )
    stats = result["stats"]
    assert stats["generated_tokens"] == 11
    assert stats["accepted_draft_tokens"] == 8
    assert stats["completion"]["verified_coefficients"] == 55
    assert stats["completion"]["compensated_coefficients"] == 15
    assert stats["completion"]["verification_round"] == 2
    assert result["completion"].actions.shape == (10, 7)
    assert result["completion"].actions[:, -1].eq(-1).all()
