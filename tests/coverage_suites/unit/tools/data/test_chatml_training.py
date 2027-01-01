# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Check token alignment, supervision, visual patch order, and local robot recordings."""

import inspect
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from megatron.energon import Batch
from megatron.training import global_vars
from tools.datasets.qwenvl.data import utils


class ChatTokenizer(PreTrainedTokenizerFast):
    """Support the training tokenizer's list-of-special-token lookup."""

    def encode(self, text, **kwargs):
        if isinstance(text, list):
            return self.convert_tokens_to_ids(text)
        if text in ("\n", " "):
            return [self.convert_tokens_to_ids("nl" if text == "\n" else "space")]
        return super().encode(text, **kwargs)


@pytest.fixture
def encoder_factory(monkeypatch, tmp_path):
    from tools.datasets.qwenvl.data import dataset_helpers
    from tools.datasets.vla.data import dataset_helpers_vlm

    words = [
        "<pad>",
        "<unk>",
        "<|im_start|>",
        "<|im_end|>",
        "user",
        "assistant",
        "system",
        "<|vision_start|>",
        "<|vision_end|>",
        "<|image_pad|>",
        "<|video_pad|>",
        "lift",
        "done",
        "<boa>",
        "<EOA>",
        "<action_split>",
        "nl",
        "space",
    ]
    vocab = {word: i for i, word in enumerate(words)}
    backend = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = ChatTokenizer(
        tokenizer_object=backend,
        pad_token="<pad>",
        unk_token="<unk>",
        chat_template=(
            "{% for turn in messages %}<|im_start|> {{ turn.role }} nl "
            "{% if turn.content is string %}{{ turn.content }} "
            "{% else %}{% for part in turn.content %}"
            "{% if part.type == 'text' %}{{ part.text }} "
            "{% else %}<|{{ part.type }}_pad|> {% endif %}"
            "{% endfor %}{% endif %}<|im_end|> {% endfor %}"
        ),
    )
    tokenizer.image_token_id = vocab["<|image_pad|>"]
    tokenizer.video_token_id = vocab["<|video_pad|>"]
    args = SimpleNamespace(
        tensor_model_parallel_size=2,
        context_parallel_size=2,
        sequence_parallel=True,
        temporal_patch_size=2,
        spatial_merge_size=2,
        patch_size=2,
        max_padding_length=64,
        vision_root=str(tmp_path),
        use_system_prompt=False,
        curr_iteration=1,
        enable_variable_seq_lengths=True,
        image_min_pixels=28**2,
        image_max_pixels=112**2,
    )
    monkeypatch.setattr(global_vars, "_GLOBAL_ARGS", args)
    monkeypatch.setattr(global_vars, "_GLOBAL_TOKENIZER", tokenizer)

    def make(kind):
        module = dataset_helpers if kind == "qwen" else dataset_helpers_vlm
        monkeypatch.setattr(module, "FIRST_MAX_PADDING_FLAG", True)
        return module, module.TaskEncoder()

    return make


def chat(question="lift", answer="done", **metadata):
    return SimpleNamespace(
        __key__="demo",
        __restore_key__=("shard", 0),
        __sources__=None,
        __subflavor__=None,
        __subflavors__={},
        imgs=[],
        videos=[],
        metadata=metadata,
        conversation=json.dumps(
            {
                "conversations": [
                    {"from": "human", "value": question},
                    {"from": "gpt", "value": answer},
                ]
            }
        ),
    )


@pytest.mark.parametrize("kind", ["qwen", "vla"])
def test_multimodal_batch_keeps_spatial_and_temporal_patch_order(encoder_factory, kind):
    module, encoder = encoder_factory(kind)
    assert module.convert_to_qwen2vl_content("a<image><video><image>b") == [
        {"type": "text", "text": "a"},
        {"type": "image", "image": "0"},
        {"type": "video", "video": "0"},
        {"type": "image", "image": "1"},
        {"type": "text", "text": "b"},
    ]
    image = np.arange(3 * 4 * 8, dtype=np.float32).reshape(3, 4, 8)
    frames = np.stack([image, image + 100])
    (images,), image_grid = encoder._flatten_visual_inputs([image])
    (videos,), video_grid = encoder._flatten_visual_inputs([frames], is_image=False)
    assert image_grid.tolist() == video_grid.tolist() == [[1, 2, 4]]
    assert images[:, 0].tolist() == [0, 2, 16, 18, 4, 6, 20, 22]
    assert images[0, :8].tolist() == [0, 1, 8, 9] * 2
    assert videos[0, :8].tolist() == [0, 1, 8, 9, 100, 101, 108, 109]
    with pytest.raises(AssertionError):
        encoder._flatten_visual_inputs([frames[:1]], is_image=False)
    plain = encoder.encode_chatml(chat())
    assert plain.target[plain.target != -100][:2].tolist() == [12, 3]
    assert plain.target[-1] == -100


class MissingBatchIdentity(TypeError):
    """The legacy converter passes __keys__ only, newer Energon requires two more fields."""


@pytest.mark.parametrize(
    "kind",
    [
        "qwen",
        pytest.param(
            "vla",
            marks=pytest.mark.xfail(
                {"__key__", "__restore_key__"} <= set(inspect.signature(Batch).parameters),
                reason="Legacy VLA batch constructor omits required Energon identity fields",
                raises=MissingBatchIdentity,
                strict=True,
            ),
        ),
    ],
)
def test_variable_padding_and_batch_masks(encoder_factory, kind):
    module, encoder = encoder_factory(kind)
    plain = encoder.encode_chatml(chat())
    image = np.arange(3 * 4 * 8, dtype=np.float32).reshape(3, 4, 8)
    frames = np.stack([image, image + 100])
    (images,), image_grid = encoder._flatten_visual_inputs([image])
    (videos,), video_grid = encoder._flatten_visual_inputs([frames], is_image=False)
    try:
        warmup = encoder.batch([plain])
    except TypeError as exc:
        if str(exc) != (
            "VQATaskBatch.__init__() missing 2 required keyword-only arguments: "
            "'__key__' and '__restore_key__'"
        ):
            raise
        raise MissingBatchIdentity(str(exc)) from exc
    assert warmup.text.shape == (1, 64)
    assert warmup.imgs.shape == warmup.videos.shape == (0, 24)
    visual = module.ImageTaskSample(
        __key__="frame",
        **({"__restore_key__": ("shard", 2)} if kind == "qwen" else {}),
        __subflavors__={},
        imgs=images,
        videos=videos,
        image_thw_grids=image_grid,
        video_thw_grids=video_grid,
        image_input_mask=[True, True, False, False, False],
        video_input_mask=[False, False, True, True, False],
        second_per_grid_ts=[0.25],
        text=[9, 9, 10, 10, 12],
        target=[-100, -100, -100, 12, -100],
    )
    batch = encoder.encode_batch(encoder.batch([visual, plain]))
    assert batch["__keys__"] == ["frame", "demo"] and "__subflavors__" not in batch
    if kind == "qwen" and hasattr(Batch, "from_samples"):
        assert list(batch["__restore_key__"]) == [("shard", 2), ("shard", 0)]
    assert batch["text"].shape == (2, (len(plain.text) + 3) // 4 * 4)
    assert batch["text"][0, 5:].eq(0).all() and batch["target"][0, 5:].eq(-100).all()
    assert batch["image_input_mask"].nonzero().tolist() == [[0, 0], [0, 1]]
    assert batch["video_input_mask"].nonzero().tolist() == [[0, 2], [0, 3]]
    assert batch["second_per_grid_ts"].tolist() == [0.25]
    torch.testing.assert_close(batch["videos"], torch.from_numpy(videos))
    torch.testing.assert_close(batch["imgs"], torch.from_numpy(images))


@pytest.mark.parametrize("kind", ["qwen", "vla"])
def test_visual_tokens_match_local_image_grid_and_are_never_supervised(
    encoder_factory, tmp_path, kind
):
    from transformers import Qwen2VLImageProcessor

    module, encoder = encoder_factory(kind)
    encoder.tokenizer.processor = SimpleNamespace(
        image_processor=Qwen2VLImageProcessor(
            patch_size=2, temporal_patch_size=2, merge_size=2, min_pixels=28**2, max_pixels=112**2
        )
    )
    Image.new("L", (28, 28), 100).save(tmp_path / "view.png")
    row = chat("<image>lift")
    with pytest.raises(AssertionError, match="image placeholders"):
        encoder.encode_chatml(row)
    row.imgs = ["view.png"]
    encoded = encoder.encode_chatml(row)
    assert encoded.image_thw_grids.tolist() == [[1, 14, 14]]
    assert encoded.imgs.shape == (196, 24)
    assert encoded.image_input_mask.sum() == 49
    assert encoded.target[encoded.image_input_mask].tolist() == [-100] * 49
    assert encoded.target[encoded.target != -100][:2].tolist() == [12, 3]
    row.imgs = ["missing.png"]
    with pytest.raises(ValueError, match="missing.png.*demo"):
        encoder.encode_chatml(row)
    row.imgs = []
    row.conversation = [{"role": "gpt", "content": "bad"}] * 2
    with pytest.raises(module.InternalWarning, match="role"):
        encoder.encode_chatml(row)


@pytest.mark.parametrize("storage", ["inline", "files"])
def test_robot_actions_are_shifted_and_separated_without_supervising_the_prompt(
    encoder_factory, tmp_path, storage
):
    _, encoder = encoder_factory("vla")
    chunks = [[0, 7], [2047]]
    if storage == "files":
        for i, chunk in enumerate(chunks):
            np.save(tmp_path / f"{i}.npy", chunk)
        chunks = ["0.npy", "1.npy"]
    row = chat(answer="done<boa><action_token><action_token>", action_eepose_token=chunks)
    result = encoder.encode_chatml(row)
    expected = [12, 13, 149595, 149602, 15, 151642, 3]
    labels = result.target[result.target != -100]
    assert labels[:-1].tolist() == expected
    trained = np.flatnonzero(result.target != -100)
    np.testing.assert_array_equal(result.text[trained + 1], labels)
    end = encoder.encode_chatml(chat(answer="<EOA>"))
    assert end.target[end.target != -100][0] == 14
    with pytest.raises(ValueError, match="Action token 2048"):
        encoder.encode_chatml(chat(answer="<action_token>", action_token=[[2048]]))


def test_document_boundaries_reset_attention_positions_and_loss_independently():
    ids = torch.tensor([[1, 0, 3, 0, 4], [0, 0, 5, 6, 7]])
    mask, loss, positions = utils.get_ltor_masks_and_position_ids(ids, 0, True, True, True)
    assert positions.tolist() == [[0, 1, 0, 1, 0], [0, 0, 0, 1, 2]]
    torch.testing.assert_close(loss, ids.ne(0).float())
    groups = torch.tensor([[0, 0, 1, 1, 2], [0, 1, 2, 2, 2]])
    allowed = groups[:, :, None].eq(groups[:, None, :]).tril()
    torch.testing.assert_close(mask[:, 0], ~allowed)
    packed = ids.masked_fill(ids == 0, -5)
    torch.testing.assert_close(utils.get_ltor_position_ids_packed_seq(packed), positions)
    no_mask, full_loss, continuous = utils.get_ltor_masks_and_position_ids(
        ids,
        0,
        False,
        False,
        False,
        create_attention_mask=False,
    )
    assert no_mask is None and full_loss.eq(1).all()
    torch.testing.assert_close(continuous, torch.arange(5).expand_as(ids))


@pytest.mark.parametrize("kind", ["qwen", "vla"])
def test_vqa_weighted_answer_uses_merged_image_tokens_and_masked_prompt(
    encoder_factory, tmp_path, kind
):
    module, encoder = encoder_factory(kind)
    # Megatron tokenization returns ids. Register the placeholder so adjacent copies
    # remain separate when the encoder expands a single image into merged patches.
    encoder.tokenizer.add_special_tokens({"additional_special_tokens": ["<|image_pad|>"]})
    encoder.tokenizer.tokenize = encoder.tokenizer.encode
    encoder.patch_size = 14
    path = tmp_path / "front.png"
    Image.new("RGB", (56, 56), (10, 20, 30)).save(path)
    sample = SimpleNamespace(
        __key__="answer",
        __restore_key__=("shard", 1),
        __sources__=None,
        __subflavor__=None,
        __subflavors__={},
        image=path,
        context="<image>lift",
        answers=["lift", "done"],
        answer_weights=[0, 5],
    )
    state = np.random.get_state()
    try:
        result = encoder.encode_vqa(sample)
    finally:
        np.random.set_state(state)
    if kind == "qwen":
        assert result.__restore_key__ == sample.__restore_key__
    assert result.image_thw_grids.tolist() == [[1, 4, 4]]
    assert result.image_input_mask.sum() == 4
    assert (result.target[result.image_input_mask] == -100).all()
    assert result.target[-3:].tolist() == [12, 3, -100]
    encoder.seq_len = len(result.text) - 1
    sample.answers = "done"
    with pytest.raises(module.InternalWarning, match="Long sequence"):
        encoder.encode_vqa(sample)
    sample.__subflavors__["has_video"] = True
    with pytest.raises(NotImplementedError, match="videos"):
        encoder.encode_vqa(sample)
