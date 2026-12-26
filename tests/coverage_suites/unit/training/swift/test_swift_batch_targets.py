# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.
"""Test label alignment across Swift training tasks with a fixed word vocabulary."""

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PretrainedConfig, PreTrainedTokenizerFast

from megatron.data.swift.processor import ShimModelInfo, ShimModelMeta
from megatron.data.swift.template import get_template


@pytest.fixture
def make_template(tmp_path):
    tokens = [
        "<pad>",
        "<|im_start|>",
        "<|im_end|>",
        "user",
        "assistant",
        "sky",
        "blue",
        "green",
        "red",
        "system",
        "rank",
        "dark",
    ]
    raw = Tokenizer(models.WordLevel({word: i for i, word in enumerate(tokens)}))
    raw.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=raw,
        pad_token="<pad>",
        eos_token="<|im_end|>",
        additional_special_tokens=["<|im_start|>"],
    )
    tokenizer.model_meta = ShimModelMeta("qwen3", "qwen3_nothinking")

    def build(task, problem_type=None, **kwargs):
        config = PretrainedConfig(problem_type=problem_type, num_labels=3)
        tokenizer.model_info = ShimModelInfo("qwen3", str(tmp_path), config, task_type=task)
        template = get_template(tokenizer, **kwargs)
        template.set_mode("train")
        return template

    return build


def query(text):
    return [{"role": "user", "content": text}]


def test_split_resets_labels_and_fractional_weights_at_each_chunk(make_template):
    template = make_template(
        "causal_lm", max_length=8, truncation_strategy="split", is_binary_loss_scale=False
    )
    sample = {
        "messages": [
            *query("sky"),
            {
                "role": "assistant",
                "content": "blue green red dark blue green red dark blue green red",
                "loss_scale": 0.25,
            },
        ]
    }
    rows = template.encode(sample, return_length=True)
    assert [row["lengths"] for row in rows] == [[8], [8], [2]]
    assert rows[0]["labels"] == [-100] * 6 + [6, 7]
    assert rows[1]["labels"] == [-100, 11, 6, 7, 8, 11, 6, 7]
    assert rows[2]["labels"] == [-100, 2]
    batch = template.data_collator(rows)
    assert batch["loss_scale"].tolist() == [
        [0] * 6 + [0.25] * 2,
        [0] + [0.25] * 7,
        [0, 1] + [0] * 6,
    ]
    assert batch["input_ids"][-1].tolist() == [8, 2] + [0] * 6
    assert batch["labels"][-1].tolist() == [-100, 2] + [-100] * 6


def test_embedding_batch_keeps_anchor_and_orders_negatives(make_template):
    template = make_template("embedding")
    row = template.encode(
        {
            "messages": query("sky"),
            "label": 0.75,
            "positive_messages": [query("blue")],
            "negative_messages": [query("red"), query("green")],
        }
    )
    batch = template.data_collator([row])
    assert batch["input_ids"][:, 2].tolist() == [5, 6, 8, 7]
    torch.testing.assert_close(batch["labels"], torch.tensor([0.75, 0, 0]))
    template.set_mode("transformers")
    anchor = template.encode({"messages": query("sky")})
    assert "labels" not in anchor
    assert anchor["input_ids"] == batch["input_ids"][0].tolist()


def test_reranker_pairs_each_candidate_with_query_and_instruction(make_template, monkeypatch):
    monkeypatch.setenv("MAX_POSITIVE_SAMPLES", "1")
    monkeypatch.setenv("MAX_NEGATIVE_SAMPLES", "2")
    template = make_template("reranker")
    row = template.encode(
        {
            "messages": [{"role": "system", "content": "rank"}, *query("sky")],
            "positive_messages": [query(" blue")],
            "negative_messages": [query(" red"), query(" green")],
        }
    )
    batch = template.data_collator([row])
    assert batch["labels"].tolist() == [1, 0, 0]
    assert batch["input_ids"][:, :7].tolist() == [[1, 9, 10, 2, 1, 3, 5]] * 3
    assert batch["input_ids"][0, 7].item() == 6
    assert sorted(batch["input_ids"][1:, 7].tolist()) == [7, 8]


@pytest.mark.parametrize(
    "problem,labels,expected,preds",
    [
        ("single_label_classification", ["1", "2"], torch.tensor([1, 2]), [1, 2]),
        (
            "multi_label_classification",
            [[0, 1], [2]],
            torch.tensor([[1.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
            [[0, 1], [2]],
        ),
        ("regression", [0.5, -1.5], torch.tensor([0.5, -1.5]), [0.5, -1.5]),
    ],
)
def test_classification_targets_and_decoded_scores(make_template, problem, labels, expected, preds):
    template = make_template("seq_cls", problem)
    rows = [
        template.encode({"messages": query(text), "label": label})
        for text, label in zip(["sky", "dark sky"], labels, strict=True)
    ]
    batch = template.data_collator(rows)
    torch.testing.assert_close(batch["labels"], expected)
    assert batch["attention_mask"].tolist() == [[1] * 6 + [0], [1] * 7]
    logits = (
        torch.tensor([[0.0, 2.0, -1.0], [-1.0, -2.0, 3.0]])
        if problem != "regression"
        else expected[:, None]
    )
    decoded, scores = template.decode_seq_cls(logits, top_logprobs=2)
    assert decoded == preds
    if problem == "regression":
        assert scores == [None, None]
    else:
        top = scores[0]["content"][0]["top_logprobs"]
        assert [item["index"] for item in top] == [1, 0]
        probabilities = (
            logits.softmax(-1) if problem == "single_label_classification" else logits.sigmoid()
        )
        assert top[0]["logprob"] == pytest.approx(probabilities[0, 1].log().item())


def test_lazy_dataset_recovers_valid_rows_and_preserves_strict_errors(make_template):
    from datasets import Dataset

    from megatron.data.swift.dataset import AddLengthPreprocessor, LazyLLMDataset
    from megatron.data.swift.template import MaxLengthError

    template = make_template("causal_lm", max_length=8)

    def sample(prompt):
        return {"messages": [*query(prompt), {"role": "assistant", "content": "blue"}]}

    valid = sample("sky")
    preprocessed = AddLengthPreprocessor(template).preprocess(valid.copy())
    assert preprocessed == {**valid, "lengths": [8]}
    source = Dataset.from_list([sample("dark sky"), valid])
    lazy = LazyLLMDataset(source, template.encode, random_state=0)
    assert len(lazy) == 2
    assert list(lazy["messages"]) == [sample("dark sky")["messages"], valid["messages"]]
    assert lazy[0] == lazy[1] == template.encode(valid, return_length=True)
    with pytest.raises(MaxLengthError, match="max_length"):
        LazyLLMDataset(source, template.encode, strict=True)[0]
    with pytest.raises(ValueError, match="Failed to retrieve"):
        LazyLLMDataset(source.select([0]), template.encode)[0]


def test_reward_model_keeps_margins_without_language_model_labels(make_template):
    template = make_template("seq_cls", "regression")
    template.set_mode("rlhf")
    sample = {
        "messages": [*query("sky"), {"role": "assistant", "content": "blue"}],
        "margin": "0.5",
    }
    with pytest.raises(ValueError, match="rejected"):
        template.encode(sample)
    row = template.encode(dict(sample, rejected_response="green"))
    batch = template.data_collator([row])
    assert "labels" not in batch and "loss_scale" not in batch
    assert batch["input_ids"][:, 6:].tolist() == [[6, 2], [7, 2]]
    assert batch["margin"].tolist() == [0.5]


def test_kto_separates_reference_and_completion_targets(make_template):
    template = make_template("causal_lm")
    template.set_mode("kto")
    row = template.encode(
        {
            "messages": [*query("sky"), {"role": "assistant", "content": "blue"}],
            "rejected_response": "dark green",
            "label": True,
        }
    )
    batch = template.data_collator([row])
    assert batch["label"] == [True]
    assert batch["completion_labels"].tolist() == [[-100] * 6 + [6, 2]]
    assert batch["KL_completion_labels"].tolist() == [[-100] * 6 + [11, 7, 2]]


def test_left_padding_keeps_sparse_metadata_and_protects_token_fields(make_template):
    template = make_template("causal_lm", remove_unused_columns=False, padding_side="left")
    rows = [
        template.encode(
            {
                "messages": [*query("sky"), {"role": "assistant", "content": "blue"}],
                "source": "first",
                "labels": "bad",
            }
        ),
        template.encode(
            {
                "messages": [*query("dark sky"), {"role": "assistant", "content": "red"}],
                "teacher": "second",
            }
        ),
    ]
    batch = template.data_collator(rows)
    assert batch["source"] == ["first", None]
    assert batch["teacher"] == [None, "second"]
    assert batch["attention_mask"].tolist() == [[0] + [1] * 8, [1] * 9]
    assert batch["labels"].tolist() == [[-100] * 7 + [6, 2], [-100] * 7 + [8, 2]]
    assert template.safe_decode(batch["labels"][0], skip_special_tokens=True) == "[-100 * 7]blue"


@pytest.mark.parametrize("side", ["left", "right"])
def test_multiaxis_positions_follow_text_and_image_batch_order(make_template, side):
    template = make_template("causal_lm")
    if side == "left":
        template.set_mode("transformers")
    first = torch.tensor([[[0, 1]], [[0, 2]], [[0, 3]]])
    second = torch.tensor([[[0, 1, 2]], [[0, 2, 4]], [[0, 3, 6]]])
    rows = [
        {
            "input_ids": [5, 6],
            "position_ids": first,
            "pixel_values": torch.tensor([[1.0, 2.0]]),
            "image_grid_thw": torch.tensor([[1, 1, 1]]),
            "image_sizes": torch.tensor([[8, 8]]),
        },
        {
            "input_ids": [11, 5, 6],
            "position_ids": second,
            "pixel_values": torch.tensor([[3.0, 4.0], [5.0, 6.0]]),
            "image_grid_thw": torch.tensor([[1, 2, 1]]),
            "image_sizes": torch.tensor([[16, 8]]),
            "video_grid_thw": torch.tensor([[2, 1, 1]]),
            "pixel_values_videos": torch.tensor([[7.0], [8.0]]),
        },
    ]
    batch = template.data_collator(rows)
    positions = batch["position_ids"]
    assert positions.shape == (3, 2, 3)
    start = int(side == "left")
    assert torch.equal(positions[:, 0:1, start : start + 2], first)
    assert torch.equal(positions[:, 1:2], second)
    assert not positions[:, 0, 0 if start else -1].any()
    assert batch["attention_mask"][0].tolist() == ([0, 1, 1] if start else [1, 1, 0])
    assert batch["pixel_values"].tolist() == [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
    assert batch["image_grid_thw"].tolist() == [[1, 1, 1], [1, 2, 1]]
    assert batch["image_sizes"].tolist() == [[8, 8], [16, 8]]
    assert batch["pixel_values_videos"].tolist() == [[7.0], [8.0]]
    assert batch["video_grid_thw"].tolist() == [[2, 1, 1]]


def test_media_expansion_preserves_answer_weights_and_excludes_literal_tags(make_template):
    template = make_template("causal_lm")
    tokenizer = template.tokenizer
    tokenizer.add_special_tokens({"additional_special_tokens": ["<image>", "<video>", "<audio>"]})
    image, video, audio = tokenizer.convert_tokens_to_ids(["<image>", "<video>", "<audio>"])
    tokenizer.image_token_id = image
    tokenizer.video_token_id = video
    tokenizer.audio_token_id = audio
    expanded = [[image, image], [video, video, video], [audio]]
    ids, labels, weights, mask = template._extend_tokens(
        [image, 5, video, audio, 6, image],
        [-100] * 4 + [6, image],
        [0] * 4 + [0.5, 1],
        [0, 2, 3],
        expanded.__getitem__,
        mm_mask=[False] * 6,
    )
    assert ids == [image, image, 5, video, video, video, audio, 6, image]
    assert labels == [-100] * 7 + [6, image]
    assert weights == [0] * 7 + [0.5, 1]
    assert template.create_mm_token_type_ids(ids, mask).tolist() == [1, 1, 0, 2, 2, 2, 3, 0, 0]


def test_grounding_uses_each_images_dimensions_and_inserts_only_missing_tags(make_template):
    from PIL import Image

    from megatron.data.swift.template import StdTemplateInputs

    template = make_template("causal_lm", norm_bbox="norm1000")
    inputs = StdTemplateInputs(
        messages=query("<image> compare"),
        images=[Image.new("RGB", (40, 20)), Image.new("L", (80, 100))],
        objects={
            "ref": ["left", "right"],
            "bbox": [[8, 10, 40, 50], [4, 5, 30, 10]],
            "image_id": [1, 0],
        },
    )
    template._get_height_width(inputs)
    template._add_default_tags(inputs)
    assert inputs.messages == query("<image><image> compare")
    contexts, weights = template._pre_tokenize(
        ["<image>", "<image>", "<ref-object>", "<bbox>", "<ref-object>", "<bbox>"], [1] * 6, inputs
    )
    assert contexts == [
        "<image>",
        "<image>",
        "left",
        "[(100,100),(500,500)]",
        "right",
        "[(100,250),(750,500)]",
    ]
    assert weights == [0, 0, 1, 1, 1, 1]
    with pytest.raises(NotImplementedError, match="text-only"):
        template.encode({"messages": query("<image>"), "images": inputs.images})


def test_cached_images_distinguish_shapes_and_recover_legacy_tags(
    make_template, tmp_path, monkeypatch
):
    from PIL import Image

    from megatron.data.swift.template import StdTemplateInputs

    template = make_template("causal_lm")
    monkeypatch.setenv("MODELSCOPE_CACHE", str(tmp_path))
    data = bytes(range(12))
    images = [
        Image.frombytes(mode, size, data)
        for mode, size in [("L", (3, 4)), ("L", (4, 3)), ("RGB", (2, 2))]
    ]
    paths = [template._save_pil_image(image) for image in images]
    assert len(set(paths)) == 3
    for path, original in zip(paths, images, strict=True):
        with Image.open(path) as saved:
            assert saved.mode == original.mode and saved.size == original.size
            assert saved.tobytes() == data
            assert template._save_pil_image(saved) == path
    inputs = StdTemplateInputs(
        messages=query(f"<img>{paths[0]}</img> <img>{paths[1]}</img><start-image>")
    )
    template._replace_image_tags(inputs)
    template._replace_start_image_tags(inputs)
    assert inputs.images == paths[:2]
    assert inputs.generate_mode and inputs.messages == query("<image> <image>")
