# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Check LLaVA OneVision data preparation with tiny local files and CPU tensors."""

import importlib.util
import json
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
import yaml
from PIL import Image, ImageFile


@pytest.fixture
def converter(monkeypatch):
    # The converter imports the training stack and changes global settings on import.
    # Keep its optional dependencies and side effects local to this fixture.
    spec = importlib.util.find_spec("tools.datasets.llava_onevision.llava_ov_wds")
    module = importlib.util.module_from_spec(spec)
    conversation = SimpleNamespace(
        SeparatorStyle=SimpleNamespace(PLAIN="plain", LLAMA_2="llama2"),
        default_conversation=SimpleNamespace(version="qwen", sep_style="chat"),
    )
    imports = {
        "llava": SimpleNamespace(conversation=conversation),
        "llava.constants": SimpleNamespace(
            DEFAULT_IMAGE_TOKEN="<image>",
            DEFAULT_IM_START_TOKEN="<im_start>",
            DEFAULT_IM_END_TOKEN="<im_end>",
            IMAGE_TOKEN_INDEX=-200,
            IGNORE_INDEX=-100,
        ),
        "llava.mm_utils": SimpleNamespace(
            process_anyres_image=None,
            process_highres_image=None,
            process_highres_image_crop_split=None,
            tokenizer_image_token=None,
        ),
        "llava.model": ModuleType("llava.model"),
        "llava.train.llava_trainer": SimpleNamespace(LLaVATrainer=None),
        "llava.utils": SimpleNamespace(
            rank0_print=lambda *args: None, process_video_with_decord=None
        ),
        "transformers": SimpleNamespace(
            TrainingArguments=object,
            Trainer=object,
            PreTrainedModel=object,
            PreTrainedTokenizer=object,
            AutoConfig=None,
        ),
        "deepspeed": ModuleType("deepspeed"),
        "webdataset": Mock(),
    }
    monkeypatch.setenv("FLAGSCALE_LAUNCH_TIMES", "1")
    monkeypatch.setenv("FLAGSCALE_LAUNCH_INDEX", "0")
    with monkeypatch.context() as isolated:
        for name, value in imports.items():
            isolated.setitem(sys.modules, name, value)
        isolated.setattr(torch.multiprocessing, "set_sharing_strategy", lambda strategy: None)
        isolated.setattr(ImageFile, "LOAD_TRUNCATED_IMAGES", False)
        spec.loader.exec_module(module)
    return module


class ChatTokenizer:
    """A fixed vocabulary makes masked positions visible without loading model weights."""

    additional_special_tokens_ids = [11, 12]
    chat_template = None
    model_max_length = 256
    pad_token_id = 0
    padding_side = "right"

    def __init__(self, llama=False):
        self.llama = llama
        self.tokens = {
            "<|begin_of_text|>": 10,
            "<|start_header_id|>": 11,
            "<|eot_id|>": 12,
            "<|end_header_id|>": 13,
            "\n\n": 14,
            "system": 21,
            "user": 22,
            "assistant": 23,
            "describe": 31,
            "blue": 32,
            "orphan": 33,
        }

    def add_tokens(self, tokens, special_tokens):
        assert special_tokens
        self.tokens.update(dict.fromkeys(tokens, 99))

    def convert_tokens_to_ids(self, token):
        return self.tokens.get(token, -1)

    def apply_chat_template(self, messages):
        (message,) = messages
        words = [self.tokens.get(word, 40) for word in message["content"].split()]
        role = self.tokens[message["role"]]
        if self.llama:
            return [10, 11, role, 13, 14, *words, 12]
        return [11, role, 198, *words, 12, 198]


def _row(key, **media):
    return {
        "id": key,
        "conversations": [
            {"from": "human", "value": "describe <image>" if media else "describe"},
            {"from": "gpt", "value": "blue"},
        ],
        **media,
    }


def test_manifest_sampling_precedes_launch_partition(converter, tmp_path, monkeypatch):
    first = tmp_path / "head.json"
    last = tmp_path / "tail.jsonl"
    first.write_text(json.dumps([_row(i) for i in range(5)]))
    last.write_text("\n".join(json.dumps(_row(i)) for i in range(5, 9)))
    manifest = tmp_path / "mix.yaml"
    manifest.write_text(
        yaml.safe_dump(
            {
                "datasets": [
                    {"json_path": str(first), "sampling_strategy": "first:50%"},
                    {"json_path": str(last), "sampling_strategy": "end:2"},
                ]
            }
        )
    )
    args = converter.DataArguments(data_path=str(manifest))
    monkeypatch.setenv("FLAGSCALE_LAUNCH_TIMES", "2")
    partitions = []
    for index in range(2):
        monkeypatch.setenv("FLAGSCALE_LAUNCH_INDEX", str(index))
        dataset = converter.LazySupervisedDataset(args.data_path, ChatTokenizer(), args)
        partitions.append([dataset[i]["id"] for i in range(len(dataset))])
        assert args.dataset_paths == [str(first), str(last)]
    assert partitions == [[0, 1], [2, 7, 8]]


def test_brace_expansion_preserves_order_and_modality_lengths(converter, tmp_path):
    (tmp_path / "media.json").write_text(json.dumps([_row(1, image="x"), _row(2, video="v")]))
    (tmp_path / "chat.json").write_text(json.dumps([_row(3)]))
    args = converter.DataArguments(data_path=str(tmp_path / "{chat,media}.json"))
    dataset = converter.LazySupervisedDataset(args.data_path, ChatTokenizer(), args)
    assert [row["id"] for row in dataset.list_data_dict] == [3, 1, 2]
    assert dataset.lengths == [2, 131, 3]
    assert dataset.modality_lengths == [-2, 3, 3]
    args.early_mix_text = True
    assert dataset.modality_lengths == [2, 3, 3]


@pytest.mark.parametrize("version", ["qwen", "llama_v3"])
def test_chat_masks_prompts_but_supervises_answer_and_delimiters(converter, version):
    converter.conversation_lib.default_conversation.version = version
    tokenizer = ChatTokenizer(llama=version == "llama_v3")
    turns = [
        {"from": "gpt", "value": "orphan"},
        {"from": "human", "value": "describe <image>"},
        {"role": "assistant", "content": "blue"},
    ]
    data = converter.preprocess([turns], tokenizer, has_image=True)
    ids = data["input_ids"][0]
    labels = data["labels"][0]
    assert ids.shape == labels.shape
    assert ids.tolist().count(-200) == 1
    assert ids.tolist().count(10) == int(tokenizer.llama)
    assert 33 not in ids and 31 in ids
    assert labels[torch.isin(ids, torch.tensor([21, 22, 31, 40, -200]))].eq(-100).all()
    for token in (11, 12, 23, 32):
        assert token in ids and labels[ids == token].eq(token).all()
    assert "<image>" not in tokenizer.tokens and tokenizer.chat_template is None


def test_single_image_is_moved_to_front_and_interleaved_images_keep_order(converter):
    converter.conversation_lib.default_conversation.version = "mmtag"
    args = converter.DataArguments(is_multimodal=True)
    args.mm_use_im_start_end = True
    turns = [
        {"value": "describe <image>"},
        {"value": "left <image> right <image>QA_GT_caption_based_noisy"},
    ]
    converter.preprocess_multimodal([turns], args)
    wrapped = "<im_start><image><im_end>"
    assert turns == [
        {"value": f"<Image>{wrapped}</Image>\ndescribe"},
        {"value": f"left {wrapped} right {wrapped}"},
    ]


class PixelProcessor:
    image_mean = (1.0, 0.0, 0.0)
    crop_size = {"height": 2, "width": 4}

    def preprocess(self, images, return_tensors):
        assert return_tensors == "pt"
        if isinstance(images, Image.Image):
            images = [images]
        self.pixels = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2)
        return {"pixel_values": self.pixels}


@pytest.fixture
def data_args(converter, tmp_path):
    args = converter.DataArguments(
        data_path=str(tmp_path / "input.json"),
        image_folder=str(tmp_path),
        video_folder=str(tmp_path),
        is_multimodal=True,
    )
    args.mm_use_im_start_end = False
    args.image_processor = PixelProcessor()
    return args


def test_mixed_batch_preserves_media_order_and_center_pads_each_image(
    converter, data_args, tmp_path
):
    Image.new("RGB", (4, 2), "blue").save(tmp_path / "wide.png")
    Image.new("RGB", (2, 4), "green").save(tmp_path / "tall.png")
    rows = [_row("pair", image=["wide.png", "tall.png"]), _row("text")]
    rows[0]["conversations"][0]["value"] = "<image> describe <image>"
    (tmp_path / "input.json").write_text(json.dumps(rows))
    module = converter.make_supervised_data_module(ChatTokenizer(), data_args)
    dataset = module["train_dataset"]
    batch = module["data_collator"]([dataset[0], dataset[1]])
    assert dataset.list_data_dict == rows
    assert batch["modalities"] == ["image", "image", "text"]
    assert batch["image_sizes"] == [(4, 2), (2, 4), (4, 2)]
    wide, tall, text = batch["images"]
    assert wide.shape == tall.shape == (3, 4, 4)
    assert wide[2, :, 1].tolist() == [0, 255, 255, 0]
    assert tall[0, 1].tolist() == [255, 0, 0, 255]
    assert text.shape == (1, 3, 2, 4) and not text.any()
    assert batch["input_ids"].eq(-200).sum(dim=1).tolist() == [2, 0]


@pytest.mark.parametrize("side", ["left", "right"])
def test_collator_truncates_then_aligns_padding_and_attention(converter, side):
    tokenizer = SimpleNamespace(padding_side=side, model_max_length=3, pad_token_id=None)
    batch = converter.DataCollatorForSupervisedDataset(tokenizer)(
        [
            {
                "input_ids": torch.tensor(tokens),
                "labels": torch.tensor(tokens, dtype=torch.int32),
                "prompt": prompt,
            }
            for tokens, prompt in [([1, 2], "short"), ([4, 5, 6, 7], "long")]
        ]
    )
    short = [0, 1, 2] if side == "left" else [1, 2, 0]
    assert batch["input_ids"].tolist() == [short, [4, 5, 6]]
    assert batch["attention_mask"].tolist() == [[bool(i) for i in short], [True] * 3]
    assert batch["labels"].dtype == torch.long
    assert batch["labels"].tolist() == [[i or -100 for i in short], [4, 5, 6]]
    assert batch["prompts"] == ["short", "long"]


def _stream(converter, monkeypatch, args, rows):
    # WebDataset yields the fields of a tar sample as raw bytes.
    records = []
    for row in rows:
        records.append(
            {
                key: (json.dumps(value) if key == "conversations" else value).encode()
                for key, value in row.items()
            }
        )
    converter.wds.WebDataset.return_value.shuffle.return_value = records
    monkeypatch.setitem(sys.modules, "webdataset", converter.wds)
    return converter.SupervisedWebDataset("samples.tar", ChatTokenizer(), args)


@pytest.mark.parametrize("streaming", [False, True])
def test_video_sampling_retains_frame_order_and_endpoints(
    converter, data_args, tmp_path, monkeypatch, streaming
):
    folder = tmp_path / "shareVideoGPTV"
    folder.mkdir()
    for frame in reversed(range(11)):
        Image.new("L", (4, 2), frame).save(folder / f"{frame:02}.png")
    rows = [_row("clip", video=folder.name)]
    if streaming:
        data_args.force_sample = True
        data_args.frames_upbound = 3
        data_args.add_time_instruction = True
        dataset = _stream(converter, monkeypatch, data_args, rows)
        dataset.tokenizer.tokens.update({"5.50": 51, "0.00s,2.50s,5.00s.Please": 52})
        (sample,) = dataset
        assert 51 in sample["input_ids"] and 52 in sample["input_ids"]
        # Inspect which frames are passed to the vision processor.
        frames = data_args.image_processor.pixels
        expected = [0, 5, 10]
    else:
        (tmp_path / "input.json").write_text(json.dumps(rows))
        dataset = converter.LazySupervisedDataset(data_args.data_path, ChatTokenizer(), data_args)
        sample = dataset[0]
        frames, size, kind = sample["image"][0]
        assert (size, kind) == ((4, 2), "video")
        expected = [0, 1, 2, 3, 4, 5, 6, 7, 8, 10]
    assert sample["id"] == "clip"
    assert frames.shape == (len(expected), 3, 2, 4)
    assert frames[:, 0, 0, 0].tolist() == expected


def test_stream_preserves_utf8_ids_and_image_size_before_padding(
    converter, data_args, tmp_path, monkeypatch
):
    Image.new("L", (2, 4), 128).save(tmp_path / "样本.png")
    data_args.image_aspect_ratio = "pad"
    dataset = _stream(
        converter, monkeypatch, data_args, [_row("图", image="样本.png"), _row("text")]
    )
    picture, text = dataset
    assert picture["id"] == "图"
    pixels, size, kind = dataset.process_image("样本.png")
    assert (size, kind) == ((2, 4), "image")
    assert pixels[0, 1].tolist() == [255, 128, 128, 255]
    placeholder, size, kind = text["image"][0]
    assert not placeholder.any() and (size, kind) == ((4, 2), "text")


def test_missing_image_retries_before_falling_back_to_next_row(
    converter, data_args, tmp_path, monkeypatch
):
    clock = Mock()
    monkeypatch.setattr(converter, "time", clock)
    rows = [_row("bad", image="missing.png"), _row("valid")]
    (tmp_path / "input.json").write_text(json.dumps(rows))
    dataset = converter.LazySupervisedDataset(data_args.data_path, ChatTokenizer(), data_args)
    assert dataset[0]["id"] == "valid"
    assert clock.sleep.call_count == 3
    assert dataset.list_data_dict == rows


def test_legacy_chat_masks_header_and_human_text_on_every_turn(converter):
    class WordTokenizer:
        model_max_length = 32
        pad_token_id = 0
        words = ["System", "###", "User:", "Assistant:", "describe", "blue", "again", "green"]

        def __call__(self, text, **kwargs):
            ids = [self.words.index(word) + 1 for word in text.split()]
            return SimpleNamespace(input_ids=torch.tensor([ids]))

    converter.conversation_lib.default_conversation = SimpleNamespace(
        version="legacy", sep_style="chat", system="System", roles=("User", "Assistant")
    )
    turns = _row("first")["conversations"] + [
        {"from": "human", "value": "again"},
        {"from": "gpt", "value": "green"},
    ]
    result = converter.preprocess([turns], WordTokenizer())
    assert result["input_ids"][0].tolist() == [1, 2, 3, 5, 2, 4, 6, 2, 3, 7, 2, 4, 8, 2]
    assert result["labels"][0].tolist() == [-100, 2, 3, -100, 2, 4, 6, 2, 3, -100, 2, 4, 8, 2]


def test_manifest_rejects_unsupported_input_before_reading_it(converter, tmp_path):
    manifest = tmp_path / "sources.yaml"
    manifest.write_text(yaml.safe_dump({"datasets": [{"json_path": "data.csv"}]}))
    with pytest.raises(ValueError, match=r"Unsupported file type: data\.csv"):
        converter.LazySupervisedDataset(str(manifest), ChatTokenizer(), converter.DataArguments())


@pytest.mark.parametrize(
    "style,method", [("LLAMA_2", "llama_2"), ("GEMMA", "gemma"), ("TWO", "v1"), ("MPT", "mpt")]
)
@pytest.mark.parametrize("image", [False, True])
def test_conversation_masks_and_rejects_misaligned_token_counts(converter, style, method, image):
    # One ID per character, including BOS. Gemma's turn terminator spans two IDs.
    class Conversation:
        roles = ("user", "bot")
        sep_style = style
        sep = "|\n" if style == "GEMMA" else "|"
        sep2 = "~"

        def append_message(self, role, text):
            self.messages.append((role, text))

        def get_prompt(self):
            (_, question), (_, answer) = self.messages
            if style == "LLAMA_2":
                return f"[INST] {question} [/INST] {answer}~"
            if style == "TWO":
                return f"user: {question}|bot: {answer}~"
            prefix = "system|" if style == "MPT" else ""
            return f"{prefix}user{question}{self.sep}bot{answer}{self.sep}"

    class Tokenizer:
        model_max_length = 256
        pad_token_id = 0
        extra = False

        def __call__(self, text, **kwargs):
            if isinstance(text, list):
                return SimpleNamespace(
                    input_ids=torch.tensor([self(row).input_ids for row in text])
                )
            ids = [1, *map(ord, text)]
            if self.extra and text.endswith(("~", "|", "|\n")):
                ids.append(2)
            return SimpleNamespace(input_ids=ids)

    def tokenize_image(text, tokenizer, return_tensors=None):
        ids = tokenizer(text).input_ids
        return torch.tensor(ids) if return_tensors else ids

    converter.conversation_lib.default_conversation = SimpleNamespace(copy=Conversation)
    setattr(converter.conversation_lib.SeparatorStyle, style, style)
    converter.tokenizer_image_token = tokenize_image
    encode = getattr(converter, "preprocess_" + method)
    tok = Tokenizer()
    rows = [
        [
            {"from": "gpt", "value": "omit"},
            {"from": "human", "value": "Q"},
            {"from": "gpt", "value": "A"},
        ]
    ]
    sample = encode(rows, tok, has_image=image)
    ids, labels = sample["input_ids"][0], sample["labels"][0]
    assert labels[0].item() == -100
    assert labels[ids == ord("Q")].tolist() == [-100]
    assert labels[ids == ord("A")].tolist() == [ord("A")]
    tok.extra = True
    assert encode(rows, tok, has_image=image)["labels"].eq(-100).all()
    with pytest.raises(AssertionError):
        encode([[rows[0][1]] * 2], tok, has_image=image)


@pytest.mark.parametrize(
    "rank,checkpoint,include_embeddings", [(0, True, False), (-1, False, True), (1, True, True)]
)
def test_adapter_checkpoint_selects_weights_and_limits_writes_to_primary_rank(
    converter, tmp_path, monkeypatch, rank, checkpoint, include_embeddings
):
    trainer = Mock()
    trainer.args = SimpleNamespace(
        mm_tunable_parts="mm_vision_resampler", local_rank=rank, use_im_start_end=include_embeddings
    )
    weights = {
        key: torch.tensor([i])
        for i, key in enumerate(["mm_projector", "vision_resampler", "embed_tokens", "lm_head"])
    }
    trainer.model.named_parameters.return_value = weights.items()
    monkeypatch.setattr(torch.cuda, "synchronize", Mock())
    converter.maybe_zero_3 = lambda value, **kwargs: value.clone()
    dest = tmp_path / "checkpoint-12" if checkpoint else tmp_path
    converter.safe_save_model_for_hf_trainer(trainer, str(dest))
    trainer.accelerator.wait_for_everyone.assert_called_once()
    trainer.model.config.save_pretrained.assert_called_once_with(str(dest))
    if rank > 0:
        assert not list(tmp_path.rglob("*.bin"))
        return
    path = (
        tmp_path / "mm_projector/checkpoint-12.bin" if checkpoint else tmp_path / "mm_projector.bin"
    )
    saved = torch.load(path, map_location="cpu", weights_only=True)
    expected = {"mm_projector", "vision_resampler"}
    if include_embeddings:
        expected.add("embed_tokens")
    assert set(saved) == expected
    for key in expected:
        torch.testing.assert_close(saved[key], weights[key])
