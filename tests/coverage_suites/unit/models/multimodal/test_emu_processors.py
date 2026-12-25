# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Emu visual-token prompts, batching, decoding and constraints on CPU."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from PIL import Image


@pytest.fixture(scope="module")
def emu():
    # The package initializer also loads the optional Emu3.5 checkout and vLLM.
    package = importlib.util.find_spec("flagscale.inference.emu_utils")
    path = Path(package.origin).with_name("processing_emu3.py")
    spec = importlib.util.spec_from_file_location("processing_emu3", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def processor(emu, monkeypatch):
    # Permit tiny local codecs at the Transformers processor type-check boundary.
    def bind(instance, image_processor, tokenizer, chat_template):
        instance.image_processor = image_processor
        instance.tokenizer = tokenizer
        instance.chat_template = chat_template

    monkeypatch.setattr(emu.ProcessorMixin, "__init__", bind)
    tokenizer = Mock(
        bos_token="<b>",
        boi_token="<i>",
        img_token="<pixels>",
        eol_token="<row>",
        eof_token="<end>",
        eoi_token="</i>",
        eos_token="</b>",
        pad_token="<pad>",
        model_input_names=["input_ids", "attention_mask"],
    )
    tokenizer.encode.return_value = [1, 2, 3, 4, 5, 6, 7, 10]
    tokenizer.side_effect = lambda prompts, **kwargs: {"input_ids": [[len(p)] for p in prompts]}
    vision = Mock(
        config=SimpleNamespace(ch_mult=[1, 2], codebook_size=4),
        spatial_scale_factor=2,
        device="cpu",
        dtype=torch.float32,
    )
    vision.encode.side_effect = lambda pixels: pixels[:, 0, ::2, ::2].long()
    vision.decode.side_effect = lambda ids: ids
    images = Mock(model_input_names=["pixel_values", "attention_mask"])

    def preprocess(batch, return_tensors):
        if isinstance(batch, Image.Image):
            batch = [batch]
        values = torch.from_numpy(np.stack(batch)).unsqueeze(1)
        return {"pixel_values": values}

    images.side_effect = preprocess
    images.postprocess.side_effect = lambda image: {"pixel_values": image}
    return emu.Emu3Processor(
        images, vision, tokenizer, chat_template="{image_prompt} {text_prompt}"
    )


def test_generation_maps_each_ratio_to_a_token_grid(processor):
    batch = processor(["wide", "tall"], ratio=["2:1", "1:2"], image_area=128, return_tensors="pt")
    assert batch["image_size"].tolist() == [[4, 8], [8, 4]]
    assert processor.tokenizer.call_args.args[0] == [
        "<b>wide<i>4*8<pixels>",
        "<b>tall<i>8*4<pixels>",
    ]
    processor.vision_tokenizer.encode.assert_not_called()
    assert processor.model_input_names == ["input_ids", "attention_mask", "pixel_values"]


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"mode": "U"}, "exactly one"),
        ({"mode": "U", "image": [1]}, "Invalid input image"),
        ({"mode": "U", "image": 42}, "Invalid input image"),
        ({"mode": "G", "image": Image.new("L", (1, 1))}, "only .text."),
        ({"ratio": ["2:1", "1:1"]}, "ratio number"),
    ],
)
def test_invalid_inputs_fail_before_encoding(processor, kwargs, error):
    with pytest.raises(ValueError, match=error):
        processor("question", **kwargs)
    processor.vision_tokenizer.encode.assert_not_called()


def test_padding_different_sizes_matches_independent_encoding(processor):
    images = [Image.new("L", (5, 2), 1), Image.new("L", (2, 5), 3)]
    separate = processor.tokenize_image(images)
    assert processor.vision_tokenizer.encode.call_count == 2
    processor.vision_tokenizer.encode.reset_mock()
    padded = processor.tokenize_image(images, padding_image=True)
    processor.vision_tokenizer.encode.assert_called_once()
    pixels = processor.vision_tokenizer.encode.call_args.args[0]
    assert pixels.shape == (2, 1, 5, 5)
    assert not pixels[0, :, 2:].any() and not pixels[1, :, :, 2:].any()
    assert [item.shape for item in padded] == [(1, 3), (3, 1)]
    torch.testing.assert_close(separate, padded)


def test_understanding_prompt_round_trip_preserves_visual_rows_and_surrounding_text(processor):
    image = Image.fromarray(np.arange(16, dtype=np.uint8).reshape(4, 4) // 4)
    result = processor("describe", image=image, mode="U")
    assert result["image_size"] == [[2, 2]]
    visual = (
        "<i>2*2<pixels><|visual token 000000|><|visual token 000000|><row>"
        "<|visual token 000002|><|visual token 000002|><row><end></i>"
    )
    assert processor.tokenizer.call_args.args[0] == [f"<b>{visual} describe"]
    processor.tokenizer.decode.return_value = "first" + visual + "last"
    before, reconstructed, after = processor.decode([1])
    assert (before, after) == ("first", "last")
    assert reconstructed.tolist() == [[0, 0], [2, 2]]
    processor.tokenizer.batch_decode.return_value = ["plain", visual]
    plain, pixels = processor.batch_decode([[1], [2]])
    assert plain == "plain" and torch.equal(pixels, reconstructed)


def test_prefix_constraints_track_independent_prompts_and_reuse_masks(emu, processor):
    allowed = processor.build_prefix_constrained_fn(torch.tensor([1, 2]), torch.tensor([5, 6]))
    mask = emu.CachedPrefixConstrainedLogitsProcessor(allowed, num_beams=1)
    scores = torch.arange(12, dtype=torch.float32)
    # A row delimiter, five visual tokens, the closing delimiter, then frame/image/text end.
    expected = [[4], *[[7, 8, 9, 10]] * 5, [4], [5], [2], [3], [6]]
    for offset, valid in enumerate(expected):
        masked = mask([1] * (3 + offset), scores)
        assert torch.isfinite(masked).nonzero().flatten().tolist() == valid
        torch.testing.assert_close(masked[valid], scores[valid])
        if offset == 3:
            assert allowed(1, [1] * 8) == (4,)
    assert allowed(1, [1] * 9) == [7, 8, 9, 10]
    assert allowed(1, [1] * 15) == (4,)


class TinyCodebook(torch.nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.bias = torch.nn.Parameter(torch.zeros(channels))

    def encode(self, pixels):
        assert pixels.shape == (1, 3, 16, 32)
        assert pixels.dtype == self.bias.dtype
        return None, None, [pixels[0, 0, ::16, ::16].long()]


@pytest.fixture
def emu35(monkeypatch, tmp_path):
    package = importlib.util.find_spec("flagscale.inference.emu_utils")
    path = Path(package.origin).with_name("processing_emu3p5.py")
    spec = importlib.util.spec_from_file_location("processing_emu3p5", path)
    module = importlib.util.module_from_spec(spec)
    imports = {
        "vllm.outputs": SimpleNamespace(RequestOutput=object),
        "src.utils.generation_utils": SimpleNamespace(multimodal_decode=Mock()),
        "src.utils.input_utils": SimpleNamespace(
            smart_resize=lambda image, area: image,
            format_image_string=lambda tokenizer, ids: str(ids.tolist()),
        ),
        "src.vision_tokenizer.ibq": SimpleNamespace(IBQ=TinyCodebook),
    }
    with monkeypatch.context() as isolated:
        for name, dependency in imports.items():
            isolated.setitem(sys.modules, name, dependency)
        spec.loader.exec_module(module)
    module.AutoTokenizer = Mock()
    tokenizer = module.AutoTokenizer.from_pretrained.return_value
    vocabulary = [*module.special_tokens.values(), *module.resolution_str]
    tokenizer.encode.side_effect = lambda text, **kwargs: (
        [vocabulary.index(text)] if text in vocabulary else [999]
    )
    monkeypatch.setattr(torch.cuda, "empty_cache", Mock())
    (tmp_path / "config.yaml").write_text("channels: 3")
    torch.save({"bias": torch.ones(3)}, tmp_path / "model.ckpt")
    return module


@pytest.mark.parametrize(
    "task, ratio, shape, stop",
    [
        ("t2i", "16:9", (85, 47), "EOI"),
        ("t2i", "auto", (None, None), "EOI"),
        ("story", "default", (None, None), "EOS"),
    ],
)
def test_emu35_resolution_and_stop_tokens_follow_task(emu35, tmp_path, task, ratio, shape, stop):
    processor = emu35.Emu3p5Processor(task, tmp_path, tmp_path, ratio=ratio, device="cpu")
    assert (processor.image_width, processor.image_height) == shape
    assert processor.stop_token_id == processor.special_token_ids[stop]
    assert set(processor.resolution_map.values()) == set("0123456789*")
    assert not processor.img_tokenizer.training
    assert not processor.img_tokenizer.bias.requires_grad
    assert processor.img_tokenizer.bias.tolist() == [1, 1, 1]
    condition, baseline = processor.process_inputs("test")
    assert condition == [processor.special_token_ids["BOS"], 999]
    assert baseline == [999]


def test_emu35_shares_normalized_reference_images_but_only_decodes_conditional_output(
    emu35, tmp_path
):
    processor = emu35.Emu3p5Processor("x2i", tmp_path, tmp_path, device="cpu")
    images = [tmp_path / "black.png", tmp_path / "white.png"]
    for path, value in zip(images, (0, 255)):
        Image.new("L", (32, 16), value).save(path)
    processor.process_inputs({"reference_image": images, "prompt": "compare"})
    conditional, baseline = [c.args[0] for c in processor.text_tokenizer.encode.call_args_list[-2:]]
    assert "[[-1, -1]][[1, 1]]" in conditional and "[[-1, -1]][[1, 1]]" in baseline
    assert "compare" in conditional and "compare" not in baseline
    request = SimpleNamespace(outputs=[SimpleNamespace(token_ids=[7, 8])])
    processor.text_tokenizer.decode.return_value = "result"
    emu35.multimodal_decode.return_value = [("text", "answer")]
    assert processor.process_results([request, None]) == [("text", "answer")]
    assert processor.text_tokenizer.decode.call_args.args[0].tolist() == [7, 8]
    emu35.multimodal_decode.assert_called_once_with(
        "result", processor.text_tokenizer, processor.img_tokenizer
    )
