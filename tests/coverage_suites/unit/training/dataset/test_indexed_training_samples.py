# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Real binary shards and deterministic sample boundaries for SFT and infilling."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch


def shard(prefix, rows):
    from megatron.core.datasets.indexed_dataset import IndexedDataset, IndexedDatasetBuilder

    builder = IndexedDatasetBuilder(str(prefix) + ".bin", dtype=np.int32)
    for row in rows:
        builder.add_item(torch.tensor(row, dtype=torch.int32))
        builder.end_document()
    builder.finalize(str(prefix) + ".idx")
    return IndexedDataset(str(prefix), multimodal=False, mmap=True)


def test_concatenation_honors_shard_boundaries(tmp_path):
    from megatron.training.datasets.concated_indexed_dataset import ConcatedIndexedDataset

    left = shard(tmp_path / "left", [[10, 11], [20, 21, 22]])
    right = shard(tmp_path / "right", [[30, 31, 32, 33]])
    joined = ConcatedIndexedDataset([left, right])
    assert len(joined) == 3
    assert joined.sequence_lengths.tolist() == [2, 3, 4]
    assert joined.document_indices.tolist() == [0, 1, 2, 3]
    assert joined[1].tolist() == [20, 21, 22]
    assert joined.get(np.int64(2), offset=1, length=2).tolist() == [31, 32]


@pytest.mark.parametrize("separate", [True, False])
def test_sft_target_and_shifted_mask_across_documents(tmp_path, separate):
    from megatron.training.datasets.sft_dataset_fs import SFTDataset

    path = tmp_path / "tiny_text_document"
    # Pin the shuffle order explicitly so the first sample crosses a document boundary.
    ds = SFTDataset.__new__(SFTDataset)
    ds.dataset = shard(path, [[10, 11, 12, 13, 14], [15, 16, 17, 18]])
    ds.dataset_path = str(path)
    ds.config = SimpleNamespace(
        tokenizer=SimpleNamespace(eod=99),
        mmap_bin_files=True,
        add_extra_token_to_sequence=True,
        sequence_length=4,
        reset_position_ids=False,
        reset_attention_mask=False,
        eod_mask_loss=False,
        create_attention_mask=True,
    )
    ds.sample_index = np.array([[0, 0], [0, 4], [1, 3]])
    ds.shuffle_index = np.array([1, 0])
    ds.document_index = np.array([0, 1])
    ds.masks_and_position_ids_are_cacheable = True
    ds.masks_and_position_ids_are_cached = False
    ds._pad_token_id = -1
    ds.apply_sft_dataset_separated_loss_mask_if_existed = separate
    ds.loss_mask_dataset = None
    ds._build_loss_mask_dataset()
    assert ds.loss_mask_dataset is None
    shard(tmp_path / "tiny_loss_mask_document", [[0, 0, 1, 1, 0], [1, 0, 1, 1]])
    ds._build_loss_mask_dataset()
    for i, start, expected in [(0, 14, [1, 0, 1, 1]), (1, 10, [0, 1, 1, 0])]:
        if separate:
            aux, documents = ds._query_document_sample_shuffle_indices_aux_dataset(
                ds.loss_mask_dataset, i
            )
            assert aux[1:].tolist() == expected
            assert documents.tolist() == ([0, 1] if i == 0 else [0])
        else:
            assert ds.loss_mask_dataset is None
    # Upstream Megatron may return packed document lengths as a third value.
    try:
        ds[0]
    except ValueError as error:
        if (
            str(error) != "too many values to unpack (expected 2)"
            or len(ds._query_document_sample_shuffle_indices(0)) != 3
        ):
            raise
        pytest.xfail("SFTDataset expects two fields, installed GPTDataset returns three")
    for i, start, expected in [(0, 14, [1, 0, 1, 1]), (1, 10, [0, 1, 1, 0])]:
        item = ds[i]
        assert item["tokens"].tolist() == list(range(start, start + 4))
        assert item["labels"].tolist() == list(range(start + 1, start + 5))
        assert item["position_ids"].tolist() == list(range(4))
        assert item["loss_mask"].tolist() == (expected if separate else [1] * 4)
        assert item["attention_mask"].squeeze().equal(torch.ones(4, 4, dtype=torch.bool).triu(1))
    if not separate:
        assert not ds[None]["loss_mask"].any()


class ByteCodec:
    def ids_to_text(self, ids, remove_special_tokens):
        return bytes(map(int, ids)).decode("ascii")

    def text_to_ids(self, text):
        return list(text.encode("ascii"))


@pytest.mark.parametrize("spm", [0.0, 1.0])
def test_infilling_preserves_payload_per_fragment_and_total_length(tmp_path, spm):
    from megatron.training.datasets.fim_dataset import GPTFIMDataset

    ds = GPTFIMDataset.__new__(GPTFIMDataset)
    ds.config = SimpleNamespace(tokenizer=SimpleNamespace(_tokenizer=ByteCodec()))
    ds.fim_rate = ds.fragment_fim_rate = 1.0
    ds.fim_spm_rate = spm
    ds.no_fim_prefix = "keep"
    ds.fim_split_sample = ord("|")
    ds.prefix_tok_id, ds.suffix_tok_id, ds.middle_tok_id, ds.pad_tok_id, ds.eod_tok_id = range(
        256, 261
    )
    ds.np_rng = np.random.RandomState(41)
    text = np.array(list(b"abcdef|keep-data"))
    parts = ds._fim_split_and_permute_sequence(text)
    cut = np.flatnonzero(parts == ord("|")).item()
    assert parts[cut + 1 :].tolist() == list(b"keep-data")
    assert parts[:cut][parts[:cut] >= 256].tolist() == [256, 257, 258]
    assert sorted(parts[:cut][parts[:cut] < 256]) == sorted(b"abcdef")
    if spm:
        assert parts[:2].tolist() == [256, 257]
    ds.dataset = shard(tmp_path / "code", [[97, 98, 99, 260], [100, 101, 102, 103]])
    ds.shuffle_index = np.array([0])
    ds.sample_index = np.array([[0, 0], [1, 3]])
    ds.document_index = np.array([0, 1])
    for rate in (0.0, 1.0):
        ds.fim_rate = rate
        sample, docs = ds._query_document_sample_shuffle_indices(0)
        assert docs.tolist() == [0, 1] and len(sample) == 8
        if rate:
            assert sample[0] == 256 and sample[6:].tolist() == [260, 256]
        else:
            assert sample.tolist() == [97, 98, 99, 260, 100, 101, 102, 103]
