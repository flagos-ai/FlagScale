# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
import json

import pytest

from megatron.training.datasets.sft_dataset import SFTDataset, SFTLowLevelDataset
from tests.coverage_suites.helpers.chat import turn


def test_native_jsonl_reads_all_messages_in_order(tmp_path):
    import fsspec
    from datasets.filesystems import is_remote_filesystem

    if is_remote_filesystem(fsspec.filesystem("file")):
        pytest.skip("datasets misclassifies fsspec's local cache as remote")
    path = tmp_path / "train.jsonl"
    rows = [turn("blue"), turn("red green") + turn("blue")]
    path.write_text("".join(json.dumps({"messages": row}) + "\n" for row in rows))
    data = SFTLowLevelDataset(str(path))
    assert SFTDataset.numel_low_level_dataset(data) == 2
    assert [data[0], data[1]] == rows
