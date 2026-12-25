# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
import os
from types import SimpleNamespace

import pytest
import torch

from tests.coverage_suites.helpers.training import plan


@pytest.mark.skipif(
    os.getenv("FLAGSCALE_TEST_PLATFORM") != "ppu" or os.getenv("WORLD_SIZE") != "2",
    reason="Two PPU workers required",
)
def test_two_rank_mesh_and_saved_data_cursor(tmp_path, monkeypatch):
    from megatron.training import checkpointing
    from tests.unit_tests.test_utilities import Utils

    from flagscale.train.utils.train_utils import StatefulDistributedSampler

    for key in ("NVTE_FLASH_ATTN", "NVTE_FUSED_ATTN", "NVTE_UNFUSED_ATTN"):
        monkeypatch.delenv(key, raising=False)
    Utils.initialize_model_parallel()
    try:
        rank = torch.distributed.get_rank()
        # Both same-device ranks use a distinct logical stage label.
        config = plan(
            hetero_process_meshes=[1, 1, 1, 1, 1] * 2,
            hetero_device_types=["first", "last"],
            hetero_current_device_type=["last", "first"][rank],
            pipeline_model_parallel_size=2,
            expert_tensor_parallel_size_per_process_mesh=[1, 1],
            micro_batch_size=2,
            standalone_embedding_stage=False,
            enable_hetero=True,
            num_layers_per_virtual_pipeline_stage=None,
            hetero_pipeline_layer_split=[6, 10],
            sequence_parallel=True,
            experimental_attention_variant=None,
        )
        config.pre_validate_args()
        assert config.rank_mapper.to_logical_ranks([rank]) == [1 - rank]
        assert (
            config.pipeline_model_parallel_size == 1
            and config.all_pipeline_model_parallel_size == 2
        )
        assert config.micro_batch_size == 2 and not config.sequence_parallel

        sampler = StatefulDistributedSampler(range(20), shuffle=True, seed=21)
        sampler.set_epoch(3)
        it = iter(sampler)
        prefix = [next(it) for _ in range(4)]
        loader = SimpleNamespace(iterable=SimpleNamespace(save_state=sampler.state_dict))
        checkpointing.maybe_save_dataloader_state(loader, 7, str(tmp_path))
        (path,) = tmp_path.rglob(f"train_dataloader_dprank{rank:03d}.pt")
        state = torch.load(path, weights_only=True)["dataloader_state_dict"]
        assert state == {"epoch": 3, "yielded": 4}
        restored = StatefulDistributedSampler(range(20), shuffle=True, seed=21)
        restored.load_state_dict(state)
        remaining = list(restored)
        assert remaining == list(it)
        assert list(restored) == prefix + remaining
        grads = {"weight": torch.arange(4.0)}
        checkpointing.save_grads(str(tmp_path), grads, 7, "gradients")
        files = list(tmp_path.rglob("*.pth"))
        assert len(files) == int(rank == 0)
        if rank == 0:
            torch.testing.assert_close(torch.load(files[0], weights_only=True), grads)
    finally:
        Utils.destroy_model_parallel()
