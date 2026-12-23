# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Pretrain and SFT DeepSeek-V4."""

######## FlagScale Begin ########
import os

import torch._dynamo

# torch does not read this from the environment. The packed CSA helpers are compiled
# with fullgraph=True and specialize per layer kind, which exceeds the default of 8.
if "TORCHDYNAMO_CACHE_SIZE_LIMIT" in os.environ:
    torch._dynamo.config.recompile_limit = int(os.environ["TORCHDYNAMO_CACHE_SIZE_LIMIT"])
######## FlagScale End ########

from model_specific_batch import get_batch_for_model_with_all_stage_tokens
from train_gpt import main

from megatron.core.context_parallel.utils import get_packed_seq_padding_mask
from megatron.core.parallel_state import get_context_parallel_group

from flagscale.models.megatron.deepseek_v4.deepseek_builder import deepseek_builder


def get_batch(data_iterator, vp_stage=None, dualpipev_stage=None):
    cp_batch = get_batch_for_model_with_all_stage_tokens(data_iterator, vp_stage, dualpipev_stage)
    batch = cp_batch.get_batch()
    packed_seq_params = cp_batch.get_packed_seq_params()
    tokens, loss_mask = batch["tokens"], batch["loss_mask"]
    padding_mask = None
    if packed_seq_params is not None and packed_seq_params.cu_seqlens_q_padded is not None:
        cp_group = get_context_parallel_group()
        if cp_group.size() == 1:
            # Core uses physical offsets for CP=1. CSA also needs logical lengths.
            logical_offsets = batch["cu_seqlens"].squeeze(0)
            packed_seq_params.cu_seqlens_q = packed_seq_params.cu_seqlens_kv = logical_offsets
        local_rows = tokens.size(1)
        padding_mask = get_packed_seq_padding_mask(
            packed_seq_params, cp_group.rank() * local_rows, local_rows
        ).unsqueeze(0)
        if loss_mask is not None:
            loss_mask = loss_mask.masked_fill(padding_mask, 0)
    loss_scale = batch.get("loss_scale")  ######### FlagScale Modify #########
    return (
        tokens,
        batch["labels"],
        loss_mask,
        batch["attention_mask"],
        batch["position_ids"],
        packed_seq_params,
        padding_mask,
        *((loss_scale,) if loss_scale is not None else ()),  ######### FlagScale Modify #########
    )


if __name__ == "__main__":
    main(deepseek_builder, get_batch_func=get_batch, build_dataset_on_all_pipeline_stages=True)
