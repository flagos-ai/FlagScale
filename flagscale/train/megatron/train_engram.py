# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Pretrain and SFT Engram."""

from model_specific_batch import get_batch_for_model_with_all_stage_tokens
from train_gpt import main

from flagscale.models.megatron.engram.engram_builder import engram_builder


def get_batch(data_iterator, vp_stage=None, dualpipev_stage=None):
    cp_batch = get_batch_for_model_with_all_stage_tokens(data_iterator, vp_stage, dualpipev_stage)
    batch = cp_batch.get_batch()
    loss_scale = batch.get("loss_scale")  ######### FlagScale Modify #########
    return (
        batch["tokens"],
        batch["labels"],
        batch["loss_mask"],
        batch["attention_mask"],
        batch["position_ids"],
        cp_batch.get_packed_seq_params(),
        None,
        *((loss_scale,) if loss_scale is not None else ()),  ######### FlagScale Modify #########
    )


if __name__ == "__main__":
    main(engram_builder, get_batch_func=get_batch, build_dataset_on_all_pipeline_stages=True)
