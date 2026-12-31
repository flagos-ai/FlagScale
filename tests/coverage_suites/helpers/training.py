# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace


def plan(**changes):
    from megatron.training.arguments_fs import FSTrainArguments

    args = SimpleNamespace(
        hetero_process_meshes=None,
        recompute_granularity_per_stage_micro_batch=None,
        recompute_method_per_stage_micro_batch=None,
        recompute_num_layers_per_stage_micro_batch=None,
        use_dualpipev=False,
        peft_type=None,
        use_engram=False,
        transformer_impl="transformer_engine",
        num_experts=None,
        ckpt_format="torch",
        recompute_method=None,
        recompute_granularity=None,
        recompute_num_layers=None,
        pipeline_model_parallel_size=4,
        num_layers=16,
        decoder_first_pipeline_num_layers=2,
        decoder_last_pipeline_num_layers=6,
        moe_shared_expert_overlap=False,
        moe_shared_expert_intermediate_size=None,
        moe_fb_overlap=True,
        overlap_grad_reduce=False,
        overlap_param_gather=False,
        untie_embeddings_and_output_weights=True,
        mtp_num_layers=None,
        rank=0,
        engram_embedding_parallel_method="alltoall",
        engram_embedding_parallel_size=2,
        engram_offload_embedding_optimizer_states=False,
        use_megatron_fsdp=False,
        init_model_with_meta_device=False,
        use_distributed_optimizer=True,
    )
    vars(args).update(changes)
    return FSTrainArguments(args)
