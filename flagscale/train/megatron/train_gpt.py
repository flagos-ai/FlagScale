# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Pretrain and SFT GPT."""

# Capture the true program start time BEFORE any heavy imports.
import time

_PROGRAM_START_TIME = time.time()

import json

# Suppress warnings on all ranks but rank 0.
import os
import warnings

rank = int(os.environ.get("RANK", 0))

if rank != 0:
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)

from contextlib import nullcontext
from functools import partial
from typing import Any

import torch

######### FlagScale Begin #########
# Use FlagScale's tokenizer shim which handles FlagScale-specific tokenizer
# types (QwenTokenizerFS, etc.) and delegates standard types to upstream.
from gpt_builders import gpt_builder
from model_provider import model_provider
from model_specific_batch import (
    broadcast_loss_scale_on_tp_rank,
    slice_loss_scale_on_cp_rank,
)

from megatron.core import mpu
from megatron.core.datasets.blended_megatron_dataset_builder import BlendedMegatronDatasetBuilder
from megatron.core.datasets.gpt_dataset import GPTDataset, GPTDatasetConfig, MockGPTDataset
from megatron.core.enums import ModelType
from megatron.core.models.gpt import GPTModel
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.parallel_state import (
    get_context_parallel_group,
    get_hybrid_data_context_parallel_groups,
)
from megatron.core.rerun_state_machine import get_rerun_state_machine
from megatron.core.transformer.multi_token_prediction import (
    get_mtp_ranks,
    mtp_on_this_rank as mtp_on_this_rank_func,
)
from megatron.core.utils import (
    StragglerDetector,
    flatten_batch_for_packed_sequences,
    get_attr_wrapped_model,
    get_batch_on_this_cp_rank,
    get_batch_on_this_tp_rank,
)
from megatron.plugin.hetero.parallel_context import get_parallel_context
from megatron.plugin.platform import get_platform
from megatron.training import (
    get_args,
    get_timers,
    inprocess_restart,
    pretrain,
    print_rank_0,
    set_startup_timestamps,
)
from megatron.training.argument_utils import pretrain_cfg_container_from_args
from megatron.training.arguments import core_transformer_config_from_args, parse_and_validate_args
from megatron.training.datasets.fim_dataset import GPTFIMDataset, GPTFIMDatasetConfig
from megatron.training.datasets.sft_dataset import SFTDataset
from megatron.training.extra_valid import extra_valid_datasets_provider
from megatron.training.tokenizer import build_tokenizer
from megatron.training.training import update_seqlen_stats_from_cu_seqlens
from megatron.training.utils import get_blend_and_blend_per_split, is_first_or_last_pipeline_stage

######### FlagScale End #########

cur_platform = get_platform()

try:
    from megatron.post_training.arguments import add_modelopt_args
    from megatron.post_training.loss_func import loss_func as loss_func_modelopt

    has_nvidia_modelopt = True
except ImportError:
    has_nvidia_modelopt = False

stimer = StragglerDetector()


def get_batch(data_iterator, vp_stage: int | None = None, dualpipev_stage: int | None = None):
    """Generate a batch."""

    BATCH_KEYS = [
        "attention_mask",
        "cu_seqlens",
        "cu_seqlens_padded",
        "hybrid_cp_group",
        "labels",
        "local_cp_size",
        "loss_mask",
        "max_seqlen",
        "position_ids",
        "tokens",
    ]

    args = get_args()
    config = core_transformer_config_from_args(args)

    cp_size = args.context_parallel_size
    tp_rank = mpu.get_tensor_model_parallel_rank()
    is_sft = args.sft
    has_cu_seqlens = is_sft or args.dataloader_inter_document_masking
    ######### FlagScale Modify #########
    is_swift_sft = is_sft and getattr(args, "sft_data_backend", "megatron") == "swift"
    create_attention_mask_in_dataloader = args.create_attention_mask_in_dataloader
    mtp_on_this_rank = mtp_on_this_rank_func(
        layout=config.pipeline_model_parallel_layout,
        mtp_num_layers=config.mtp_num_layers,
        ignore_virtual=False,
        vp_stage=vp_stage,
        ignore_dualpipev=False,
        dualpipev_stage=dualpipev_stage,
    )
    is_hybrid_cp = args.hybrid_context_parallel

    if (
        not is_first_or_last_pipeline_stage(vp_stage, dualpipev_stage)
        and not mtp_on_this_rank
        and not has_cu_seqlens
    ):
        return [None for _ in BATCH_KEYS]

    batch = {}
    if tp_rank == 0:
        batch = next(data_iterator)
        ######### FlagScale Begin #########
        batch_keys = (*BATCH_KEYS, "loss_scale") if is_swift_sft else BATCH_KEYS
        for key in batch_keys:
            batch[key] = (
                batch[key].to(cur_platform.device(), non_blocking=True)
                if key in batch and batch[key] is not None
                else None
            )
        ######### FlagScale End #########

    seq_length = args.seq_length
    if getattr(args, "sft_online_packing", False) and args.variable_seq_lengths:
        # The core TP broadcast allocates its receive buffers from seq_length.
        seq_length = batch["tokens"].shape[1] if tp_rank == 0 else 0
        if mpu.get_tensor_model_parallel_world_size() > 1:
            length = torch.tensor(seq_length, dtype=torch.int64, device=cur_platform.device())
            torch.distributed.broadcast(
                length,
                mpu.get_tensor_model_parallel_src_rank(),
                group=mpu.get_tensor_model_parallel_group(),
            )
            seq_length = int(length.item())

    ######### FlagScale Begin #########
    if tp_rank == 0 and is_swift_sft:
        # SFT packed sequences are variable-length (total <= seq_length); the TP
        # broadcast path allocates fixed (mbs, seq_length) receive buffers, so pad
        # the pack up to seq_length here to keep sender/receiver shapes equal.
        cu = batch.get("cu_seqlens")
        cu_padded = batch.get("cu_seqlens_padded")
        physical_cu = cu_padded if cu_padded is not None else cu
        total = None if physical_cu is None else int(physical_cu.reshape(-1)[-1])
        for key in ("tokens", "labels", "loss_mask", "loss_scale", "position_ids"):
            item = batch.get(key)
            if item is None or item.shape[-1] >= seq_length:
                continue
            batch[key] = torch.nn.functional.pad(item, (0, seq_length - item.shape[-1]))
        # Append a zero-real-token physical segment for TP-shape padding. Real
        # and physical prefix arrays must retain matching shapes.
        if cu is not None and total is not None and total < seq_length:
            cu_flat = cu.reshape(-1)
            physical_flat = physical_cu.reshape(-1)
            batch["cu_seqlens"] = torch.cat([cu_flat, cu_flat[-1:]], dim=0).unsqueeze(0)
            batch["cu_seqlens_padded"] = torch.cat(
                [physical_flat, physical_flat.new_tensor([seq_length])], dim=0
            ).unsqueeze(0)
            physical_lengths = batch["cu_seqlens_padded"][0].diff()
            batch["max_seqlen"] = physical_lengths.max().reshape_as(batch["max_seqlen"])
    ######### FlagScale End #########

    batch = get_batch_on_this_tp_rank(
        batch,
        broadcast_src_rank=mpu.get_tensor_model_parallel_src_rank(),
        broadcast_group=mpu.get_tensor_model_parallel_group(),
        is_sft=has_cu_seqlens,
        is_hybrid_cp=is_hybrid_cp,
        create_attention_mask_in_dataloader=create_attention_mask_in_dataloader,
        cp_size=cp_size,
        tp_rank=tp_rank,
        micro_batch_size=args.micro_batch_size,
        seq_length=seq_length,
        mtp_on_this_rank=mtp_on_this_rank,
        pipeline_model_parallel_size=args.pipeline_model_parallel_size,
        is_pipeline_first_stage=mpu.is_pipeline_first_stage(),
        is_pipeline_last_stage=mpu.is_pipeline_last_stage(),
        is_dualpipev=mpu.get_dualpipev_pipeline_model_parallel_world_size() is not None,
    )

    ######### FlagScale Begin #########
    if is_swift_sft:
        # Upstream's broadcast covers a fixed key set.
        batch = broadcast_loss_scale_on_tp_rank(
            batch,
            args,
            tp_rank,
            mpu.get_tensor_model_parallel_src_rank(),
            mpu.get_tensor_model_parallel_group(),
            seq_length,
        )
    ######### FlagScale End #########

    batch = flatten_batch_for_packed_sequences(batch)
    if not is_first_or_last_pipeline_stage(vp_stage, dualpipev_stage) and not mtp_on_this_rank:
        assert has_cu_seqlens
        return (
            None,
            batch["cu_seqlens"],
            batch["cu_seqlens_padded"],
            None,
            None,
            None,
            None,
            batch["max_seqlen"],
            None,
            None,
        )

    ######### FlagScale Begin #########
    cp_group = get_context_parallel_group()
    use_contiguous_cp = is_swift_sft and args.experimental_attention_variant == "dsv4_hybrid"
    cp_layout_kwargs = {"use_contiguous_cp": True} if use_contiguous_cp else {}
    ######### FlagScale End #########
    batch = get_batch_on_this_cp_rank(
        batch,
        is_hybrid_cp=is_hybrid_cp,
        cp_group=cp_group,
        hybrid_cp_group_func=get_hybrid_data_context_parallel_groups,
        use_per_sequence_balancing=args.dataloader_inter_document_masking and not is_sft,
        **cp_layout_kwargs,  ######### FlagScale Modify #########
    )

    # Return values in BATCH_KEYS order so callers can unpack into the fixed
    # names regardless of any provenance fields wrappers like BlendedDataset
    # add (e.g. "dataset_id"). The for-loop above already populates every
    # BATCH_KEYS entry on tp_rank 0; other tp_ranks receive a fresh dict from
    # get_batch_on_this_tp_rank. BATCH_KEYS is already alphabetical, matching
    # the historical sorted(batch.keys()) order.
    ######### FlagScale Begin #########
    values = [batch[key] for key in BATCH_KEYS]
    if is_swift_sft and batch.get("loss_scale") is not None:
        batch = slice_loss_scale_on_cp_rank(
            batch,
            cp_group,
            is_hybrid_cp=is_hybrid_cp,
            use_contiguous_cp=use_contiguous_cp,
        )
        # Preserve the ten-field return for batches without per-token weights.
        values.insert(7, batch["loss_scale"])
    return values
    ######### FlagScale End #########


# define spiky loss as a loss that's 10x the max loss observed
SPIKY_LOSS_FACTOR = 10


def loss_func(
    loss_mask: torch.Tensor,
    output_tensor: torch.Tensor,
    model: GPTModel | None = None,
    ######### FlagScale Begin #########
    *,
    loss_scale: torch.Tensor | None = None,
    ######### FlagScale End #########
):
    """Loss function.

    Args:
        loss_mask (torch.Tensor): Used to mask out some portions of the loss
        output_tensor (torch.Tensor): The tensor with the losses
        model (GPTModel, optional): The model (can be wrapped)
        loss_scale (torch.Tensor, optional): Per-token loss weights from the
            ms-swift SFT backend. Weights the numerator only; the denominator
            stays the token count from ``loss_mask``. ``None`` for every binary
            loss_scale strategy, which is the common case.

    Returns:
        the loss scalar for this micro-batch
        the number of non-padded tokens in this microbatch
        a dict containing reporting metrics on the loss and number of tokens across
            the data parallel ranks
    """
    args = get_args()

    if has_nvidia_modelopt and getattr(args, "modelopt_enabled", False):  # [ModelOpt]
        ######### FlagScale Modify #########
        assert loss_scale is None, "a non-binary loss_scale is not supported with ModelOpt"
        loss, num_tokens, report = loss_func_modelopt(loss_mask, output_tensor, model=model)
    else:
        losses = output_tensor.view(-1).float()
        loss_mask = loss_mask.view(-1).float()
        ######### FlagScale Begin #########
        if loss_scale is not None:
            # Matches ms-swift (swift/megatron/trainers/trainer.py): the weights
            # scale the summed loss, while num_tokens below keeps counting
            # tokens. Folding them into loss_mask instead would divide by the
            # sum of the weights and silently diverge.
            losses = losses * loss_scale.view(-1).float()
        ######### FlagScale End #########
        loss = torch.sum(losses * loss_mask)

        num_tokens = loss_mask.sum().clone().detach().to(torch.int)
        report = {"lm loss": torch.cat([loss.clone().detach().view(1), num_tokens.view(1)])}

    # Check individual rank losses are not NaN prior to DP all-reduce.
    rerun_state_machine = get_rerun_state_machine()
    if args.check_for_nan_in_loss_and_grad:
        rerun_state_machine.validate_result(
            result=loss,
            rejection_func=torch.isnan,
            message="found NaN in local forward loss calculation",
            tolerance=0.0,  # forward pass calculations are determinisic
            fatal=True,
        )
        rerun_state_machine.validate_result(
            result=loss,
            rejection_func=torch.isinf,
            message="found Inf in local forward loss calculation",
            tolerance=0.0,  # forward pass calculations are determinisic
            fatal=True,
        )
    # Check for spiky loss
    if args.check_for_spiky_loss:
        rerun_state_machine.validate_result(
            result=loss,
            rejection_func=partial(
                rerun_state_machine.is_unexpectedly_large,
                threshold=SPIKY_LOSS_FACTOR,
                context="loss",
            ),
            message="Spiky loss",
            tolerance=0.0,  # forward pass calculations are determinisic
            fatal=False,
        )

    return loss, num_tokens, report


def forward_step(
    data_iterator, model: GPTModel, return_schedule_plan: bool = False, get_batch_func=get_batch
):
    """Forward training step.

    Args:
        data_iterator : Input data iterator
        model (GPTModel): The GPT Model
        return_schedule_plan (bool): Whether to return the schedule plan instead of the output tensor
    """
    args = get_args()
    timers = get_timers()

    # Get the batch.
    timers("batch-generator", log_level=2).start()
    global stimer
    with stimer(bdata=True):
        vp_stage = get_attr_wrapped_model(model, "vp_stage")
        dualpipev_stage = get_attr_wrapped_model(model, "dualpipev_stage")
        batch = get_batch_func(data_iterator, vp_stage, dualpipev_stage)

    ######### FlagScale Begin #########
    padding_mask = packed_seq_params = loss_scale = None
    if len(batch) in (7, 8):
        # The provider already prepared the model inputs and packed metadata.
        tokens, labels, loss_mask, attention_mask, position_ids, packed_seq_params, padding_mask = (
            batch[:7]
        )
        if len(batch) == 8:
            loss_scale = batch[7]
    ######### FlagScale End #########
    else:
        ######### FlagScale Begin #########
        # Weighted raw batches insert loss_scale after the legacy loss_mask field.
        if len(batch) == 11:
            loss_scale = batch[7]
            batch = (*batch[:7], *batch[8:])
        ######### FlagScale End #########
        (
            attention_mask,
            cu_seqlens,
            cu_seqlens_padded,
            hybrid_cp_group,
            labels,
            local_cp_size,
            loss_mask,
            max_seqlen,
            position_ids,
            tokens,
        ) = batch

        if cu_seqlens is not None:
            # cu_seqlens / cu_seqlens_padded carry the dataloader's batch dim (1, n).
            # PackedSeqParams (and TE attention) expect 1-D, so squeeze before use.
            cu_seqlens = cu_seqlens[0]
            if cu_seqlens_padded is not None:
                cu_seqlens_padded = cu_seqlens_padded[0]
            # Use real (unpadded) cu_seqlens to feed the FLOPs accounting: varlen
            # attention only computes work for real tokens within each chunk.
            # Virtual chunks on this physical stage consume the same packed microbatch.
            if vp_stage is None or vp_stage == 0:
                update_seqlen_stats_from_cu_seqlens(cu_seqlens)
            cu_seqlens_for_params = (
                cu_seqlens_padded if cu_seqlens_padded is not None else cu_seqlens
            )  # TODO(asolergi-nv): Currently there is a bug forcing cu_seqlens to be cu_seqlens_padded
            packed_seq_params = PackedSeqParams(
                qkv_format="thd",
                cu_seqlens_q=cu_seqlens_for_params,
                cu_seqlens_kv=cu_seqlens_for_params,
                cu_seqlens_q_padded=cu_seqlens_padded,
                cu_seqlens_kv_padded=cu_seqlens_padded,
                max_seqlen_q=int(max_seqlen.item()),
                max_seqlen_kv=int(max_seqlen.item()),
                local_cp_size=int(local_cp_size.item()) if local_cp_size is not None else None,
                cp_group=hybrid_cp_group,
            )

    timers("batch-generator").stop()

    padding_kwargs = {"padding_mask": padding_mask} if padding_mask is not None else {}
    with stimer:
        if return_schedule_plan:
            assert args.overlap_moe_expert_parallel_comm, (
                "overlap_moe_expert_parallel_comm must be enabled to return the schedule plan"
            )
            schedule_plan = model.build_schedule_plan(
                tokens,
                position_ids,
                attention_mask,
                labels=labels,
                loss_mask=loss_mask,
                packed_seq_params=packed_seq_params,
                **padding_kwargs,
            )
            ######### FlagScale Modify #########
            return schedule_plan, partial(loss_func, loss_mask, loss_scale=loss_scale, model=model)
        else:
            activation_context = nullcontext()
            if getattr(args, "dsv4_offload_checkpoint_inputs", False):
                if args.recompute_granularity != "full":
                    raise ValueError("DSV4 checkpoint input offload requires full recomputation")
                # Only checkpoint inputs accumulate across in-flight microbatches.
                # The loss stage has no pipeline warmup and needs no offload.
                if not mpu.is_pipeline_last_stage():
                    activation_context = torch.autograd.graph.save_on_cpu(pin_memory=True)
            with activation_context:
                output_tensor = model(
                    tokens,
                    position_ids,
                    attention_mask,
                    labels=labels,
                    loss_mask=loss_mask,
                    packed_seq_params=packed_seq_params,
                    **padding_kwargs,
                )

    # [ModelOpt]: model is needed to access ModelOpt distillation losses
    ######### FlagScale Modify #########
    return output_tensor, partial(loss_func, loss_mask, loss_scale=loss_scale, model=model)


def is_dataset_built_on_rank(vp_stage=None, is_packed_sequence=False):
    args = get_args()
    config = core_transformer_config_from_args(args)
    if getattr(args, "build_dataset_on_all_pipeline_stages", False):
        return mpu.get_tensor_model_parallel_rank() == 0
    if mpu.get_tensor_model_parallel_rank() != 0:
        return False
    elif is_packed_sequence:
        return True
    return is_first_or_last_pipeline_stage(vp_stage) or mtp_on_this_rank_func(
        layout=config.pipeline_model_parallel_layout,
        mtp_num_layers=config.mtp_num_layers,
        ignore_virtual=False,
        vp_stage=vp_stage,
    )


def core_gpt_dataset_config_from_args(args: Any) -> GPTDatasetConfig:
    tokenizer = build_tokenizer(args)

    # Sometimes --data-path is too long, instead we parse it from a file.
    blend: tuple[list[str], list[float] | None] | None
    blend_per_split: list[tuple[list[str], list[float] | None] | None] | None
    blend, blend_per_split = get_blend_and_blend_per_split(args)

    sequences_per_dataset = None
    if args.per_dataset_sequences_path is not None:
        with open(args.per_dataset_sequences_path, "r") as f:
            sequences_per_dataset = json.load(f)

    data_args = {
        "random_seed": args.seed,
        "sequence_length": args.seq_length,
        "blend": blend,
        "blend_per_split": blend_per_split,
        "split": args.split,
        "multiple_validation_sets": args.multiple_validation_sets,
        "full_validation": args.full_validation,
        "num_dataset_builder_threads": args.num_dataset_builder_threads,
        "path_to_cache": args.data_cache_path,
        "mmap_bin_files": args.mmap_bin_files,
        "tokenizer": tokenizer,
        "reset_position_ids": args.reset_position_ids,
        "reset_attention_mask": args.reset_attention_mask,
        "eod_mask_loss": args.eod_mask_loss,
        "create_attention_mask": args.create_attention_mask_in_dataloader,
        "object_storage_cache_path": args.object_storage_cache_path,
        "mid_level_dataset_surplus": args.mid_level_dataset_surplus,
        "allow_ambiguous_pad_tokens": args.allow_ambiguous_pad_tokens,
        "fast_cache_load": args.dataloader_fast_cache_load,
        "sequences_per_dataset": sequences_per_dataset,
        "defer_npy_index_mmap": args.dataloader_defer_npy_index_mmap,
        "context_parallel_size": args.context_parallel_size,
        "data_parallel_size": args.data_parallel_size,
        "sequence_parallel_size": args.tensor_model_parallel_size * args.sequence_parallel,
        "hybrid_context_parallel": args.hybrid_context_parallel,
        "inter_document_masking": args.dataloader_inter_document_masking,
    }

    # add FIM args to the config
    if args.fim_data:
        extra_tokens = {
            "prefix": args.fim_prefix_token,
            "middle": args.fim_middle_token,
            "suffix": args.fim_suffix_token,
            "pad": args.fim_pad_token,
            "eod": args.fim_eod_token,
        }
        data_args.update(
            {
                "fim_rate": args.fim_rate,
                "fim_spm_rate": args.fim_spm_rate,
                "fim_extra_tokens": extra_tokens,
                "fim_split_sample": args.fim_split_sample,
                "fim_fragment_rate": args.fim_fragment_rate,
                "fim_no_prefix": args.fim_no_prefix,
            }
        )
        return GPTFIMDatasetConfig(**data_args)

    return GPTDatasetConfig(**data_args)


def train_valid_test_datasets_provider(train_val_test_num_samples, vp_stage=None):
    """Build the train test and validation datasets.

    Args:
        train_val_test_num_samples : A list containing the number of samples in train test and validation.
    """
    args = get_args()

    ######### FlagScale Begin #########
    config = None
    para_ctx = get_parallel_context()
    if para_ctx is not None:
        config = para_ctx.get_dataset_config()
    ######### FlagScale End #########
    if config is None:
        config = core_gpt_dataset_config_from_args(args)

    if getattr(args, "sft_online_packing", False):
        from megatron.training.datasets.streaming_sft_dataset import StreamingPackedSFTDataset

        if not args.sft or args.micro_batch_size != 1 or args.context_parallel_size != 1:
            raise ValueError("Online text SFT packing requires SFT, micro batch size 1 and CP=1")
        if args.sft_packing_window_size < 1:
            raise ValueError("sft_packing_window_size must be positive")
        if args.full_validation or args.dataloader_type == "external":
            raise ValueError("Online packing uses a step-based, internally managed data loader")
        if config.create_attention_mask or config.reset_attention_mask or config.reset_position_ids:
            raise ValueError(
                "Online SFT packing uses THD boundaries for attention and position resets"
            )
        if not is_dataset_built_on_rank(vp_stage, is_packed_sequence=True):
            return None, None, None
        if config.blend is not None:
            sources = [(config.blend, split) for split in config.split_matrix]
        else:
            sources = [(blend, (0.0, 1.0)) for blend in config.blend_per_split]
        print_rank_0(
            f"> online SFT packing: {args.sft_packing_window_size} x "
            f"{config.sequence_length} token window per input worker"
        )
        pad_to_multiple = None
        if args.variable_seq_lengths:
            pad_to_multiple = args.tensor_model_parallel_size if args.sequence_parallel else 1
        return tuple(
            StreamingPackedSFTDataset(
                blend,
                config.tokenizer,
                config.sequence_length,
                args.sft_packing_window_size,
                config.random_seed,
                mpu.get_data_parallel_rank(),
                mpu.get_data_parallel_world_size(),
                split,
                pad_to_multiple=pad_to_multiple,
            )
            if blend and split and num_samples
            else None
            for (blend, split), num_samples in zip(sources, train_val_test_num_samples)
        )

    ######### FlagScale Begin #########
    # ms-swift online SFT data backend (Phase 1): bypass the BlendedMegatron
    # builder and return SwiftSFTDataset instances directly. The custom collator
    # is attached later in build_pretraining_data_loader.
    if args.sft and getattr(args, "sft_data_backend", "megatron") == "swift":
        from data.swift import SwiftSFTConfig, build_swift_sft_datasets

        assert args.sft_dataset, "--sft-dataset is required when --sft-data-backend swift"
        swift_config = SwiftSFTConfig(
            model_dir=args.sft_model_dir or args.load or args.pretrained_checkpoint,
            model_type=args.sft_model_type,
            template=args.sft_template,
            max_length=args.sft_max_length or args.seq_length,
            truncation_strategy=args.sft_truncation_strategy,
            loss_scale=args.sft_loss_scale,
            add_non_thinking_prefix=args.sft_add_non_thinking_prefix,
            dataset=list(args.sft_dataset),
            val_dataset=list(args.sft_val_dataset) if args.sft_val_dataset else [],
            split_dataset_ratio=args.sft_split_dataset_ratio,
            packing=args.sft_packing,
            packing_length=args.sft_packing_length,
            packing_strategy=args.sft_packing_strategy,
            packing_num_proc=args.sft_packing_num_proc,
            context_parallel_size=args.context_parallel_size,
            dataset_num_proc=args.sft_dataset_num_proc,
            load_from_cache_file=args.sft_load_from_cache_file,
            cache_dir=args.sft_cache_dir,
            data_seed=args.seed,
        )
        print_rank_0("> building ms-swift online SFT datasets ...")
        train_ds, valid_ds = build_swift_sft_datasets(swift_config)
        print_rank_0("> finished creating ms-swift SFT datasets ...")
        return train_ds, valid_ds, None
    ######### FlagScale End #########

    is_packed_sequence = args.dataloader_inter_document_masking
    if args.sft:
        dataset_type = SFTDataset
        is_packed_sequence = True  # SFT always uses packed sequence
    else:
        if args.mock_data:
            dataset_type = MockGPTDataset
        elif args.fim_data:
            dataset_type = GPTFIMDataset
        else:
            dataset_type = GPTDataset

    print_rank_0("> building train, validation, and test datasets for GPT ...")

    is_dataset_built = partial(
        is_dataset_built_on_rank, vp_stage=vp_stage, is_packed_sequence=is_packed_sequence
    )
    train_ds, valid_ds, test_ds = BlendedMegatronDatasetBuilder(
        dataset_type, train_val_test_num_samples, is_dataset_built, config
    ).build()

    print_rank_0("> finished creating GPT datasets ...")

    return train_ds, valid_ds, test_ds


def get_embedding_ranks(pp_ranks: list[int]):
    """Get the embedding ranks."""
    embedding_ranks = [pp_ranks[0]]
    if len(pp_ranks) > 1:
        args = get_args()
        if not args.untie_embeddings_and_output_weights:
            embedding_ranks.append(pp_ranks[-1])
        config = core_transformer_config_from_args(args)
        mtp_ranks = get_mtp_ranks(pp_ranks, config)
        embedding_ranks.extend(mtp_ranks)
    embedding_ranks = list(set(embedding_ranks))
    embedding_ranks = sorted(embedding_ranks)
    return embedding_ranks


def main(
    model_builder=gpt_builder, get_batch_func=get_batch, build_dataset_on_all_pipeline_stages=False
):
    # Timestamp right after entering __main__ block (after all imports/library setup)
    _MAIN_ENTRY_TIME = time.time()

    # Register startup timestamps for timing report in pretrain()
    set_startup_timestamps(program_start=_PROGRAM_START_TIME, main_entry=_MAIN_ENTRY_TIME)

    # Temporary for transition to core datasets
    train_valid_test_datasets_provider.is_distributed = True

    ######### FlagScale Begin #########
    extra_valid_datasets_provider.is_distributed = True
    ######### FlagScale End #########

    # Optionally enable inprocess restart on pretrain
    pretrain_func, store = inprocess_restart.maybe_wrap_for_inprocess_restart(pretrain)

    args = parse_and_validate_args(
        extra_args_provider=add_modelopt_args if has_nvidia_modelopt else None,
        args_defaults={"tokenizer_type": "GPT2BPETokenizer"},
    )
    args.build_dataset_on_all_pipeline_stages = build_dataset_on_all_pipeline_stages
    full_config = pretrain_cfg_container_from_args(args)
    pretrain_func(
        full_config,
        train_valid_test_datasets_provider,
        partial(model_provider, model_builder),
        ModelType.encoder_or_decoder,
        partial(forward_step, get_batch_func=get_batch_func),
        store=store,
        get_embedding_ranks=get_embedding_ranks,
        ######### FlagScale Begin #########
        extra_valid_dataset_provider=extra_valid_datasets_provider,
        ######### FlagScale End #########
    )


if __name__ == "__main__":
    main()
