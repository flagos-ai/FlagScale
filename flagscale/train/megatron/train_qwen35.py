# Copyright (c) 2025, BAAI. All rights reserved.
#
# Adopted from flagscale.train.megatron.train_qwen3_vl
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import sys
import logging
from functools import partial
from copy import deepcopy
from typing import List, Optional, Tuple, Union

import torch
import torch._dynamo

from argparse import Namespace

from megatron.core import parallel_state
from megatron.training.checkpointing import get_checkpoint_name
from megatron.training.datasets.sft_dataset import packed_position_ids
from megatron.core.enums import ModelType
from megatron.training.datasets.qwenvl_packing import pack_vl_batch, packed_params
from megatron.core.rerun_state_machine import get_rerun_state_machine
from megatron.core.utils import StragglerDetector, get_attr_wrapped_model

from megatron.training.training import update_seqlen_stats_from_cu_seqlens
from megatron.training.utils import unwrap_model
from megatron.training import get_args, get_timers, get_tokenizer, print_rank_0
from megatron.training.argument_utils import pretrain_cfg_container_from_args
from megatron.training.arguments import core_transformer_config_from_args, parse_and_validate_args
from megatron.training.yaml_arguments import core_transformer_config_from_yaml

try:
    from megatron.post_training.arguments import add_modelopt_args
    from megatron.post_training.loss_func import loss_func as loss_func_modelopt
    from megatron.post_training.model_provider import model_provider as model_provider_modelopt

    has_nvidia_modelopt = True
except ImportError:
    has_nvidia_modelopt = False

from megatron.training.training import pretrain
stimer = StragglerDetector()

# Qwen2.5-VL data handling
from megatron.core.num_microbatches_calculator import get_num_microbatches
torch._dynamo.config.suppress_errors = True
from megatron.core.parallel_state import (
    get_tensor_model_parallel_rank,
    get_pipeline_model_parallel_world_size,
    get_pipeline_model_parallel_rank,
)
from megatron.energon import (
    LimitDataset,
    RepeatDataset,
    WorkerConfig,
    get_loader,
    get_savable_loader,
    get_train_dataset,
    get_val_datasets,
)

from megatron.training.tokenizer.tokenizer import build_tokenizer
from megatron.training.global_vars import get_tokenizer

from flagscale.models.megatron.qwen2_5_vl.tensor_parallel import broadcast_data

from flagscale.models.megatron.qwen35.qwen35_model import Qwen35Model
from flagscale.models.megatron.qwen35.transformer_config import (
    Qwen35TransformerConfig,
    get_vision_model_config,
    get_vision_projection_config,
)
from flagscale.models.megatron.qwen35.layer_specs import (
    get_qwen35_language_model_spec,
    get_qwen35_mtp_block_spec,
    get_mlp_module_spec
)
from flagscale.models.megatron.qwen3_vl.layer_specs import get_qwen3vl_vision_model_spec

from megatron.plugin.platform import get_platform
cur_platform = get_platform()

from tools.datasets.qwenvl.data.dataset_helpers import TaskEncoder, print_error_handler

IGNORE_IDX = -100


def model_provider(
    pre_process=True, post_process=True, add_encoder=True, add_decoder=True,
    vp_stage=None, config=None, pg_collection=None, **kwargs
) -> Union[Qwen35Model]:
    """Provide a Qwen3.5 model instance."""
    args = get_args()
    print_rank_0("start building qwen3.5 model ...")

    if args.record_memory_history:
        torch.cuda.memory._record_memory_history(
            True,
            # keep 100,000 alloc/free events from before the snapshot
            trace_alloc_max_entries=100000,
            # record stack information for the trace events
            trace_alloc_record_context=True,
        )

        def oom_observer(device, alloc, device_alloc, device_free):
            # snapshot right after an OOM happened
            print('saving allocated state during OOM')

            filename = f"oom_rank-{torch.distributed.get_rank()}_{args.memory_snapshot_path}"
            torch.cuda.memory._dump_snapshot(filename)

        torch._C._cuda_attach_out_of_memory_observer(oom_observer)

    # Build transformer config with Qwen35 config class
    if config is None:
        config = core_transformer_config_from_args(args, Qwen35TransformerConfig)
    # Qwen3.5 uses zero-centered gamma for RMSNorm; override if needed
    # (core_transformer_config_from_args may be affected by apply_layernorm_1p)
    config.layernorm_zero_centered_gamma = getattr(args, 'layernorm_zero_centered_gamma', True)
    use_te = args.transformer_impl == "transformer_engine"
    if not use_te:
        raise NotImplementedError("Qwen3.5 model is only implemented with TransformerEngine!")

    if args.rotary_seq_len_interpolation_factor is not None or args.rotary_seq_len_interpolation_factor != 1:
        print_rank_0('Multimodal RoPE currently does not support RoPE interpolation, set to None...')
        args.rotary_seq_len_interpolation_factor = None

    # Vision configs (identical encoder to Qwen3-VL)
    enable_vision = getattr(args, 'enable_vision', True)
    if enable_vision:
        vision_config = get_vision_model_config(args, deepcopy(config))
        vision_config.pipeline_model_parallel_size = 1
        vision_config.first_pipeline_num_layers = None
        vision_projector_config = get_vision_projection_config(
            deepcopy(config), vision_config.hidden_size, args.spatial_merge_size
        )
    else:
        print_rank_0("Vision is disabled, building text-only model...")
        vision_config = None
        vision_projector_config = None

    print_rank_0("building Qwen3.5 model in TE...")

    # Language model spec: hybrid GDN + Attention
    language_layer_spec = get_qwen35_language_model_spec(config, vp_stage=vp_stage)

    # Vision model spec (identical to Qwen3-VL)
    if enable_vision:
        vision_model_spec = get_qwen3vl_vision_model_spec()
        vision_projector_spec = get_mlp_module_spec(add_norm=False).submodules
    else:
        vision_model_spec = None
        vision_projector_spec = None

    if args.vl_padding_free:
        alignment = args.tensor_model_parallel_size if args.sequence_parallel else 1
        if args.seq_length is None or args.seq_length <= 0 or args.seq_length % alignment:
            raise ValueError("VL padding-free requires a positive TP-aligned --seq-length")
        if not 0 < args.max_padding_length <= args.seq_length:
            raise ValueError("--max-padding-length must be positive and at most --seq-length")
        if not enable_vision or args.context_parallel_size != 1 or args.pipeline_model_parallel_size != 1:
            raise ValueError("VL padding-free training requires vision, CP=1 and PP=1")
        if args.tp_comm_overlap or args.deterministic_mode:
            raise ValueError("VL padding-free training requires TP overlap and deterministic mode off")
    if args.enable_variable_seq_lengths or args.vl_padding_free:
        config.variable_seq_lengths = True

    # MTP (Multi-Token Prediction) spec
    mtp_block_spec = get_qwen35_mtp_block_spec(args, config)

    # args.padded_vocab_size = args.vocab_size
    # print(f"set args.padded_vocab_size to before init model: {args.padded_vocab_size=}")

    model = Qwen35Model(
        language_transformer_config=config,
        language_transformer_layer_spec=language_layer_spec,
        language_vocab_size=args.padded_vocab_size,
        language_max_sequence_length=args.max_position_embeddings,

        vision_transformer_config=vision_config,
        vision_transformer_layer_spec=vision_model_spec,
        vision_projection_config=vision_projector_config,
        vision_projection_layer_spec=vision_projector_spec,
        vision_projection_type='mlp',

        language_position_embedding_type=args.position_embedding_type,
        language_rotary_percent=args.rotary_percent,
        language_rotary_base=args.rotary_base,

        pre_process=pre_process,
        post_process=post_process,
        add_decoder=add_decoder,
        add_encoder=add_encoder,
        enable_vision=enable_vision,

        fp16_lm_cross_entropy=args.fp16_lm_cross_entropy,
        parallel_output=True,
        language_share_embeddings_and_output_weights=not args.untie_embeddings_and_output_weights,
        mtp_block_spec=mtp_block_spec,
        vp_stage=vp_stage,
        pg_collection=pg_collection,
    )

    model.freeze(
        freeze_language_model=args.freeze_LM,
        freeze_vision_model=args.freeze_ViT if enable_vision else False,
        freeze_vision_projection=False,
    )

    return model


def get_ltor_masks_and_position_ids(
    input_ids,
    image_thw_grids,
    video_thw_grids,
    target,
    pad_token,
    second_per_grid_ts,
    ignore_index=None,
    model: Qwen35Model = None,
):
    """Build masks and position ids for left-to-right model."""
    args = get_args()

    if not getattr(args, 'enable_vision', True):
        # Text-only: position_ids is [3, B, S] with all three dimensions identical
        batch_size, seq_len = input_ids.shape
        pos = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(batch_size, -1)
        position_ids = pos.unsqueeze(0).expand(3, -1, -1)
    else:
        # Multimodal: compute mRoPE position indices from vision grids
        position_ids, _ = model.get_rope_index(
            input_ids=input_ids,
            image_grid_thw=image_thw_grids,
            video_grid_thw=video_thw_grids,
            attention_mask=input_ids != pad_token,
        )

    # Loss mask
    loss_mask = torch.ones(target.size(), dtype=torch.float, device=input_ids.device)
    loss_mask[target == pad_token] = 0.0
    if ignore_index is not None:
        loss_mask[target == ignore_index] = 0.0

    # Attention mask
    attention_mask = None

    return attention_mask, loss_mask, position_ids


def get_batch(
    data_iterator, model: Qwen35Model = None
) -> Tuple:
    """Generate a batch."""
    imgs = None
    tokens = None
    labels = None
    loss_mask = None
    attention_mask = None
    position_ids = None

    args = get_args()
    enable_vision = getattr(args, 'enable_vision', True)

    cur_platform.range_push("get_data")
    if data_iterator is not None and get_tensor_model_parallel_rank() == 0:
        data = next(data_iterator)
        pad_token_id = IGNORE_IDX
        while (data["target"] == pad_token_id).all():
            logging.getLogger(__name__).warning(
                "The current data is invalid because the target is all pad_token_id! "
                "Get next data to avoid fail, but it's better to check the data!"
            )
            data = next(data_iterator)
    else:
        data = None

    data_text = broadcast_data(["text"], data, torch.int64)["text"]
    target = broadcast_data(["target"], data, torch.int64)["target"]

    if enable_vision:
        imgs = broadcast_data(["imgs"], data, torch.float32)["imgs"]
        videos = broadcast_data(["videos"], data, torch.float32)["videos"]
        image_thw_grids = broadcast_data(["image_thw_grids"], data, torch.long)["image_thw_grids"]
    else:
        imgs = None
        videos = None
        image_thw_grids = None

    if enable_vision:
        video_thw_grids = broadcast_data(["video_thw_grids"], data, torch.long)["video_thw_grids"]
        second_per_grid_ts = broadcast_data(['second_per_grid_ts'], data, torch.float32)['second_per_grid_ts']
        image_input_mask = broadcast_data(["image_input_mask"], data, torch.bool)["image_input_mask"]
        video_input_mask = broadcast_data(["video_input_mask"], data, torch.bool)["video_input_mask"]
    else:
        video_thw_grids = None
        second_per_grid_ts = None
        image_input_mask = None
        video_input_mask = None
    cur_platform.range_pop()

    cur_platform.range_push("index tokens")
    tokenizer = get_tokenizer()

    tokens = data_text.long().contiguous()
    labels = target.contiguous()

    assert tokens.shape == labels.shape, f"tokens: {tokens.shape} != labels: {labels.shape}"
    cur_platform.range_pop()

    cur_platform.range_push("get_ltor_masks_and_position_ids")
    attention_mask, loss_mask, position_ids = get_ltor_masks_and_position_ids(
        tokens,
        image_thw_grids,
        video_thw_grids,
        labels,
        pad_token=tokenizer.pad_token_id,
        second_per_grid_ts=second_per_grid_ts,
        ignore_index=IGNORE_IDX,
        model=model,
    )
    cur_platform.range_pop()

    packed_seq_params = None
    if args.vl_padding_free and model.training:
        lengths = broadcast_data(["seq_lengths"], data, torch.long)["seq_lengths"]
        alignment = args.tensor_model_parallel_size if args.sequence_parallel else 1
        (tokens, labels, loss_mask, position_ids, image_input_mask, video_input_mask,
         boundaries, packed_seq_params) = pack_vl_batch(
            tokens, labels, loss_mask, position_ids, image_input_mask, video_input_mask,
            lengths, tokenizer.pad_token_id, alignment, IGNORE_IDX,
        )
        update_seqlen_stats_from_cu_seqlens(boundaries)

    return (
        tokens,
        labels,
        loss_mask,
        attention_mask,
        position_ids,
        imgs,
        videos,
        image_thw_grids,
        video_thw_grids,
        image_input_mask,
        video_input_mask,
        packed_seq_params,
    )


SPIKY_LOSS_FACTOR = 10


def loss_func(
    loss_mask: torch.Tensor,
    output_tensor: torch.Tensor,
    model: Optional[Qwen35Model] = None,
):
    """Loss function."""
    args = get_args()

    if has_nvidia_modelopt and getattr(args, "modelopt_enabled", False):
        return loss_func_modelopt(loss_mask, output_tensor, model=model)

    losses = output_tensor.view(-1).float()
    loss_mask = loss_mask.view(-1).float()
    loss = torch.sum(losses * loss_mask)

    rerun_state_machine = get_rerun_state_machine()
    if args.check_for_nan_in_loss_and_grad:
        rerun_state_machine.validate_result(
            result=loss,
            rejection_func=torch.isnan,
            message="found NaN in local forward loss calculation",
            tolerance=0.0,
            fatal=True,
        )
        rerun_state_machine.validate_result(
            result=loss,
            rejection_func=torch.isinf,
            message="found Inf in local forward loss calculation",
            tolerance=0.0,
            fatal=True,
        )

    if args.check_for_spiky_loss:
        rerun_state_machine.validate_result(
            result=loss,
            rejection_func=partial(
                rerun_state_machine.is_unexpectedly_large,
                threshold=SPIKY_LOSS_FACTOR,
                context="loss",
            ),
            message="Spiky loss",
            tolerance=0.0,
            fatal=False,
        )

    num_tokens = loss_mask.sum().clone().detach().to(torch.int)
    reporting_loss = torch.cat([loss.clone().detach().view(1), num_tokens.view(1)])

    return (loss, num_tokens, {'lm loss': reporting_loss})


def forward_step(data_iterator, model: Qwen35Model):
    """Forward training step."""
    args = get_args()
    timers = get_timers()

    timers('batch-generator', log_level=2).start()
    global stimer
    with stimer(bdata=True):
        (
            tokens,
            labels,
            loss_mask,
            attention_mask,
            position_ids,
            imgs,
            videos,
            image_thw_grids,
            video_thw_grids,
            image_input_mask,
            video_input_mask,
            packed_seq_params,
        ) = get_batch(data_iterator, model=unwrap_model(model))
    timers('batch-generator').stop()

    enable_vision = getattr(args, 'enable_vision', True)

    if enable_vision:
        vision_data = torch.cat([imgs, videos], dim=0)
        vision_grid = torch.cat([image_thw_grids, video_thw_grids], dim=0)

        with stimer:
            output_tensor = model(
                input_ids=tokens,
                position_ids=position_ids,
                vision_data=vision_data,
                vision_grid_thw=vision_grid,
                video_start_index=image_input_mask.sum().cpu().item(),
                image_input_mask=image_input_mask,
                video_input_mask=video_input_mask,
                packed_seq_params=packed_seq_params,
                attention_mask=attention_mask,
                labels=labels,
                loss_mask=loss_mask,
            )
    else:
        with stimer:
            output_tensor = model(
                input_ids=tokens,
                position_ids=position_ids,
                attention_mask=attention_mask,
                labels=labels,
                loss_mask=loss_mask,
            )

    return output_tensor, partial(loss_func, loss_mask, model=model)


def run_online_eval(model):
    """Run evaluation during training."""
    return []


def write_online_eval_to_tensorboard(data, iteration, writer):
    """Write online evaluation data to Tensorboard."""
    if not writer:
        return
    for item in data:
        for k, v in item.items():
            writer.add_scalar(k, v, iteration)


###############################################################################
# Text-only (GPT-style) data loading — used when enable_vision=False
###############################################################################

from megatron.core import mpu
from megatron.core.utils import get_batch_on_this_tp_rank, get_batch_on_this_cp_rank
from megatron.training.utils import is_first_or_last_pipeline_stage
from megatron.core.parallel_state import get_context_parallel_group
from megatron.core.transformer.multi_token_prediction import (
    mtp_on_this_rank as mtp_on_this_rank_func,
)
from flagscale.train.megatron.train_gpt import (
    get_batch as get_batch_gpt,
    train_valid_test_datasets_provider as train_valid_test_datasets_provider_gpt,
    get_embedding_ranks,
    is_dataset_built_on_rank as _is_dataset_built_on_rank_gpt,
)


def _broadcast_mrope_inputs_on_this_tp_rank(batch, tp_rank, create_attention_mask_in_dataloader):
    """Broadcast position_ids (and attention_mask) from TP rank 0 for mrope intermediate PP stages."""
    src = mpu.get_tensor_model_parallel_src_rank()
    group = mpu.get_tensor_model_parallel_group()
    device = cur_platform.device()

    def _broadcast_tensor(tensor, dtype):
        if tp_rank == 0:
            assert tensor is not None, "mrope with PP > 1 requires the dataloader to provide this tensor"
            tensor = tensor.to(device=device, dtype=dtype).contiguous()
            shape = torch.tensor(tensor.shape, dtype=torch.int64, device=device)
            ndim = torch.tensor([tensor.dim()], dtype=torch.int64, device=device)
        else:
            ndim = torch.empty(1, dtype=torch.int64, device=device)
        torch.distributed.broadcast(ndim, src, group=group)
        if tp_rank != 0:
            shape = torch.empty(int(ndim.item()), dtype=torch.int64, device=device)
        torch.distributed.broadcast(shape, src, group=group)
        if tp_rank != 0:
            tensor = torch.empty(tuple(shape.tolist()), dtype=dtype, device=device)
        torch.distributed.broadcast(tensor, src, group=group)
        return tensor

    position_ids = _broadcast_tensor(batch.get("position_ids") if tp_rank == 0 else None, torch.int64)
    attention_mask = None
    if create_attention_mask_in_dataloader:
        attention_mask = _broadcast_tensor(batch.get("attention_mask") if tp_rank == 0 else None, torch.bool)
    return {"position_ids": position_ids, "attention_mask": attention_mask}


def is_dataset_built_on_rank(vp_stage=None, is_packed_sequence=False):
    """Extends train_gpt's version: also build dataset on mrope intermediate PP stages."""
    args = get_args()
    config = core_transformer_config_from_args(args)
    needs_dataset_for_mrope = (
        getattr(args, 'position_embedding_type', None) == 'mrope'
        and not is_first_or_last_pipeline_stage(vp_stage)
        and not mtp_on_this_rank_func(
            layout=config.pipeline_model_parallel_layout,
            mtp_num_layers=config.mtp_num_layers,
            ignore_virtual=False,
            vp_stage=vp_stage,
        )
    )
    return _is_dataset_built_on_rank_gpt(vp_stage, is_packed_sequence) or needs_dataset_for_mrope


def get_batch_text(data_iterator, vp_stage: Optional[int] = None):
    """Generate a batch for text-only training (GPT-style), with mRoPE position_ids."""
    args = get_args()
    config = core_transformer_config_from_args(args)
    tp_rank = mpu.get_tensor_model_parallel_rank()
    is_intermediate_stage = not is_first_or_last_pipeline_stage(vp_stage) and not mtp_on_this_rank_func(
        layout=config.pipeline_model_parallel_layout,
        mtp_num_layers=config.mtp_num_layers,
        ignore_virtual=False,
        vp_stage=vp_stage,
    )
    is_mrope = getattr(args, 'position_embedding_type', None) == 'mrope'

    if is_intermediate_stage and is_mrope and not args.sft:
        ######### FlagScale Begin #########
        # mrope computes rotary embeddings from position_ids on every PP stage.
        # main's get_batch_gpt returns all-None for intermediate non-SFT stages,
        # so fetch the batch here and broadcast position_ids across TP, then
        # apply the same zigzag CP slicing as other stages.
        assert not args.hybrid_context_parallel, "mrope with PP > 1 does not support hybrid context parallel yet"
        batch = {}
        if tp_rank == 0:
            data = next(data_iterator)
            BATCH_KEYS = ["attention_mask", "cu_seqlens", "cu_seqlens_padded", "hybrid_cp_group", "labels", "local_cp_size", "loss_mask", "max_seqlen", "position_ids", "tokens"]
            for key in BATCH_KEYS:
                batch[key] = data[key].to(cur_platform.device(), non_blocking=True) if key in data and data[key] is not None else None
        mrope_inputs = _broadcast_mrope_inputs_on_this_tp_rank(
            batch, tp_rank, args.create_attention_mask_in_dataloader
        )
        out = {key: None for key in ["attention_mask", "cu_seqlens", "cu_seqlens_padded", "hybrid_cp_group", "labels", "local_cp_size", "loss_mask", "max_seqlen", "position_ids", "tokens"]}
        out.update(mrope_inputs)
        out = get_batch_on_this_cp_rank(out, is_hybrid_cp=False, cp_group=get_context_parallel_group())
        attention_mask, cu_seqlens, cu_seqlens_padded, hybrid_cp_group, labels, local_cp_size, loss_mask, max_seqlen, position_ids, tokens = (
            out["attention_mask"], out["cu_seqlens"], out["cu_seqlens_padded"], out["hybrid_cp_group"], out["labels"], out["local_cp_size"], out["loss_mask"], out["max_seqlen"], out["position_ids"], out["tokens"]
        )
        ######### FlagScale End #########
    else:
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
        ) = get_batch_gpt(data_iterator, vp_stage)

    packed_seq_params = None
    if cu_seqlens is not None:
        cu_seqlens = cu_seqlens[0]
        if cu_seqlens_padded is not None:
            cu_seqlens_padded = cu_seqlens_padded[0]
        # Virtual chunks on this physical stage consume the same packed microbatch.
        if vp_stage is None or vp_stage == 0:
            update_seqlen_stats_from_cu_seqlens(cu_seqlens)
        cu_seqlens_for_params = cu_seqlens_padded if cu_seqlens_padded is not None else cu_seqlens
        # GPT omits position IDs on later pipeline stages. Qwen applies mRoPE on
        # every stage. For an unpartitioned packed sequence, each example starts at 0.
        if position_ids is None and get_args().context_parallel_size == 1:
            position_ids = packed_position_ids(cu_seqlens_for_params).unsqueeze(0)
        packed_seq_params = packed_params(
            cu_seqlens, cu_seqlens_padded, int(max_seqlen.item()),
            local_cp_size=int(local_cp_size.item()) if local_cp_size is not None else None,
            cp_group=hybrid_cp_group,
        )

    # Expand position_ids from [B, S] to [3, B, S] for mRoPE (text-only: all 3 dims identical)
    if position_ids is not None:
        position_ids = position_ids.unsqueeze(0).expand(3, -1, -1).contiguous()

    return tokens, labels, loss_mask, attention_mask, position_ids, packed_seq_params


def forward_step_text(data_iterator, model: Qwen35Model, return_schedule_plan: bool = False):
    """Forward training step for text-only mode."""
    args = get_args()
    timers = get_timers()

    timers('batch-generator', log_level=2).start()
    global stimer
    with stimer(bdata=True):
        vp_stage = get_attr_wrapped_model(model, "vp_stage")
        tokens, labels, loss_mask, attention_mask, position_ids, packed_seq_params = get_batch_text(
            data_iterator, vp_stage
        )
    timers('batch-generator').stop()

    with stimer:
        if return_schedule_plan:
            assert args.overlap_moe_expert_parallel_comm, \
                "overlap_moe_expert_parallel_comm must be enabled to return the schedule plan"
            schedule_plan = model.build_schedule_plan(
                tokens, position_ids, attention_mask, labels=labels, loss_mask=loss_mask
            )
            return schedule_plan, partial(loss_func, loss_mask, model=model)
        else:
            output_tensor = model(
                input_ids=tokens,
                position_ids=position_ids,
                attention_mask=attention_mask,
                labels=labels,
                loss_mask=loss_mask,
                packed_seq_params=packed_seq_params,
            )

    return output_tensor, partial(loss_func, loss_mask, model=model)


###############################################################################
# Multimodal (energon) data loading — used when enable_vision=True
###############################################################################

def datasets_provider(worker_config=None):
    """Create multimodal train, validation and test datasets."""
    args = get_args()
    dname = args.data_path[0] if type(args.data_path) is list else args.data_path
    train_dataset = get_train_dataset(
        dname,
        batch_size=args.micro_batch_size,
        task_encoder=TaskEncoder(vl_padding_free=args.vl_padding_free),
        worker_config=worker_config,
        virtual_epoch_length=0,
        max_samples_per_sequence=args.max_samples_per_sequence,
        shuffle_buffer_size=args.shuffle_buffer_size,
        handler=print_error_handler,
        repeat=True,
        image_decode="pil",
    )
    val_datasets_without_source_datasets = None
    if args.eval_iters > 0:
        eval_mbs = args.eval_micro_batch_size if args.vl_padding_free else args.micro_batch_size
        eval_batches = (
            args.eval_global_batch_size // (eval_mbs * args.data_parallel_size)
            if args.vl_padding_free else get_num_microbatches()
        )
        val_datasets = get_val_datasets(
            dname,
            batch_size=eval_mbs,
            task_encoder=TaskEncoder(),
            worker_config=worker_config,
            handler=print_error_handler,
            image_decode="pil",
        )
        val_datasets_without_source_datasets = [
            LimitDataset(
                RepeatDataset(val_ds, worker_config=worker_config),
                length=args.eval_iters * eval_batches,
                worker_config=worker_config,
                reset_after_epoch=True,
            )
            for val_ds, _src_ds in val_datasets
        ]

    return train_dataset, val_datasets_without_source_datasets, None


def is_dataloader_rank(transformer_pipeline_model_parallel_size):
    """Check if we should have the dataloader on this rank."""
    is_first_rank = get_tensor_model_parallel_rank() == 0
    return is_first_rank


def train_valid_test_dataloaders_provider(train_val_test_num_samples):
    """Build multimodal train, validation and test dataloaders."""
    args = get_args()
    if not is_dataloader_rank(args.transformer_pipeline_model_parallel_size):
        return None, None, None

    worker_debug_path = None
    worker_log_level = 0

    rank = parallel_state.get_data_parallel_rank()
    world_size = parallel_state.get_data_parallel_world_size()
    data_parallel_group = parallel_state.get_data_parallel_group()

    worker_config = WorkerConfig(
        rank=rank,
        world_size=world_size,
        num_workers=args.num_workers,
        data_parallel_group=data_parallel_group,
        worker_debug_path=worker_debug_path,
        worker_log_level=worker_log_level,
    )
    train_ds, valid_ds1, test_ds = datasets_provider(worker_config)

    train_dataloader = get_savable_loader(train_ds, worker_config=worker_config)
    if args.load is not None:
        if getattr(args, "dataloader_save", None):
            dp_rank = parallel_state.get_data_parallel_rank()
            data_save_name = get_checkpoint_name(
                args.dataloader_save,
                args.iteration,
                pipeline_rank=0,
                basename=f"train_dataloader_dprank{dp_rank:03d}.pt",
            )
            if os.path.exists(data_save_name):
                try:
                    dataset_state_dict = torch.load(data_save_name, map_location="cpu", weights_only=False)
                    train_dataloader.restore_state_rank(dataset_state_dict["dataloader_state_dict"])
                    print_rank_0(f"restored dataset state from {data_save_name}")
                except Exception as e:
                    print_rank_0("loading dataloader checkpoint failed. Skipping. " + str(e))

    if valid_ds1 is not None:
        valid_dataloader = [
            EnergonDataloader(get_loader(valid_ds, worker_config=worker_config))
            for valid_ds in valid_ds1
        ]
    else:
        valid_dataloader = EnergonDataloader(None)
    test_dataloader = None

    return EnergonDataloader(train_dataloader), valid_dataloader, EnergonDataloader(test_dataloader)


class EnergonDataloader:
    """Wrapper for Megatron Energon dataloader."""
    def __init__(self, dataloader):
        self._dataloader = dataloader
        self._iter = iter(cyclic_iter(dataloader))

    def __next__(self):
        return self._iter.__next__()

    def __iter__(self):
        return self._iter.__iter__()

    def save_state(self):
        return self._dataloader.save_state_rank()


def cyclic_iter(iter):
    while True:
        for x in iter:
            yield x


def add_qwen35_extra_args(parser):
    """Extra arguments for Qwen3.5 training."""
    group = parser.add_argument_group(title="qwen35 arguments")
    group.add_argument("--disable-vision-class-token", action="store_true", default=False)
    group.add_argument("--enable-vision", action="store_true", default=True,
                       help="Enable vision encoder for multimodal training (default).")
    group.add_argument("--no-enable-vision", dest="enable_vision", action="store_false",
                       help="Disable vision encoder for text-only LLM training.")
    group.add_argument("--dataloader-save", type=str, default=None)
    group.add_argument("--extra-vocab-size", type=int, default=0)
    group.add_argument("--spatial-merge-size", type=int, default=2)
    group.add_argument("--temporal-patch-size", type=int, default=2)
    group.add_argument("--patch-size", type=int, default=16)
    group.add_argument("--max-padding-length", type=int, default=None)
    group.add_argument("--vl-padding-free", action="store_true",
                       help="Override micro batch size with GBS/DP and pack samples up to --seq-length.")
    group.add_argument("--enable-variable-seq-lengths", action="store_true", default=False)
    group.add_argument("--vision-root", type=str, default=None)
    group.add_argument("--max-samples-per-sequence", type=int, default=2**31 - 1)
    group.add_argument("--shuffle-buffer-size", type=int, default=0)
    group.add_argument("--vision-ration", type=float, default=0.1)
    group.add_argument("--image-max-pixels", type=int, default=768 * 768)
    group.add_argument("--image-min-pixels", type=int, default=32 * 32)
    group.add_argument("--vision-recompute-activations", action="store_true", default=False)
    group.add_argument("--no-use-system-prompt", dest="use_system_prompt", action="store_false", default=True)
    group.add_argument(
        "--convert-checkpoint-from-megatron-to-transformers",
        action="store_true",
        help="Convert Megatron checkpoint to Transformers checkpoint.",
    )
    group.add_argument("--freeze-LM", action="store_true", default=False)
    group.add_argument("--freeze-ViT", action="store_true", default=False)
    group.add_argument(
        "--allow-missing-vision-projection-checkpoint",
        action="store_true",
        default=False,
    )
    group.add_argument("--use-te", action="store_true", default=False)
    group.add_argument("--layernorm-zero-centered-gamma", action="store_true", default=True)

    # Vision encoder parameters (varies across models, no default)
    group.add_argument("--vision-num-layers", type=int, default=None)
    group.add_argument("--vision-hidden-size", type=int, default=None)
    group.add_argument("--vision-ffn-hidden-size", type=int, default=None)
    group.add_argument("--vision-num-attention-heads", type=int, default=None)

    return parser


if __name__ == "__main__":
    # Determine vision mode from CLI args before megatron initialization.
    # NOTE: FlagScale's flatten_dict_to_args skips bool=False values in YAML,
    # so to disable vision in YAML, use `no_enable_vision: True` (generates --no-enable-vision).
    import argparse
    _pre_parser = argparse.ArgumentParser(add_help=False)
    _pre_parser.add_argument("--enable-vision", action="store_true", default=True)
    _pre_parser.add_argument("--no-enable-vision", dest="enable_vision", action="store_false")
    _pre_args, _ = _pre_parser.parse_known_args()
    _enable_vision = _pre_args.enable_vision

    args = parse_and_validate_args(
        extra_args_provider=add_qwen35_extra_args,
        args_defaults={'tokenizer_type': 'Qwen2VLTokenizer' if _enable_vision else 'HFTokenizerFS'},
    )
    if args.max_padding_length is None:
        args.max_padding_length = args.seq_length if args.vl_padding_free else 2048
    full_config = pretrain_cfg_container_from_args(args)

    if _enable_vision:
        # Multimodal mode: use energon dataloaders
        train_valid_test_dataloaders_provider.is_distributed = True
        pretrain(
            full_config,
            train_valid_test_dataloaders_provider,
            model_provider,
            ModelType.encoder_or_decoder,
            forward_step,
            process_non_loss_data_func=write_online_eval_to_tensorboard,
            non_loss_data_func=run_online_eval,
            get_embedding_ranks=get_embedding_ranks,
        )
    else:
        # Text-only mode: use GPT-style dataset (bin/idx)
        train_valid_test_datasets_provider_gpt.is_distributed = True
        pretrain(
            full_config,
            train_valid_test_datasets_provider_gpt,
            model_provider,
            ModelType.encoder_or_decoder,
            forward_step_text,
            get_embedding_ranks=get_embedding_ranks,
        )
