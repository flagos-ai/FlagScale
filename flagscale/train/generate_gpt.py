"""
MemRift-enabled Megatron GPT text generation.

Layer-by-layer weight streaming: decompress one layer at a time (CPU → GPU),
run forward, then release the materialized weights.

Usage example (Mistral-7B):
  torchrun --nnodes 1 --nproc_per_node 1 flagscale/train/generate_gpt.py \\
    --tensor-model-parallel-size 1 --pipeline-model-parallel-size 1 \\
    --bf16 --disable-bias-linear --no-gradient-accumulation-fusion \\
    --transformer-impl transformer_engine \\
    --num-layers 32 --hidden-size 4096 --ffn-hidden-size 14336 \\
    --num-attention-heads 32 --group-query-attention --num-query-groups 8 \\
    --seq-length 2048 --max-position-embeddings 131072 \\
    --position-embedding-type rope \\
    --rotary-base 1000000 \\
    --normalization RMSNorm --norm-epsilon 1e-05 --swiglu \\
    --untie-embeddings-and-output-weights --make-vocab-size-divisible-by 64 \\
    --tokenizer-type HuggingFaceTokenizer \\
    --tokenizer-model /path/to/model \\
    --memrift-enable --memrift-weight-enable \\
    --memrift-compressed-weight-dir /path/to/compressed_weights \\
    --memrift-zstd-level 3 --memrift-prefetch-layers 1 \\
    --memrift-weight-async --memrift-decode-pool-workers 48 \\
    --prompt "Once upon a time" --max-new-tokens 50 --greedy
"""

import sys
import time
from functools import partial
from pathlib import Path

import torch

# When launched as a script, make the local FlagScale training package and
# the external megatron.core namespace visible just as in train_gpt.py.
_train_dir = Path(__file__).resolve().parent
sys.path[:0] = [str(_train_dir), str(_train_dir.parents[1])]

from megatron.core.enums import ModelType
from megatron.core.inference.contexts import StaticInferenceContext
from megatron.gpt_builders import gpt_builder
from megatron.model_provider import model_provider
from megatron.training import get_model, get_tokenizer, print_rank_0
from megatron.training.arguments import parse_and_validate_args
from megatron.training.checkpointing import load_checkpoint
from megatron.training.initialize import initialize_megatron

# ════════════════════════════════════════════════════════════════════════════
# Extra CLI args
# ════════════════════════════════════════════════════════════════════════════


def _extra_args(parser):
    parser.set_defaults(
        tokenizer_type="HuggingFaceTokenizer",
        train_iters=1,
        eval_iters=0,
        micro_batch_size=1,
        global_batch_size=1,
        no_load_optim=True,
        no_load_rng=True,
        exit_on_missing_checkpoint=True,
    )
    group = parser.add_argument_group("MemRift Generate")
    group.add_argument(
        "--prompt",
        type=str,
        default="Once upon a time",
        help="Input prompt for generation.",
    )
    group.add_argument(
        "--max-new-tokens",
        type=int,
        default=50,
        help="Maximum number of new tokens to generate.",
    )
    group.add_argument(
        "--prompt-tokens",
        type=int,
        default=0,
        help="If >0, build a synthetic prompt of exactly N tokens (ignores --prompt). "
        "Used for max-context-length benchmarking.",
    )
    group.add_argument(
        "--kv-quant-8bit",
        action="store_true",
        help="Unsupported by the Megatron static KV cache. Passing this option raises an error.",
    )
    group.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="Sampling temperature (1.0 = no scaling).",
    )
    group.add_argument(
        "--top-k",
        type=int,
        default=0,
        help="Top-K sampling (0 = disabled).",
    )
    group.add_argument(
        "--greedy",
        action="store_true",
        help="Use greedy decoding (argmax).",
    )
    return parser


# ════════════════════════════════════════════════════════════════════════════
# Sampling
# ════════════════════════════════════════════════════════════════════════════


def _sample(logits: torch.Tensor, args) -> torch.Tensor:
    """Return next-token id [batch, 1]."""
    if args.greedy or args.temperature == 0.0:
        return logits.argmax(dim=-1, keepdim=True)
    logits = logits / max(args.temperature, 1e-5)
    if getattr(args, "top_k", 0) > 0:
        v, _ = torch.topk(logits, min(args.top_k, logits.size(-1)))
        logits[logits < v[:, -1:]] = float("-inf")
    probs = torch.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1)


# ════════════════════════════════════════════════════════════════════════════
# Generation loop
# ════════════════════════════════════════════════════════════════════════════


@torch.no_grad()
def generate(model, tokenizer, args):
    """
    Auto-regressive generation with KV cache (StaticInferenceContext).

    Phase 1 – Prefill : forward entire prompt at once, collect logits for next token.
    Phase 2 – Decode  : forward one token per step, reusing KV cache.

    Weight streaming releases materialized decoder weights after each layer.
    """
    device = torch.cuda.current_device()

    # ── Build prompt (synthetic for benchmarking, or tokenise text) ──
    if getattr(args, "prompt_tokens", 0) and args.prompt_tokens > 0:
        # Synthetic prompt of exactly N tokens for max-context benchmarking.
        # Use a fixed safe token id (avoids EOS / special tokens).
        n = int(args.prompt_tokens)
        safe_id = 100 % getattr(args, "padded_vocab_size", 32000)
        prompt_tokens = [safe_id] * n
        print_rank_0(f"[generate] synthetic prompt of {n} tokens (id={safe_id})")
    else:
        prompt_tokens = tokenizer.tokenize(args.prompt)
    if not prompt_tokens:
        print_rank_0("[generate] empty tokenisation, aborting")
        return
    prompt_len = len(prompt_tokens)
    max_seq = prompt_len + args.max_new_tokens
    if max_seq > args.max_position_embeddings:
        raise ValueError("Prompt plus requested output exceeds --max-position-embeddings")

    tokens = torch.tensor(prompt_tokens, dtype=torch.long, device=device).unsqueeze(0)

    # ── StaticInferenceContext (KV cache) ──
    ctx = StaticInferenceContext(max_batch_size=1, max_sequence_length=max_seq)
    ctx.enable_prefill_mode()

    print_rank_0(f"\nPrompt ({prompt_len} tokens): {args.prompt!r}")
    print_rank_0("Generating …")
    torch.cuda.synchronize(device)
    t_start = time.perf_counter()

    # ── Phase 1: Prefill ──
    # attention_mask=None: let the flash/TE backend apply causal masking via the
    # model's attn_mask_type + inference_context. Materializing an explicit
    # [N, N] causal mask is O(N^2) memory (~32 GB at N=90k) and is the dominant
    # long-context memory cost, so we avoid it entirely.
    pos_ids = torch.arange(prompt_len, dtype=torch.long, device=device).unsqueeze(0)
    logits = model(tokens, pos_ids, None, inference_context=ctx, runtime_gather_output=True)
    # logits: [batch, seq_len, vocab]  (or last-token only in decode mode)
    next_id = _sample(logits[:, -1, :], args)  # [1, 1]
    tokens = torch.cat([tokens, next_id], dim=-1)

    ctx.sequence_len_offset = prompt_len
    ctx.enable_decode_mode()
    torch.cuda.synchronize(device)
    ttft = time.perf_counter() - t_start  # time to first token

    # ── Phase 2: Decode ──
    for _ in range(args.max_new_tokens - 1):
        if next_id.item() == tokenizer.eod:
            break
        cur_pos = ctx.sequence_len_offset  # 0-indexed position of new token
        cur_tok = tokens[:, -1:]  # [1, 1]
        pos_single = torch.tensor([[cur_pos]], dtype=torch.long, device=device)

        logits = model(cur_tok, pos_single, None, inference_context=ctx, runtime_gather_output=True)
        next_id = _sample(logits[:, -1, :], args)
        tokens = torch.cat([tokens, next_id], dim=-1)
        ctx.sequence_len_offset += 1

    # ── Report ──
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t_start
    new_tokens = tokens.shape[1] - prompt_len
    token_ids = tokens[0, prompt_len:].tolist()
    if args.memrift_print_debug:
        print_rank_0(f"[generate] token IDs: {token_ids}")
    try:
        generated_text = tokenizer.detokenize(token_ids)
    except Exception:
        generated_text = str(token_ids)

    peak_gb = torch.cuda.max_memory_allocated(device) / 1024**3

    print_rank_0(f"\nGenerated ({new_tokens} new tokens):\n  {generated_text}")
    print_rank_0(f"\n{'─' * 50}")
    print_rank_0(f"  Time to first token : {ttft * 1000:.1f} ms")
    print_rank_0(f"  Total time          : {elapsed * 1000:.1f} ms")
    print_rank_0(f"  Throughput          : {new_tokens / elapsed:.2f} tokens/s")
    print_rank_0(f"  GPU peak memory     : {peak_gb:.3f} GB")
    print_rank_0(f"{'─' * 50}")


# ════════════════════════════════════════════════════════════════════════════
# main
# ════════════════════════════════════════════════════════════════════════════


def main():
    args = parse_and_validate_args(extra_args_provider=_extra_args)
    if args.max_new_tokens < 1 or args.prompt_tokens < 0:
        raise ValueError("Use --max-new-tokens >= 1 and --prompt-tokens >= 0")
    if args.kv_quant_8bit:
        raise ValueError("The Megatron static KV cache does not support --kv-quant-8bit")
    if args.memrift_enable:
        if not args.memrift_weight_enable or not args.memrift_compressed_weight_dir:
            raise ValueError(
                "Generation requires --memrift-weight-enable and a compressed directory"
            )
        if args.load or args.pretrained_checkpoint or args.peft_type:
            raise ValueError("Use only compressed base weights for MemRift generation")
        args.memrift_inference = True
    elif not (args.load or args.pretrained_checkpoint):
        raise ValueError("Specify a Megatron checkpoint or enable MemRift weight streaming")

    initialize_megatron()
    model_list = get_model(
        partial(model_provider, gpt_builder),
        ModelType.encoder_or_decoder,
        wrap_with_ddp=False,
    )
    if args.memrift_enable:
        from flagscale.compress.memrift.train_hooks import _memrift_loaders_for_model

        # Fail closed if the training integration did not install its loaders.
        _memrift_loaders_for_model(model_list)
    else:
        load_checkpoint(model_list, None, None)

    model = model_list[0].eval()
    torch.cuda.reset_peak_memory_stats()
    generate(model, get_tokenizer(), args)


if __name__ == "__main__":
    try:
        main()
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
