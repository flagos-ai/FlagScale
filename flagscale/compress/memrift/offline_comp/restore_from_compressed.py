"""Restore MemRift weights into the original HF model before installing LoRA."""

import argparse
import math
import time

import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from flagscale.compress.memrift.format import (
    decompress_exponent,
    load_index,
    read_compressed_weight,
    reconstruct_bf16_cpu,
)


def _restore_tensor(compdir, item):
    if item["scheme"] == "split_zstd" and item["dtype"] not in {"bfloat16", "float32"}:
        raise ValueError(f"Unsupported split_zstd dtype for {item['name']}: {item['dtype']}")
    payload, compressed, dtype = read_compressed_weight(compdir, item)
    if item["scheme"] == "raw_torch":
        if not isinstance(payload, torch.Tensor):
            raise TypeError(f"raw_torch entry is not a tensor: {item['name']}")
        return payload

    numel = math.prod(item["shape"])
    exp = decompress_exponent(compressed, numel)
    if exp.size != numel:
        raise ValueError(f"Exponent size mismatch for {item['name']}")
    if dtype == torch.bfloat16:
        return reconstruct_bf16_cpu(payload.numpy(), exp, item["shape"])

    # FP32 has three little-endian sign/mantissa bytes per element.
    sm = payload.numpy().reshape(numel, 3).astype(np.uint32)
    packed = sm[:, 0] | (sm[:, 1] << 8) | (sm[:, 2] << 16)
    bits = ((packed >> 23) << 31) | (exp.astype(np.uint32) << 23) | (packed & 0x7FFFFF)
    return torch.from_numpy(bits).view(torch.float32).reshape(item["shape"])


@torch.no_grad()
def restore_weights(model, compdir, check_diff=False):
    """Restore the exact parameter set emitted by prepare_weight on the bare HF model."""
    params = dict(model.named_parameters())
    index = load_index(compdir)
    names = {item["name"] for item in index}
    if len(names) != len(index):
        raise ValueError("Duplicate parameter names in compressed index")
    if names != params.keys():
        raise ValueError(
            f"Compressed index does not match the model. Missing: {sorted(params.keys() - names)}, "
            f"unexpected: {sorted(names - params.keys())}"
        )

    for item in index:
        name = item["name"]
        target = params[name]
        restored = _restore_tensor(compdir, item)
        if list(restored.shape) != item["shape"] or restored.shape != target.shape:
            raise ValueError(
                f"Shape mismatch for {name}: model={tuple(target.shape)}, "
                f"compressed={tuple(restored.shape)}, index={item['shape']}"
            )
        if str(restored.dtype) != f"torch.{item['dtype']}" or restored.dtype != target.dtype:
            raise ValueError(
                f"Dtype mismatch for {name}: model={target.dtype}, "
                f"compressed={restored.dtype}, index={item['dtype']}"
            )
        # Compare with the still-unmodified reference rather than loading a second model.
        if check_diff and not torch.equal(
            target.reshape(-1).view(torch.uint8), restored.reshape(-1).view(torch.uint8)
        ):
            raise ValueError(f"Restored tensor differs from the original parameter: {name}")
        target.copy_(restored)
        del restored
    return len(index)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="/opt/models/hf/Mistral-7B-v0.1")
    parser.add_argument("--compdir", default="./zstd_comped_weights")
    parser.add_argument("--tokenizer", help="Tokenizer path or HF ID, defaults to --model")
    parser.add_argument("--test_text", default="Hello, world")
    parser.add_argument("--check_diff", action="store_true", help="Require a bitwise round trip")
    parser.add_argument(
        "--trust-remote-code", action="store_true", help="Allow custom HF model code"
    )
    args = parser.parse_args()

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        device_map={"": "cpu"},
        trust_remote_code=args.trust_remote_code,
    )
    start = time.perf_counter()
    count = restore_weights(model, args.compdir, check_diff=args.check_diff)
    print(f"Restored {count} tensors in {time.perf_counter() - start:.3f} s")
    if args.check_diff:
        print("All frozen parameters match bit for bit (max absolute difference = 0)")

    # PEFT changes module paths and inserts new parameters not present in the HF index.
    peft_cfg = LoraConfig(
        lora_alpha=16,
        lora_dropout=0.0,
        r=16,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, peft_cfg, autocast_adapter_dtype=True)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer or args.model, use_fast=True, trust_remote_code=args.trust_remote_code
    )
    inputs = tokenizer(args.test_text, return_tensors="pt", return_token_type_ids=False)
    with torch.no_grad():
        logits = model(**inputs.to(model.device)).logits
        if not torch.isfinite(logits).all():
            raise ValueError("Non-finite logits after restoring the compressed weights")
        print(f"Forward OK, logits sum = {logits.float().sum().item():.4f}")


if __name__ == "__main__":
    main()
