"""Compress Hugging Face model parameters into a MemRift weight directory."""

import argparse
import json
import time
from pathlib import Path

import torch
import zstandard as zstd
from transformers import AutoModelForCausalLM

from flagscale.compress.memrift import ops as fs_sp
from flagscale.compress.memrift.format import write_compressed_weight


@torch.no_grad()
def prepare_weights(model, outdir, level):
    """Use the unwrapped model's names, including all frozen base parameters."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    compressor = zstd.ZstdCompressor(level=level)
    index = []
    start = time.perf_counter()
    for name, param in model.named_parameters():
        filename = f"{len(index):06}.bin"
        path = outdir / filename
        if param.dtype in (torch.bfloat16, torch.float32):
            stream = torch.cuda.current_stream(param.device)
            cpu_exp, sm_bits = fs_sp.split(param.contiguous(), stream.cuda_stream)
            stream.synchronize()
            compressed = compressor.compress(cpu_exp.numpy())
            write_compressed_weight(path, sm_bits.cpu().numpy(), compressed, param.numel())
            del cpu_exp, sm_bits, compressed
            scheme = "split_zstd"
        else:
            torch.save(param.detach().cpu(), path)
            scheme = "raw_torch"
        index.append(
            dict(
                name=name,
                file=filename,
                shape=list(param.shape),
                dtype=str(param.dtype).removeprefix("torch."),
                scheme=scheme,
            )
        )

    with (outdir / "index.json").open("w") as f:
        json.dump(index, f)
    print(f"Wrote {len(index)} tensors to {outdir} in {time.perf_counter() - start:.3f} s")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="/opt/models/hf/Mistral-7B-v0.1")
    parser.add_argument("--outdir", default="./zstd_comped_weights")
    parser.add_argument("--level", type=int, default=1)
    parser.add_argument(
        "--trust-remote-code", action="store_true", help="Allow custom HF model code"
    )
    args = parser.parse_args()
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
        trust_remote_code=args.trust_remote_code,
    )
    prepare_weights(model, args.outdir, args.level)


if __name__ == "__main__":
    main()
