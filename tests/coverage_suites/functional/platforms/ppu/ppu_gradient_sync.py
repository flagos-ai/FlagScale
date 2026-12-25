# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.
"""Opt-in two-rank PyTorch DDP check for PPU, independent of Megatron DDP.

From the repository root, run:
    torchrun --standalone --nproc-per-node=2 -m tests.coverage_suites.functional.platforms.ppu.ppu_gradient_sync
Append ``--backend gloo`` for a CPU-only check.
"""

import argparse
import os
from contextlib import nullcontext
from copy import deepcopy
from datetime import timedelta

import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel


def check_step(device, microbatches):
    torch.manual_seed(42)
    reference = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 1))
    model = DistributedDataParallel(
        deepcopy(reference).to(device), device_ids=[device.index] if device.type == "cuda" else None
    )
    lr = 0.125
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, foreach=False)

    # Equal-sized shards make the average of local mean gradients the global mean.
    # Opposing targets prevent a local-only backward from matching the reference.
    inputs = torch.tensor(
        [[1.0, 0.0, 2.0, -1.0], [0.0, 1.0, 0.0, 1.0], [-1.0, 2.0, 1.0, 0.0], [1.0, 1.0, -1.0, 2.0]]
    )
    targets = torch.tensor([[2.0], [3.0], [-2.0], [-3.0]])
    (reference(inputs) - targets).square().mean().backward()
    rank = dist.get_rank()
    local_inputs = inputs.chunk(2)[rank].to(device)
    local_targets = targets.chunk(2)[rank].to(device)
    # Delay the all-reduce until the last microbatch. The reference still uses
    # the whole batch, so an omitted shard or wrong loss scale changes the result.
    for i, (x, y) in enumerate(
        zip(local_inputs.chunk(microbatches), local_targets.chunk(microbatches), strict=True)
    ):
        with model.no_sync() if i + 1 < microbatches else nullcontext():
            loss = (model(x) - y).square().mean() / microbatches
            loss.backward()

    expected = dict(reference.named_parameters())
    for name, param in model.module.named_parameters():
        torch.testing.assert_close(
            param.grad.cpu(), expected[name].grad, msg=f"rank={rank}: {name} gradient mismatch"
        )
    optimizer.step()
    for name, param in model.module.named_parameters():
        initial = expected[name]
        torch.testing.assert_close(
            param.detach().cpu(),
            initial.detach() - lr * initial.grad,
            msg=f"rank={rank}: {name} SGD update mismatch",
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("nccl", "gloo"), default="nccl")
    args = parser.parse_args()
    if int(os.environ.get("WORLD_SIZE", "0")) != 2:
        parser.error("launch with torchrun --standalone --nproc-per-node=2")

    device = torch.device("cpu")
    if args.backend == "nccl":
        # PPU exposes the CUDA device API and the NCCL backend through PCCL.
        from flagscale.platforms.platform_cuda import PlatformCUDA

        platform = PlatformCUDA()
        local_rank = int(os.environ["LOCAL_RANK"])
        platform.set_device(local_rank)
        device = platform.device(local_rank)

    dist.init_process_group(args.backend, timeout=timedelta(seconds=120))
    try:
        for microbatches in (1, 2):
            check_step(device, microbatches)
            print(
                f"rank={dist.get_rank()} {args.backend} microbatches={microbatches}: "
                "DDP gradients and SGD update PASS",
                flush=True,
            )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
