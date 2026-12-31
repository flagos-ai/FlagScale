# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.
"""Check equivalent PPU vision patch projections across linear and Conv3d layouts."""

import torch
from torch import nn

from flagscale.models.megatron.qwen2_5_vl.vit_model import PatchEmbed


def test_patch_projection_linear_and_conv_layouts_produce_same_outputs_and_gradients():
    """The flattened HF patch projection and Megatron Conv3d must agree numerically."""
    channels, temporal, patch, hidden = 3, 2, 2, 5
    flat_dim = channels * temporal * patch * patch
    generator = torch.Generator().manual_seed(2718)
    weight = torch.randn(hidden, flat_dim, generator=generator, dtype=torch.float64)
    bias = torch.randn(hidden, generator=generator, dtype=torch.float64)

    linear = PatchEmbed(
        patch_size=patch,
        temporal_patch_size=temporal,
        in_channels=channels,
        embed_dim=hidden,
        bias=True,
    )
    linear.proj = nn.Linear(flat_dim, hidden, bias=True, dtype=torch.float64)
    linear.proj.weight.data.copy_(weight)
    linear.proj.bias.data.copy_(bias)

    conv = PatchEmbed(
        patch_size=patch,
        temporal_patch_size=temporal,
        in_channels=channels,
        embed_dim=hidden,
        bias=True,
    )
    conv.proj = nn.Conv3d(
        channels,
        hidden,
        kernel_size=(temporal, patch, patch),
        stride=(temporal, patch, patch),
        bias=True,
        dtype=torch.float64,
    )
    conv.proj.weight.data.copy_(weight.reshape(hidden, channels, temporal, patch, patch))
    conv.proj.bias.data.copy_(bias)

    tiles = torch.linspace(-1.25, 1.5, 4 * flat_dim, dtype=torch.float64).reshape(4, flat_dim)
    linear_tiles = tiles.clone().requires_grad_()
    conv_tiles = tiles.clone().requires_grad_()

    # Exercise both implementation paths explicitly. The PPU image's PyTorch version may select
    # only one path in forward(), but both layouts are used by supported model/runtime versions.
    linear_output = linear._forward_matmul(linear_tiles)
    conv_output = conv._forward_conv(conv_tiles)
    torch.testing.assert_close(linear_output, conv_output)
    assert linear_output.shape == (4, hidden)
    assert linear_output.dtype == conv_output.dtype == torch.float64

    linear_loss = linear_output.square().sum()
    conv_loss = conv_output.square().sum()
    linear_input_grad, linear_weight_grad = torch.autograd.grad(
        linear_loss, (linear_tiles, linear.proj.weight)
    )
    conv_input_grad, conv_weight_grad = torch.autograd.grad(
        conv_loss, (conv_tiles, conv.proj.weight)
    )
    torch.testing.assert_close(linear_input_grad, conv_input_grad)
    torch.testing.assert_close(linear_weight_grad, conv_weight_grad.reshape_as(weight))
