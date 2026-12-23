# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.

"""MemRift correctness tests. CUDA tests require the optional split/merge extension."""

from pathlib import Path

import pytest
import torch
from hydra import compose, initialize_config_dir
from torch import nn

from flagscale.compress.memrift import megatron_dynamic_loader as loader, ops
from flagscale.compress.memrift.activation_compression import (
    DecoderLayerWrapper,
    activation_compression_context,
)
from flagscale.compress.memrift.async_compressor import AsyncCompressor

ROOT = Path(__file__).resolve().parents[4]


@pytest.fixture
def cuda_kernel():
    if not torch.cuda.is_available() or not ops.is_available():
        pytest.skip("Build the optional MemRift CUDA extension to run this test")
    pytest.importorskip("zstandard")


@pytest.mark.parametrize("model", ["aquila2_7b", "llama31_8b"])
def test_hydra_example(model):
    from flagscale.runner.runner_factory import RunnerFactory

    with initialize_config_dir(version_base=None, config_dir=str(ROOT / "examples/memrift/conf")):
        conf = compose(config_name=f"train_{model}_mock")
    assert RunnerFactory.get_launcher(conf.experiment.runner.get("type", "ssh"))
    assert conf.train.model.memrift_weight_enable
    assert conf.train.model.memrift_activation_enable
    assert conf.train.model.peft_type == "lora"
    assert (ROOT / conf.experiment.task.entrypoint).is_file()


@pytest.mark.parametrize("groups", [2, 4])
def test_qkv_order(groups):
    # 4 query heads, 2 source KV heads, head size 2. Dense targets repeat complete KV heads.
    q = torch.arange(8).view(-1, 1).expand(-1, 8).contiguous()
    k = torch.tensor([10, 11, 20, 21]).view(-1, 1).expand(-1, 8).contiguous()
    v = k + 20
    group = loader.MergedWeightGroup(
        "self_attention.linear_qkv",
        0,
        target_shape=(8 + 4 * groups, 8),
        num_attention_heads=4,
        num_query_groups=groups,
        hidden_size=8,
        kv_channels=2,
        group_query_attention=groups == 2,
    )
    out = loader._materialize_qkv_megatron_order(group, q, k, v)
    expected = torch.cat(
        [
            q.reshape(groups, -1, 8),
            k.view(2, 2, 8).repeat_interleave(groups // 2, dim=0),
            v.view(2, 2, 8).repeat_interleave(groups // 2, dim=0),
        ],
        dim=1,
    ).reshape(-1, 8)
    assert torch.equal(out, expected), (
        f"{(out != expected).sum().item()}/{out.numel()} elements differ"
    )


def test_dense_attention_ignores_unused_cli_group_count():
    # Megatron defaults --num-query-groups to one even without --group-query-attention.
    q, k, v = torch.arange(3 * 8 * 8).reshape(3, 8, 8)
    group = loader.MergedWeightGroup(
        "self_attention.linear_qkv",
        0,
        target_shape=(24, 8),
        num_attention_heads=4,
        num_query_groups=1,
        group_query_attention=False,
        hidden_size=8,
        kv_channels=2,
    )
    actual = loader._materialize_qkv_megatron_order(group, q, k, v)
    expected = torch.stack([x.reshape(4, 2, 8) for x in (q, k, v)], dim=1).reshape(24, 8)
    assert torch.equal(actual, expected)


class CheckpointLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attention = nn.Module()
        self.self_attention.linear_qkv = nn.Linear(4, 12)
        self.self_attention.linear_proj = nn.Linear(4, 4)
        self.mlp = nn.Module()
        self.mlp.linear_fc1 = nn.Linear(4, 8)
        self.mlp.linear_fc2 = nn.Linear(8, 4)


@pytest.mark.parametrize("strict", [True, False])
def test_activation_only_checkpoint(strict):
    # A checkpoint must also load into an ordinary, unwrapped model.
    src = nn.Sequential(DecoderLayerWrapper(CheckpointLayer(), None, False))
    dst = nn.Sequential(DecoderLayerWrapper(CheckpointLayer(), None, False))
    plain = nn.Sequential(CheckpointLayer())
    for model in (dst, plain):
        state = src.state_dict()
        status = model.load_state_dict(state, strict=strict)
        assert not status.missing_keys and not status.unexpected_keys
        for key, value in model.state_dict().items():
            assert torch.equal(state[key], value), key


def test_wrapper_exposes_megatron_layer_metadata():
    layer = CheckpointLayer()
    layer.layer_number = 3
    wrapper = DecoderLayerWrapper(layer, None, False)
    assert wrapper.layer_number == 3
    assert wrapper.self_attention is layer.self_attention
    assert list(map(id, wrapper.parameters())) == list(map(id, layer.parameters()))


def test_checkpoint_key_collision_is_rejected():
    wrapper = DecoderLayerWrapper(nn.Linear(3, 4), None, False)
    state = wrapper.state_dict()
    state["layer.weight"] = state["weight"].clone()
    with pytest.raises(RuntimeError, match="collision"):
        wrapper.load_state_dict(state)


@pytest.mark.usefixtures("cuda_kernel")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("split", ["split", "split_copy"])
@pytest.mark.parametrize("layout", ["odd", "transpose", "slice", "four_d", "bit_patterns"])
def test_cuda_roundtrip(dtype, split, layout):
    assert ops.is_available(), ops._load_error
    x = torch.randn(17, 19, device="cuda", dtype=dtype)
    if layout == "transpose":
        x = x.t()
    elif layout == "slice":
        x = x[1:14:2, 2:15:2]
    elif layout == "four_d":
        x = torch.randn(2, 3, 4, 7, device="cuda", dtype=dtype).permute(1, 0, 3, 2)
    elif layout == "bit_patterns":
        if dtype == torch.bfloat16:
            x = torch.arange(65536, device="cuda", dtype=torch.int32).to(torch.int16).view(dtype)
        else:
            x = torch.randint(-(2**31), 2**31 - 1, (65536,), dtype=torch.int32, device="cuda").view(
                dtype
            )
    s = torch.cuda.current_stream()
    parts = getattr(ops, split)(x, s.cuda_stream)
    s.synchronize()
    out = ops.merge(
        parts[0],
        parts[1],
        list(x.shape),
        list(x.stride()),
        x.storage_offset(),
        dtype,
        s.cuda_stream,
    )
    s.synchronize()
    assert x.stride() == out.stride() and x.storage_offset() == out.storage_offset()
    assert torch.equal(out.contiguous().view(torch.uint8), x.contiguous().view(torch.uint8))


@pytest.mark.usefixtures("cuda_kernel")
@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_backward_gradients(dtype, async_mode):
    comp = AsyncCompressor(2, 2, 2, 1, async_mode)
    x = torch.randn(17, 19, device="cuda", dtype=dtype, requires_grad=True)

    def loss(z):
        y = (z * 2).t()[1::2, :]
        return (y.sin() * y.square()).float().mean()

    try:
        baseline = torch.autograd.grad(loss(x), x)[0]
        with activation_compression_context(comp, use_async=async_mode):
            val = loss(x)
        got = torch.autograd.grad(val, x)[0]
        torch.testing.assert_close(got, baseline, rtol=0, atol=0)
    finally:
        comp.shutdown()


def test_five_dimensional_activation(cuda_kernel):
    x = torch.randn(2, 3, 4, 5, 6, device="cuda", requires_grad=True)
    with activation_compression_context(zstd_level=1):
        loss = (x * 2).square().sum()
    loss.backward()
    torch.testing.assert_close(x.grad, 8 * x)


def test_offline_roundtrip(cuda_kernel, tmp_path):
    pytest.importorskip("peft")
    from flagscale.compress.memrift.offline_comp.prepare_weight import prepare_weights
    from flagscale.compress.memrift.offline_comp.restore_from_compressed import restore_weights

    src = nn.Module()
    src.model = nn.Module()
    src.model.embed_tokens = nn.Embedding(13, 7, dtype=torch.bfloat16, device="cuda")
    src.lm_head = nn.Linear(7, 13, dtype=torch.float32, device="cuda")
    expected = {name: param.detach().cpu().clone() for name, param in src.named_parameters()}
    prepare_weights(src, tmp_path, 1)
    dst = src.cpu()
    with torch.no_grad():
        for param in dst.parameters():
            param.zero_()
    assert restore_weights(dst, tmp_path) == len(expected)
    for key, param in dst.named_parameters():
        assert torch.equal(param, expected[key])


def constant_param(shape=(128, 128), exp=127):
    import zstandard as zstd

    n = shape[0] * shape[1]
    return loader.CompressedParam(
        shape,
        torch.zeros(n, dtype=torch.uint8),
        zstd.ZstdCompressor().compress(bytes([exp]) * n),
        torch.bfloat16,
        torch.device("cuda", torch.cuda.current_device()),
    )


def test_callback(cuda_kernel):
    comp = AsyncCompressor(1, 1, 1, 1, True)
    cp = constant_param()
    received = []
    try:
        comp.materialize_async(
            cp.exp_mv, cp._sm_gpu, cp.orig_shape, cp._dtype, callback=received.append
        ).result(timeout=10)
        assert len(received) == 1 and received[0].eq(1).all()
    finally:
        comp.shutdown()


@pytest.mark.parametrize("deep", [False, True])
def test_backward_prefetch_wait(monkeypatch, deep, cuda_kernel):
    # Use the actual weight prefetch worker. Delay only its stream to force a pending event.
    monkeypatch.setattr(loader, "_DEEP_ASYNC", deep)
    comp = AsyncCompressor(1, 1, 1, 1, True)
    cp = constant_param()
    linear = nn.Linear(128, 128, device="cuda", dtype=torch.bfloat16, bias=False).requires_grad_(
        False
    )
    linear.weight.data = torch.empty(0, device="cuda", dtype=torch.bfloat16)
    group = loader.MergedWeightGroup("mlp.linear_fc2", 0, {"single": cp}, linear)
    try:
        # Warm the kernel and allocators before delaying the producer stream.
        w, ev, buf = comp.materialize_async(cp.exp_mv, cp._sm_gpu, cp.orig_shape, cp._dtype).result(
            10
        )
        ev.synchronize()
        w.zero_()
        torch.cuda.synchronize()
        del w, buf
        with torch.cuda.stream(comp.h2d_stream):
            torch.cuda._sleep(180000000)
        cp._prefetch_future = comp.materialize_async(
            cp.exp_mv, cp._sm_gpu, cp.orig_shape, cp._dtype
        )
        weight = loader.unpack_weight_for_backward(group)
        read = weight.clone()
        torch.cuda.synchronize()

        assert weight.eq(1).all()
        assert torch.equal(read, weight), (
            f"stale elements {(read != weight).sum().item()}/{weight.numel()}"
        )
    finally:
        torch.cuda.synchronize()
        loader._clear_param_group(group)
        loader.reset_bwd_tracking()
        comp.shutdown()


@pytest.mark.parametrize("deep", [False, True])
def test_fc1_pinned_buffer_lifetime(monkeypatch, deep, cuda_kernel):
    monkeypatch.setattr(loader, "_DEEP_ASYNC", deep)
    shape = (512, 512)
    group = loader.MergedWeightGroup(
        "mlp.linear_fc1", 0, {"gate": constant_param(shape, 127), "up": constant_param(shape, 128)}
    )
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        warm = loader._materialize_group_tensor(group)
        stream.synchronize()
        del warm
        torch.cuda._sleep(180000000)
        actual = loader._materialize_group_tensor(group)
        # Simulate the next two weights reusing pinned host memory, no manual aliasing.
        buffers = [torch.empty(shape, dtype=torch.uint8, pin_memory=True) for _ in range(2)]
        for b in buffers:
            b.zero_()
        stream.synchronize()
    correct = torch.cat(
        [
            torch.ones(shape, device="cuda", dtype=torch.bfloat16),
            torch.full(shape, 2.0, device="cuda", dtype=torch.bfloat16),
        ]
    )

    assert torch.equal(correct, actual), (
        f"wrong elements {(actual != correct).sum().item()}/{correct.numel()}"
    )


@pytest.mark.parametrize(
    "payload", [b"", (3).to_bytes(8, "little"), (4).to_bytes(8, "little") + b"x"]
)
def test_reject_invalid_weight_before_streaming(tmp_path, payload):
    import json

    entry = dict(
        name="model.embed_tokens.weight",
        shape=[2, 2],
        scheme="split_zstd",
        dtype="bfloat16",
        file="weight.bin",
    )
    (tmp_path / "index.json").write_text(json.dumps([entry]))
    (tmp_path / "weight.bin").write_bytes(payload)
    dynamic = loader.MegatronDynamicLoader(nn.Module(), str(tmp_path), torch.device("cpu"))
    with pytest.raises(ValueError, match="numel mismatch|Truncated"):
        dynamic.load_weights()
