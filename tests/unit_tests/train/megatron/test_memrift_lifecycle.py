# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Exercise the Megatron integration without allocating CUDA tensors."""

from types import SimpleNamespace

import pytest
from torch import nn

from megatron.training import async_utils, training_memrift

from flagscale.compress.memrift import memory_profiler, train_hooks


@pytest.fixture
def lifecycle(monkeypatch):
    options = SimpleNamespace(
        memrift_enable=True,
        memrift_weight_enable=True,
        memrift_profile_memory=True,
        async_save=True,
    )
    events = []
    model = nn.Linear(2, 2)
    loader = SimpleNamespace(
        model=model,
        released_params={id(model.weight)},
        materialize_all_layers=lambda: events.append("materialize"),
        release_all_layers=lambda: events.append("release"),
    )
    other_loader = SimpleNamespace(
        model=nn.Linear(2, 2), release_all_layers=lambda: events.append("other model")
    )
    profiler = SimpleNamespace(
        on_iter_start=lambda: events.append("start"), on_iter_end=lambda: events.append("end")
    )
    monkeypatch.setattr(training_memrift, "get_args", lambda: options)
    monkeypatch.setattr(train_hooks, "_LOADERS", [loader, other_loader])
    monkeypatch.setattr(memory_profiler, "get_memory_profiler", lambda: profiler)
    monkeypatch.setattr(
        async_utils, "maybe_finalize_async_save", lambda blocking: events.append(("wait", blocking))
    )
    return options, events, [nn.Sequential(model)]


@pytest.mark.parametrize("fail", [False, True])
def test_skipped_or_failed_step_releases_only_its_own_model(lifecycle, fail):
    _, events, model = lifecycle

    @training_memrift.with_memrift_step
    def step(forward_step_func, data_iterator, model, iteration):
        events.append(("step", iteration))
        if fail:
            raise RuntimeError("failed step")
        return "skipped"

    if fail:
        with pytest.raises(RuntimeError, match="failed step"):
            step(None, None, model, iteration=7)
    else:
        assert step(None, None, model, iteration=7) == "skipped"
    assert events == ["start", ("step", 7), "end", "release"]


@pytest.mark.parametrize("fail", [False, True])
def test_checkpoint_waits_for_writer_before_releasing_weights(lifecycle, fail):
    _, events, model = lifecycle

    @training_memrift.with_memrift_checkpoint
    def save(iteration, model):
        events.append(("save", iteration))
        if fail:
            raise RuntimeError("failed save")
        return "saved"

    if fail:
        with pytest.raises(RuntimeError, match="failed save"):
            save(iteration=2, model=model)
    else:
        assert save(2, model) == "saved"
    assert events == ["materialize", ("save", 2), ("wait", True), "release"]


def test_disabled_or_activation_only_runs_do_not_materialize_weights(lifecycle):
    options, events, model = lifecycle
    step = training_memrift.with_memrift_step(lambda *args: events.append("step"))
    save = training_memrift.with_memrift_checkpoint(lambda *args: events.append("save"))
    options.memrift_enable = False
    step(None, None, model)
    save(1, model)
    assert events == ["step", "save"]

    events.clear()
    options.memrift_enable = True
    options.memrift_weight_enable = False
    step(None, None, model)
    save(2, model)
    assert events == ["start", "step", "end", "save"]


def test_optimizer_rejects_streamed_parameters(lifecycle):
    _, _, model = lifecycle
    layer = model[0][0]
    optimizer = SimpleNamespace(param_groups=[{"params": [layer.bias]}])
    train_hooks.validate_memrift_optimizer(model, optimizer)
    optimizer.param_groups[0]["params"].append(layer.weight)
    with pytest.raises(RuntimeError, match="frozen base parameters"):
        train_hooks.validate_memrift_optimizer(model, optimizer)


def test_finalize_rebinds_replaced_parameters_and_storage(monkeypatch):
    from flagscale.compress.memrift.activation_compression import DecoderLayerWrapper

    layer = nn.Linear(4, 4)
    layer.weight.requires_grad_(False)
    wrapper = DecoderLayerWrapper(layer, compressor=None, use_async=False)
    wrapper.skip_storage_ptrs = {layer.bias.untyped_storage().data_ptr()}
    group = SimpleNamespace(target_module=layer, target_attr="weight")
    prefetched = []
    loader = SimpleNamespace(
        model=wrapper,
        layer2groups={"0": [group]},
        released_params={id(layer.weight)},
        prefetch_initial_layers=lambda: prefetched.append(id(layer.weight)),
    )
    monkeypatch.setattr(train_hooks, "_LOADERS", [loader])
    old_weight, old_bias = layer.weight, layer.bias
    layer.weight = nn.Parameter(old_weight.detach().clone(), requires_grad=False)
    layer.bias = nn.Parameter(old_bias.detach().clone())
    train_hooks.finalize_memrift_injection([nn.Sequential(wrapper)])
    assert loader.released_params == {id(layer.weight)}
    assert wrapper.skip_storage_ptrs == {layer.bias.untyped_storage().data_ptr()}
    assert prefetched == [id(layer.weight)]


def test_checkpoint_releases_weights_when_async_writer_raises(lifecycle, monkeypatch):
    _, events, model = lifecycle

    def fail(blocking):
        assert blocking
        raise RuntimeError("failed writer")

    monkeypatch.setattr(async_utils, "maybe_finalize_async_save", fail)
    save = training_memrift.with_memrift_checkpoint(lambda *args: events.append("save"))
    with pytest.raises(RuntimeError, match="failed writer"):
        save(1, model)
    assert events == ["materialize", "save", "release"]
