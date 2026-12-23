# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.

"""MemRift lifecycle hooks for the shared Megatron training loop.

Only import compression code when requested: standard training and CPU-only
tools must work without the CUDA extension or compression dependencies.
"""

from functools import wraps

from .global_vars import get_args


def with_memrift_step(step):
    """Include optimizer work in profiling and release weights on every exit."""

    @wraps(step)
    def wrapped(forward_step_func, data_iterator, model, *args, **kwargs):
        options = get_args()
        if not getattr(options, "memrift_enable", False):
            return step(forward_step_func, data_iterator, model, *args, **kwargs)

        loaders = ()
        if getattr(options, "memrift_weight_enable", False):
            from flagscale.compress.memrift.train_hooks import _memrift_loaders_for_model

            loaders = _memrift_loaders_for_model(model)

        profiler = None
        if getattr(options, "memrift_profile_memory", False):
            from flagscale.compress.memrift.memory_profiler import get_memory_profiler

            profiler = get_memory_profiler()

        try:
            if profiler is not None:
                profiler.on_iter_start()
            try:
                # DecoderLayerWrapper installs saved_tensors_hooks per layer.
                return step(forward_step_func, data_iterator, model, *args, **kwargs)
            finally:
                if profiler is not None:
                    profiler.on_iter_end()
        finally:
            for loader in loaders:
                loader.release_all_layers()

    return wrapped


def with_memrift_checkpoint(save):
    """Keep streamed parameters materialized until the checkpoint writer finishes."""

    @wraps(save)
    def wrapped(iteration, model, *args, **kwargs):
        options = get_args()
        if not (
            getattr(options, "memrift_enable", False)
            and getattr(options, "memrift_weight_enable", False)
        ):
            return save(iteration, model, *args, **kwargs)

        from flagscale.compress.memrift.train_hooks import (
            finish_memrift_checkpoint_save,
            prepare_memrift_checkpoint_io,
        )

        loaders = prepare_memrift_checkpoint_io(model)
        try:
            return save(iteration, model, *args, **kwargs)
        finally:
            try:
                if getattr(options, "async_save", False):
                    from .async_utils import maybe_finalize_async_save

                    maybe_finalize_async_save(blocking=True)
            finally:
                finish_memrift_checkpoint_save(loaders)

    return wrapped


# Keep the original MemRift imports usable without maintaining a separate copy
# of the training loop. Defer imports because training uses the decorators above.
def pretrain(*args, **kwargs):
    from .training import pretrain as run

    return run(*args, **kwargs)


def get_model(*args, **kwargs):
    from .training import get_model as build

    return build(*args, **kwargs)
