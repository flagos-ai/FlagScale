# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.

"""KERV++ operators for the device selected by FlagScale."""


def load_worker_ops(device_index: int):
    """Bind the worker through FlagScale and load only the matching KERV operators."""
    from flagscale.platforms import get_platform

    platform = get_platform()
    if type(device_index) is not int or not 0 <= device_index < platform.device_count():
        raise ValueError(f"Invalid device_index for {platform.name()}: {device_index!r}")

    device = platform.device(device_index)
    if device.type == "npu":
        from . import ascend as ops
    elif device.type == "musa":
        from . import moore as ops
    elif device.type == "cuda":
        from . import metax as ops

        # MACA shares the CUDA device type with other PyTorch builds.
        ops.require_maca()
    else:
        raise ValueError(f"KERV++ has no operators for {device.type}")

    platform.set_device(device_index)
    return device, ops
