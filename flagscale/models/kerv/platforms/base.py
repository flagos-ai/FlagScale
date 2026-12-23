# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.

"""Select a single visible accelerator for the current KERV worker."""

from __future__ import annotations

import importlib

import torch

# MACA exposes torch.cuda. Checking the device type alone would also allow
# CUDA or ROCm workers to run an incompatible MetaX kernel.
_RUNTIMES = {
    "ascend": ("npu", "torch_npu"),
    "metax": ("cuda", None),
    "moore": ("musa", "torch_musa"),
}


def resolve_device(platform: str, device_index: int = 0) -> torch.device:
    """Register the selected backend and bind the worker to a logical device.

    Indices are relative to the devices visible to this process. Some operations
    in third-party VLA implementations allocate on the current device.
    """
    if platform not in _RUNTIMES:
        raise ValueError(f"Unknown KERV platform {platform!r}. Choose from {tuple(_RUNTIMES)}")
    if type(device_index) is not int or device_index < 0:
        raise ValueError("device_index must be a nonnegative integer")
    kind, extension = _RUNTIMES[platform]
    if extension:
        try:
            importlib.import_module(extension)
        except (ImportError, OSError) as exc:
            raise RuntimeError(
                f"KERV on {platform} requires {extension} compatible with the installed PyTorch"
            ) from exc
    elif not getattr(torch.version, "maca", None):
        raise RuntimeError("MetaX requires the MACA build of PyTorch (torch.version.maca)")
    runtime = getattr(torch, kind, None)
    if runtime is None or not runtime.is_available():
        raise RuntimeError(f"No visible {platform} accelerator for KERV")
    if device_index >= runtime.device_count():
        raise ValueError(f"device_index {device_index} exceeds the visible {platform} device range")
    runtime.set_device(device_index)
    return torch.device(kind, device_index)
