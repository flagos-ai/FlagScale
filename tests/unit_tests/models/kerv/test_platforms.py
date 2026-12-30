# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.

"""Check KERV++ operator dispatch through FlagScale without vendor devices."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from flagscale.models.kerv.ops.kervpp import ascend, load_worker_ops, metax, moore
from flagscale.platforms import PlatformBase, platform_manager


@pytest.fixture
def platforms(monkeypatch):
    devices = {}
    for kind in ("npu", "cuda", "musa"):
        platform = Mock(spec=PlatformBase)
        platform.name.return_value = kind
        platform.device_count.return_value = 2
        platform.device.return_value = SimpleNamespace(type=kind)
        devices[kind] = platform
    monkeypatch.setattr(platform_manager, "_current_platform", None)
    monkeypatch.setattr(platform_manager, "PLATFORMS", devices)
    monkeypatch.setattr(torch.version, "maca", "mock", raising=False)
    return devices


@pytest.mark.parametrize("kind,ops", [("npu", ascend), ("cuda", metax), ("musa", moore)])
def test_worker_uses_flagscale_device(platforms, monkeypatch, kind, ops):
    monkeypatch.setenv("FS_PLATFORM", kind)
    device, backend = load_worker_ops(1)
    assert backend is ops
    assert device is platforms[kind].device.return_value
    platforms[kind].device.assert_called_once_with(1)
    platforms[kind].set_device.assert_called_once_with(1)
    for other in platforms.values():
        other.is_available.assert_not_called()
        if other is not platforms[kind]:
            other.set_device.assert_not_called()


def test_worker_uses_existing_platform_instance(platforms, monkeypatch):
    monkeypatch.delenv("FS_PLATFORM", raising=False)
    platform_manager.set_platform(platforms["musa"])
    _, ops = load_worker_ops(0)
    assert ops is moore


def test_cuda_without_maca_never_installs_metax_ops(platforms, monkeypatch):
    monkeypatch.setenv("FS_PLATFORM", "cuda")
    monkeypatch.delattr(torch.version, "maca")
    with pytest.raises(RuntimeError, match="MACA"):
        load_worker_ops(0)
    platforms["cuda"].set_device.assert_not_called()


@pytest.mark.parametrize("index", [-1, 2, False, 0.5])
def test_device_bounds(platforms, monkeypatch, index):
    monkeypatch.setenv("FS_PLATFORM", "npu")
    with pytest.raises(ValueError, match="device_index"):
        load_worker_ops(index)
    platforms["npu"].set_device.assert_not_called()


def test_unavailable_platform_error_comes_from_flagscale(platforms, monkeypatch):
    monkeypatch.setenv("FS_PLATFORM", "unknown")
    with pytest.raises(ValueError, match="FS_PLATFORM"):
        load_worker_ops(0)
