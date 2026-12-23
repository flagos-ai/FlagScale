# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.

"""Exercise device selection without installing any vendor extension."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from flagscale.models.kerv.platforms import base, resolve_device


@pytest.fixture
def devices(monkeypatch):
    runtime = Mock()
    runtime.device_count.return_value = 2
    runtime.is_available.return_value = True
    torch = SimpleNamespace(
        version=SimpleNamespace(maca="test"), cuda=runtime, device=lambda kind, i: (kind, i)
    )

    def register(extension):
        setattr(torch, {"torch_npu": "npu", "torch_musa": "musa"}[extension], runtime)

    imports = Mock(side_effect=register)
    monkeypatch.setattr(base, "importlib", SimpleNamespace(import_module=imports))
    monkeypatch.setattr(base, "torch", torch)
    return runtime, imports


@pytest.mark.parametrize(
    "platform,kind,extension",
    [("ascend", "npu", "torch_npu"), ("metax", "cuda", None), ("moore", "musa", "torch_musa")],
)
def test_selects_only_requested_extension(devices, platform, kind, extension):
    runtime, imports = devices
    assert resolve_device(platform, 1) == (kind, 1)
    if extension:
        imports.assert_called_once_with(extension)
    else:
        imports.assert_not_called()
    runtime.set_device.assert_called_once_with(1)


def test_metax_requires_maca(devices):
    runtime, _ = devices
    del base.torch.version.maca
    with pytest.raises(RuntimeError, match="MACA"):
        resolve_device("metax")
    runtime.set_device.assert_not_called()


def test_missing_extension_and_invisible_device(devices):
    runtime, imports = devices
    imports.side_effect = ImportError("vendor SDK unavailable")
    with pytest.raises(RuntimeError, match="torch_musa"):
        resolve_device("moore")
    runtime.is_available.return_value = False
    with pytest.raises(RuntimeError, match="No visible"):
        resolve_device("metax")
    runtime.set_device.assert_not_called()


@pytest.mark.parametrize("index", [-1, 2, False, 0.5])
def test_device_bounds(devices, index):
    with pytest.raises(ValueError, match="device_index"):
        resolve_device("ascend", index)
    devices[0].set_device.assert_not_called()


def test_unknown_backend_rejected_before_loading(devices):
    with pytest.raises(ValueError, match="Unknown KERV platform"):
        resolve_device("cuda")
    devices[1].assert_not_called()
