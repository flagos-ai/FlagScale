# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.

"""KERV accelerator selection. Vendor runtimes are loaded only on request."""

from .base import resolve_device

__all__ = ["resolve_device"]
