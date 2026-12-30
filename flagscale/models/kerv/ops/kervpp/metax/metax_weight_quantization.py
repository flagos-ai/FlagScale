# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.
# Adapted from KERV (MIT, Copyright (c) 2025 PineTreeWss).

"""Use the shared MACA weight-only runtime for UniVLA's Emu3 decoder."""

from . import require_maca
from .weight_only import apply_cpu_weight_only


def apply_metax_w8a16(model, execution: str = "reconstruct") -> dict:
    """Pack the policy on CPU before transferring it to the selected MACA device."""
    require_maca()
    return apply_cpu_weight_only(model, execution)
