# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Broad pytest discovery must not import optional dependencies."""

import importlib.util
import os
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]
_ALLOWED = frozenset(os.environ.get("FLAGSCALE_COVERAGE_TARGETS", "").split())


# Enflame coverage workers start with -S. Restore the image's TE bootstrap
# after coverage starts, before collecting modules that import Transformer Engine.
if (
    _ALLOWED
    and os.environ.get("FLAGSCALE_TEST_PLATFORM") == "enflame"
    and importlib.util.find_spec("enflame_te_bootstrap") is not None
):
    importlib.import_module("enflame_te_bootstrap")


def pytest_ignore_collect(collection_path, config):
    relative = collection_path.relative_to(_ROOT).as_posix()
    if not any(path == relative or path.startswith(relative + "/") for path in _ALLOWED):
        return True
    return None


@pytest.hookimpl(tryfirst=True)
def pytest_pycollect_makemodule(module_path, parent):
    # Explicit paths can bypass ignore_collect, including a user's direct pytest invocation.
    if module_path.relative_to(_ROOT).as_posix() not in _ALLOWED:
        raise pytest.UsageError("Run registered suites through the coverage planner")
