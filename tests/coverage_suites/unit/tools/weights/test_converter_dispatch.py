# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Verify checkpoint conversion routing without creating worker processes."""

import importlib.util
import sys
from unittest.mock import Mock

import pytest

from tools.checkpoint import utils


@pytest.fixture
def converter(monkeypatch):
    # The standalone script imports its sibling by the unqualified name.
    monkeypatch.setitem(sys.modules, "utils", utils)
    spec = importlib.util.find_spec("tools.checkpoint.convert")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "mp", Mock())
    return module


@pytest.mark.parametrize(
    "models", [["llama"], ["mistral", "mixtral"], ["llama", "glm5"], ["qwen3", "glm5", "llama"]]
)
def test_loader_and_saver_share_queue_but_have_independent_model_types(
    converter, monkeypatch, models
):
    loader, saver = Mock(), Mock()
    monkeypatch.setitem(sys.modules, "loader_mcore", loader)
    monkeypatch.setitem(sys.modules, "saver_transformers", saver)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "convert",
            "--model-type",
            *models,
            "--load-dir",
            "input",
            "--save-dir",
            "output",
            "--saver",
            "transformers",
            "--max-queue-size",
            "3",
            "--skip-mtp",
        ],
    )
    process = converter.mp.Process
    if len(models) > 2 or models == ["llama", "glm5"]:
        with pytest.raises(ValueError if len(models) > 2 else AssertionError):
            converter.main()
        process.assert_not_called()
        loader.load_checkpoint.assert_not_called()
        return
    converter.main()
    converter.mp.Queue.assert_called_once_with(maxsize=3)
    process.return_value.start.assert_called_once_with()
    process.return_value.join.assert_called_once_with()
    assert process.call_args.kwargs["target"] is saver.save_checkpoint
    write_queue, write_args = process.call_args.kwargs["args"]
    read_queue, read_args = loader.load_checkpoint.call_args.args
    assert read_queue is write_queue is converter.mp.Queue.return_value
    assert read_args is not write_args
    assert (read_args.model_type, write_args.model_type) == (models[0], models[-1])
    assert read_args.skip_mtp and write_args.skip_mtp
    assert read_args.load_dir == "input" and write_args.save_dir == "output"


def test_plugin_fallback_requires_argument_registration(converter, monkeypatch):
    imports = Mock(
        side_effect=[ModuleNotFoundError(), object(), ModuleNotFoundError(), ModuleNotFoundError()]
    )
    monkeypatch.setattr(converter, "importlib", Mock(import_module=imports))
    with pytest.raises(SystemExit, match="not a plugin"):
        converter.load_plugin("loader", "custom")
    with pytest.raises(SystemExit, match="Unable to load"):
        converter.load_plugin("saver", "missing")
    assert [c.args[0] for c in imports.call_args_list] == [
        "loader_custom",
        "custom",
        "saver_missing",
        "missing",
    ]
