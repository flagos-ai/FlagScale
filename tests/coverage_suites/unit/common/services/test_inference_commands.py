# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Verify the exact launch boundary without starting external inference servers."""

from unittest.mock import Mock

import pytest
from omegaconf import OmegaConf

from flagscale.serve import run_inference_engine as engine
from flagscale.serve.args_mapping.mapping_funcs import llama_cpp as llama


@pytest.fixture
def process(monkeypatch):
    launch = Mock()
    launch.return_value.communicate.return_value = (None, None)
    launch.return_value.returncode = 17
    monkeypatch.setattr(engine.subprocess, "Popen", launch)
    monkeypatch.setattr(engine.serve, "load_args", lambda: None)
    monkeypatch.setattr(engine, "get_free_port", lambda: 8119)
    return launch


@pytest.mark.parametrize("backend", ["vllm", "llama_cpp", "sglang"])
def test_engine_selection_and_argument_precedence(backend, tmp_path, monkeypatch, process):
    folder = tmp_path / "model directory"
    weights = folder / "shards" / "model.GGUF"
    weights.parent.mkdir(parents=True)
    weights.touch()
    model = {
        "serve_id": "chat",
        "engine": "ignored",
        "engine_args": {"model": str(folder)},
        "engine_args_specific": {
            "vllm": {"model": "stale", "port": 8088},
            "llama_cpp": {"threads": 7},
            "sglang": {"dist-init-addr": "stale:1234"},
        },
    }
    cfg = OmegaConf.create(
        {
            "serve": [{}, model],
            "experiment": {
                "task": {"backend": backend},
                "runner": {"nnodes": 3, "master_addr": "master", "master_port": 12345},
            },
        }
    )
    monkeypatch.setattr(engine.serve, "task_config", cfg)
    monkeypatch.setattr(engine, "check_port_occupied", lambda host, port: False)
    engine.main()
    process.assert_called_once()
    process.return_value.communicate.assert_called_once_with()
    cmd = process.call_args.args[0]
    assert "stale" not in cmd and "stale:1234" not in cmd
    if backend == "vllm":
        assert cmd[:3] == ["vllm", "serve", str(folder)]
        assert cmd[cmd.index("--port") + 1] == "8088"
    elif backend == "llama_cpp":
        assert cmd[:3] == ["llama-server", "--model", str(weights)]
        assert cmd[cmd.index("--threads") + 1] == "7"
    else:
        assert cmd[:5] == ["python", "-m", "sglang.launch_server", "--model-path", str(folder)]
        assert cmd[-6:] == ["--node-rank", "0", "--nnodes", "3", "--dist-init-addr", "master:12345"]


@pytest.mark.parametrize(
    "config,reason",
    [
        ([], "No 'serve'"),
        ([{}], "No valid"),
        ([{"serve_id": "a", "engine": "unknown"}], "Unsupported"),
    ],
)
def test_invalid_service_fails_before_spawning(config, reason, monkeypatch, process):
    monkeypatch.setattr(engine.serve, "task_config", {"serve": config})
    with pytest.raises(ValueError, match=reason):
        engine.main()
    process.assert_not_called()


@pytest.mark.parametrize("start", [engine.llama_cpp_serve, engine.sglang_serve, engine.vllm_serve])
def test_missing_model_never_starts_engine(start, process):
    with pytest.raises(ValueError, match="model"):
        start({})
    process.assert_not_called()


@pytest.mark.parametrize("occupied", [True, False])
def test_sglang_port_conflict_or_child_failure(monkeypatch, process, occupied):
    monkeypatch.setattr(
        engine.serve, "task_config", OmegaConf.create({"experiment": {"runner": {}}})
    )
    sock = Mock()
    if occupied:
        sock.bind.side_effect = OSError("in use")
    factory = Mock()
    factory.return_value.__enter__ = Mock(return_value=sock)
    factory.return_value.__exit__ = Mock(return_value=False)
    monkeypatch.setattr(engine.socket, "socket", factory)
    cfg = OmegaConf.create({"engine_args": {"model": "local"}})
    if occupied:
        with pytest.raises(ValueError, match="8119"):
            engine.sglang_serve(cfg)
        process.assert_not_called()
    else:
        assert engine.sglang_serve(cfg) == 17
    sock.bind.assert_called_once_with(("127.0.0.1", 8119))


@pytest.mark.parametrize(
    "option,value,expected",
    [
        ("max_model_len", "8k", {"ctx_size": 8000}),
        ("max_model_len", "8K", {"ctx_size": 8192}),
        ("max_model_len", 512, {"ctx_size": 512}),
        ("kv_cache_dtype", "fp8_e5m2", {"cache_type_k": "q8_0", "cache_type_v": "q8_0"}),
        ("kv_cache_dtype", "f16", {"cache_type_k": "f16", "cache_type_v": "f16"}),
        ("reasoning_parser", "Deep-Seek", {"reasoning_format": "deepseek"}),
        ("uvicorn_log_level", "WARNING", {"log_verbosity": 0}),
        ("uvicorn_log_level", "debug", {"log_verbosity": 1}),
        (
            "rope_scaling",
            '{"rope_type":"yarn","factor":2}',
            {"rope_scaling": "yarn", "rope_scale": 2},
        ),
    ],
)
def test_llama_common_option_conversion(option, value, expected):
    assert getattr(llama, f"llama_cpp_{option}_converter")(value) == expected


@pytest.mark.parametrize(
    "option,value",
    [
        ("max_model_len", None),
        ("max_model_len", "8M"),
        ("kv_cache_dtype", "fp2"),
        ("reasoning_parser", "unknown"),
        ("uvicorn_log_level", "silent"),
        ("rope_scaling", "{"),
        ("rope_scaling", []),
        ("rope_scaling", {"rope_type": "invalid"}),
        ("rope_scaling", {"rope_type": "linear"}),
    ],
)
def test_llama_rejects_unsupported_options(option, value):
    with pytest.raises(ValueError):
        getattr(llama, f"llama_cpp_{option}_converter")(value)


def test_llama_local_model_resolution(tmp_path):
    folder = str(tmp_path)
    assert llama.llama_cpp_model_converter(folder) == {"model": folder}
    path = tmp_path / "missing"
    with pytest.raises(FileNotFoundError):
        llama.llama_cpp_model_converter(str(path))
    path.touch()
    with pytest.raises(NotADirectoryError):
        llama.llama_cpp_model_converter(str(path))
