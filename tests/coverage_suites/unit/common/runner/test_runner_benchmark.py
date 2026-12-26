# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Run the real client and metric aggregation against in-memory event streams."""

import asyncio
import subprocess
from contextlib import closing
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, call

import numpy as np
import pytest
from omegaconf import OmegaConf

from flagscale.runner import utils


@pytest.fixture
def run():
    with closing(asyncio.new_event_loop()) as loop:
        yield loop.run_until_complete


@pytest.fixture
def stream(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    http = MagicMock()
    monkeypatch.setattr(utils, "aiohttp", http)
    session = http.ClientSession.return_value.__aenter__.return_value = MagicMock()
    response = session.post.return_value.__aenter__.return_value = MagicMock()
    response.status = 200
    response.content.__aiter__.return_value = [
        b"\n",
        b'data: {"choices":[{"delta":{"content":"he"}}],"usage":null}',
        b'data: {"choices":[{"delta":{"content":"llo"}}]}',
        b'data: {"usage":{"completion_tokens":2}}',
        b"data: [DONE]",
    ]
    monkeypatch.setattr(utils, "time", Mock())
    monkeypatch.setattr(utils, "tqdm", Mock())
    return session, response


def test_benchmark_reports_token_counts_and_latency_percentiles(run, stream):
    session, _ = stream
    utils.time.perf_counter.side_effect = [0, 1, 1.25, 1.75, 2, 4]
    result = run(
        utils.benchmark(
            "http://local/chat/completions",
            "weights",
            "alias",
            None,
            [("hello", 3, 9, None)],
            ["ttft", "itl", "tpot", "e2el"],
            [50, 99.5],
        )
    )
    assert result["completed"] == 1 and result["duration"] == 4
    assert result["total_input_tokens"] == 3 and result["total_output_tokens"] == 2
    assert result["request_throughput"] == 0.25
    assert result["total_token_throughput"] == 1.25
    assert result["p99.5_ttft_ms"] == 250 and result["p50_itl_ms"] == 500
    assert result["mean_tpot_ms"] == 750 and result["median_e2el_ms"] == 1000
    assert session.post.call_args.kwargs["json"]["model"] == "alias"
    utils.tqdm.return_value.update.assert_called_once_with(1)
    utils.tqdm.return_value.close.assert_called_once_with()


@pytest.mark.parametrize("outcome", ["ok", "rejected", "bad json"])
def test_streamed_multimodal_request_and_error_reporting(run, stream, outcome):
    session, response = stream
    utils.time.perf_counter.side_effect = [0, 0.25, 0.75, 1]
    if outcome == "rejected":
        response.status = 429
        response.reason = "busy"
    elif outcome == "bad json":
        response.content.__aiter__.return_value = [b"data: invalid"]
    media = {"type": "image_url", "image_url": {"url": "local.png"}}
    request = utils.RequestFuncInput(
        "describe",
        "http://local/profile",
        5,
        8,
        "base",
        ignore_eos=True,
        multi_modal_content=media,
        extra_body={"temperature": 0.5},
    )
    output = run(utils.async_request_openai_chat_completions(request))
    payload = session.post.call_args.kwargs["json"]
    assert payload["messages"][0]["content"] == [{"type": "text", "text": "describe"}, media]
    assert payload["model"] == "base" and payload["ignore_eos"]
    assert payload["temperature"] == 0.5
    assert payload["max_completion_tokens"] == payload["n_predict"] == 8
    assert output.success is (outcome == "ok")
    if output.success:
        assert output.generated_text == "hello" and output.output_tokens == 2
        assert output.latency == 1 and output.ttft == 0.25 and output.itl == [0.5]
    else:
        assert ("busy" if outcome == "rejected" else "JSONDecodeError") in output.error


def test_generated_requests_share_prefix_and_respect_length_bounds(monkeypatch):
    monkeypatch.setattr(utils, "np", SimpleNamespace(random=np.random.RandomState(9)))
    tokenizer = SimpleNamespace(vocab_size=10, decode=tuple)
    requests = utils.dummy_random_input(tokenizer, 3, 10, 6, 20, 0.5)
    assert len(requests) == 20
    for prompt, length, output, media in requests:
        assert prompt[:3] == requests[0][0][:3]
        assert 8 <= len(prompt) == length <= 13
        assert 3 <= output <= 6 and media is None
        assert all(0 <= token < 10 for token in prompt)


@pytest.mark.parametrize(
    "attempts, ready", [([TimeoutError(), 1, 0], True), ([OSError(), 1, 1], False)]
)
def test_ray_readiness_retry_budget(monkeypatch, attempts, ready):
    sockets = MagicMock()
    connection = sockets.socket.return_value.__enter__.return_value
    connection.connect_ex.side_effect = attempts
    monkeypatch.setattr(utils, "socket", sockets)
    monkeypatch.setattr(utils, "time", Mock())
    assert utils.wait_for_ray_master("head", 8000, max_attempts=3, interval=4) is ready
    assert connection.connect_ex.call_args_list == [call(("head", 8000))] * 3
    assert utils.time.sleep.call_args_list == [call(4), call(4)]


def test_master_selection_prefers_platform_inventory_and_handles_missing_hosts(
    monkeypatch, tmp_path
):
    cfg = OmegaConf.create({"experiment": {"runner": {"nnodes": 2}}})
    monkeypatch.delenv("AIRS_SWITCH", raising=False)
    with pytest.raises(ValueError, match="hostfile"):
        utils.is_master(cfg)
    platform = tmp_path / "platform"
    platform.write_text("10.0.0.1 slots=2\n10.0.0.2 slots=2\n")
    cfg.experiment.runner.hostfile = "unused"
    monkeypatch.setenv("AIRS_SWITCH", "1")
    monkeypatch.setenv("AIRS_HOSTFILE_PATH", str(platform))
    socket = Mock()
    monkeypatch.setattr(utils, "socket", socket)
    socket.gethostbyname.side_effect = ["10.0.0.2", "10.0.0.1"]
    assert not utils.is_master(cfg)
    assert utils.is_master(cfg)
    monkeypatch.setattr(utils, "subprocess", Mock())
    utils.subprocess.run.return_value.stdout = "head\n"
    assert utils.is_master(cfg, {"head": {}, "worker": {}})


def test_remote_metadata_failure_is_distinct_from_zero_size(monkeypatch):
    execute = Mock(
        side_effect=[
            SimpleNamespace(stdout="0\n"),
            SimpleNamespace(stdout="1777\n"),
            subprocess.CalledProcessError(1, "stat"),
            subprocess.CalledProcessError(1, "stat"),
        ]
    )
    monkeypatch.setattr(utils.subprocess, "run", execute)
    assert utils.get_remote_file_size("host", "log", 2200) == 0
    assert utils.get_remote_file_mtime("host", "log", 2200) == 1777
    assert utils.get_remote_file_size("host", "log", 2200) == -1
    assert utils.get_remote_file_mtime("host", "log", 2200) == -1
    assert execute.call_args_list[0].args[0] == ["ssh", "-p", "2200", "host", "stat -c%s log"]
