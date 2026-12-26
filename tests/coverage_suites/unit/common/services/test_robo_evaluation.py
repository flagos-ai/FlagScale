# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Offline checks of FlagEval dataset mapping, polling and server ownership."""

import json
import subprocess
import sys
from unittest.mock import Mock, call

import pytest
import requests

from flagscale.eval import robo


def response(payload=None, status=200):
    item = Mock(status_code=status)
    item.json.return_value = payload
    return item


@pytest.fixture
def api(monkeypatch):
    http = Mock(exceptions=requests.exceptions)
    monkeypatch.setattr(robo, "requests", http)
    monkeypatch.setattr(robo, "time", Mock())
    robo.time.time.return_value = 100
    monkeypatch.setattr(robo, "subprocess", Mock(TimeoutExpired=subprocess.TimeoutExpired))
    monkeypatch.setenv("FLAGEVAL_SECRET", "local-test")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval",
            "--base-url",
            "https://eval.invalid",
            "--model-name",
            "pi0_5",
            "--datasets",
            "b",
            "a",
            "--server-host",
            "localhost",
            "--poll-interval",
            "7",
        ],
    )
    return http


def test_ordered_submission_retries_and_cleanup(api):
    api.get.side_effect = [
        requests.ConnectionError(),
        response(status=503),
        response(),
        response([{"name": "a", "id": 1}, {"name": "b", "id": 2}]),
        response({"status": "R", "details": [{"dataset": "a", "status": "R"}]}),
        response({"status": "S"}),
        response({"done": False}),
        response({"done": True, "url": "first"}),
        response({"done": True, "url": "second"}),
    ]
    api.post.return_value = response({"id": 42})
    robo.main()
    post = api.post.call_args
    assert post.args == ("https://eval.invalid/robo-batches",)
    assert json.loads(post.kwargs["data"]) == dict(
        modelId="pi0_5", datasets=[2, 1], url="ws://localhost", description=""
    )
    assert post.kwargs["headers"]["Content-Type"] == "application/json"
    assert [c.args[0].split("/")[-2] for c in api.get.call_args_list[-3:]] == ["2", "2", "1"]
    assert robo.time.sleep.call_args_list == [call(5), call(5), call(7), call(7)]
    proc = robo.subprocess.Popen.return_value
    proc.terminate.assert_called_once_with()
    proc.wait.assert_called_once_with(timeout=10)
    proc.kill.assert_not_called()


@pytest.mark.parametrize("code,message", [(400, "bad request"), (401, "Authentication failed")])
def test_attached_server_is_not_owned_on_error(api, code, message):
    sys.argv.extend(["--attach", "--server-port", "9100"])
    api.get.return_value = response([{"name": "a", "id": 1}, {"name": "b", "id": 2}])
    api.post.return_value = response({"detail": "bad request"}, code)
    with pytest.raises(SystemExit, match=message):
        robo.main()
    robo.subprocess.Popen.assert_not_called()
    assert json.loads(api.post.call_args.kwargs["data"])["url"] == "ws://localhost:9100"
    api.get.assert_called_once()


def test_readiness_timeout_reaps_stuck_server(api):
    robo.time.time.side_effect = [0, 301]
    proc = robo.subprocess.Popen.return_value
    proc.wait.side_effect = subprocess.TimeoutExpired("serve", 10)
    with pytest.raises(TimeoutError, match="localhost:80/healthz"):
        robo.main()
    assert proc.method_calls == [call.terminate(), call.wait(timeout=10), call.kill()]
    api.post.assert_not_called()


def test_missing_credentials_or_unknown_dataset_prevents_submission(api, monkeypatch):
    monkeypatch.delenv("FLAGEVAL_SECRET")
    with pytest.raises(SystemExit, match="FLAGEVAL_SECRET"):
        robo.main()
    robo.subprocess.Popen.assert_not_called()
    api.get.return_value = response([{"name": "a", "id": 1}])
    with pytest.raises(ValueError, match="not found.*b"):
        robo.get_dataset_ids("https://eval.invalid", "test", ["a", "b"])
    api.post.assert_not_called()
