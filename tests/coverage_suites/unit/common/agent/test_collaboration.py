# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Verify agent coordination and failure handling without a Redis server."""

import importlib.util
import sys
from threading import Event
from types import SimpleNamespace
from unittest.mock import ANY, MagicMock, Mock, call

import pytest


class RedisError(Exception):
    pass


@pytest.fixture
def backend(monkeypatch):
    # Load the package privately so a fake Redis client never leaks to another suite.
    redis = SimpleNamespace(ConnectionPool=Mock(), Redis=MagicMock())
    errors = SimpleNamespace(
        ConnectionError=ConnectionError, TimeoutError=TimeoutError, RedisError=RedisError
    )
    spec = importlib.util.find_spec("flagscale.agent.collaboration")
    package = importlib.util.module_from_spec(spec)
    child = f"{spec.name}.collaborator"
    with monkeypatch.context() as isolated:
        isolated.setitem(sys.modules, "redis", redis)
        isolated.setitem(sys.modules, "redis.exceptions", errors)
        isolated.setitem(sys.modules, spec.name, package)
        isolated.delitem(sys.modules, child, raising=False)
        try:
            spec.loader.exec_module(package)
            module = sys.modules[child]
        finally:
            sys.modules.pop(child, None)
    client = redis.Redis.return_value
    client.__enter__.return_value = client
    return package.Collaborator, module, client


def test_config_controls_database_cleanup_without_logging_password(backend, capsys):
    collaborator, module, client = backend
    collaborator.from_config({})
    client.flushdb.assert_not_called()
    config = dict(host="cache", port=6380, db=3, password="private-test-value")
    instance = collaborator.from_config({**config, "clear": True})
    module.ConnectionPool.assert_called_with(**config, decode_responses=True)
    module.Redis.assert_called_once_with(connection_pool=instance.pool)
    client.flushdb.assert_called_once_with()
    instance._close_db()
    instance.pool.disconnect.assert_called_once_with()
    assert config["password"] not in capsys.readouterr().out


@pytest.mark.parametrize("ttl", [None, 60])
def test_registration_publishes_only_after_the_pipeline_commits(backend, ttl):
    collaborator, _, client = backend
    pipe = client.pipeline.return_value.__enter__.return_value
    events = Mock()
    events.attach_mock(pipe, "transaction")
    events.attach_mock(client.publish, "notify")
    client.publish.return_value = 2
    data = {"role": "worker"}
    assert collaborator().register_agent("alpha", data, expire_second=ttl)
    expected = [call.transaction.hset("AGENT_INFO", key="alpha", value=ANY)]
    if ttl is not None:
        expected.append(call.transaction.expire("AGENT_INFO", ttl))
    expected.extend([call.transaction.execute(), call.notify("AGENT_REGISTRATION", "alpha")])
    assert events.mock_calls == expected


def test_registration_failure_never_advertises_an_uncommitted_agent(backend):
    collaborator, _, client = backend
    pipe = client.pipeline.return_value.__enter__.return_value
    pipe.execute.side_effect = RedisError("transaction failed")
    assert not collaborator().register_agent("alpha", {"role": "worker"}, 30)
    client.publish.assert_not_called()


@pytest.mark.parametrize("subscribers", [0, 2])
def test_publish_requires_an_active_subscriber_and_releases_connection(backend, subscribers):
    collaborator, _, client = backend
    client.publish.return_value = subscribers
    assert collaborator().send("jobs", "next") is (subscribers > 0)
    client.publish.assert_called_once_with("jobs", "next")
    client.close.assert_called_once_with()


def test_listener_ignores_subscription_events_and_honors_stop(backend):
    collaborator, _, client = backend
    subscription = client.pubsub.return_value
    subscription.listen.return_value = [
        {"type": "subscribe", "data": 1},
        {"type": "message", "data": "first"},
        {"type": "message", "data": "second"},
    ]
    stop = Event()
    received = []

    def receive(payload):
        received.append(payload)
        stop.set()

    collaborator().listen("jobs", receive, stop)
    subscription.subscribe.assert_called_once_with("jobs")
    assert received == ["first"]


def test_short_term_status_uses_ordered_list_scoped_to_one_agent(backend):
    collaborator, _, client = backend
    instance = collaborator()
    client.rpush.side_effect = [1, 2]
    client.lrange.return_value = ["idle", "running"]
    client.delete.side_effect = [1, 0]
    assert instance.record_agent_status("worker", "idle")
    assert instance.record_agent_status("worker", "running", 0.2)
    assert instance.read_agent_status("worker") == ["idle", "running"]
    assert instance.clear_agent_status("worker")
    assert not instance.clear_agent_status("worker")
    key = "SHORT_STATUS:worker"
    assert client.rpush.call_args_list == [call(key, "idle"), call(key, "running")]
    client.lrange.assert_called_once_with(key, 0, -1)
    client.delete.assert_called_with(key)


def test_heartbeat_requires_existing_registration(backend):
    collaborator, _, client = backend
    instance = collaborator()
    client.hexists.side_effect = [False, True]
    client.expire.return_value = 1
    assert not instance.agent_heartbeat("missing", 30)
    client.expire.assert_not_called()
    assert instance.agent_heartbeat("registered", 60)
    client.hexists.assert_called_with("AGENT_INFO", "registered")
    client.expire.assert_called_once_with("AGENT_INFO", 60)
    client.hkeys.return_value = ("registered",)
    client.hgetall.return_value = {"registered": "worker"}
    client.hget.return_value = "worker"
    assert instance.read_all_agents_name() == ["registered"]
    assert instance.read_all_agents_info() == {"registered": "worker"}
    assert instance.read_agent_info("registered") == "worker"
    client.hget.assert_called_once_with("AGENT_INFO", "registered")


def test_busy_status_distinguishes_unknown_free_and_busy(backend):
    collaborator, _, client = backend
    instance = collaborator()
    client.hget.side_effect = [None, "1", "0"]
    client.hset.side_effect = [1, 0]  # Redis returns zero for a successful overwrite.
    assert instance.agent_is_busy("worker") is None
    for busy in (True, False):
        assert instance.update_agent_busy("worker", busy)
        client.hset.assert_called_with("AGENT_BUSY", "worker", int(busy))
        assert instance.agent_is_busy("worker") is busy


@pytest.mark.parametrize("still_busy", [False, True])
def test_wait_polls_all_agents_together_and_stops_at_timeout(backend, still_busy):
    collaborator, module, client = backend
    clock = Mock()
    clock.time.side_effect = [100, 100, 101, 102]
    module.time = clock
    client.hmget.side_effect = [["1", None], ["1" if still_busy else "0", None]]
    assert collaborator().wait_agents_free(
        ["worker", "missing"], check_interval=1, timeout=1.5
    ) is (not still_busy)
    assert client.hmget.call_args_list == [call("AGENT_BUSY", ["worker", "missing"])] * 2
    assert clock.sleep.call_args_list == [call(1)] * (2 if still_busy else 1)


def test_environment_decodes_json_and_keeps_plain_values_in_bulk_reads(backend):
    collaborator, _, client = backend
    instance = collaborator()
    details = {"task": "summarize"}
    assert instance.record_environment("desk", details)
    client.hset.assert_called_once_with("ENVIRONMENT_INFO", "desk", ANY)
    encoded = '{"task":"summarize"}'
    client.hget.side_effect = [encoded, None]
    assert instance.read_environment("desk") == details
    assert instance.read_environment("unknown") is None
    client.hgetall.side_effect = [{"desk": encoded, "label": "workspace"}, {}]
    assert instance.read_environment("") == {"desk": details, "label": "workspace"}
    assert instance.read_environment("") is None


def test_connection_loss_returns_safe_defaults_and_closes_publish_client(backend):
    collaborator, _, client = backend
    instance = collaborator()
    for operation in (
        "publish",
        "rpush",
        "lrange",
        "delete",
        "hset",
        "hget",
        "hgetall",
        "hkeys",
        "hexists",
        "hmget",
    ):
        getattr(client, operation).side_effect = ConnectionError("disconnected")
    assert not instance.send("jobs", "task")
    client.close.assert_called_once_with()
    assert instance.record_agent_status("a", "idle") is False
    assert instance.read_agent_status("a") == []
    assert instance.clear_agent_status("a") is False
    assert instance.read_agent_info("a") is None
    assert instance.read_all_agents_info() == {}
    assert instance.read_all_agents_name() == []
    assert instance.agent_heartbeat("a", 10) is False
    assert instance.update_agent_busy("a", True) is False
    assert instance.agent_is_busy("a") is None
    assert instance.wait_agents_free(["a"]) is False
    assert instance.record_environment("desk", {}) is False
    assert instance.read_environment("desk") is None
