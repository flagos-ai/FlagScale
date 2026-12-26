# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Verify disaggregated scheduling and streamed load accounting without sockets."""

import asyncio
import importlib.util
import sys
from contextlib import closing
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock

import pytest
from omegaconf import OmegaConf

from flagscale import serve


@pytest.fixture
def router(monkeypatch):
    app = Mock()
    app.route.side_effect = lambda *args, **kwargs: lambda fn: fn
    quart = SimpleNamespace(
        Quart=lambda name: app,
        request=SimpleNamespace(get_json=AsyncMock()),
        make_response=AsyncMock(side_effect=lambda body: SimpleNamespace(body=body)),
    )
    config = OmegaConf.create(
        {
            "serve": [{"engine_args": {"model": "local"}}],
            "experiment": {"runner": {"deploy": {"port": 8000, "pd_proxy_port": 9000}}},
        }
    )
    spec = importlib.util.find_spec("flagscale.serve.run_disagg_xpyd_router")
    module = importlib.util.module_from_spec(spec)
    with monkeypatch.context() as isolated:
        isolated.setattr(serve, "load_args", lambda: None)
        isolated.setattr(serve, "task_config", config)
        for name, dependency in {
            "quart": quart,
            "msgpack": Mock(),
            "zmq": Mock(),
            "transformers": SimpleNamespace(AutoTokenizer=Mock()),
        }.items():
            isolated.setitem(sys.modules, name, dependency)
        spec.loader.exec_module(module)
    module.threading = Mock()
    module.aiohttp = MagicMock()
    module.random = SimpleNamespace(choice=lambda items: items[-1])
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    tokenizer = module.AutoTokenizer.from_pretrained.return_value
    tokenizer.encode.side_effect = lambda text, **kwargs: text.split()
    tokenizer.apply_chat_template.side_effect = lambda messages, **kwargs: " ".join(
        item["content"] for item in messages
    )
    return module


def test_registration_preserves_load_and_schedulers_pick_by_distinct_criteria(router):
    lm = router.lm
    lm.register("P", "one", "old")
    lm.register("P", "two", "b")
    lm.increment_load("P", "one", 100)
    lm.increment_load("P", "two", 5)
    lm.increment_load("P", "two", 5)
    lm.register("P", "one", "new")
    assert lm.get_loaded("P", "robin") == ("one", "new")
    assert lm.get_loaded("P", "slo", 10) == ("two", "b")
    assert lm.get_loaded("P", "random") == ("two", "b")
    lm.decrement_load("P", "one", 100)
    assert lm.get_loaded("P", "slo", 10) == ("one", "new")
    with pytest.raises(ValueError, match="Unknown load type"):
        lm.get_loaded("P", "invalid")


@pytest.mark.parametrize("chat,cancel", [(True, False), (False, True)])
def test_prefill_and_decode_share_request_id_and_release_load(router, chat, cancel):
    router.lm.register("P", "prefill", "p1")
    router.lm.register("D", "decode", "d1")
    prompt = {"prompt": "first second"}
    if chat:
        prompt = {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "first "},
                        {"type": "image_url", "url": "test"},
                        {"type": "text", "text": "second"},
                    ],
                }
            ]
        }
    data = {**prompt, "max_tokens": 16}
    endpoint = "/v1/chat/completions" if chat else "/v1/completions"
    router.request.path = endpoint
    router.request.get_json.return_value = data
    session = router.aiohttp.ClientSession.return_value.__aenter__.return_value = MagicMock()
    response = session.post.return_value.__aenter__.return_value = MagicMock()
    response.status = 200
    loads = router.lm._instances
    prefill, decode = loads["P"]["prefill"], loads["D"]["decode"]

    async def chunks(size):
        if prefill["load_num"]:
            assert prefill["load_len"] == 2 and decode["load_num"] == 0
            yield b"prefill only"
        else:
            assert decode["load_len"] == 2 and prefill["load_num"] == 0
            yield b"a"
            yield b"b"

    response.content.iter_chunked = chunks

    async def consume():
        result = await router.handle_request()
        assert result.timeout is None and prefill["load_num"] == 0
        assert await anext(result.body) == b"a"
        assert decode["load_num"] == 1
        if cancel:
            await result.body.aclose()
        else:
            assert [part async for part in result.body] == [b"b"]

    with closing(asyncio.new_event_loop()) as loop:
        loop.run_until_complete(consume())
        loop.run_until_complete(loop.shutdown_asyncgens())
    assert decode["load_num"] == decode["load_len"] == 0
    first, second = [c.kwargs for c in session.post.call_args_list]
    assert first["url"] == f"http://prefill{endpoint}" and first["json"]["max_tokens"] == 1
    assert second["url"] == f"http://decode{endpoint}" and second["json"] == data
    assert data["max_tokens"] == 16
    request_id = first["headers"]["X-Request-Id"]
    assert request_id.startswith("___prefill_addr_p1___decode_addr_d1_")
    assert request_id == second["headers"]["X-Request-Id"]


def test_discovery_populates_separate_prefill_and_decode_pools(router):
    poller, channel = Mock(), Mock()
    poller.poll.side_effect = [[(channel, 1)]] * 3 + [InterruptedError()]
    channel.recv_multipart.return_value = (b"peer", b"payload")
    router.msgpack.loads.side_effect = [
        {"type": role, "http_address": name, "zmq_address": name + "-zmq"}
        for role, name in [("P", "input"), ("D", "output"), ("unknown", "ignored")]
    ]
    with pytest.raises(InterruptedError):
        router._listen_for_register(poller, channel)
    assert router.prefill_instances == {"input": "input-zmq"}
    assert router.decode_instances == {"output": "output-zmq"}
    assert router.lm.get_loaded("P") == ("input", "input-zmq")
    assert router.lm.get_loaded("D") == ("output", "output-zmq")


def test_discovery_and_http_use_separate_ports(router):
    router.main()
    channel = router.zmq.Context.return_value.socket.return_value
    channel.bind.assert_called_once_with("tcp://0.0.0.0:9000")
    router.zmq.Poller.return_value.register.assert_called_once_with(channel, router.zmq.POLLIN)
    router.app.run.assert_called_once_with(host="0.0.0.0", port=8000)
    listener = router.threading.Thread.return_value
    listener.start.assert_called_once_with()
    listener.join.assert_called_once_with()


@pytest.mark.parametrize("key", ["port", "pd_proxy_port"])
def test_missing_port_prevents_startup(router, key):
    del router.TASK_CONFIG.experiment.runner.deploy[key]
    with pytest.raises(ValueError, match=key):
        router.main()
    router.zmq.Context.assert_not_called()
    router.app.run.assert_not_called()
