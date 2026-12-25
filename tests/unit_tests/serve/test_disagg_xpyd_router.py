# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Zero-mock loopback HTTP regression tests for disaggregated xPyD routing."""

from __future__ import annotations

import asyncio
import copy
import json
import math
import socket
import threading
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

import aiohttp
import pytest
from aiohttp import web

from flagscale.serve.disagg_xpyd_core import (
    DisaggStreamBody,
    LoadManager,
    NoAvailableInstanceError,
    UpstreamError,
    build_prefill_request,
    build_upstream_headers,
    count_chat_tokens_with_tokenizer,
    count_text_tokens_with_tokenizer,
    dispatch_router_request,
    execute_disagg_request,
    forward_request,
    process_registration_frames,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable


class _WorkerServer:
    """Real loopback HTTP server recording every received request."""

    def __init__(self, name: str, addr: str, records: list[dict[str, Any]]) -> None:
        self.name = name
        self.addr = addr
        self.records = records


@asynccontextmanager
async def _start_worker_server(
    name: str,
    handler: Callable[[web.Request, list[dict[str, Any]]], Awaitable[web.StreamResponse]],
) -> AsyncIterator[_WorkerServer]:
    records: list[dict[str, Any]] = []

    async def _wrapped(req: web.Request) -> web.StreamResponse:
        return await handler(req, records)

    app = web.Application()
    app.router.add_post("/v1/chat/completions", _wrapped)
    app.router.add_post("/v1/completions", _wrapped)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    sockets = site._server.sockets  # type: ignore[union-attr]
    port = sockets[0].getsockname()[1]
    server = _WorkerServer(name=name, addr=f"127.0.0.1:{port}", records=records)
    try:
        yield server
    finally:
        await runner.cleanup()


def _get_unused_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@pytest.mark.parametrize(
    ("strategy", "prompt_tokens"),
    [("slo", 128), ("slo", 0), ("robin", 128)],
)
def test_concurrent_requests_balance_across_decode_workers_no_thundering_herd(
    strategy: str, prompt_tokens: int
) -> None:
    """8 concurrent requests with slow Prefill must distribute 2-per-worker across 4 Decode
    servers (including under 'slo' when prompt_tokens == 0) and return all P/D loads to 0.
    """

    async def _run() -> None:
        async def prefill_handler(req: web.Request, records: list[dict[str, Any]]) -> web.Response:
            body = await req.json()
            records.append(
                {
                    "path": req.path,
                    "request_id": req.headers.get("X-Request-Id"),
                    "body": body,
                }
            )
            await asyncio.sleep(0.05)
            return web.json_response({"stage": "prefill", "ok": True})

        async def decode_handler(req: web.Request, records: list[dict[str, Any]]) -> web.Response:
            body = await req.json()
            records.append(
                {
                    "path": req.path,
                    "request_id": req.headers.get("X-Request-Id"),
                    "body": body,
                }
            )
            await asyncio.sleep(0.02)
            return web.json_response({"stage": "decode", "ok": True})

        async with (
            _start_worker_server("P0", prefill_handler) as p0,
            _start_worker_server("P1", prefill_handler) as p1,
            _start_worker_server("D0", decode_handler) as d0,
            _start_worker_server("D1", decode_handler) as d1,
            _start_worker_server("D2", decode_handler) as d2,
            _start_worker_server("D3", decode_handler) as d3,
            aiohttp.ClientSession() as session,
        ):
            lm = LoadManager()
            for idx, p in enumerate((p0, p1)):
                lm.register("P", p.addr, f"127.0.0.1:{20000 + idx}")
            for idx, d in enumerate((d0, d1, d2, d3)):
                lm.register("D", d.addr, f"127.0.0.1:{21000 + idx}")

            async def send_one(i: int) -> tuple[int, dict[str, Any], str]:
                payload = {
                    "model": "qwen3",
                    "messages": [{"role": "user", "content": f"hello {i}"}],
                    "max_tokens": 64,
                }
                result = await execute_disagg_request(
                    lm,
                    "/v1/chat/completions",
                    payload,
                    strategy=strategy,
                    prompt_tokens_num=prompt_tokens,
                    session=session,
                )
                raw = await result.read_all()
                return result.status, json.loads(raw), result.request_id

            results = await asyncio.gather(*(send_one(i) for i in range(8)))
            assert all(status == 200 and body["stage"] == "decode" for status, body, _ in results)

            # Every Prefill worker handles 4/8; every Decode worker handles 2/8 (ZERO thundering herd!)
            assert [len(p.records) for p in (p0, p1)] == [4, 4]
            assert [len(d.records) for d in (d0, d1, d2, d3)] == [2, 2, 2, 2]

            # Exact same X-Request-Id reaches both Prefill and Decode for every request
            prefill_rids = {rec["request_id"] for p in (p0, p1) for rec in p.records}
            decode_rids = {rec["request_id"] for d in (d0, d1, d2, d3) for rec in d.records}
            returned_rids = {rid for _, _, rid in results}
            assert prefill_rids == decode_rids == returned_rids
            assert len(returned_rids) == 8

            # All load counters must return cleanly to zero
            snap = lm.snapshot()
            for pool in ("P", "D"):
                for info in snap[pool].values():
                    assert info["load_num"] == 0
                    assert info["load_len"] == 0

    asyncio.run(_run())


@pytest.mark.parametrize(
    ("status_code", "error_payload"),
    [
        (400, {"error": "maximum context length exceeded"}),
        (422, {"detail": "invalid request field"}),
        (503, {"error": "prefill worker overloaded"}),
    ],
)
def test_prefill_error_aborts_before_decode_and_releases_loads(
    status_code: int, error_payload: dict[str, Any]
) -> None:
    """Non-200 Prefill responses must propagate status/body, NEVER call Decode, and release P+D loads."""

    async def _run() -> None:
        async def failing_prefill(req: web.Request, records: list[dict[str, Any]]) -> web.Response:
            records.append({"path": req.path})
            return web.json_response(error_payload, status=status_code)

        async def never_called_decode(
            req: web.Request, records: list[dict[str, Any]]
        ) -> web.Response:
            records.append({"path": req.path})
            return web.json_response({"unexpected": True})

        async with (
            _start_worker_server("P0", failing_prefill) as p0,
            _start_worker_server("D0", never_called_decode) as d0,
            aiohttp.ClientSession() as session,
        ):
            lm = LoadManager()
            lm.register("P", p0.addr, "127.0.0.1:22000")
            lm.register("D", d0.addr, "127.0.0.1:22001")

            result = await execute_disagg_request(
                lm,
                "/v1/chat/completions",
                {"model": "qwen3", "messages": [{"role": "user", "content": "hi"}]},
                strategy="slo",
                prompt_tokens_num=64,
                session=session,
            )

            assert result.status == status_code
            assert result.is_streaming is False
            assert result.content_type is not None
            assert result.content_type.startswith("application/json")
            assert json.loads(await result.read_all()) == error_payload
            assert len(p0.records) == 1
            assert len(d0.records) == 0

            snap = lm.snapshot()
            assert snap["P"][p0.addr]["load_num"] == 0
            assert snap["P"][p0.addr]["load_len"] == 0
            assert snap["D"][d0.addr]["load_num"] == 0
            assert snap["D"][d0.addr]["load_len"] == 0

    asyncio.run(_run())


def test_prefill_and_decode_cancellation_and_setup_errors_release_all_loads() -> None:
    """Connection errors, setup errors, and CancelledError in Prefill OR Decode must release loads."""

    async def _run() -> None:
        prefill_started = asyncio.Event()
        prefill_release = asyncio.Event()
        decode_started = asyncio.Event()
        decode_release = asyncio.Event()

        async def hanging_prefill(req: web.Request, records: list[dict[str, Any]]) -> web.Response:
            records.append({"path": req.path})
            prefill_started.set()
            await prefill_release.wait()
            return web.json_response({"ok": True})

        async def ok_prefill(req: web.Request, records: list[dict[str, Any]]) -> web.Response:
            records.append({"path": req.path})
            return web.json_response({"ok": True})

        async def hanging_decode(req: web.Request, records: list[dict[str, Any]]) -> web.Response:
            records.append({"path": req.path})
            decode_started.set()
            await decode_release.wait()
            return web.json_response({"ok": True})

        dead_port = _get_unused_port()

        async with (
            _start_worker_server("P_hang", hanging_prefill) as p_hang,
            _start_worker_server("P_ok", ok_prefill) as p_ok,
            _start_worker_server("D_hang", hanging_decode) as d_hang,
            aiohttp.ClientSession() as session,
        ):
            # Case A: connection refused on Prefill
            lm_dead = LoadManager()
            lm_dead.register("P", f"127.0.0.1:{dead_port}", "127.0.0.1:23000")
            lm_dead.register("D", d_hang.addr, "127.0.0.1:23001")

            with pytest.raises(aiohttp.ClientError):
                await execute_disagg_request(
                    lm_dead,
                    "/v1/completions",
                    {"model": "qwen3", "prompt": "hi"},
                    strategy="slo",
                    prompt_tokens_num=32,
                    session=session,
                )
            assert len(d_hang.records) == 0
            assert lm_dead.snapshot()["P"][f"127.0.0.1:{dead_port}"]["load_num"] == 0
            assert lm_dead.snapshot()["D"][d_hang.addr]["load_num"] == 0

            # Case B: setup exception after P+D reservation rolls back BOTH P and D (P1-2)
            def _exploding_uuid() -> str:
                raise RuntimeError("uuid failure")

            with pytest.raises(RuntimeError, match="uuid failure"):
                await execute_disagg_request(
                    lm_dead,
                    "/v1/completions",
                    {"model": "qwen3", "prompt": "hi"},
                    strategy="slo",
                    prompt_tokens_num=32,
                    session=session,
                    request_id_generator=_exploding_uuid,
                )
            assert lm_dead.snapshot()["P"][f"127.0.0.1:{dead_port}"]["load_num"] == 0
            assert lm_dead.snapshot()["D"][d_hang.addr]["load_num"] == 0

            # Case C: CancelledError mid-Prefill
            lm_p_cancel = LoadManager()
            lm_p_cancel.register("P", p_hang.addr, "127.0.0.1:23010")
            lm_p_cancel.register("D", d_hang.addr, "127.0.0.1:23011")

            task_p = asyncio.create_task(
                execute_disagg_request(
                    lm_p_cancel,
                    "/v1/completions",
                    {"model": "qwen3", "prompt": "hi"},
                    strategy="slo",
                    prompt_tokens_num=40,
                    session=session,
                )
            )
            await prefill_started.wait()
            assert lm_p_cancel.snapshot()["P"][p_hang.addr]["load_num"] == 1
            assert lm_p_cancel.snapshot()["D"][d_hang.addr]["load_num"] == 1

            task_p.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task_p
            prefill_release.set()

            assert len(d_hang.records) == 0
            assert lm_p_cancel.snapshot()["P"][p_hang.addr]["load_num"] == 0
            assert lm_p_cancel.snapshot()["D"][d_hang.addr]["load_num"] == 0

            # Case D: CancelledError mid-Decode (while awaiting Decode response headers)
            lm_d_cancel = LoadManager()
            lm_d_cancel.register("P", p_ok.addr, "127.0.0.1:23020")
            lm_d_cancel.register("D", d_hang.addr, "127.0.0.1:23021")

            task_d = asyncio.create_task(
                execute_disagg_request(
                    lm_d_cancel,
                    "/v1/completions",
                    {"model": "qwen3", "prompt": "hi"},
                    strategy="slo",
                    prompt_tokens_num=40,
                    session=session,
                )
            )
            await decode_started.wait()
            assert lm_d_cancel.snapshot()["P"][p_ok.addr]["load_num"] == 0
            assert lm_d_cancel.snapshot()["D"][d_hang.addr]["load_num"] == 1

            task_d.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task_d
            decode_release.set()

            assert lm_d_cancel.snapshot()["D"][d_hang.addr]["load_num"] == 0
            assert lm_d_cancel.snapshot()["D"][d_hang.addr]["load_len"] == 0

    asyncio.run(_run())


def test_decode_error_streaming_body_unstarted_aclose_keepalive_and_double_iter_guard() -> None:
    """Decode non-200 status propagates, DisaggStreamBody releases D even if never started,
    shared ClientSession preserves keep-alive reuse across 200 streams, and closed/re-iterated
    responses raise clear RuntimeError.
    """

    async def _run() -> None:
        async def ok_prefill(req: web.Request, records: list[dict[str, Any]]) -> web.Response:
            records.append(await req.json())
            return web.json_response({"ok": True})

        async def failing_decode(req: web.Request, records: list[dict[str, Any]]) -> web.Response:
            records.append(await req.json())
            return web.json_response({"error": "decode OOM"}, status=503)

        seen_client_ports: list[int] = []

        async def sse_decode(req: web.Request, records: list[dict[str, Any]]) -> web.StreamResponse:
            peer = req.transport.get_extra_info("peername") if req.transport else None
            if peer:
                seen_client_ports.append(peer[1])
            records.append(await req.json())
            resp = web.StreamResponse(
                status=200,
                headers={"Content-Type": "text/event-stream; charset=utf-8"},
            )
            await resp.prepare(req)
            for idx in range(5):
                try:
                    await resp.write(f"data: chunk-{idx}\n\n".encode())
                    await asyncio.sleep(0.005)
                except ConnectionResetError:
                    break
            try:
                await resp.write_eof()
            except ConnectionResetError:
                pass
            return resp

        async with (
            _start_worker_server("P0", ok_prefill) as p0,
            _start_worker_server("D_fail", failing_decode) as d_fail,
            _start_worker_server("D_sse", sse_decode) as d_sse,
            aiohttp.ClientSession() as shared_session,
        ):
            # Case 1: Decode returns 503 -> true status 503 propagated, load released
            lm_fail = LoadManager()
            lm_fail.register("P", p0.addr, "127.0.0.1:24000")
            lm_fail.register("D", d_fail.addr, "127.0.0.1:24001")

            res_err = await execute_disagg_request(
                lm_fail,
                "/v1/chat/completions",
                {"model": "qwen3", "messages": [{"role": "user", "content": "hi"}], "stream": True},
                strategy="slo",
                prompt_tokens_num=50,
                session=shared_session,
            )
            assert res_err.status == 503
            assert res_err.is_streaming is False
            assert json.loads(await res_err.read_all()) == {"error": "decode OOM"}
            assert lm_fail.snapshot()["P"][p0.addr]["load_num"] == 0
            assert lm_fail.snapshot()["D"][d_fail.addr]["load_num"] == 0

            # Case 2: Sequential 200 SSE streams over shared_session reuse TCP keep-alive socket
            lm_sse = LoadManager()
            lm_sse.register("P", p0.addr, "127.0.0.1:24010")
            lm_sse.register("D", d_sse.addr, "127.0.0.1:24011")

            for _ in range(2):
                res_full = await execute_disagg_request(
                    lm_sse,
                    "/v1/chat/completions",
                    {
                        "model": "qwen3",
                        "messages": [{"role": "user", "content": "hi"}],
                        "stream": True,
                    },
                    strategy="slo",
                    prompt_tokens_num=50,
                    session=shared_session,
                )
                assert res_full.status == 200
                assert res_full.content_type == "text/event-stream; charset=utf-8"
                assert lm_sse.snapshot()["P"][p0.addr]["load_num"] == 0
                assert lm_sse.snapshot()["D"][d_sse.addr]["load_num"] == 1
                body_full = (await res_full.read_all()).decode()
                assert "data: chunk-0" in body_full and "data: chunk-4" in body_full
                assert lm_sse.snapshot()["D"][d_sse.addr]["load_num"] == 0
                # Re-iterating a closed streaming DisaggResponse raises RuntimeError (P2-1)
                with pytest.raises(RuntimeError, match="closed"):
                    await res_full.read_all()

            assert len(seen_client_ports) == 2
            assert seen_client_ports[0] == seen_client_ports[1]

            # Case 3: DisaggStreamBody unstarted aclose() releases Decode load (P1-3)
            res_unstarted = await execute_disagg_request(
                lm_sse,
                "/v1/chat/completions",
                {"model": "qwen3", "messages": [{"role": "user", "content": "hi"}], "stream": True},
                strategy="slo",
                prompt_tokens_num=50,
            )
            body_wrapper = DisaggStreamBody(res_unstarted)
            assert lm_sse.snapshot()["D"][d_sse.addr]["load_num"] == 1
            await body_wrapper.aclose()
            await body_wrapper.aclose()  # idempotent
            assert lm_sse.snapshot()["D"][d_sse.addr]["load_num"] == 0
            assert lm_sse.snapshot()["D"][d_sse.addr]["load_len"] == 0

            # Case 4: DisaggStreamBody early break + aclose()
            res_early = await execute_disagg_request(
                lm_sse,
                "/v1/chat/completions",
                {"model": "qwen3", "messages": [{"role": "user", "content": "hi"}], "stream": True},
                strategy="slo",
                prompt_tokens_num=50,
            )
            body_early = DisaggStreamBody(res_early)
            try:
                async for chunk in body_early:
                    assert chunk
                    break
            finally:
                await body_early.aclose()
            assert lm_sse.snapshot()["D"][d_sse.addr]["load_num"] == 0
            assert lm_sse.snapshot()["D"][d_sse.addr]["load_len"] == 0

    asyncio.run(_run())


def test_dispatch_router_request_error_status_mapping_and_logger_safety() -> None:
    """Exercise dispatch_router_request with the real FlagScale logger across 400/503/504/502/500,
    confirming no Logger.error(exc_info=...) TypeError and aiohttp timeout -> 504 (not 502).
    """

    async def _run() -> None:
        slow_release = asyncio.Event()

        async def slow_prefill(req: web.Request, records: list[dict[str, Any]]) -> web.Response:
            await slow_release.wait()
            return web.json_response({"ok": True})

        async def ok_decode(req: web.Request, records: list[dict[str, Any]]) -> web.Response:
            return web.json_response({"ok": True})

        # 400: non-dict JSON body
        lm_empty = LoadManager()
        res_400, err_400 = await dispatch_router_request(lm_empty, "/v1/completions", None)
        assert res_400 is None and err_400 is not None and err_400[1] == 400

        # 503: empty pool (NoAvailableInstanceError)
        res_503, err_503 = await dispatch_router_request(
            lm_empty, "/v1/completions", {"prompt": "hi"}
        )
        assert res_503 is None and err_503 is not None and err_503[1] == 503

        # 502: connection refused (aiohttp.ClientError)
        dead_port = _get_unused_port()
        lm_dead = LoadManager()
        lm_dead.register("P", f"127.0.0.1:{dead_port}", "127.0.0.1:26000")
        lm_dead.register("D", f"127.0.0.1:{dead_port}", "127.0.0.1:26001")
        res_502, err_502 = await dispatch_router_request(
            lm_dead, "/v1/completions", {"prompt": "hi"}
        )
        assert res_502 is None and err_502 is not None and err_502[1] == 502

        # 504: real socket read timeout (aiohttp.ServerTimeoutError -> 504, NOT 502!)
        async with (
            _start_worker_server("P_slow", slow_prefill) as p_slow,
            _start_worker_server("D_ok", ok_decode) as d_ok,
        ):
            lm_slow = LoadManager()
            lm_slow.register("P", p_slow.addr, "127.0.0.1:26010")
            lm_slow.register("D", d_ok.addr, "127.0.0.1:26011")
            res_504, err_504 = await dispatch_router_request(
                lm_slow,
                "/v1/completions",
                {"prompt": "hi"},
                timeout=aiohttp.ClientTimeout(sock_read=0.05),
            )
            slow_release.set()
            assert res_504 is None and err_504 is not None and err_504[1] == 504
            assert lm_slow.snapshot()["P"][p_slow.addr]["load_num"] == 0
            assert lm_slow.snapshot()["D"][d_ok.addr]["load_num"] == 0

            # 500: unexpected internal error (e.g., unknown scheduling strategy)
            res_500, err_500 = await dispatch_router_request(
                lm_slow,
                "/v1/completions",
                {"prompt": "hi"},
                strategy="invalid_strategy",
            )
            assert res_500 is None and err_500 is not None and err_500[1] == 500

    asyncio.run(_run())


def test_prefill_payload_shaping_and_headers_over_real_loopback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prefill must cap max_tokens/max_completion_tokens/min_tokens to 1, force stream=False,
    strip stream_options, and never emit 'Bearer None' — while Decode receives the original body.
    """
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    async def _run() -> None:
        async def record_handler(req: web.Request, records: list[dict[str, Any]]) -> web.Response:
            records.append({"headers": dict(req.headers), "body": await req.json()})
            return web.json_response({"ok": True})

        async with (
            _start_worker_server("P0", record_handler) as p0,
            _start_worker_server("D0", record_handler) as d0,
            aiohttp.ClientSession() as session,
        ):
            lm = LoadManager()
            lm.register("P", p0.addr, "127.0.0.1:25000")
            lm.register("D", d0.addr, "127.0.0.1:25001")

            original = {
                "model": "qwen3",
                "messages": [{"role": "user", "content": "explain megakernels"}],
                "max_tokens": 2048,
                "max_completion_tokens": 4096,
                "min_tokens": 32,
                "stream": True,
                "stream_options": {"include_usage": True},
            }
            original_copy = copy.deepcopy(original)

            res = await execute_disagg_request(
                lm,
                "/v1/chat/completions",
                original,
                strategy="robin",
                session=session,
            )
            assert res.status == 200
            await res.read_all()

            assert original == original_copy

            prefill_body = p0.records[0]["body"]
            assert prefill_body["max_tokens"] == 1
            assert prefill_body["max_completion_tokens"] == 1
            assert prefill_body["min_tokens"] == 1
            assert prefill_body["stream"] is False
            assert "stream_options" not in prefill_body

            assert d0.records[0]["body"] == original_copy
            assert "Authorization" not in p0.records[0]["headers"]
            assert "Authorization" not in d0.records[0]["headers"]

    asyncio.run(_run())


def test_forward_request_raises_upstream_error_on_non_200() -> None:
    """Backward-compatible forward_request must raise UpstreamError instead of yielding error bytes."""

    async def _run() -> None:
        async def bad_req(req: web.Request, records: list[dict[str, Any]]) -> web.Response:
            return web.json_response({"error": "bad model"}, status=400)

        async with _start_worker_server("W0", bad_req) as w0:
            with pytest.raises(UpstreamError) as exc_info:
                async for _ in forward_request(
                    f"http://{w0.addr}/v1/completions",
                    {"model": "missing", "prompt": "hi"},
                    "req-123",
                    stage="prefill",
                ):
                    pass
            assert exc_info.value.stage == "prefill"
            assert exc_info.value.status == 400
            assert json.loads(exc_info.value.body) == {"error": "bad model"}

    asyncio.run(_run())


def test_registration_resilience_load_manager_validation_and_token_counting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify registration frame/payload resilience + Condition notifications, NaN/inf rejection,
    P rollback when D is empty, SLO compute_ratio, thread safety, auth precedence, and token counting.
    """
    # Malformed ZMQ registration frames (1 frame, 3 frames, corrupt bytes, non-dict, bad addr)
    lm_reg = LoadManager()
    p_map: dict[str, str] = {}
    d_map: dict[str, str] = {}
    p_cv = threading.Condition()
    d_cv = threading.Condition()

    def _json_unpack(raw: bytes) -> Any:
        return json.loads(raw.decode("utf-8"))

    assert (
        process_registration_frames([b"only-one"], load_manager=lm_reg, unpack_fn=_json_unpack)
        is False
    )
    assert (
        process_registration_frames(
            [b"id", b"", b"three"], load_manager=lm_reg, unpack_fn=_json_unpack
        )
        is False
    )
    assert (
        process_registration_frames(
            [b"id", b"\xff\xfe-corrupt"], load_manager=lm_reg, unpack_fn=_json_unpack
        )
        is False
    )
    assert (
        process_registration_frames(
            [b"id", b'["not-a-dict"]'], load_manager=lm_reg, unpack_fn=_json_unpack
        )
        is False
    )
    assert (
        process_registration_frames(
            [b"id", b'{"type": "P", "http_address": "   ", "zmq_address": "127.0.0.1:1"}'],
            load_manager=lm_reg,
            unpack_fn=_json_unpack,
        )
        is False
    )

    # Valid registration wakes Condition waiter and strips whitespace from addresses
    notified = threading.Event()

    def _waiter() -> None:
        with p_cv:
            p_cv.wait_for(lambda: "127.0.0.1:8001" in p_map, timeout=2.0)
            if "127.0.0.1:8001" in p_map:
                notified.set()

    waiter_thread = threading.Thread(target=_waiter)
    waiter_thread.start()
    valid_p = json.dumps(
        {"type": "P", "http_address": " 127.0.0.1:8001 ", "zmq_address": " 127.0.0.1:18001 "}
    ).encode()
    assert (
        process_registration_frames(
            [b"id", valid_p],
            load_manager=lm_reg,
            unpack_fn=_json_unpack,
            prefill_instances=p_map,
            decode_instances=d_map,
            prefill_cv=p_cv,
            decode_cv=d_cv,
        )
        is True
    )
    waiter_thread.join(timeout=2.0)
    assert notified.is_set()
    assert "127.0.0.1:8001" in lm_reg.snapshot("P")

    # NaN, inf, <=0, bool, non-numeric compute_ratio rejected (P1-4)
    for bad_ratio in (float("nan"), float("inf"), float("-inf"), 0.0, -1.0, True, "2.0"):
        with pytest.raises(ValueError, match="compute_ratio"):
            lm_reg.register("D", "127.0.0.1:8002", "127.0.0.1:18002", compute_ratio=bad_ratio)  # type: ignore[arg-type]

    # Non-finite token counts rejected with ValueError (P2-2)
    with pytest.raises(ValueError, match="finite"):
        lm_reg.increment_load("P", "127.0.0.1:8001", tokens=math.inf)  # type: ignore[arg-type]

    # P populated + D empty raises NoAvailableInstanceError("D") AND rolls back P load
    with pytest.raises(NoAvailableInstanceError) as exc_d:
        asyncio.run(
            execute_disagg_request(
                lm_reg,
                "/v1/completions",
                {"prompt": "hi"},
                strategy="slo",
                prompt_tokens_num=100,
            )
        )
    assert exc_d.value.rtype == "D"
    assert lm_reg.snapshot()["P"]["127.0.0.1:8001"]["load_num"] == 0
    assert lm_reg.snapshot()["P"]["127.0.0.1:8001"]["load_len"] == 0

    # Weighted compute_ratio under SLO (both token_num=100 AND token_num=0) across 16 threads
    for tok_num in (100, 0):
        lm_slo = LoadManager()
        lm_slo.register("D", "127.0.0.1:9101", "127.0.0.1:19101", compute_ratio=1.0)
        lm_slo.register("D", "127.0.0.1:9102", "127.0.0.1:19102", compute_ratio=3.0)
        chosen: list[str] = []
        chosen_lock = threading.Lock()

        def _worker(
            tokens: int = tok_num,
            mgr: LoadManager = lm_slo,
            out: list[str] = chosen,
            lock: threading.Lock = chosen_lock,
        ) -> None:
            addr, _ = mgr.select_and_increment_load("D", "slo", token_num=tokens)
            with lock:
                out.append(addr)

        threads = [threading.Thread(target=_worker) for _ in range(16)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert chosen.count("127.0.0.1:9102") == 12
        assert chosen.count("127.0.0.1:9101") == 4

    # Header precedence: caller Authorization > OPENAI_API_KEY > omitted
    monkeypatch.setenv("OPENAI_API_KEY", "env-secret")
    assert build_upstream_headers("r1")["Authorization"] == "Bearer env-secret"
    assert (
        build_upstream_headers("r1", authorization="Bearer caller-token")["Authorization"]
        == "Bearer caller-token"
    )
    monkeypatch.delenv("OPENAI_API_KEY")
    assert "Authorization" not in build_upstream_headers("r1")

    assert build_prefill_request({"model": "m", "stream": True}) == {
        "model": "m",
        "max_tokens": 1,
        "stream": False,
    }

    # Safe chat & text token counting including raw str in list content and apply_chat_template fallback
    class _FailingTemplateTokenizer:
        def apply_chat_template(
            self, messages: list[dict[str, str]], add_generation_prompt: bool, tokenize: bool
        ) -> str:
            raise ValueError("tokenizer has no chat_template")

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return list(range(len(text.split())))

    tok = _FailingTemplateTokenizer()
    chat_msgs = [
        {
            "role": "user",
            "content": [
                "prefix",
                {"type": "text", "text": " hello world"},
                {"type": "image_url", "image_url": {"url": "x"}},
            ],
        },
        {"role": "assistant", "content": None, "tool_calls": [{"id": "1"}]},
        {"role": "tool", "tool_call_id": "1"},
    ]
    assert count_chat_tokens_with_tokenizer(chat_msgs, tok) == 3
    assert count_chat_tokens_with_tokenizer(None, tok) == 0
    assert count_text_tokens_with_tokenizer("one two three", tok) == 3
    assert count_text_tokens_with_tokenizer(["one two", "three"], tok) == 3
    assert count_text_tokens_with_tokenizer([101, 202, 303, 404], tok) == 4
    assert count_text_tokens_with_tokenizer([[1, 2], [3, 4, 5]], tok) == 5
    assert count_text_tokens_with_tokenizer(None, tok) == 0


def test_quart_response_with_disagg_stream_body_end_to_end() -> None:
    """Verify real Quart route returning Response(DisaggStreamBody(result)) streams 200 SSE,
    propagates non-200 errors, and releases Decode load on unstarted IterableBody exit.
    """
    quart = pytest.importorskip("quart")

    async def _run() -> None:
        async def ok_prefill(req: web.Request, records: list[dict[str, Any]]) -> web.Response:
            return web.json_response({"ok": True})

        async def sse_decode(req: web.Request, records: list[dict[str, Any]]) -> web.StreamResponse:
            resp = web.StreamResponse(
                status=200,
                headers={"Content-Type": "text/event-stream; charset=utf-8"},
            )
            await resp.prepare(req)
            await resp.write(b"data: token-1\n\n")
            await resp.write(b"data: token-2\n\n")
            await resp.write_eof()
            return resp

        async with (
            _start_worker_server("P0", ok_prefill) as p0,
            _start_worker_server("D0", sse_decode) as d0,
            aiohttp.ClientSession() as session,
        ):
            lm = LoadManager()
            lm.register("P", p0.addr, "127.0.0.1:27000")
            lm.register("D", d0.addr, "127.0.0.1:27001")

            qapp = quart.Quart("test_disagg_xpyd")

            @qapp.route("/v1/chat/completions", methods=["POST"])
            async def _route():
                payload = await quart.request.get_json(silent=True)
                result, error = await dispatch_router_request(
                    lm,
                    quart.request.path,
                    payload,
                    strategy="slo",
                    session=session,
                )
                if error is not None:
                    return error
                assert result is not None
                if not result.is_streaming:
                    headers = {"Content-Type": result.content_type} if result.content_type else None
                    return quart.Response(result.body or b"", status=result.status, headers=headers)
                body = DisaggStreamBody(result)
                try:
                    headers = {"Content-Type": result.content_type} if result.content_type else None
                    resp = quart.Response(body, status=result.status, headers=headers)
                    resp.timeout = None
                    return resp
                except BaseException:
                    await body.aclose()
                    raise

            client = qapp.test_client()
            # Real HTTP 200 SSE route through Quart's make_response / ASGI pipeline
            resp_200 = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "qwen3",
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": True,
                },
            )
            assert resp_200.status_code == 200
            assert resp_200.headers["Content-Type"].startswith("text/event-stream")
            data_200 = await resp_200.get_data()
            assert b"data: token-1" in data_200 and b"data: token-2" in data_200
            assert lm.snapshot()["P"][p0.addr]["load_num"] == 0
            assert lm.snapshot()["D"][d0.addr]["load_num"] == 0

            # Real HTTP 400 on malformed JSON body
            resp_400 = await client.post(
                "/v1/chat/completions",
                data="not-json",
                headers={"Content-Type": "text/plain"},
            )
            assert resp_400.status_code == 400

            # Unstarted Quart IterableBody.__aexit__ must still release Decode load
            direct_res = await execute_disagg_request(
                lm,
                "/v1/chat/completions",
                {"model": "qwen3", "messages": [{"role": "user", "content": "hi"}], "stream": True},
                strategy="slo",
                session=session,
            )
            qresp = quart.Response(DisaggStreamBody(direct_res), status=200)
            assert lm.snapshot()["D"][d0.addr]["load_num"] == 1
            async with qresp.response:
                pass  # Exit without iterating a single chunk
            assert lm.snapshot()["D"][d0.addr]["load_num"] == 0

    asyncio.run(_run())
