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

"""Core scheduling, request shaping, and HTTP dispatch logic for the disaggregated xPyD router."""

from __future__ import annotations

import asyncio
import math
import os
import random
import threading
import uuid
from typing import TYPE_CHECKING, Any

import aiohttp

from flagscale.logger import logger

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable

DEFAULT_AIOHTTP_TIMEOUT = aiohttp.ClientTimeout(total=6 * 60 * 60)
_VALID_RESOURCE_TYPES = frozenset({"P", "D"})


class NoAvailableInstanceError(RuntimeError):
    """Raised when no registered Prefill or Decode instances exist for scheduling."""

    def __init__(self, rtype: str) -> None:
        self.rtype = rtype
        super().__init__(f"No available {rtype}-instances registered")


class UpstreamError(RuntimeError):
    """Raised when an upstream Prefill or Decode worker returns a non-200 HTTP response."""

    def __init__(
        self,
        stage: str,
        status: int,
        body: bytes,
        content_type: str | None = None,
    ) -> None:
        self.stage = stage
        self.status = status
        self.body = body
        self.content_type = content_type
        super().__init__(f"Upstream {stage} request failed with HTTP {status}")


def random_uuid() -> str:
    return uuid.uuid4().hex


def _normalize_tokens(tokens: int | float) -> int:
    if isinstance(tokens, bool):
        raise ValueError("tokens must be a finite number, not bool")
    if isinstance(tokens, float) and not math.isfinite(tokens):
        raise ValueError(f"tokens must be finite, got {tokens!r}")
    if not isinstance(tokens, (int, float)):
        raise ValueError(f"tokens must be numeric, got {tokens!r}")
    return max(0, int(tokens))


def _build_instance_url(addr: str, endpoint: str) -> str:
    base = addr.strip().rstrip("/")
    if not base.startswith(("http://", "https://")):
        base = f"http://{base}"
    path = endpoint if endpoint.startswith("/") else f"/{endpoint}"
    return f"{base}{path}"


def build_upstream_headers(
    request_id: str,
    *,
    authorization: str | None = None,
    api_key: str | None = None,
) -> dict[str, str]:
    """Build upstream HTTP headers without emitting a broken ``Bearer None`` token."""
    headers = {"X-Request-Id": request_id}
    if authorization:
        headers["Authorization"] = authorization
    else:
        resolved_key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY")
        if resolved_key:
            headers["Authorization"] = f"Bearer {resolved_key}"
    return headers


def build_prefill_request(original_data: dict[str, Any]) -> dict[str, Any]:
    """Create a shallow Prefill payload capped at 1 token with non-streaming execution.

    Does not mutate ``original_data``. Caps ``max_tokens``, ``max_completion_tokens``, and
    ``min_tokens`` (> 1), disables streaming, and removes ``stream_options`` (which vLLM
    rejects when ``stream=False``).
    """
    prefill_request = dict(original_data)
    prefill_request["max_tokens"] = 1
    if (
        "max_completion_tokens" in prefill_request
        and prefill_request["max_completion_tokens"] is not None
    ):
        prefill_request["max_completion_tokens"] = 1
    min_tokens = prefill_request.get("min_tokens")
    if isinstance(min_tokens, int) and not isinstance(min_tokens, bool) and min_tokens > 1:
        prefill_request["min_tokens"] = 1
    prefill_request["stream"] = False
    prefill_request.pop("stream_options", None)
    return prefill_request


def normalize_chat_messages(messages: Any) -> list[dict[str, str]]:
    """Normalize OpenAI chat messages (including tool-call ``content: None`` and multimodal blocks)."""
    if not isinstance(messages, list):
        return []
    normalized: list[dict[str, str]] = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role", ""))
        raw_content = msg.get("content", "")
        if raw_content is None:
            content = ""
        elif isinstance(raw_content, list):
            parts: list[str] = []
            for part in raw_content:
                if isinstance(part, str):
                    parts.append(part)
                elif isinstance(part, dict) and part.get("type") == "text":
                    text = part.get("text")
                    if isinstance(text, str):
                        parts.append(text)
            content = "".join(parts)
        elif isinstance(raw_content, str):
            content = raw_content
        else:
            content = str(raw_content)
        normalized.append({"role": role, "content": content})
    return normalized


def count_chat_tokens_with_tokenizer(messages: Any, tokenizer: Any) -> int:
    """Count prompt tokens for ``/v1/chat/completions`` safely across text, multimodal, and tool calls.

    Falls back to encoding concatenated normalized message text if ``apply_chat_template`` is
    unavailable or raises (for example, base models without a chat template or strict role-alternation
    templates after tool-call messages).
    """
    normalized = normalize_chat_messages(messages)
    if not normalized:
        return 0
    try:
        text = tokenizer.apply_chat_template(
            normalized, add_generation_prompt=False, tokenize=False
        )
    except Exception as exc:
        logger.warning(f"apply_chat_template failed ({exc}); falling back to plain content count")
        text = "\n".join(msg["content"] for msg in normalized if msg["content"])
    if not text:
        return 0
    return len(tokenizer.encode(text, add_special_tokens=False))


def count_text_tokens_with_tokenizer(prompt: Any, tokenizer: Any) -> int:
    """Count prompt tokens for ``/v1/completions`` across str, list[str], list[int], and list[list[int]]."""
    if prompt is None:
        return 0
    if isinstance(prompt, str):
        return len(tokenizer.encode(prompt, add_special_tokens=False))
    if isinstance(prompt, list):
        if not prompt:
            return 0
        if all(isinstance(item, int) and not isinstance(item, bool) for item in prompt):
            return len(prompt)
        total = 0
        for item in prompt:
            if isinstance(item, str):
                total += len(tokenizer.encode(item, add_special_tokens=False))
            elif isinstance(item, list) and all(
                isinstance(tok, int) and not isinstance(tok, bool) for tok in item
            ):
                total += len(item)
        return total
    return len(tokenizer.encode(str(prompt), add_special_tokens=False))


class LoadManager:
    """Thread-safe instance registry and atomic load tracker for Prefill ('P') and Decode ('D') pools."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._instances: dict[str, dict[str, dict[str, Any]]] = {"P": {}, "D": {}}

    @staticmethod
    def _validate_rtype(rtype: str) -> None:
        if rtype not in _VALID_RESOURCE_TYPES:
            raise ValueError(f"Unknown resource type: {rtype!r}")

    def register(
        self,
        rtype: str,
        http_addr: str,
        zmq_addr: str,
        *,
        compute_ratio: float | None = None,
    ) -> None:
        self._validate_rtype(rtype)
        if not isinstance(http_addr, str) or not http_addr.strip():
            raise ValueError(f"Invalid http_addr: {http_addr!r}")
        if not isinstance(zmq_addr, str) or not zmq_addr.strip():
            raise ValueError(f"Invalid zmq_addr: {zmq_addr!r}")
        clean_http = http_addr.strip()
        clean_zmq = zmq_addr.strip()

        if compute_ratio is not None and (
            isinstance(compute_ratio, bool)
            or not isinstance(compute_ratio, (int, float))
            or not math.isfinite(compute_ratio)
            or compute_ratio <= 0
        ):
            raise ValueError(f"compute_ratio must be a finite number > 0, got {compute_ratio!r}")

        with self._lock:
            if clean_http not in self._instances[rtype]:
                self._instances[rtype][clean_http] = {
                    "zmq": clean_zmq,
                    "load_num": 0,
                    "load_len": 0,
                    "compute_ratio": float(compute_ratio) if compute_ratio is not None else 1.0,
                }
                logger.info(f"Registered new {rtype}-instance {clean_http} (zmq={clean_zmq})")
            else:
                self._instances[rtype][clean_http]["zmq"] = clean_zmq
                if compute_ratio is not None:
                    self._instances[rtype][clean_http]["compute_ratio"] = float(compute_ratio)

    def snapshot(self, rtype: str | None = None) -> dict[str, Any]:
        with self._lock:
            if rtype is not None:
                self._validate_rtype(rtype)
                return {addr: dict(info) for addr, info in self._instances[rtype].items()}
            return {
                pool: {addr: dict(info) for addr, info in instances.items()}
                for pool, instances in self._instances.items()
            }

    def increment_load(self, rtype: str, http_addr: str, tokens: int = 0) -> None:
        self._validate_rtype(rtype)
        safe_tokens = _normalize_tokens(tokens)
        with self._lock:
            info = self._instances[rtype][http_addr]
            info["load_num"] += 1
            info["load_len"] += safe_tokens
            logger.debug(f"[{rtype}] +1 load on {http_addr}, now={info['load_num']}")

    def decrement_load(self, rtype: str, http_addr: str, tokens: int = 0) -> None:
        self._validate_rtype(rtype)
        safe_tokens = _normalize_tokens(tokens)
        with self._lock:
            info = self._instances[rtype].get(http_addr)
            if info is None:
                logger.warning(f"[{rtype}] decrement_load skipped for unknown instance {http_addr}")
                return
            info["load_num"] = max(0, info["load_num"] - 1)
            info["load_len"] = max(0, info["load_len"] - safe_tokens)
            logger.debug(f"[{rtype}] -1 load on {http_addr}, now={info['load_num']}")

    def _select_locked(
        self, rtype: str, load_type: str, token_num: int = 0
    ) -> tuple[str, dict[str, Any]]:
        self._validate_rtype(rtype)
        pool = self._instances[rtype]
        if not pool:
            raise NoAvailableInstanceError(rtype)

        safe_tokens = _normalize_tokens(token_num)
        if load_type == "random":
            http_addr, info = random.choice(list(pool.items()))
        elif load_type == "robin":
            http_addr, info = min(pool.items(), key=lambda kv: kv[1]["load_num"])
        elif load_type == "slo":
            http_addr, info = min(
                pool.items(),
                key=lambda kv: (
                    (kv[1]["load_len"] + safe_tokens) / kv[1]["compute_ratio"],
                    kv[1]["load_num"] / kv[1]["compute_ratio"],
                ),
            )
        else:
            raise ValueError(f"Unknown load type: {load_type}")
        return http_addr, info

    def select_and_increment_load(
        self, rtype: str, load_type: str = "robin", token_num: int = 0
    ) -> tuple[str, str]:
        """Atomically select an instance and reserve its load under a single lock acquisition."""
        safe_tokens = _normalize_tokens(token_num)
        with self._lock:
            http_addr, info = self._select_locked(rtype, load_type, safe_tokens)
            info["load_num"] += 1
            info["load_len"] += safe_tokens
            zmq_addr = info["zmq"]
            logger.debug(
                f"[{rtype}] atomically selected {http_addr} via '{load_type}', load_num={info['load_num']}"
            )
            return http_addr, zmq_addr

    def get_random(self, rtype: str) -> tuple[str, str]:
        with self._lock:
            http_addr, info = self._select_locked(rtype, "random")
            return http_addr, info["zmq"]

    def get_robin_loaded(self, rtype: str) -> tuple[str, str]:
        with self._lock:
            http_addr, info = self._select_locked(rtype, "robin")
            return http_addr, info["zmq"]

    def get_slo_loaded(self, rtype: str, token_num: int = 0) -> tuple[str, str]:
        with self._lock:
            http_addr, info = self._select_locked(rtype, "slo", token_num)
            return http_addr, info["zmq"]

    def get_loaded(
        self, rtype: str, load_type: str = "robin", token_num: int = 0
    ) -> tuple[str, str]:
        with self._lock:
            http_addr, info = self._select_locked(rtype, load_type, token_num)
            return http_addr, info["zmq"]


def process_registration_frames(
    frames: list[bytes],
    *,
    load_manager: LoadManager,
    unpack_fn: Callable[[bytes], Any],
    prefill_instances: dict[str, str] | None = None,
    decode_instances: dict[str, str] | None = None,
    prefill_cv: threading.Condition | None = None,
    decode_cv: threading.Condition | None = None,
) -> bool:
    """Validate and apply a single ZMQ ROUTER registration multipart message without raising.

    Returns ``True`` when a valid P or D worker was registered, ``False`` otherwise.
    """
    if not isinstance(frames, (list, tuple)) or len(frames) != 2:
        logger.warning(
            f"Ignoring malformed registration multipart frame count: {len(frames) if isinstance(frames, (list, tuple)) else type(frames).__name__}"
        )
        return False

    _, message = frames
    try:
        data = unpack_fn(message)
    except Exception as exc:
        logger.warning(f"Ignoring unreadable registration payload: {exc}")
        return False

    if not isinstance(data, dict):
        logger.warning(f"Unexpected non-dict registration message: {data!r}")
        return False

    typ = data.get("type")
    http_addr = data.get("http_address")
    zmq_addr = data.get("zmq_address")
    if not isinstance(http_addr, str) or not http_addr.strip():
        logger.warning(f"Ignoring registration with invalid http_address: {data!r}")
        return False
    if not isinstance(zmq_addr, str) or not zmq_addr.strip():
        logger.warning(f"Ignoring registration with invalid zmq_address: {data!r}")
        return False

    clean_http = http_addr.strip()
    clean_zmq = zmq_addr.strip()
    if typ == "P":
        load_manager.register("P", clean_http, clean_zmq)
        if prefill_instances is not None and prefill_cv is not None:
            with prefill_cv:
                prefill_instances[clean_http] = clean_zmq
                prefill_cv.notify_all()
        return True
    if typ == "D":
        load_manager.register("D", clean_http, clean_zmq)
        if decode_instances is not None and decode_cv is not None:
            with decode_cv:
                decode_instances[clean_http] = clean_zmq
                decode_cv.notify_all()
        return True

    logger.warning(f"Unexpected registration message type: {data!r}")
    return False


async def forward_request(
    url: str,
    data: dict[str, Any],
    request_id: str,
    *,
    stage: str = "upstream",
    session: aiohttp.ClientSession | None = None,
    timeout: aiohttp.ClientTimeout = DEFAULT_AIOHTTP_TIMEOUT,
    authorization: str | None = None,
    api_key: str | None = None,
    chunk_size: int = 1024,
) -> AsyncIterator[bytes]:
    """POST JSON payload to an upstream worker and yield chunks, raising ``UpstreamError`` on non-200."""
    headers = build_upstream_headers(request_id, authorization=authorization, api_key=api_key)
    owned_session = session is None
    active_session = session if session is not None else aiohttp.ClientSession(timeout=timeout)
    try:
        async with active_session.post(url=url, json=data, headers=headers) as resp:
            if resp.status != 200:
                content = await resp.read()
                raise UpstreamError(
                    stage=stage,
                    status=resp.status,
                    body=content,
                    content_type=resp.headers.get("Content-Type"),
                )
            async for chunk in resp.content.iter_chunked(chunk_size):
                yield chunk
    finally:
        if owned_session:
            await active_session.close()


class DisaggResponse:
    """Response handle returned by ``execute_disagg_request`` with leak-proof cleanup.

    For non-200 responses, ``body`` is populated immediately and all upstream resources and
    load counters have already been released. For 200 streaming responses, calling
    ``iter_chunks()`` to completion or calling ``await aclose()`` (even if iteration was
    never started or stopped early) guarantees that Decode's load reservation, the upstream
    HTTP response, and any owned session are released exactly once.
    """

    def __init__(
        self,
        *,
        status: int,
        content_type: str | None,
        prefill_addr: str,
        decode_addr: str,
        request_id: str,
        body: bytes | None = None,
        resp: aiohttp.ClientResponse | None = None,
        owned_session: aiohttp.ClientSession | None = None,
        release_decode: Callable[[], None] | None = None,
        chunk_size: int = 1024,
    ) -> None:
        self.status = status
        self.content_type = content_type
        self.prefill_addr = prefill_addr
        self.decode_addr = decode_addr
        self.request_id = request_id
        self.body = body
        self._resp = resp
        self._owned_session = owned_session
        self._release_decode = release_decode
        self._chunk_size = chunk_size
        self._closed = body is not None
        self._stream_started = False
        self._eof = body is not None

    @property
    def is_streaming(self) -> bool:
        return self.body is None

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        resp = self._resp
        self._resp = None
        owned_session = self._owned_session
        self._owned_session = None
        release_decode = self._release_decode
        self._release_decode = None
        try:
            if release_decode is not None:
                release_decode()
        finally:
            try:
                if resp is not None:
                    if self._eof:
                        resp.release()
                        await resp.wait_for_close()
                    else:
                        resp.close()
            finally:
                if owned_session is not None:
                    await owned_session.close()

    async def iter_chunks(self) -> AsyncIterator[bytes]:
        if self.body is not None:
            if self.body:
                yield self.body
            return
        if self._closed:
            raise RuntimeError("Cannot iterate a closed DisaggResponse")
        if self._stream_started:
            raise RuntimeError("DisaggResponse stream can only be iterated once")
        self._stream_started = True

        resp = self._resp
        if resp is None:
            await self.aclose()
            return
        try:
            async for chunk in resp.content.iter_chunked(self._chunk_size):
                yield chunk
            self._eof = True
        finally:
            await self.aclose()

    async def read_all(self) -> bytes:
        if self.body is not None:
            return self.body
        chunks: list[bytes] = []
        async for chunk in self.iter_chunks():
            chunks.append(chunk)
        return b"".join(chunks)

    async def __aenter__(self) -> DisaggResponse:
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        await self.aclose()


class DisaggStreamBody:
    """Async-iterator body wrapper whose ``aclose()`` releases Decode resources even if never started.

    Unlike an async generator function (whose ``finally`` block does not run if ``aclose()`` is
    called before the first ``__anext__()``), Quart's ``IterableBody.__aexit__`` calling
    ``await body.aclose()`` unconditionally closes the underlying ``DisaggResponse`` and releases
    the Decode load reservation.
    """

    def __init__(self, response: DisaggResponse) -> None:
        self._response = response
        self._iterator: AsyncIterator[bytes] | None = None

    def __aiter__(self) -> DisaggStreamBody:
        return self

    async def __anext__(self) -> bytes:
        if self._iterator is None:
            self._iterator = self._response.iter_chunks()
        try:
            return await self._iterator.__anext__()
        except BaseException:
            await self.aclose()
            raise

    async def aclose(self) -> None:
        iterator = self._iterator
        self._iterator = None
        try:
            if iterator is not None:
                await iterator.aclose()
        finally:
            await self._response.aclose()


async def execute_disagg_request(
    lm: LoadManager,
    endpoint: str,
    original_data: dict[str, Any],
    *,
    strategy: str = "slo",
    prompt_tokens_num: int = 0,
    session: aiohttp.ClientSession | None = None,
    timeout: aiohttp.ClientTimeout = DEFAULT_AIOHTTP_TIMEOUT,
    authorization: str | None = None,
    api_key: str | None = None,
    request_id_generator: Callable[[], str] = random_uuid,
    chunk_size: int = 1024,
) -> DisaggResponse:
    """Execute disaggregated Prefill -> Decode routing with atomic P+D load reservation.

    Guarantees:
    - Both P and D loads are atomically reserved before awaiting Prefill so concurrent
      requests spread across Decode workers instead of stampeding onto a single worker.
    - If Prefill returns non-200 or raises (including setup errors or ``CancelledError``),
      P and D loads are immediately released and Decode is NEVER invoked.
    - Decode's HTTP status and Content-Type are inspected before returning a streaming
      response so non-200 Decode errors propagate their true status code.
    """
    if not isinstance(original_data, dict):
        raise ValueError("Request body must be a JSON object")

    safe_tokens = _normalize_tokens(prompt_tokens_num)
    prefill_addr, prefill_zmq = lm.select_and_increment_load("P", strategy, safe_tokens)
    prefill_released = False

    def release_prefill() -> None:
        nonlocal prefill_released
        if not prefill_released:
            prefill_released = True
            lm.decrement_load("P", prefill_addr, safe_tokens)

    try:
        decode_addr, decode_zmq = lm.select_and_increment_load("D", strategy, safe_tokens)
    except BaseException:
        release_prefill()
        raise

    decode_released = False

    def release_decode() -> None:
        nonlocal decode_released
        if not decode_released:
            decode_released = True
            lm.decrement_load("D", decode_addr, safe_tokens)

    # Stage 1: Build request + execute Prefill
    owned_prefill_session: aiohttp.ClientSession | None = None
    try:
        request_id = (
            f"___prefill_addr_{prefill_zmq}___decode_addr_{decode_zmq}_{request_id_generator()}"
        )
        headers = build_upstream_headers(request_id, authorization=authorization, api_key=api_key)
        prefill_request = build_prefill_request(original_data)
        prefill_url = _build_instance_url(prefill_addr, endpoint)
        decode_url = _build_instance_url(decode_addr, endpoint)

        if session is None:
            owned_prefill_session = aiohttp.ClientSession(timeout=timeout)
        prefill_session = session if session is not None else owned_prefill_session

        async with prefill_session.post(
            url=prefill_url, json=prefill_request, headers=headers
        ) as prefill_resp:
            prefill_body = await prefill_resp.read()
            if prefill_resp.status != 200:
                release_decode()
                return DisaggResponse(
                    status=prefill_resp.status,
                    content_type=prefill_resp.headers.get("Content-Type"),
                    prefill_addr=prefill_addr,
                    decode_addr=decode_addr,
                    request_id=request_id,
                    body=prefill_body,
                )
    except BaseException:
        release_decode()
        raise
    finally:
        release_prefill()
        if owned_prefill_session is not None:
            await owned_prefill_session.close()

    # Stage 2: Execute Decode (inspect status before returning stream)
    owned_decode_session: aiohttp.ClientSession | None = None
    decode_resp: aiohttp.ClientResponse | None = None
    try:
        if session is None:
            owned_decode_session = aiohttp.ClientSession(timeout=timeout)
        decode_session = session if session is not None else owned_decode_session

        decode_resp = await decode_session.post(url=decode_url, json=original_data, headers=headers)
        if decode_resp.status != 200:
            err_body = await decode_resp.read()
            err_ct = decode_resp.headers.get("Content-Type")
            err_status = decode_resp.status
            release_decode()
            try:
                decode_resp.release()
                await decode_resp.wait_for_close()
            finally:
                if owned_decode_session is not None:
                    await owned_decode_session.close()
            return DisaggResponse(
                status=err_status,
                content_type=err_ct,
                prefill_addr=prefill_addr,
                decode_addr=decode_addr,
                request_id=request_id,
                body=err_body,
            )
    except BaseException:
        release_decode()
        try:
            if decode_resp is not None:
                decode_resp.close()
        finally:
            if owned_decode_session is not None:
                await owned_decode_session.close()
        raise

    return DisaggResponse(
        status=decode_resp.status,
        content_type=decode_resp.headers.get("Content-Type"),
        prefill_addr=prefill_addr,
        decode_addr=decode_addr,
        request_id=request_id,
        resp=decode_resp,
        owned_session=owned_decode_session,
        release_decode=release_decode,
        chunk_size=chunk_size,
    )


async def dispatch_router_request(
    lm: LoadManager,
    endpoint: str,
    original_data: Any,
    *,
    strategy: str = "slo",
    token_counter: Callable[[str, dict[str, Any]], int] | None = None,
    session: aiohttp.ClientSession | None = None,
    timeout: aiohttp.ClientTimeout = DEFAULT_AIOHTTP_TIMEOUT,
    authorization: str | None = None,
    api_key: str | None = None,
) -> tuple[DisaggResponse | None, tuple[dict[str, str], int] | None]:
    """Validate request, compute SLO tokens, dispatch P->D, and map errors to HTTP status codes.

    Returns ``(DisaggResponse, None)`` on upstream response (200 streaming or non-200 error body)
    or ``(None, (error_json, status_code))`` for router-level errors (400/502/503/504/500).
    """
    try:
        if not isinstance(original_data, dict):
            return None, ({"error": "Request body must be a JSON object"}, 400)

        prompt_tokens_num = 0
        if strategy == "slo" and token_counter is not None:
            prompt_tokens_num = _normalize_tokens(token_counter(endpoint, original_data))
        logger.info(f"---------------- prompt_tokens_num {prompt_tokens_num} -------------- ")

        result = await execute_disagg_request(
            lm,
            endpoint,
            original_data,
            strategy=strategy,
            prompt_tokens_num=prompt_tokens_num,
            session=session,
            timeout=timeout,
            authorization=authorization,
            api_key=api_key,
        )
        return result, None
    except NoAvailableInstanceError as exc:
        logger.logger.error("No available upstream instance", exc_info=exc)
        return None, ({"error": str(exc)}, 503)
    except (TimeoutError, asyncio.TimeoutError, aiohttp.ServerTimeoutError) as exc:
        logger.logger.error("Upstream request timed out in proxy server", exc_info=exc)
        return None, ({"error": "Upstream request timed out"}, 504)
    except aiohttp.ClientError as exc:
        logger.logger.error("Upstream connection error in proxy server", exc_info=exc)
        return None, ({"error": f"Upstream connection error: {exc}"}, 502)
    except Exception as exc:
        logger.logger.error("Error in proxy server", exc_info=exc)
        return None, ({"error": str(exc)}, 500)
