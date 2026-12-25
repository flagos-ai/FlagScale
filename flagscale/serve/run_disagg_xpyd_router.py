# Copyright (c) 2025, BAAI. All rights reserved.
#
# Adopted from https://github.com/vllm-project/vllm/blob/1ad957950ffc1552af5abda78c03d88ddb67945b/examples/online_serving/disagg_xpyd/disagg_prefill_proxy_xpyd.py. Below is the original copyright:
#
# SPDX-License-Identifier: Apache-2.0
#


import socket
import threading
from functools import lru_cache
from typing import Any

import aiohttp
import msgpack
import zmq
from quart import Quart, Response, request
from transformers import AutoTokenizer

from flagscale import serve
from flagscale.logger import logger
from flagscale.serve.disagg_xpyd_core import (
    DEFAULT_AIOHTTP_TIMEOUT as AIOHTTP_TIMEOUT,
    DisaggStreamBody,
    LoadManager,
    NoAvailableInstanceError,
    UpstreamError,
    build_prefill_request,
    count_chat_tokens_with_tokenizer,
    count_text_tokens_with_tokenizer,
    dispatch_router_request,
    forward_request,
    process_registration_frames,
    random_uuid,
)

__all__ = [
    "AIOHTTP_TIMEOUT",
    "DisaggStreamBody",
    "LoadManager",
    "NoAvailableInstanceError",
    "UpstreamError",
    "app",
    "build_prefill_request",
    "count_chat_tokens",
    "count_text_tokens",
    "decode_cv",
    "decode_instances",
    "forward_request",
    "handle_request",
    "lm",
    "load_hf_tokenizer",
    "main",
    "prefill_cv",
    "prefill_instances",
    "random_uuid",
    "start_service_discovery",
]

serve.load_args()
TASK_CONFIG = serve.task_config
_SERVE_CFG = TASK_CONFIG.get("serve", None) or []
_ENGINE_ARGS = ((_SERVE_CFG[0] or {}).get("engine_args", None) or {}) if _SERVE_CFG else {}
MODEL_PATH = _ENGINE_ARGS.get("model", None)

# Scheduling strategy: 'random', 'robin', 'slo'
_EXPERIMENT_CFG = TASK_CONFIG.get("experiment", None) or {}
_RUNNER_CFG = _EXPERIMENT_CFG.get("runner", None) or {}
_DEPLOY_CFG = _RUNNER_CFG.get("deploy", None) or {}
SCHEDULING_STRATEGY = _DEPLOY_CFG.get("prefill_decode_strategy", None) or "slo"


@lru_cache(maxsize=32)
def load_hf_tokenizer(model_path: str):
    return AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)


def count_chat_tokens(messages: Any) -> int:
    if not MODEL_PATH:
        logger.warning("MODEL_PATH is not configured; defaulting prompt token count to 0")
        return 0
    tokenizer = load_hf_tokenizer(MODEL_PATH)
    return count_chat_tokens_with_tokenizer(messages, tokenizer)


def count_text_tokens(prompt: Any) -> int:
    if not MODEL_PATH:
        logger.warning("MODEL_PATH is not configured; defaulting prompt token count to 0")
        return 0
    tokenizer = load_hf_tokenizer(MODEL_PATH)
    return count_text_tokens_with_tokenizer(prompt, tokenizer)


def _count_request_tokens(endpoint: str, payload: dict[str, Any]) -> int:
    if endpoint.endswith("/chat/completions"):
        return count_chat_tokens(payload.get("messages"))
    return count_text_tokens(payload.get("prompt"))


# -----------------------------------------------------------------------------
# Globals & configuration
# -----------------------------------------------------------------------------
lm = LoadManager()

# Legacy registration dicts & Conditions retained for external waiting
prefill_instances: dict[str, str] = {}
decode_instances: dict[str, str] = {}
prefill_cv = threading.Condition()
decode_cv = threading.Condition()


# -----------------------------------------------------------------------------
# Service discovery: receive instance registrations
# -----------------------------------------------------------------------------
def _listen_for_register(poller, router_socket):
    while True:
        try:
            socks = dict(poller.poll())
            if router_socket in socks:
                frames = router_socket.recv_multipart()
                process_registration_frames(
                    frames,
                    load_manager=lm,
                    unpack_fn=msgpack.loads,
                    prefill_instances=prefill_instances,
                    decode_instances=decode_instances,
                    prefill_cv=prefill_cv,
                    decode_cv=decode_cv,
                )
        except Exception as exc:
            logger.logger.error("Error in service discovery registration loop", exc_info=exc)


def start_service_discovery(hostname, port):
    if not hostname:
        hostname = socket.gethostname()
    if port == 0:
        raise ValueError("Port cannot be 0")

    context = zmq.Context()
    router_socket = context.socket(zmq.ROUTER)
    router_socket.bind(f"tcp://{hostname}:{port}")

    poller = zmq.Poller()
    poller.register(router_socket, zmq.POLLIN)

    listener = threading.Thread(
        target=_listen_for_register, args=[poller, router_socket], daemon=True
    )
    listener.start()
    return listener


# -----------------------------------------------------------------------------
# HTTP proxy & request forwarding
# -----------------------------------------------------------------------------
app = Quart(__name__)
_http_session: aiohttp.ClientSession | None = None


@app.before_serving
async def _init_http_session() -> None:
    global _http_session
    if _http_session is None or _http_session.closed:
        _http_session = aiohttp.ClientSession(
            timeout=AIOHTTP_TIMEOUT,
            connector=aiohttp.TCPConnector(limit=0),
        )


@app.after_serving
async def _close_http_session() -> None:
    global _http_session
    if _http_session is not None and not _http_session.closed:
        await _http_session.close()
    _http_session = None


# support both /v1/completions and /v1/chat/completions
@app.route("/v1/completions", methods=["POST"])
@app.route("/v1/chat/completions", methods=["POST"])
async def handle_request():
    original_data = await request.get_json(silent=True)
    endpoint = request.path  # this will be '/v1/completions' or '/v1/chat/completions'
    active_session = (
        _http_session if _http_session is not None and not _http_session.closed else None
    )
    result, error = await dispatch_router_request(
        lm,
        endpoint,
        original_data,
        strategy=SCHEDULING_STRATEGY,
        token_counter=_count_request_tokens,
        session=active_session,
        timeout=AIOHTTP_TIMEOUT,
        authorization=request.headers.get("Authorization"),
    )
    if error is not None:
        return error
    assert result is not None

    if not result.is_streaming:
        headers = {"Content-Type": result.content_type} if result.content_type else None
        return Response(result.body or b"", status=result.status, headers=headers)

    body = DisaggStreamBody(result)
    try:
        headers = {"Content-Type": result.content_type} if result.content_type else None
        resp = Response(body, status=result.status, headers=headers)
        resp.timeout = None
        return resp
    except BaseException:
        await body.aclose()
        raise


def main():
    experiment_cfg = TASK_CONFIG.get("experiment", None) or {}
    runner_cfg = experiment_cfg.get("runner", None) or {}
    deploy_config = runner_cfg.get("deploy", None) or {}
    serve_port = deploy_config.get("port", None)
    # Used to register with the pd service discovery
    pd_proxy_port = deploy_config.get("pd_proxy_port", None)
    if not serve_port:
        raise ValueError("No port specified in deploy config")
    if not pd_proxy_port:
        raise ValueError("No pd_proxy_port specified in deploy config")
    logger.info(
        f"Starting Proxy Server...with pd_proxy_port {pd_proxy_port} and serve_port {serve_port}"
    )
    listener = start_service_discovery("0.0.0.0", pd_proxy_port)
    app.run(host="0.0.0.0", port=serve_port)
    listener.join()


if __name__ == "__main__":
    main()
