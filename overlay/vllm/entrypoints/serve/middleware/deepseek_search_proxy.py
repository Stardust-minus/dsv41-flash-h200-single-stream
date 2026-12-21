# SPDX-License-Identifier: Apache-2.0
# Pure ASGI proxy that forwards Anthropic server-side web_search/web_fetch
# requests (e.g. Claude Code's `web_search_20250305` sub-requests) from vLLM's
# `/v1/messages` endpoint to DeepSeek's Anthropic-compatible API, while keeping
# all normal conversations and local tool calls on local vLLM.
import json
import logging
import os
from typing import Any

import httpx
from starlette._utils import get_route_path
from starlette.datastructures import Headers
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

logger = logging.getLogger("vllm.entrypoints.serve.middleware.deepseek_search_proxy")

_HOP_BY_HOP_HEADERS = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
        "content-encoding",
        "content-length",
    }
)


def _is_server_web_tool(tool: Any) -> bool:
    if not isinstance(tool, dict):
        return False
    tool_type = tool.get("type")
    if not isinstance(tool_type, str):
        return False
    return tool_type.startswith("web_search") or tool_type.startswith(
        "deepseek_web_search"
    )


async def _empty_receive() -> Message:
    return {"type": "http.disconnect"}


def _make_replay_receive(body: bytes, orig_receive: Receive) -> Receive:
    sent = False

    async def replay_receive() -> Message:
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": body, "more_body": False}
        return await orig_receive()

    return replay_receive


def _replace_content_length(scope: Scope, new_len: int) -> Scope:
    new_headers = [
        (k, v)
        for (k, v) in scope.get("headers", [])
        if k.lower() != b"content-length"
    ]
    new_headers.append((b"content-length", str(new_len).encode("ascii")))
    new_scope = dict(scope)
    new_scope["headers"] = new_headers
    return new_scope


class DeepSeekSearchProxyMiddleware:
    """ASGI middleware intercepting Anthropic server-side web_search/web_fetch
    requests and streaming them through DeepSeek's Anthropic-compatible API.

    Environment variables:
      - DEEPSEEK_SEARCH_API_KEY: DeepSeek API key (feature disabled if unset)
      - DEEPSEEK_SEARCH_BASE_URL: default "https://api.deepseek.com/anthropic"
      - DEEPSEEK_SEARCH_MODEL: default "deepseek-chat"
      - DEEPSEEK_SEARCH_TIMEOUT_S: default "120"
      - DEEPSEEK_SEARCH_FORWARD_MIXED: "0" (default: forward only pure web-tool
        requests, strip unsupported web tools if mixed with local custom tools)
        or "1" (forward any request containing web_search_*/web_fetch_*).
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app
        self.api_key = os.environ.get("DEEPSEEK_SEARCH_API_KEY", "").strip()
        self.base_url = os.environ.get(
            "DEEPSEEK_SEARCH_BASE_URL", "https://api.deepseek.com/anthropic"
        ).rstrip("/")
        self.target_model = (
            os.environ.get("DEEPSEEK_SEARCH_MODEL", "deepseek-chat").strip()
            or "deepseek-chat"
        )
        self.timeout_s = float(os.environ.get("DEEPSEEK_SEARCH_TIMEOUT_S", "120"))
        self.forward_mixed = os.environ.get("DEEPSEEK_SEARCH_FORWARD_MIXED", "0") == "1"
        self._client: httpx.AsyncClient | None = None
        if self.api_key:
            logger.info(
                "DeepSeekSearchProxyMiddleware enabled: base_url=%s model=%s forward_mixed=%s",
                self.base_url,
                self.target_model,
                self.forward_mixed,
            )

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                timeout=httpx.Timeout(self.timeout_s, connect=15.0),
                follow_redirects=True,
            )
        return self._client

    async def _forward_to_deepseek(
        self,
        scope: Scope,
        send: Send,
        url_path: str,
        payload: dict[str, Any],
    ) -> None:
        orig_model = payload.get("model")
        fwd_payload = dict(payload)
        fwd_payload["model"] = self.target_model

        qs = scope.get("query_string", b"").decode("latin-1")
        target_url = f"{self.base_url}{url_path}"
        if qs:
            target_url = f"{target_url}?{qs}"

        in_headers = Headers(scope=scope)
        fwd_headers = {
            "content-type": "application/json",
            "accept-encoding": "identity",
            "x-api-key": self.api_key,
            "anthropic-version": in_headers.get("anthropic-version", "2023-06-01"),
        }
        if beta := in_headers.get("anthropic-beta"):
            fwd_headers["anthropic-beta"] = beta
        if accept := in_headers.get("accept"):
            fwd_headers["accept"] = accept

        is_stream = bool(fwd_payload.get("stream", False))
        logger.info(
            "Forwarding %s (model=%s -> %s, stream=%s, tools=%s) to %s",
            url_path,
            orig_model,
            self.target_model,
            is_stream,
            [t.get("type") for t in fwd_payload.get("tools", []) if isinstance(t, dict)],
            self.base_url,
        )

        client = self._get_client()
        try:
            async with client.stream(
                "POST",
                target_url,
                headers=fwd_headers,
                content=json.dumps(fwd_payload).encode("utf-8"),
            ) as resp:
                resp_headers: list[tuple[bytes, bytes]] = []
                for k, v in resp.headers.raw:
                    if k.lower().decode("latin-1") in _HOP_BY_HOP_HEADERS:
                        continue
                    resp_headers.append((k, v))

                await send(
                    {
                        "type": "http.response.start",
                        "status": resp.status_code,
                        "headers": resp_headers,
                    }
                )
                async for chunk in resp.aiter_bytes():
                    if chunk:
                        await send(
                            {
                                "type": "http.response.body",
                                "body": chunk,
                                "more_body": True,
                            }
                        )
                await send(
                    {
                        "type": "http.response.body",
                        "body": b"",
                        "more_body": False,
                    }
                )
        except Exception as exc:
            logger.exception("DeepSeek search proxy request failed: %s", exc)
            err_resp = JSONResponse(
                content={
                    "type": "error",
                    "error": {
                        "type": "api_error",
                        "message": f"Upstream DeepSeek search proxy error: {exc}",
                    },
                },
                status_code=502,
            )
            await err_resp(scope, _empty_receive, send)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if (
            not self.api_key
            or scope["type"] != "http"
            or scope.get("method") != "POST"
        ):
            await self.app(scope, receive, send)
            return

        url_path = get_route_path(scope)
        if url_path not in ("/v1/messages", "/v1/messages/count_tokens"):
            await self.app(scope, receive, send)
            return

        # Read complete request body once
        chunks: list[bytes] = []
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            chunk = message.get("body", b"")
            if chunk:
                chunks.append(chunk)
            if not message.get("more_body", False):
                break
        body = b"".join(chunks)

        # Zero-JSON-parse fast path for normal coding/chat requests
        if b"web_search" not in body:
            await self.app(scope, _make_replay_receive(body, receive), send)
            return

        try:
            payload = json.loads(body)
        except Exception:
            await self.app(scope, _make_replay_receive(body, receive), send)
            return

        tools = payload.get("tools") if isinstance(payload, dict) else None
        if not isinstance(tools, list) or not tools:
            await self.app(scope, _make_replay_receive(body, receive), send)
            return

        web_tools = [t for t in tools if _is_server_web_tool(t)]
        if not web_tools:
            await self.app(scope, _make_replay_receive(body, receive), send)
            return

        other_tools = [t for t in tools if not _is_server_web_tool(t)]
        if not other_tools or self.forward_mixed:
            await self._forward_to_deepseek(scope, send, url_path, payload)
            return

        # Mixed tools (local custom tools + server web tool) with forward_mixed=False:
        # Strip unsupported Anthropic server web tools so local vLLM handles custom tools cleanly.
        logger.warning(
            "Stripping unsupported server web tools %s from mixed /v1/messages request "
            "(keeping %d local tools; set DEEPSEEK_SEARCH_FORWARD_MIXED=1 to forward mixed requests)",
            [t.get("type") for t in web_tools],
            len(other_tools),
        )
        cleaned_payload = dict(payload)
        cleaned_payload["tools"] = other_tools
        cleaned_body = json.dumps(cleaned_payload).encode("utf-8")
        await self.app(
            _replace_content_length(scope, len(cleaned_body)),
            _make_replay_receive(cleaned_body, receive),
            send,
        )
