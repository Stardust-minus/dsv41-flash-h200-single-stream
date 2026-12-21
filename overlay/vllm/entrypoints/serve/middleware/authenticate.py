# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Extended overlay: supports both `Authorization: Bearer <key>` (OpenAI / Anthropic Bearer)
# and `x-api-key: <key>` (Anthropic SDK / Claude Code) with constant-time SHA-256 checks.
import hashlib
import secrets
from collections.abc import Awaitable

from starlette._utils import get_route_path
from starlette.datastructures import Headers
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

GUARDED_PREFIX = ("/v1", "/v2", "/inference", "/cohere")


class AuthenticationMiddleware:
    """Pure ASGI middleware that authenticates each request by checking
    `Authorization: Bearer <key>` or `x-api-key: <key>` against configured API keys.

    Note:
        Authentication is skipped when:
        1. The HTTP method is OPTIONS.
        2. The request path doesn't start with GUARDED_PREFIX (e.g. /health).
    """

    def __init__(self, app: ASGIApp, tokens: list[str]) -> None:
        from .deepseek_search_proxy import DeepSeekSearchProxyMiddleware

        # Wrap inner app so DeepSeek web_search forwarding ALWAYS runs AFTER auth succeeds.
        self.app = DeepSeekSearchProxyMiddleware(app)
        self.api_tokens = [hashlib.sha256(t.encode("utf-8")).digest() for t in tokens]

    def _matches_any(self, candidate: str) -> bool:
        if not candidate:
            return False
        cand_hash = hashlib.sha256(candidate.encode("utf-8")).digest()
        token_match = False
        for token_hash in self.api_tokens:
            token_match |= secrets.compare_digest(cand_hash, token_hash)
        return token_match

    def verify_token(self, headers: Headers) -> bool:
        authorization_header_value = headers.get("Authorization")
        if authorization_header_value:
            scheme, _, param = authorization_header_value.partition(" ")
            if scheme.lower() == "bearer" and self._matches_any(param):
                return True

        x_api_key = headers.get("x-api-key")
        if x_api_key and self._matches_any(x_api_key):
            return True

        return False

    def __call__(self, scope: Scope, receive: Receive, send: Send) -> Awaitable[None]:
        if (
            scope["type"] not in ("http", "websocket")
            or scope.get("method") == "OPTIONS"
        ):
            return self.app(scope, receive, send)
        url_path = get_route_path(scope)
        headers = Headers(scope=scope)
        if url_path.startswith(GUARDED_PREFIX) and not self.verify_token(headers):
            if url_path.startswith("/v1/messages"):
                response = JSONResponse(
                    content={
                        "type": "error",
                        "error": {
                            "type": "authentication_error",
                            "message": "Invalid or missing API key.",
                        },
                    },
                    status_code=401,
                )
            else:
                response = JSONResponse(
                    content={"error": "Unauthorized"}, status_code=401
                )
            return response(scope, receive, send)
        return self.app(scope, receive, send)
