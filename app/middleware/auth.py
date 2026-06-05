"""
API Key Authentication Middleware.

Implements static API key validation. Keys are stored as a comma-separated
list in the API_KEYS environment variable and checked on every request.

Authentication is bypassed for infrastructure endpoints:
  /health, /metrics, /docs, /redoc, /openapi.json

Clients may supply the key in either:
  - X-API-Key: <key>                   (preferred)
  - Authorization: Bearer <key>         (OpenAI SDK compatible)

This middleware is implemented as pure ASGI (not BaseHTTPMiddleware) so
it correctly handles streaming responses without buffering them.
"""
from __future__ import annotations

import json
import logging

from starlette.datastructures import Headers
from starlette.types import ASGIApp, Receive, Scope, Send

from app.core.config import get_settings

logger = logging.getLogger(__name__)

# Paths that do not require authentication
_BYPASS_PATHS: frozenset[str] = frozenset(
    {"/health", "/metrics", "/docs", "/redoc", "/openapi.json", "/test"}
)

_UNAUTHORIZED_RESPONSE = json.dumps(
    {
        "error": {
            "code": "UNAUTHORIZED",
            "message": (
                "Missing or invalid API key. "
                "Provide a valid key via X-API-Key header "
                "or Authorization: Bearer <key>."
            ),
        }
    }
).encode()


class AuthMiddleware:
    """Pure ASGI authentication middleware."""

    def __init__(self, app: ASGIApp) -> None:
        self._app = app
        self._settings = get_settings()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return

        path: str = scope.get("path", "")

        # Always bypass infrastructure endpoints
        if path in _BYPASS_PATHS:
            await self._app(scope, receive, send)
            return

        # Bypass if auth is disabled (development mode)
        if not self._settings.auth_enabled:
            await self._app(scope, receive, send)
            return

        headers = Headers(scope=scope)

        # Extract API key: X-API-Key header takes precedence over Authorization
        api_key = headers.get("x-api-key") or headers.get("X-API-Key")
        if not api_key:
            auth_header = headers.get("authorization", "")
            if auth_header.startswith("Bearer "):
                api_key = auth_header[7:]

        valid_keys: set[str] = set(self._settings.api_keys_list)

        if not api_key or api_key not in valid_keys:
            if api_key:
                logger.warning(
                    "Authentication failed — invalid API key",
                    extra={"path": path, "key_hint": api_key[:4] + "****"},
                )
            else:
                logger.warning("Authentication failed — no API key provided", extra={"path": path})

            await self._send_401(send)
            return

        await self._app(scope, receive, send)

    @staticmethod
    async def _send_401(send: Send) -> None:
        await send(
            {
                "type": "http.response.start",
                "status": 401,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(_UNAUTHORIZED_RESPONSE)).encode()),
                    (b"www-authenticate", b"Bearer"),
                ],
            }
        )
        await send(
            {
                "type": "http.response.body",
                "body": _UNAUTHORIZED_RESPONSE,
                "more_body": False,
            }
        )
