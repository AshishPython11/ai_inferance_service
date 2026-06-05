"""
Request Context Middleware.

Responsibilities:
  1. Extract or generate a correlation ID (UUID4) per request.
     Reads X-Request-ID from the incoming request if present,
     otherwise generates a new UUID4.

  2. Store the ID in the `request_id_var` ContextVar so that every
     logger call made during this request automatically includes it
     in the JSON log output — without passing it through function args.

  3. Emit a structured access log line for every completed HTTP request
     (method, path, status code, latency_ms).

  4. Append X-Request-ID to the response headers so clients can
     correlate their requests to server-side logs.

Pure ASGI implementation to support streaming responses without buffering.
"""
from __future__ import annotations

import logging
import time
import uuid

from starlette.datastructures import Headers, MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.core.logging import request_id_var

logger = logging.getLogger(__name__)


class RequestContextMiddleware:
    """Pure ASGI middleware for request correlation IDs and access logging."""

    def __init__(self, app: ASGIApp) -> None:
        self._app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return

        headers = Headers(scope=scope)
        request_id = headers.get("x-request-id") or str(uuid.uuid4())
        start_time = time.monotonic()

        # Store in ContextVar — readable by any logger during this request
        token = request_id_var.set(request_id)

        async def send_with_context(message: Message) -> None:
            if message["type"] == "http.response.start":
                # Inject X-Request-ID into response headers
                raw_headers: list = list(message.get("headers", []))
                raw_headers.append((b"x-request-id", request_id.encode()))
                message = {**message, "headers": raw_headers}

                # Access log
                duration_ms = (time.monotonic() - start_time) * 1000
                method = scope.get("method", "UNKNOWN")
                path = scope.get("path", "/")
                status = message.get("status", 0)
                logger.info(
                    "HTTP request",
                    extra={
                        "method": method,
                        "path": path,
                        "status": status,
                        "latency_ms": round(duration_ms, 2),
                        "request_id": request_id,
                    },
                )

            await send(message)

        try:
            await self._app(scope, receive, send_with_context)
        finally:
            request_id_var.reset(token)
