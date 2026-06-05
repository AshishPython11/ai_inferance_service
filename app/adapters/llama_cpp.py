"""
llama.cpp Adapter.

Communicates with llama-server (the llama.cpp HTTP server) via its
OpenAI-compatible REST API. llama-server runs as a separate Docker
container and is started with --parallel 10 to enable concurrent slots.

The adapter maintains a persistent httpx.AsyncClient connection pool
for efficient reuse across requests.
"""
from __future__ import annotations

import json
import logging
import time
import uuid
from typing import AsyncGenerator, Optional

import httpx

from app.adapters.base import BaseInferenceAdapter, HealthStatus
from app.core.config import Settings
from app.schemas.chat import (
    ChatChoice,
    ChatCompletionChunk,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessageResponse,
    StreamChoice,
    StreamDelta,
    UsageInfo,
)

logger = logging.getLogger(__name__)


class LlamaCppAdapter(BaseInferenceAdapter):
    """
    Adapter for llama-server (llama.cpp OpenAI-compatible HTTP API).

    llama-server exposes:
      POST /v1/chat/completions  (blocking and streaming)
      GET  /v1/models
      GET  /health
    """

    def __init__(self, settings: Settings, model_id: str) -> None:
        self._base_url = settings.llama_base_url
        self._model_id = model_id
        # Separate timeouts for connect vs. read (inference can take minutes)
        self._timeout = httpx.Timeout(
            connect=10.0,
            read=settings.request_timeout + 30,  # buffer beyond service timeout
            write=30.0,
            pool=5.0,
        )
        self._client: Optional[httpx.AsyncClient] = None

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    async def _get_client(self) -> httpx.AsyncClient:
        """Return the shared async HTTP client, creating it if necessary."""
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                base_url=self._base_url,
                timeout=self._timeout,
                headers={"Content-Type": "application/json"},
                # Keep-alive for connection reuse across requests
                limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
            )
        return self._client

    async def close(self) -> None:
        if self._client and not self._client.is_closed:
            await self._client.aclose()
            self._client = None

    # ── Request builder ───────────────────────────────────────────────────────

    def _build_payload(self, request: ChatCompletionRequest, stream: bool) -> dict:
        payload: dict = {
            "model": self._model_id,
            "messages": [m.model_dump(exclude_none=True) for m in request.messages],
            "temperature": request.temperature,
            "stream": stream,
        }
        if request.max_tokens is not None:
            payload["max_tokens"] = request.max_tokens
        if request.top_p != 1.0:
            payload["top_p"] = request.top_p
        if request.stop:
            payload["stop"] = request.stop
        if request.presence_penalty != 0.0:
            payload["presence_penalty"] = request.presence_penalty
        if request.frequency_penalty != 0.0:
            payload["frequency_penalty"] = request.frequency_penalty
        return payload

    # ── Non-streaming inference ───────────────────────────────────────────────

    async def generate(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        client = await self._get_client()
        payload = self._build_payload(request, stream=False)

        try:
            response = await client.post("/v1/chat/completions", json=payload)
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            body_preview = exc.response.text[:300]
            logger.error(
                "llama-server HTTP error",
                extra={"status": exc.response.status_code, "body": body_preview},
            )
            raise RuntimeError(
                f"llama-server returned HTTP {exc.response.status_code}: {body_preview}"
            ) from exc
        except httpx.RequestError as exc:
            logger.error("llama-server connection error", extra={"error": str(exc)})
            raise RuntimeError(f"llama-server connection failed: {exc}") from exc

        data = response.json()
        return self._parse_completion_response(data)

    def _parse_completion_response(self, data: dict) -> ChatCompletionResponse:
        choice_data = data["choices"][0]
        usage_data = data.get("usage", {})
        return ChatCompletionResponse(
            id=data.get("id", f"chatcmpl-{uuid.uuid4().hex[:12]}"),
            model=self._model_id,
            choices=[
                ChatChoice(
                    index=0,
                    message=ChatMessageResponse(
                        content=choice_data["message"]["content"] or "",
                    ),
                    finish_reason=choice_data.get("finish_reason", "stop") or "stop",
                )
            ],
            usage=UsageInfo(
                prompt_tokens=usage_data.get("prompt_tokens", 0),
                completion_tokens=usage_data.get("completion_tokens", 0),
                total_tokens=usage_data.get("total_tokens", 0),
            ),
        )

    # ── Streaming inference ───────────────────────────────────────────────────

    async def stream_generate(
        self, request: ChatCompletionRequest
    ) -> AsyncGenerator[ChatCompletionChunk, None]:
        client = await self._get_client()
        payload = self._build_payload(request, stream=True)

        stream_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        created = int(time.time())

        # First chunk: announce role (OpenAI streaming protocol)
        yield ChatCompletionChunk(
            id=stream_id,
            created=created,
            model=self._model_id,
            choices=[
                StreamChoice(
                    index=0,
                    delta=StreamDelta(role="assistant"),
                    finish_reason=None,
                )
            ],
        )

        try:
            async with client.stream("POST", "/v1/chat/completions", json=payload) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line:
                        continue
                    if line == "data: [DONE]":
                        break
                    if not line.startswith("data: "):
                        continue

                    raw_json = line[len("data: "):]
                    try:
                        chunk_data = json.loads(raw_json)
                    except json.JSONDecodeError as exc:
                        logger.warning("Malformed SSE chunk from llama-server", extra={"raw": raw_json[:100]})
                        continue

                    choices = chunk_data.get("choices", [])
                    if not choices:
                        continue

                    choice = choices[0]
                    delta_data = choice.get("delta", {})
                    content = delta_data.get("content")
                    finish_reason = choice.get("finish_reason")

                    if content is not None or finish_reason is not None:
                        yield ChatCompletionChunk(
                            id=stream_id,
                            created=created,
                            model=self._model_id,
                            choices=[
                                StreamChoice(
                                    index=0,
                                    delta=StreamDelta(content=content),
                                    finish_reason=finish_reason,
                                )
                            ],
                        )

        except httpx.HTTPStatusError as exc:
            logger.error(
                "llama-server streaming HTTP error",
                extra={"status": exc.response.status_code},
            )
            raise RuntimeError(
                f"llama-server streaming failed with HTTP {exc.response.status_code}"
            ) from exc
        except httpx.RequestError as exc:
            logger.error("llama-server stream connection error", extra={"error": str(exc)})
            raise RuntimeError(f"llama-server streaming connection failed: {exc}") from exc

    # ── Health check ──────────────────────────────────────────────────────────

    async def health_check(self) -> HealthStatus:
        client = await self._get_client()
        start = time.monotonic()
        try:
            response = await client.get("/health", timeout=5.0)
            latency_ms = (time.monotonic() - start) * 1000
            if response.status_code == 200:
                return HealthStatus(
                    healthy=True,
                    message="llama-server is healthy",
                    latency_ms=latency_ms,
                )
            return HealthStatus(
                healthy=False,
                message=f"llama-server returned HTTP {response.status_code}",
                latency_ms=latency_ms,
            )
        except Exception as exc:
            latency_ms = (time.monotonic() - start) * 1000
            return HealthStatus(healthy=False, message=str(exc), latency_ms=latency_ms)

    async def get_model_id(self) -> str:
        return self._model_id
