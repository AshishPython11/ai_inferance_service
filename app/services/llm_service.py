"""
LLM Service — request orchestration layer.

This is the single point of coordination between the API layer and the
inference backend. It composes:

  1. Cache lookup (avoid inference for repeated requests)
  2. Queue / concurrency control (InferenceQueue)
  3. Circuit breaker (fail-fast when backend is unhealthy)
  4. Inference execution (via the adapter)
  5. Metrics recording
  6. Cache population (store result for future hits)

The API layer calls only complete() and stream_complete() and is
entirely unaware of the queue, cache, or circuit breaker.
"""
from __future__ import annotations

import asyncio
import logging
import time
from typing import AsyncGenerator

from app.adapters.base import BaseInferenceAdapter, HealthStatus
from app.core.circuit_breaker import CircuitBreaker, CircuitBreakerError
from app.core.config import Settings
from app.core.metrics import (
    INFERENCE_REQUEST_DURATION_SECONDS,
    INFERENCE_REQUESTS_TOTAL,
    INFERENCE_TOKENS_TOTAL,
)
from app.schemas.chat import (
    ChatCompletionChunk,
    ChatCompletionRequest,
    ChatCompletionResponse,
)
from app.services.cache_service import CacheService
from app.services.queue_service import InferenceQueue, QueueFullError, QueueWaitTimeoutError

logger = logging.getLogger(__name__)


class LLMService:
    """Orchestrates all inference requests through cache → queue → circuit breaker → adapter."""

    def __init__(
        self,
        adapter: BaseInferenceAdapter,
        queue: InferenceQueue,
        cache: CacheService,
        circuit_breaker: CircuitBreaker,
        settings: Settings,
    ) -> None:
        self._adapter = adapter
        self._queue = queue
        self._cache = cache
        self._breaker = circuit_breaker
        self._settings = settings

    # ── Non-streaming ─────────────────────────────────────────────────────────

    async def complete(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        """
        Execute a non-streaming inference request.

        Returns a complete ChatCompletionResponse.
        Raises QueueFullError, QueueWaitTimeoutError, TimeoutError, or RuntimeError.
        """
        start_time = time.monotonic()

        # ── 1. Cache lookup ───────────────────────────────────────────────────
        cached = await self._cache.get(request)
        if cached is not None:
            logger.info(
                "Cache hit — skipping inference",
                extra={"model": request.model, "cache": "hit"},
            )
            INFERENCE_REQUESTS_TOTAL.labels(model=request.model, status="success").inc()
            return cached

        # ── 2. Acquire inference slot (queue + concurrency control) ───────────
        try:
            async with self._queue.acquire():
                # ── 3. Execute via circuit breaker ────────────────────────────
                try:
                    response = await self._breaker.call(
                        self._run_inference, request
                    )
                except CircuitBreakerError as exc:
                    INFERENCE_REQUESTS_TOTAL.labels(model=request.model, status="error").inc()
                    raise RuntimeError(str(exc)) from exc

        except QueueFullError:
            INFERENCE_REQUESTS_TOTAL.labels(model=request.model, status="queue_full").inc()
            raise
        except QueueWaitTimeoutError:
            INFERENCE_REQUESTS_TOTAL.labels(model=request.model, status="timeout").inc()
            raise

        # ── 4. Record metrics ─────────────────────────────────────────────────
        duration = time.monotonic() - start_time
        INFERENCE_REQUEST_DURATION_SECONDS.labels(model=request.model).observe(duration)
        INFERENCE_REQUESTS_TOTAL.labels(model=request.model, status="success").inc()
        INFERENCE_TOKENS_TOTAL.labels(model=request.model, token_type="prompt").inc(
            response.usage.prompt_tokens
        )
        INFERENCE_TOKENS_TOTAL.labels(model=request.model, token_type="completion").inc(
            response.usage.completion_tokens
        )

        # ── 5. Populate cache ─────────────────────────────────────────────────
        await self._cache.set(request, response)

        return response

    async def _run_inference(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        """Execute adapter.generate() with a hard timeout."""
        try:
            async with asyncio.timeout(self._settings.request_timeout):
                return await self._adapter.generate(request)
        except asyncio.TimeoutError as exc:
            raise TimeoutError(
                f"Inference timed out after {self._settings.request_timeout:.0f}s"
            ) from exc

    # ── Streaming ─────────────────────────────────────────────────────────────

    async def stream_complete(
        self, request: ChatCompletionRequest
    ) -> AsyncGenerator[ChatCompletionChunk, None]:
        """
        Execute a streaming inference request.

        Yields ChatCompletionChunk objects as tokens are generated.
        The inference slot is held for the entire duration of the stream.
        """
        start_time = time.monotonic()

        # Pre-flight check — avoid entering queue if backend is known-open
        if self._breaker.is_open:
            INFERENCE_REQUESTS_TOTAL.labels(model=request.model, status="error").inc()
            raise RuntimeError(
                "Inference backend circuit breaker is OPEN — backend is currently unavailable"
            )

        try:
            async with self._queue.acquire():
                async with self._breaker.protect():
                    async with asyncio.timeout(self._settings.request_timeout):
                        async for chunk in self._adapter.stream_generate(request):
                            yield chunk

        except QueueFullError:
            INFERENCE_REQUESTS_TOTAL.labels(model=request.model, status="queue_full").inc()
            raise
        except QueueWaitTimeoutError:
            INFERENCE_REQUESTS_TOTAL.labels(model=request.model, status="timeout").inc()
            raise
        except asyncio.TimeoutError as exc:
            INFERENCE_REQUESTS_TOTAL.labels(model=request.model, status="timeout").inc()
            raise TimeoutError(
                f"Streaming inference timed out after {self._settings.request_timeout:.0f}s"
            ) from exc
        except (asyncio.CancelledError, GeneratorExit):
            # Client disconnected mid-stream — not an error
            logger.info("Client disconnected during streaming", extra={"model": request.model})
            raise
        except Exception as exc:
            INFERENCE_REQUESTS_TOTAL.labels(model=request.model, status="error").inc()
            raise

        # Record success metrics
        duration = time.monotonic() - start_time
        INFERENCE_REQUEST_DURATION_SECONDS.labels(model=request.model).observe(duration)
        INFERENCE_REQUESTS_TOTAL.labels(model=request.model, status="success").inc()

    # ── Health ────────────────────────────────────────────────────────────────

    async def health_check(self) -> HealthStatus:
        return await self._adapter.health_check()
