"""
Redis-backed exact-match response cache.

Cache key: SHA-256 of the canonical JSON representation of the inference
parameters that affect the output (model, messages, temperature, max_tokens,
top_p, stop). Parameters that do NOT affect output (stream, user, no_cache)
are excluded from the key.

Streaming requests are never cached (users expect real-time tokens).
Requests with no_cache=True bypass both read and write.

The cache degrades gracefully: if Redis is unavailable at connection time,
caching is silently disabled and the service operates without it.
"""
from __future__ import annotations

import hashlib
import json
import logging
from typing import Optional

from app.core.metrics import INFERENCE_CACHE_HITS_TOTAL, INFERENCE_CACHE_MISSES_TOTAL
from app.schemas.chat import ChatCompletionRequest, ChatCompletionResponse

logger = logging.getLogger(__name__)

# Lazy import to avoid startup errors if redis is not installed
try:
    import redis.asyncio as aioredis
    _REDIS_AVAILABLE = True
except ImportError:
    _REDIS_AVAILABLE = False
    logger.warning("redis package not installed — caching disabled")

_CACHE_KEY_PREFIX = "ai-inference:cache:"


def _cache_key(request: ChatCompletionRequest) -> str:
    """Build a deterministic SHA-256 cache key from inference-affecting parameters."""
    key_data = {
        "model": request.model,
        "messages": [m.model_dump(exclude_none=True) for m in request.messages],
        "temperature": request.temperature,
        "max_tokens": request.max_tokens,
        "top_p": request.top_p,
        "stop": sorted(request.stop) if request.stop else None,
        "presence_penalty": request.presence_penalty,
        "frequency_penalty": request.frequency_penalty,
    }
    canonical = json.dumps(key_data, sort_keys=True, ensure_ascii=True)
    digest = hashlib.sha256(canonical.encode()).hexdigest()
    return f"{_CACHE_KEY_PREFIX}{digest}"


class CacheService:
    """Redis-backed exact-match inference response cache."""

    def __init__(self, redis_url: str, ttl: int, enabled: bool = True) -> None:
        self._redis_url = redis_url
        self._ttl = ttl
        self._enabled = enabled and _REDIS_AVAILABLE
        self._client: Optional["aioredis.Redis"] = None

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    async def connect(self) -> None:
        if not self._enabled:
            logger.info("Cache is disabled — skipping Redis connection")
            return
        try:
            self._client = aioredis.from_url(
                self._redis_url,
                encoding="utf-8",
                decode_responses=True,
                socket_connect_timeout=5,
                socket_timeout=5,
                retry_on_timeout=True,
            )
            await self._client.ping()
            logger.info("Redis cache connected", extra={"url": self._redis_url})
        except Exception as exc:
            logger.warning(
                "Redis unavailable — caching disabled for this session",
                extra={"error": str(exc)},
            )
            self._client = None

    async def disconnect(self) -> None:
        if self._client:
            try:
                await self._client.aclose()
            except Exception:
                pass
            self._client = None

    # ── Cache operations ──────────────────────────────────────────────────────

    def _should_skip(self, request: ChatCompletionRequest) -> bool:
        return (
            not self._enabled
            or self._client is None
            or request.stream  # Never cache streaming requests
            or request.no_cache  # Explicit bypass
        )

    async def get(
        self, request: ChatCompletionRequest
    ) -> Optional[ChatCompletionResponse]:
        """Return a cached response, or None on cache miss."""
        if self._should_skip(request):
            return None

        key = _cache_key(request)
        try:
            cached_json = await self._client.get(key)
            if cached_json:
                INFERENCE_CACHE_HITS_TOTAL.labels(model=request.model).inc()
                logger.debug(
                    "Cache hit",
                    extra={"key_prefix": key[-8:], "model": request.model},
                )
                return ChatCompletionResponse.model_validate_json(cached_json)
        except Exception as exc:
            logger.warning("Cache get failed (non-fatal)", extra={"error": str(exc)})

        INFERENCE_CACHE_MISSES_TOTAL.labels(model=request.model).inc()
        return None

    async def set(
        self, request: ChatCompletionRequest, response: ChatCompletionResponse
    ) -> None:
        """Store a response in the cache with TTL."""
        if self._should_skip(request):
            return

        key = _cache_key(request)
        try:
            await self._client.setex(key, self._ttl, response.model_dump_json())
            logger.debug(
                "Cache set",
                extra={"key_prefix": key[-8:], "model": request.model, "ttl": self._ttl},
            )
        except Exception as exc:
            logger.warning("Cache set failed (non-fatal)", extra={"error": str(exc)})
