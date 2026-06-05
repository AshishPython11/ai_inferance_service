"""
Circuit Breaker for the llama.cpp inference backend.

Implements the classic three-state machine:

  CLOSED    — Normal operation. All calls pass through.
              After `failure_threshold` consecutive failures → OPEN.

  OPEN      — Backend considered unhealthy. All calls rejected immediately
              with CircuitBreakerError (fast-fail, no queue consumption).
              After `recovery_timeout` seconds → HALF_OPEN.

  HALF_OPEN — One probe call allowed through to test recovery.
              Success → CLOSED.  Failure → OPEN (reset timer).

Thread / coroutine safety is ensured by an asyncio.Lock.
"""
from __future__ import annotations

import asyncio
import logging
import time
from contextlib import asynccontextmanager
from enum import Enum
from typing import Any, AsyncGenerator, Callable, Coroutine

from app.core.metrics import CIRCUIT_BREAKER_STATE

logger = logging.getLogger(__name__)


class CircuitState(Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitBreakerError(Exception):
    """Raised when a call is rejected because the circuit is open."""


class CircuitBreaker:
    """Async-safe circuit breaker wrapping the llama.cpp backend."""

    def __init__(
        self,
        name: str,
        failure_threshold: int = 5,
        recovery_timeout: float = 30.0,
    ) -> None:
        self.name = name
        self._failure_threshold = failure_threshold
        self._recovery_timeout = recovery_timeout

        self._state = CircuitState.CLOSED
        self._failure_count = 0
        self._last_failure_time: float = 0.0
        self._lock = asyncio.Lock()

        self._update_metric()

    # ── Public API ────────────────────────────────────────────────────────────

    @property
    def state(self) -> CircuitState:
        return self._state

    @property
    def is_open(self) -> bool:
        return self._state == CircuitState.OPEN

    async def call(self, fn: Callable[..., Coroutine[Any, Any, Any]], *args: Any, **kwargs: Any) -> Any:
        """
        Execute a coroutine function through the circuit breaker.
        Records success / failure and transitions state accordingly.
        """
        await self._before_call()
        try:
            result = await fn(*args, **kwargs)
            await self._record_success()
            return result
        except CircuitBreakerError:
            # Don't count circuit-breaker self-rejections as failures
            raise
        except Exception:
            await self._record_failure()
            raise

    @asynccontextmanager
    async def protect(self) -> AsyncGenerator[None, None]:
        """
        Async context manager variant — use this for streaming generators
        where the circuit breaker cannot wrap a single coroutine call.

        Usage:
            async with breaker.protect():
                async for chunk in adapter.stream_generate(req):
                    yield chunk
        """
        await self._before_call()
        try:
            yield
            await self._record_success()
        except CircuitBreakerError:
            raise
        except (asyncio.CancelledError, GeneratorExit):
            # Client disconnected — not a backend failure
            raise
        except Exception:
            await self._record_failure()
            raise

    async def record_success(self) -> None:
        await self._record_success()

    async def record_failure(self) -> None:
        await self._record_failure()

    # ── Internal state machine ────────────────────────────────────────────────

    async def _before_call(self) -> None:
        async with self._lock:
            if self._state == CircuitState.CLOSED:
                return  # Normal path

            if self._state == CircuitState.OPEN:
                elapsed = time.monotonic() - self._last_failure_time
                if elapsed >= self._recovery_timeout:
                    logger.info(
                        "Circuit breaker → HALF_OPEN (probe allowed)",
                        extra={"breaker": self.name, "elapsed_s": round(elapsed, 1)},
                    )
                    self._state = CircuitState.HALF_OPEN
                    self._update_metric()
                    return  # Let the probe through
                raise CircuitBreakerError(
                    f"Circuit breaker '{self.name}' is OPEN. "
                    f"Retry in {self._recovery_timeout - elapsed:.0f}s."
                )

            # HALF_OPEN: let the probe call through (don't raise)

    async def _record_success(self) -> None:
        async with self._lock:
            if self._state != CircuitState.CLOSED:
                logger.info(
                    "Circuit breaker → CLOSED (backend recovered)",
                    extra={"breaker": self.name},
                )
            self._state = CircuitState.CLOSED
            self._failure_count = 0
            self._update_metric()

    async def _record_failure(self) -> None:
        async with self._lock:
            self._failure_count += 1
            self._last_failure_time = time.monotonic()

            if self._state == CircuitState.HALF_OPEN:
                logger.warning(
                    "Circuit breaker → OPEN (probe failed)",
                    extra={"breaker": self.name},
                )
                self._state = CircuitState.OPEN
                self._update_metric()
            elif (
                self._state == CircuitState.CLOSED
                and self._failure_count >= self._failure_threshold
            ):
                logger.warning(
                    "Circuit breaker → OPEN after %d consecutive failures",
                    self._failure_count,
                    extra={"breaker": self.name},
                )
                self._state = CircuitState.OPEN
                self._update_metric()

    def _update_metric(self) -> None:
        state_value = {
            CircuitState.CLOSED: 0,
            CircuitState.OPEN: 1,
            CircuitState.HALF_OPEN: 2,
        }[self._state]
        CIRCUIT_BREAKER_STATE.labels(backend=self.name).set(state_value)
