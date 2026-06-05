"""
Inference Queue — concurrency control for the llama.cpp backend.

Design:
  An asyncio.Semaphore with `max_concurrent` permits controls how many
  requests are actively processed by the inference backend at once.

  A counter `_waiting` tracks how many requests are currently waiting
  for a semaphore permit. When this counter hits `max_queue_size`, new
  requests are immediately rejected with QueueFullError (HTTP 429).

  Requests that wait longer than `queue_wait_timeout` seconds without
  acquiring a permit are rejected with QueueWaitTimeoutError (HTTP 429).

Usage (async context manager):
    async with inference_queue.acquire():
        result = await adapter.generate(request)     # non-streaming

    async with inference_queue.acquire():
        async for chunk in adapter.stream_generate(request):   # streaming
            yield chunk

The slot is held for the entire duration of the `async with` block
and released in the finally clause, even if the client disconnects.
"""
from __future__ import annotations

import asyncio
import logging

from app.core.metrics import INFERENCE_ACTIVE_REQUESTS, INFERENCE_QUEUE_SIZE

logger = logging.getLogger(__name__)


class QueueFullError(Exception):
    """Raised when the waiting queue is at capacity. Client should receive HTTP 429."""


class QueueWaitTimeoutError(Exception):
    """Raised when a request waited too long for a free slot. Client should receive HTTP 429."""


class InferenceQueue:
    """
    Semaphore-based concurrency limiter for inference requests.

    Attributes:
        queue_size:      number of requests currently waiting for a slot
        active_requests: number of requests currently in inference
    """

    def __init__(
        self,
        max_concurrent: int,
        max_queue_size: int,
        queue_wait_timeout: float,
    ) -> None:
        self._semaphore = asyncio.Semaphore(max_concurrent)
        self._max_queue_size = max_queue_size
        self._queue_wait_timeout = queue_wait_timeout
        self._waiting: int = 0
        self._active: int = 0

    @property
    def queue_size(self) -> int:
        return self._waiting

    @property
    def active_requests(self) -> int:
        return self._active

    def acquire(self) -> "_QueueSlot":
        """Return an async context manager that acquires one inference slot."""
        return _QueueSlot(self)

    def _increment_waiting(self) -> None:
        self._waiting += 1
        INFERENCE_QUEUE_SIZE.set(self._waiting)

    def _decrement_waiting(self) -> None:
        self._waiting -= 1
        INFERENCE_QUEUE_SIZE.set(self._waiting)

    def _increment_active(self) -> None:
        self._active += 1
        INFERENCE_ACTIVE_REQUESTS.set(self._active)

    def _decrement_active(self) -> None:
        self._active -= 1
        INFERENCE_ACTIVE_REQUESTS.set(self._active)


class _QueueSlot:
    """
    Internal async context manager returned by InferenceQueue.acquire().

    Flow:
        __aenter__:
            1. Reject immediately if waiting queue is full (QueueFullError)
            2. Increment waiting counter
            3. Wait for semaphore with timeout (QueueWaitTimeoutError on expiry)
            4. Decrement waiting, increment active
            5. Yield control to caller

        __aexit__:
            6. Decrement active
            7. Release semaphore
    """

    __slots__ = ("_queue", "_semaphore_acquired")

    def __init__(self, queue: InferenceQueue) -> None:
        self._queue = queue
        self._semaphore_acquired = False

    async def __aenter__(self) -> "_QueueSlot":
        q = self._queue

        # Fast-reject if waiting queue is saturated
        if q._waiting >= q._max_queue_size:
            logger.warning(
                "Inference queue full — rejecting request",
                extra={"waiting": q._waiting, "max_queue_size": q._max_queue_size},
            )
            raise QueueFullError()

        q._increment_waiting()

        try:
            # Wait for a free inference slot with a deadline
            try:
                async with asyncio.timeout(q._queue_wait_timeout):
                    await q._semaphore.acquire()
                    self._semaphore_acquired = True
            except asyncio.TimeoutError:
                raise QueueWaitTimeoutError(
                    f"Waited {q._queue_wait_timeout:.0f}s for a free inference slot"
                )

            # Acquired — transition from waiting to active
            q._decrement_waiting()
            q._increment_active()

            logger.debug(
                "Inference slot acquired",
                extra={"active": q._active, "waiting": q._waiting},
            )
            return self

        except QueueWaitTimeoutError:
            q._decrement_waiting()
            raise

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._semaphore_acquired:
            self._queue._decrement_active()
            self._queue._semaphore.release()
        return None  # Do not suppress exceptions
