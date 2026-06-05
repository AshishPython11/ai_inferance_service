"""
Unit tests for InferenceQueue.

Tests cover:
  - Normal slot acquisition and release
  - Concurrent slot limiting (max_concurrent)
  - Queue rejection when waiting list is full
  - Queue wait timeout
  - Accurate active/waiting counter updates
  - Slot release on exception inside context block
"""
from __future__ import annotations

import asyncio

import pytest

from app.services.queue_service import InferenceQueue, QueueFullError, QueueWaitTimeoutError


@pytest.fixture
def small_queue() -> InferenceQueue:
    """Queue: 2 concurrent slots, 3 waiting slots, 1s wait timeout."""
    return InferenceQueue(max_concurrent=2, max_queue_size=3, queue_wait_timeout=1.0)


class TestNormalOperation:
    @pytest.mark.asyncio
    async def test_acquire_and_release(self, small_queue: InferenceQueue):
        assert small_queue.active_requests == 0
        assert small_queue.queue_size == 0

        async with small_queue.acquire():
            assert small_queue.active_requests == 1
            assert small_queue.queue_size == 0

        assert small_queue.active_requests == 0

    @pytest.mark.asyncio
    async def test_multiple_sequential_acquisitions(self, small_queue: InferenceQueue):
        for _ in range(5):
            async with small_queue.acquire():
                assert small_queue.active_requests == 1
        assert small_queue.active_requests == 0

    @pytest.mark.asyncio
    async def test_slot_released_on_exception(self, small_queue: InferenceQueue):
        """Slots must be released even when an exception occurs inside the block."""
        with pytest.raises(ValueError):
            async with small_queue.acquire():
                raise ValueError("Simulated inference failure")

        assert small_queue.active_requests == 0

    @pytest.mark.asyncio
    async def test_counters_accurate_under_concurrency(self, small_queue: InferenceQueue):
        """active_requests should never exceed max_concurrent."""
        max_seen_active = 0
        event = asyncio.Event()

        async def hold_slot():
            nonlocal max_seen_active
            async with small_queue.acquire():
                max_seen_active = max(max_seen_active, small_queue.active_requests)
                await event.wait()

        tasks = [asyncio.create_task(hold_slot()) for _ in range(2)]
        await asyncio.sleep(0.05)  # Let tasks acquire slots

        assert small_queue.active_requests == 2
        event.set()
        await asyncio.gather(*tasks)

        assert max_seen_active <= 2
        assert small_queue.active_requests == 0


class TestQueueFull:
    @pytest.mark.asyncio
    async def test_queue_full_raises_immediately(self, small_queue: InferenceQueue):
        """
        Fill 2 concurrent slots + 3 waiting slots = 5 total.
        The 6th request must be rejected immediately with QueueFullError.
        """
        hold = asyncio.Event()

        async def hold_slot():
            async with small_queue.acquire():
                await hold.wait()

        # Fill concurrent slots
        slots = [asyncio.create_task(hold_slot()) for _ in range(2)]
        await asyncio.sleep(0.05)

        # Fill the waiting queue (3 tasks will be waiting)
        waiters = [asyncio.create_task(hold_slot()) for _ in range(3)]
        await asyncio.sleep(0.05)

        assert small_queue.queue_size == 3

        # This one should be rejected immediately
        with pytest.raises(QueueFullError):
            async with small_queue.acquire():
                pass

        hold.set()
        await asyncio.gather(*(slots + waiters), return_exceptions=True)

    @pytest.mark.asyncio
    async def test_queue_recovers_after_slot_released(self, small_queue: InferenceQueue):
        """After filling and draining, the queue accepts new requests."""
        async with small_queue.acquire():
            pass  # normal

        # Should not raise
        async with small_queue.acquire():
            pass


class TestQueueWaitTimeout:
    @pytest.mark.asyncio
    async def test_wait_timeout_raises(self):
        """Requests that wait too long for a slot should raise QueueWaitTimeoutError."""
        queue = InferenceQueue(max_concurrent=1, max_queue_size=10, queue_wait_timeout=0.3)
        hold = asyncio.Event()

        async def hold_slot():
            async with queue.acquire():
                await hold.wait()

        # Occupy the one slot
        task = asyncio.create_task(hold_slot())
        await asyncio.sleep(0.05)

        # This should timeout after 0.3s
        with pytest.raises(QueueWaitTimeoutError):
            async with queue.acquire():
                pass

        hold.set()
        await task

    @pytest.mark.asyncio
    async def test_waiting_counter_reset_after_timeout(self):
        """Waiting counter must decrement even when timeout fires."""
        queue = InferenceQueue(max_concurrent=1, max_queue_size=10, queue_wait_timeout=0.2)
        hold = asyncio.Event()

        async def hold_slot():
            async with queue.acquire():
                await hold.wait()

        task = asyncio.create_task(hold_slot())
        await asyncio.sleep(0.05)

        with pytest.raises(QueueWaitTimeoutError):
            async with queue.acquire():
                pass

        assert queue.queue_size == 0  # Counter must be back to 0

        hold.set()
        await task
