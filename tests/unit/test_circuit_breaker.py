"""
Unit tests for CircuitBreaker.

Tests cover:
  - Initial state (CLOSED)
  - CLOSED → OPEN transition after failure threshold
  - OPEN → immediate rejection (CircuitBreakerError)
  - OPEN → HALF_OPEN after recovery timeout
  - HALF_OPEN → CLOSED after successful probe
  - HALF_OPEN → OPEN on probe failure
  - Failure counter resets after success
  - protect() context manager variant
"""
from __future__ import annotations

import asyncio

import pytest

from app.core.circuit_breaker import CircuitBreaker, CircuitBreakerError, CircuitState


@pytest.fixture
def breaker() -> CircuitBreaker:
    """Breaker: opens after 3 failures, recovers after 0.1s."""
    return CircuitBreaker(name="test-backend", failure_threshold=3, recovery_timeout=0.1)


class TestInitialState:
    @pytest.mark.asyncio
    async def test_starts_closed(self, breaker: CircuitBreaker):
        assert breaker.state == CircuitState.CLOSED
        assert not breaker.is_open

    @pytest.mark.asyncio
    async def test_successful_call_stays_closed(self, breaker: CircuitBreaker):
        async def succeed():
            return "ok"

        result = await breaker.call(succeed)
        assert result == "ok"
        assert breaker.state == CircuitState.CLOSED


class TestClosedToOpen:
    @pytest.mark.asyncio
    async def test_opens_after_threshold(self, breaker: CircuitBreaker):
        async def fail():
            raise ConnectionError("Backend down")

        for _ in range(3):
            with pytest.raises(ConnectionError):
                await breaker.call(fail)

        assert breaker.state == CircuitState.OPEN
        assert breaker.is_open

    @pytest.mark.asyncio
    async def test_does_not_open_before_threshold(self, breaker: CircuitBreaker):
        async def fail():
            raise ConnectionError("Backend down")

        for _ in range(2):
            with pytest.raises(ConnectionError):
                await breaker.call(fail)

        # One short of threshold — still closed
        assert breaker.state == CircuitState.CLOSED

    @pytest.mark.asyncio
    async def test_failure_count_resets_on_success(self, breaker: CircuitBreaker):
        async def fail():
            raise ConnectionError("Backend down")

        async def succeed():
            return "ok"

        for _ in range(2):
            with pytest.raises(ConnectionError):
                await breaker.call(fail)

        # Success resets the failure counter
        await breaker.call(succeed)
        assert breaker.state == CircuitState.CLOSED

        # Must fail 3 more times from scratch to open
        for _ in range(3):
            with pytest.raises(ConnectionError):
                await breaker.call(fail)

        assert breaker.state == CircuitState.OPEN


class TestOpenState:
    @pytest.mark.asyncio
    async def _trip(self, breaker: CircuitBreaker) -> None:
        async def fail():
            raise RuntimeError("error")

        for _ in range(3):
            with pytest.raises(RuntimeError):
                await breaker.call(fail)

    @pytest.mark.asyncio
    async def test_rejects_immediately_when_open(self, breaker: CircuitBreaker):
        async def fail():
            raise RuntimeError("error")

        for _ in range(3):
            with pytest.raises(RuntimeError):
                await breaker.call(fail)

        # Further calls are rejected with CircuitBreakerError, not the original error
        with pytest.raises(CircuitBreakerError):
            await breaker.call(fail)


class TestHalfOpenRecovery:
    @pytest.mark.asyncio
    async def test_transitions_to_half_open_after_timeout(self, breaker: CircuitBreaker):
        async def fail():
            raise RuntimeError("error")

        for _ in range(3):
            with pytest.raises(RuntimeError):
                await breaker.call(fail)

        assert breaker.state == CircuitState.OPEN

        await asyncio.sleep(0.15)  # Wait for recovery timeout

        # Next call should be allowed (state briefly becomes HALF_OPEN during _before_call)
        # Calling health_check-style that might succeed
        call_made = False

        async def probe():
            nonlocal call_made
            call_made = True
            return "probe_result"

        result = await breaker.call(probe)
        assert result == "probe_result"
        assert call_made
        assert breaker.state == CircuitState.CLOSED

    @pytest.mark.asyncio
    async def test_half_open_failure_reopens(self, breaker: CircuitBreaker):
        async def fail():
            raise RuntimeError("error")

        for _ in range(3):
            with pytest.raises(RuntimeError):
                await breaker.call(fail)

        await asyncio.sleep(0.15)  # Wait for recovery timeout

        # Probe fails — should immediately re-open
        with pytest.raises(RuntimeError):
            await breaker.call(fail)

        assert breaker.state == CircuitState.OPEN


class TestProtectContextManager:
    @pytest.mark.asyncio
    async def test_protect_success(self, breaker: CircuitBreaker):
        async with breaker.protect():
            pass  # No exception
        assert breaker.state == CircuitState.CLOSED

    @pytest.mark.asyncio
    async def test_protect_failure_counts(self, breaker: CircuitBreaker):
        for _ in range(3):
            with pytest.raises(ValueError):
                async with breaker.protect():
                    raise ValueError("error")

        assert breaker.state == CircuitState.OPEN

    @pytest.mark.asyncio
    async def test_protect_cancelled_not_counted_as_failure(self, breaker: CircuitBreaker):
        """CancelledError (client disconnect) should not increment failure counter."""
        with pytest.raises(asyncio.CancelledError):
            async with breaker.protect():
                raise asyncio.CancelledError()

        # Breaker should still be closed (cancellation is not a backend failure)
        assert breaker.state == CircuitState.CLOSED
        assert breaker._failure_count == 0
