"""
Shared pytest fixtures.

The test application is constructed with auth disabled and a mock LLM service
so tests are fully self-contained (no llama-server or Redis required).
"""
from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from app.adapters.base import HealthStatus
from app.core.config import Settings
from app.schemas.chat import (
    ChatChoice,
    ChatCompletionResponse,
    ChatMessageResponse,
    UsageInfo,
)


# ── Settings ──────────────────────────────────────────────────────────────────

@pytest.fixture
def test_settings() -> Settings:
    """Settings with auth disabled and reduced timeouts for fast tests."""
    return Settings(
        auth_enabled=False,
        cache_enabled=False,
        max_concurrent_requests=2,
        max_queue_size=5,
        queue_wait_timeout=2.0,
        request_timeout=10.0,
        llama_host="localhost",
        llama_port=18080,
        default_model="test-model",
        circuit_breaker_failure_threshold=3,
        circuit_breaker_recovery_timeout=1.0,
        log_level="WARNING",  # Less noise in test output
    )


# ── Mock responses ────────────────────────────────────────────────────────────

@pytest.fixture
def mock_chat_response() -> ChatCompletionResponse:
    """A valid ChatCompletionResponse for use in tests."""
    return ChatCompletionResponse(
        model="test-model",
        choices=[
            ChatChoice(
                message=ChatMessageResponse(content="Hello! I am a helpful AI assistant."),
                finish_reason="stop",
            )
        ],
        usage=UsageInfo(prompt_tokens=10, completion_tokens=15, total_tokens=25),
    )


# ── Mock LLM service ──────────────────────────────────────────────────────────

@pytest.fixture
def mock_llm_service(mock_chat_response: ChatCompletionResponse) -> MagicMock:
    """A mock LLMService that returns a predefined response."""
    service = MagicMock()
    service.complete = AsyncMock(return_value=mock_chat_response)
    service.health_check = AsyncMock(
        return_value=HealthStatus(healthy=True, message="Backend is healthy", latency_ms=2.5)
    )
    return service


@pytest.fixture
def mock_registry() -> MagicMock:
    """A mock ModelRegistry with one enabled test model."""
    model = MagicMock()
    model.id = "test-model"
    model.enabled = True

    registry = MagicMock()
    registry.list_enabled.return_value = [model]
    registry.get.return_value = model
    return registry


@pytest.fixture
def mock_queue() -> MagicMock:
    """A mock InferenceQueue with zero active/waiting requests."""
    queue = MagicMock()
    queue.active_requests = 0
    queue.queue_size = 0
    return queue
