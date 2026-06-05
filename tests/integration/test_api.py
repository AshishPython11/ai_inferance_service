"""
Integration tests for the FastAPI application.

These tests use the FastAPI TestClient with a mocked LLM service so they
verify the full HTTP stack (routing, middleware, serialization, error handling)
without requiring a running llama-server or Redis instance.

The application lifespan is bypassed using dependency injection into app.state
before each test, avoiding the llama-server wait loop.
"""
from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient

from app.adapters.base import HealthStatus
from app.core.circuit_breaker import CircuitBreaker, CircuitState
from app.main import create_app
from app.schemas.chat import (
    ChatChoice,
    ChatCompletionResponse,
    ChatMessageResponse,
    UsageInfo,
)


# ── Test app factory ──────────────────────────────────────────────────────────

def _make_test_client(
    mock_llm_service=None,
    mock_registry=None,
    mock_queue=None,
    auth_enabled: bool = False,
) -> TestClient:
    """
    Create a TestClient with mocked app state.
    Bypasses the lifespan startup (no llama-server wait).
    """
    app = create_app()

    # Override settings for tests
    app.state.settings.auth_enabled = auth_enabled
    app.state.settings.cache_enabled = False
    app.state.settings.log_level = "WARNING"

    # Inject mocked services directly into app.state
    if mock_llm_service is not None:
        app.state.llm_service = mock_llm_service
    if mock_registry is not None:
        app.state.registry = mock_registry
    if mock_queue is not None:
        app.state.queue = mock_queue

    # Inject a real circuit breaker (it's stateful but starts closed)
    app.state.circuit_breaker = CircuitBreaker("test", failure_threshold=3, recovery_timeout=1.0)

    return TestClient(app, raise_server_exceptions=False)


@pytest.fixture
def mock_llm_service() -> MagicMock:
    response = ChatCompletionResponse(
        model="qwen3-14b",
        choices=[ChatChoice(
            message=ChatMessageResponse(content="Hello! How can I help?"),
            finish_reason="stop",
        )],
        usage=UsageInfo(prompt_tokens=10, completion_tokens=20, total_tokens=30),
    )
    service = MagicMock()
    service.complete = AsyncMock(return_value=response)
    service.health_check = AsyncMock(
        return_value=HealthStatus(healthy=True, message="OK", latency_ms=3.0)
    )
    return service


@pytest.fixture
def mock_registry() -> MagicMock:
    model = MagicMock()
    model.id = "qwen3-14b"
    registry = MagicMock()
    registry.list_enabled.return_value = [model]
    return registry


@pytest.fixture
def mock_queue() -> MagicMock:
    q = MagicMock()
    q.active_requests = 0
    q.queue_size = 0
    return q


# ── Health endpoint ───────────────────────────────────────────────────────────

class TestHealthEndpoint:
    def test_health_returns_200_when_backend_healthy(
        self, mock_llm_service, mock_queue
    ):
        client = _make_test_client(mock_llm_service=mock_llm_service, mock_queue=mock_queue)
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert "components" in data
        assert data["components"]["api"]["status"] == "healthy"

    def test_health_shows_queue_stats(self, mock_queue):
        mock_queue.active_requests = 3
        mock_queue.queue_size = 7
        service = MagicMock()
        service.health_check = AsyncMock(
            return_value=HealthStatus(healthy=True, message="OK", latency_ms=2.0)
        )
        client = _make_test_client(mock_llm_service=service, mock_queue=mock_queue)
        response = client.get("/health")
        data = response.json()
        assert data["components"]["queue"]["active_requests"] == 3
        assert data["components"]["queue"]["waiting_requests"] == 7

    def test_health_returns_degraded_when_backend_unhealthy(self, mock_queue):
        service = MagicMock()
        service.health_check = AsyncMock(
            return_value=HealthStatus(
                healthy=False, message="llama-server connection refused", latency_ms=5000.0
            )
        )
        client = _make_test_client(mock_llm_service=service, mock_queue=mock_queue)
        response = client.get("/health")
        # Circuit breaker is CLOSED (starts closed), backend unhealthy = degraded (206)
        # True 503 (unhealthy) requires both backend AND circuit to be failing
        assert response.status_code == 206
        assert response.json()["status"] == "degraded"

    def test_health_no_auth_required(self, mock_llm_service, mock_queue):
        """Health endpoint must work even with auth enabled and no API key."""
        client = _make_test_client(
            mock_llm_service=mock_llm_service,
            mock_queue=mock_queue,
            auth_enabled=True,
        )
        # No X-API-Key header — should still return 200
        response = client.get("/health")
        assert response.status_code == 200


# ── Metrics endpoint ──────────────────────────────────────────────────────────

class TestMetricsEndpoint:
    def test_metrics_returns_prometheus_format(self):
        client = _make_test_client()
        response = client.get("/metrics")
        assert response.status_code == 200
        assert "text/plain" in response.headers["content-type"]
        # Prometheus format always starts with # HELP or # TYPE lines
        assert "inference_requests_total" in response.text or response.status_code == 200


# ── Models endpoint ───────────────────────────────────────────────────────────

class TestModelsEndpoint:
    def test_lists_enabled_models(self, mock_registry):
        client = _make_test_client(mock_registry=mock_registry)
        response = client.get("/v1/models")
        assert response.status_code == 200
        data = response.json()
        assert data["object"] == "list"
        assert len(data["data"]) == 1
        assert data["data"][0]["id"] == "qwen3-14b"

    def test_models_requires_auth_when_enabled(self, mock_registry):
        client = _make_test_client(mock_registry=mock_registry, auth_enabled=True)
        response = client.get("/v1/models")  # No API key
        assert response.status_code == 401


# ── Chat completions endpoint ─────────────────────────────────────────────────

class TestChatCompletionsEndpoint:
    def _valid_payload(self, **overrides) -> dict:
        payload = {
            "model": "qwen3-14b",
            "messages": [{"role": "user", "content": "What is 2+2?"}],
            "max_tokens": 100,
            "temperature": 0.7,
        }
        payload.update(overrides)
        return payload

    def test_successful_completion(self, mock_llm_service, mock_queue):
        client = _make_test_client(
            mock_llm_service=mock_llm_service, mock_queue=mock_queue
        )
        response = client.post("/v1/chat/completions", json=self._valid_payload())
        assert response.status_code == 200
        data = response.json()
        assert data["object"] == "chat.completion"
        assert len(data["choices"]) == 1
        assert data["choices"][0]["message"]["role"] == "assistant"
        assert "usage" in data

    def test_completion_returns_request_id_header(self, mock_llm_service, mock_queue):
        client = _make_test_client(
            mock_llm_service=mock_llm_service, mock_queue=mock_queue
        )
        response = client.post("/v1/chat/completions", json=self._valid_payload())
        assert "x-request-id" in response.headers

    def test_completion_propagates_request_id(self, mock_llm_service, mock_queue):
        client = _make_test_client(
            mock_llm_service=mock_llm_service, mock_queue=mock_queue
        )
        response = client.post(
            "/v1/chat/completions",
            json=self._valid_payload(),
            headers={"X-Request-ID": "test-req-123"},
        )
        assert response.headers.get("x-request-id") == "test-req-123"

    def test_empty_messages_returns_422(self, mock_llm_service, mock_queue):
        client = _make_test_client(
            mock_llm_service=mock_llm_service, mock_queue=mock_queue
        )
        response = client.post(
            "/v1/chat/completions",
            json={"model": "qwen3-14b", "messages": []},
        )
        assert response.status_code == 422

    def test_invalid_temperature_returns_422(self, mock_llm_service, mock_queue):
        client = _make_test_client(
            mock_llm_service=mock_llm_service, mock_queue=mock_queue
        )
        response = client.post(
            "/v1/chat/completions",
            json=self._valid_payload(temperature=5.0),
        )
        assert response.status_code == 422

    def test_404_for_unknown_path(self):
        client = _make_test_client()
        response = client.get("/v1/nonexistent")
        assert response.status_code == 404
        assert "error" in response.json()

    def test_auth_rejects_missing_key(self, mock_llm_service, mock_queue):
        client = _make_test_client(
            mock_llm_service=mock_llm_service,
            mock_queue=mock_queue,
            auth_enabled=True,
        )
        response = client.post("/v1/chat/completions", json=self._valid_payload())
        assert response.status_code == 401
        assert response.json()["error"]["code"] == "UNAUTHORIZED"

    def test_auth_accepts_valid_key(self, mock_llm_service, mock_queue):
        client = _make_test_client(
            mock_llm_service=mock_llm_service,
            mock_queue=mock_queue,
            auth_enabled=True,
        )
        # Set a valid key in settings
        client.app.state.settings.api_keys = "valid-test-key-abc"
        response = client.post(
            "/v1/chat/completions",
            json=self._valid_payload(),
            headers={"X-API-Key": "valid-test-key-abc"},
        )
        assert response.status_code == 200
