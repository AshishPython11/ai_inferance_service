"""
Unit tests for Pydantic request/response schemas.

Tests cover:
  - Valid request construction
  - Field defaults
  - Boundary validation (temperature range, max_tokens, etc.)
  - stop field normalization (string → list)
  - Empty messages rejection
"""
from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.schemas.chat import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    ChatChoice,
    ChatMessageResponse,
    UsageInfo,
)


class TestChatCompletionRequest:
    def test_minimal_valid_request(self):
        req = ChatCompletionRequest(
            model="qwen3-14b",
            messages=[ChatMessage(role="user", content="Hello")],
        )
        assert req.model == "qwen3-14b"
        assert len(req.messages) == 1
        assert req.temperature == 0.7
        assert req.stream is False
        assert req.max_tokens is None
        assert req.no_cache is False

    def test_full_valid_request(self):
        req = ChatCompletionRequest(
            model="qwen3-14b",
            messages=[
                ChatMessage(role="system", content="You are a helpful assistant."),
                ChatMessage(role="user", content="Summarize this document."),
            ],
            temperature=0.3,
            max_tokens=500,
            stream=True,
            top_p=0.9,
            stop=["END", "STOP"],
        )
        assert req.temperature == 0.3
        assert req.max_tokens == 500
        assert req.stream is True
        assert req.stop == ["END", "STOP"]

    def test_stop_string_normalized_to_list(self):
        """A bare stop string should be wrapped in a list."""
        req = ChatCompletionRequest(
            model="qwen3-14b",
            messages=[ChatMessage(role="user", content="Hi")],
            stop="END",
        )
        assert req.stop == ["END"]

    def test_stop_none_remains_none(self):
        req = ChatCompletionRequest(
            model="qwen3-14b",
            messages=[ChatMessage(role="user", content="Hi")],
        )
        assert req.stop is None

    def test_empty_messages_rejected(self):
        with pytest.raises(ValidationError, match="messages"):
            ChatCompletionRequest(model="qwen3-14b", messages=[])

    def test_temperature_below_zero_rejected(self):
        with pytest.raises(ValidationError):
            ChatCompletionRequest(
                model="qwen3-14b",
                messages=[ChatMessage(role="user", content="Hi")],
                temperature=-0.1,
            )

    def test_temperature_above_two_rejected(self):
        with pytest.raises(ValidationError):
            ChatCompletionRequest(
                model="qwen3-14b",
                messages=[ChatMessage(role="user", content="Hi")],
                temperature=2.1,
            )

    def test_temperature_boundary_zero(self):
        req = ChatCompletionRequest(
            model="qwen3-14b",
            messages=[ChatMessage(role="user", content="Hi")],
            temperature=0.0,
        )
        assert req.temperature == 0.0

    def test_temperature_boundary_two(self):
        req = ChatCompletionRequest(
            model="qwen3-14b",
            messages=[ChatMessage(role="user", content="Hi")],
            temperature=2.0,
        )
        assert req.temperature == 2.0

    def test_max_tokens_none_allowed(self):
        req = ChatCompletionRequest(
            model="qwen3-14b",
            messages=[ChatMessage(role="user", content="Hi")],
            max_tokens=None,
        )
        assert req.max_tokens is None

    def test_max_tokens_zero_rejected(self):
        with pytest.raises(ValidationError):
            ChatCompletionRequest(
                model="qwen3-14b",
                messages=[ChatMessage(role="user", content="Hi")],
                max_tokens=0,
            )

    def test_no_cache_excluded_from_serialization(self):
        """no_cache is an internal field and must not appear in JSON output."""
        req = ChatCompletionRequest(
            model="qwen3-14b",
            messages=[ChatMessage(role="user", content="Hi")],
            no_cache=True,
        )
        serialized = req.model_dump()
        assert "no_cache" not in serialized

    def test_all_message_roles_accepted(self):
        for role in ("system", "user", "assistant", "tool"):
            msg = ChatMessage(role=role, content="test")
            assert msg.role == role

    def test_invalid_role_rejected(self):
        with pytest.raises(ValidationError):
            ChatMessage(role="invalid_role", content="test")


class TestChatCompletionResponse:
    def test_response_has_generated_id(self):
        resp = ChatCompletionResponse(
            model="qwen3-14b",
            choices=[
                ChatChoice(
                    message=ChatMessageResponse(content="Hello!"),
                    finish_reason="stop",
                )
            ],
            usage=UsageInfo(prompt_tokens=5, completion_tokens=10, total_tokens=15),
        )
        assert resp.id.startswith("chatcmpl-")
        assert resp.object == "chat.completion"

    def test_response_total_tokens_correct(self):
        resp = ChatCompletionResponse(
            model="qwen3-14b",
            choices=[
                ChatChoice(
                    message=ChatMessageResponse(content="Hi"),
                    finish_reason="stop",
                )
            ],
            usage=UsageInfo(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        )
        assert resp.usage.total_tokens == resp.usage.prompt_tokens + resp.usage.completion_tokens

    def test_response_serializes_to_json(self):
        resp = ChatCompletionResponse(
            model="qwen3-14b",
            choices=[
                ChatChoice(
                    message=ChatMessageResponse(content="Hi"),
                    finish_reason="stop",
                )
            ],
            usage=UsageInfo(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        )
        json_str = resp.model_dump_json()
        assert "chat.completion" in json_str
        assert "qwen3-14b" in json_str
