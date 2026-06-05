"""
OpenAI-compatible chat completion schemas.

These schemas are intentionally wire-compatible with the OpenAI API so that
existing clients using the OpenAI Python SDK can switch to this service
by only changing base_url — no other code changes required.

Reference: https://platform.openai.com/docs/api-reference/chat
"""
from __future__ import annotations

import time
import uuid
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator


# ── Request ───────────────────────────────────────────────────────────────────

class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: str
    name: Optional[str] = None


class ChatCompletionRequest(BaseModel):
    model: str
    messages: list[ChatMessage] = Field(..., min_length=1)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: Optional[int] = Field(default=None, ge=1, le=8192)
    stream: bool = False
    top_p: float = Field(default=1.0, ge=0.0, le=1.0)
    stop: Optional[list[str] | str] = None
    presence_penalty: float = Field(default=0.0, ge=-2.0, le=2.0)
    frequency_penalty: float = Field(default=0.0, ge=-2.0, le=2.0)
    # OpenAI pass-through field; not used internally
    user: Optional[str] = None
    # Internal flag: bypass the Redis cache for this request
    no_cache: bool = Field(default=False, exclude=True)

    @field_validator("stop")
    @classmethod
    def normalize_stop(cls, v: Optional[list[str] | str]) -> Optional[list[str]]:
        """Normalize stop sequences: accept either a string or a list."""
        if isinstance(v, str):
            return [v]
        return v


# ── Non-streaming response ────────────────────────────────────────────────────

class ChatMessageResponse(BaseModel):
    role: Literal["assistant"] = "assistant"
    content: str


class ChatChoice(BaseModel):
    index: int = 0
    message: ChatMessageResponse
    finish_reason: Literal["stop", "length", "content_filter"] = "stop"
    logprobs: None = None


class UsageInfo(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class ChatCompletionResponse(BaseModel):
    id: str = Field(default_factory=lambda: f"chatcmpl-{uuid.uuid4().hex[:12]}")
    object: Literal["chat.completion"] = "chat.completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: list[ChatChoice]
    usage: UsageInfo
    system_fingerprint: Optional[str] = None


# ── Streaming response (SSE chunks) ──────────────────────────────────────────

class StreamDelta(BaseModel):
    role: Optional[Literal["assistant"]] = None
    content: Optional[str] = None


class StreamChoice(BaseModel):
    index: int = 0
    delta: StreamDelta
    finish_reason: Optional[Literal["stop", "length", "content_filter"]] = None
    logprobs: None = None


class ChatCompletionChunk(BaseModel):
    id: str
    object: Literal["chat.completion.chunk"] = "chat.completion.chunk"
    created: int
    model: str
    choices: list[StreamChoice]
