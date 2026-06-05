"""
Abstract base class for all inference engine adapters.

The Adapter Pattern isolates the API layer from the inference runtime.
Adding a new engine (e.g. vLLM, TGI, Ollama) requires only:
  1. Creating a new subclass of BaseInferenceAdapter
  2. Registering it in model_registry.yaml (engine: vllm)
  3. No API contract changes

Current implementations:
  - LlamaCppAdapter  (llama-server HTTP API)

Planned:
  - VLLMAdapter      (vLLM OpenAI-compatible API, GPU)
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import AsyncGenerator

from app.schemas.chat import (
    ChatCompletionChunk,
    ChatCompletionRequest,
    ChatCompletionResponse,
)


@dataclass
class HealthStatus:
    healthy: bool
    message: str = ""
    latency_ms: float = 0.0


class BaseInferenceAdapter(ABC):
    """
    Contract that every inference engine adapter must satisfy.

    All methods are async. Adapters manage their own HTTP clients
    and connection pools internally.
    """

    @abstractmethod
    async def generate(
        self, request: ChatCompletionRequest
    ) -> ChatCompletionResponse:
        """
        Run a synchronous (non-streaming) inference call.
        Returns the complete response once generation is finished.
        """
        ...

    @abstractmethod
    async def stream_generate(
        self, request: ChatCompletionRequest
    ) -> AsyncGenerator[ChatCompletionChunk, None]:
        """
        Run a streaming inference call.
        Yields ChatCompletionChunk objects as tokens are generated.
        The caller is responsible for formatting them as SSE events.
        """
        ...

    @abstractmethod
    async def health_check(self) -> HealthStatus:
        """
        Probe the underlying inference runtime.
        Should be fast (< 5s timeout) and non-blocking.
        """
        ...

    @abstractmethod
    async def get_model_id(self) -> str:
        """Return the model identifier this adapter is serving."""
        ...

    async def close(self) -> None:
        """Release any resources held by the adapter (HTTP clients, etc.)."""
