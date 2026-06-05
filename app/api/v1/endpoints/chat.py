"""
POST /v1/chat/completions

The primary inference endpoint, compatible with the OpenAI Chat Completions API.
Supports both standard (blocking JSON) and streaming (SSE) response modes.

Existing services that use the OpenAI Python SDK can migrate from Groq
by changing only their `base_url`:

    # Before:
    client = Groq(api_key=...)

    # After:
    client = OpenAI(
        api_key="your-internal-api-key",
        base_url="http://ai-inference-service/v1"
    )
"""
from __future__ import annotations

import json
import logging
import time
from typing import AsyncGenerator

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse

from app.core.logging import request_id_var
from app.schemas.chat import ChatCompletionRequest, ChatCompletionResponse
from app.schemas.errors import ErrorCode
from app.services.queue_service import QueueFullError, QueueWaitTimeoutError

logger = logging.getLogger(__name__)
router = APIRouter()


# ── Input validation ──────────────────────────────────────────────────────────

def _validate_request(request_body: ChatCompletionRequest, settings) -> None:
    """
    Validate request against configured service limits.
    Raises HTTPException(400) on violations.
    """
    if len(request_body.messages) > settings.max_message_count:
        raise HTTPException(
            status_code=400,
            detail={
                "code": ErrorCode.INVALID_REQUEST,
                "message": (
                    f"Too many messages: {len(request_body.messages)}. "
                    f"Maximum is {settings.max_message_count}."
                ),
            },
        )

    # Rough token estimate (4 chars ≈ 1 token for English text)
    total_chars = sum(len(m.content) for m in request_body.messages)
    estimated_tokens = total_chars // 4
    if estimated_tokens > settings.max_context_length:
        raise HTTPException(
            status_code=400,
            detail={
                "code": ErrorCode.INVALID_REQUEST,
                "message": (
                    f"Estimated prompt token count (~{estimated_tokens}) "
                    f"exceeds max context length ({settings.max_context_length} tokens)."
                ),
            },
        )

    if request_body.max_tokens and request_body.max_tokens > settings.max_output_tokens:
        raise HTTPException(
            status_code=400,
            detail={
                "code": ErrorCode.INVALID_REQUEST,
                "message": (
                    f"max_tokens ({request_body.max_tokens}) exceeds "
                    f"the allowed maximum ({settings.max_output_tokens})."
                ),
            },
        )


# ── SSE streaming generator ───────────────────────────────────────────────────

async def _stream_sse(
    request_body: ChatCompletionRequest, llm_service
) -> AsyncGenerator[str, None]:
    """
    Yield Server-Sent Events from the LLM service.
    Errors that occur after the stream has started are sent as data events
    (we cannot change HTTP status code after headers are sent).
    """
    try:
        async for chunk in llm_service.stream_complete(request_body):
            yield f"data: {chunk.model_dump_json()}\n\n"
        yield "data: [DONE]\n\n"

    except QueueFullError:
        err_body = json.dumps(
            {"error": {"code": ErrorCode.MODEL_BUSY, "message": "Inference queue is full. Retry later."}}
        )
        yield f"data: {err_body}\n\n"

    except QueueWaitTimeoutError:
        err_body = json.dumps(
            {"error": {"code": ErrorCode.REQUEST_TIMEOUT, "message": "Timed out waiting for an inference slot."}}
        )
        yield f"data: {err_body}\n\n"

    except TimeoutError:
        err_body = json.dumps(
            {"error": {"code": ErrorCode.REQUEST_TIMEOUT, "message": "Inference timed out."}}
        )
        yield f"data: {err_body}\n\n"

    except Exception as exc:
        logger.error("Streaming inference error", extra={"error": str(exc)})
        err_body = json.dumps(
            {"error": {"code": ErrorCode.INFERENCE_ERROR, "message": "An inference error occurred."}}
        )
        yield f"data: {err_body}\n\n"


# ── Endpoint ──────────────────────────────────────────────────────────────────

@router.post(
    "/chat/completions",
    response_model=ChatCompletionResponse,
    summary="Create a chat completion",
    description=(
        "OpenAI-compatible chat completion endpoint. "
        "Set `stream: true` to receive tokens via Server-Sent Events."
    ),
    responses={
        200: {"description": "Completion response (or SSE stream when stream=true)"},
        400: {"description": "Invalid request parameters"},
        401: {"description": "Missing or invalid API key"},
        429: {"description": "Queue full or wait timeout exceeded"},
        503: {"description": "Inference backend unavailable"},
        504: {"description": "Inference timed out"},
    },
)
async def chat_completions(
    request_body: ChatCompletionRequest,
    request: Request,
) -> StreamingResponse | ChatCompletionResponse:
    settings = request.app.state.settings
    llm_service = request.app.state.llm_service
    request_id = request_id_var.get("")

    # Validate inputs against configured limits
    _validate_request(request_body, settings)

    logger.info(
        "Inference request received",
        extra={
            "model": request_body.model,
            "messages": len(request_body.messages),
            "max_tokens": request_body.max_tokens,
            "stream": request_body.stream,
            "temperature": request_body.temperature,
        },
    )

    # ── Streaming ─────────────────────────────────────────────────────────────
    if request_body.stream:
        return StreamingResponse(
            _stream_sse(request_body, llm_service),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",  # Disable nginx buffering for SSE
                "X-Request-ID": request_id,
                "Connection": "keep-alive",
            },
        )

    # ── Non-streaming ──────────────────────────────────────────────────────────
    start_time = time.monotonic()
    try:
        response = await llm_service.complete(request_body)

    except QueueFullError:
        raise HTTPException(
            status_code=429,
            detail={"code": ErrorCode.MODEL_BUSY, "message": "Inference queue is full. Retry later."},
            headers={"Retry-After": "10"},
        )
    except QueueWaitTimeoutError:
        raise HTTPException(
            status_code=429,
            detail={"code": ErrorCode.REQUEST_TIMEOUT, "message": "Request timed out waiting for a free inference slot."},
            headers={"Retry-After": "30"},
        )
    except TimeoutError:
        raise HTTPException(
            status_code=504,
            detail={"code": ErrorCode.REQUEST_TIMEOUT, "message": "Inference timed out. Try reducing max_tokens or prompt length."},
        )
    except RuntimeError as exc:
        logger.error("Inference backend error", extra={"error": str(exc)})
        raise HTTPException(
            status_code=503,
            detail={"code": ErrorCode.INFERENCE_ERROR, "message": "Inference backend is unavailable. Please try again."},
        )

    latency_ms = (time.monotonic() - start_time) * 1000
    logger.info(
        "Inference complete",
        extra={
            "model": request_body.model,
            "latency_ms": round(latency_ms, 2),
            "prompt_tokens": response.usage.prompt_tokens,
            "completion_tokens": response.usage.completion_tokens,
            "total_tokens": response.usage.total_tokens,
        },
    )
    return response
