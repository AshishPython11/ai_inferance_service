"""
GET /health — Comprehensive service health check.

Returns the operational status of all critical service components:
  - api:           The FastAPI service itself (always healthy if reachable)
  - llama_backend: The llama.cpp inference server (checked via live probe)
  - queue:         Current active + waiting request counts
  - circuit_breaker: Current circuit state

HTTP status codes:
  200 — All components healthy
  206 — Service degraded (some components unhealthy but still serving)
  503 — Service unhealthy (inference backend down or circuit open)

This endpoint is intentionally excluded from authentication so that
monitoring systems and Docker health checks can reach it without API keys.
"""
from __future__ import annotations

import logging

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from app.core.circuit_breaker import CircuitState

logger = logging.getLogger(__name__)
router = APIRouter()


@router.get(
    "/health",
    summary="Service health check",
    description="Returns the health status of all service components. No authentication required.",
    tags=["Infrastructure"],
    include_in_schema=True,
)
async def health_check(request: Request) -> JSONResponse:
    llm_service = request.app.state.llm_service
    queue = request.app.state.queue
    breaker = getattr(request.app.state, "circuit_breaker", None)

    # ── Probe the inference backend ───────────────────────────────────────────
    backend_status = await llm_service.health_check()

    # ── Determine overall health ──────────────────────────────────────────────
    circuit_state = breaker.state.value if breaker else "unknown"
    circuit_healthy = (
        breaker is None or breaker.state != CircuitState.OPEN
    )

    if backend_status.healthy and circuit_healthy:
        overall = "healthy"
        http_status = 200
    elif not backend_status.healthy and not circuit_healthy:
        overall = "unhealthy"
        http_status = 503
    else:
        # Backend or circuit is partially degraded
        overall = "degraded"
        http_status = 206

    payload = {
        "status": overall,
        "components": {
            "api": {
                "status": "healthy",
            },
            "llama_backend": {
                "status": "healthy" if backend_status.healthy else "unhealthy",
                "message": backend_status.message,
                "latency_ms": round(backend_status.latency_ms, 2),
            },
            "circuit_breaker": {
                "state": circuit_state,
                "status": "healthy" if circuit_healthy else "open",
            },
            "queue": {
                "active_requests": queue.active_requests,
                "waiting_requests": queue.queue_size,
            },
        },
    }

    return JSONResponse(content=payload, status_code=http_status)
