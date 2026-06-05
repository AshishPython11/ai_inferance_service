"""
AI Inference Service — Application Entry Point.

Creates the FastAPI application, registers all middleware and routes,
and manages the full component lifecycle (startup → serve → shutdown).

Startup sequence:
  1. Configure JSON structured logging
  2. Load model registry from model_registry.yaml
  3. Wait for llama-server to report healthy (up to 120s)
  4. Run a warm-up inference to prime the model KV cache
  5. Initialize queue, Redis cache, and circuit breaker
  6. Register all services in app.state
  7. Begin serving requests

Shutdown sequence (on SIGTERM):
  1. uvicorn stops accepting new connections
  2. In-flight requests complete naturally
  3. Redis connection and HTTP client are cleanly closed
"""
from __future__ import annotations

import asyncio
import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from app.adapters.llama_cpp import LlamaCppAdapter
from app.api.v1.router import router as v1_router
from app.core.circuit_breaker import CircuitBreaker
from app.core.config import Settings, get_settings
from app.core.logging import configure_logging, get_logger
from app.core.registry import ModelRegistry
from app.middleware.auth import AuthMiddleware
from app.middleware.request_context import RequestContextMiddleware
from app.services.cache_service import CacheService
from app.services.llm_service import LLMService
from app.services.queue_service import InferenceQueue

logger = get_logger(__name__)


# ── Startup helpers ───────────────────────────────────────────────────────────

async def _wait_for_backend(
    adapter: LlamaCppAdapter, max_wait_seconds: float = 120.0
) -> None:
    """
    Poll llama-server's /health endpoint until it responds healthy
    or until max_wait_seconds elapses.

    This prevents the API service from accepting inference requests
    before the model is fully loaded into memory.
    """
    logger.info(
        "Waiting for llama-server to become ready",
        extra={"max_wait_s": max_wait_seconds},
    )
    start = time.monotonic()
    attempt = 0
    while (elapsed := time.monotonic() - start) < max_wait_seconds:
        attempt += 1
        health = await adapter.health_check()
        if health.healthy:
            logger.info(
                "llama-server is ready",
                extra={"elapsed_s": round(elapsed, 1), "attempts": attempt},
            )
            return
        logger.debug(
            "llama-server not ready — retrying in 5s",
            extra={
                "attempt": attempt,
                "elapsed_s": round(elapsed, 1),
                "message": health.message,
            },
        )
        await asyncio.sleep(5.0)

    raise RuntimeError(
        f"llama-server did not become ready within {max_wait_seconds:.0f}s. "
        "Check that the model file exists and llama-service is running."
    )


async def _warmup_inference(adapter: LlamaCppAdapter, model_id: str) -> None:
    """
    Run a single minimal inference request to prime the model's KV cache.
    The first inference after model load is always slower; this hides that
    latency from real users.
    """
    from app.schemas.chat import ChatCompletionRequest, ChatMessage

    logger.info("Running model warm-up inference...")
    warmup_request = ChatCompletionRequest(
        model=model_id,
        messages=[ChatMessage(role="user", content="Hello")],
        max_tokens=1,
        temperature=0.0,
    )
    try:
        await adapter.generate(warmup_request)
        logger.info("Model warm-up complete — service is ready")
    except Exception as exc:
        # Warm-up failure is non-fatal; log and continue
        logger.warning("Warm-up inference failed (non-fatal)", extra={"error": str(exc)})


# ── Lifespan ──────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Full application lifecycle: startup → yield (serve) → shutdown."""
    settings: Settings = app.state.settings

    # Configure logging first so all subsequent messages are JSON
    configure_logging(settings.log_level)
    logger.info(
        "Starting AI Inference Service",
        extra={"version": settings.app_version, "debug": settings.debug},
    )

    # ── Load model registry ───────────────────────────────────────────────────
    registry = ModelRegistry(settings.model_registry_path)
    model_config = registry.get(settings.default_model)
    if model_config is None:
        raise RuntimeError(
            f"Default model '{settings.default_model}' not found in "
            f"'{settings.model_registry_path}'. Check model_registry.yaml."
        )

    logger.info("Default model selected", extra={"model_id": model_config.id})

    # ── Inference adapter ─────────────────────────────────────────────────────
    adapter = LlamaCppAdapter(settings=settings, model_id=model_config.id)

    # Block until llama-server is ready; warm-up to prime KV cache
    await _wait_for_backend(adapter, max_wait_seconds=120.0)
    await _warmup_inference(adapter, model_config.id)

    # ── Inference queue ───────────────────────────────────────────────────────
    queue = InferenceQueue(
        max_concurrent=settings.max_concurrent_requests,
        max_queue_size=settings.max_queue_size,
        queue_wait_timeout=settings.queue_wait_timeout,
    )

    # ── Redis cache (degrades gracefully if Redis is unavailable) ─────────────
    cache = CacheService(
        redis_url=settings.redis_url,
        ttl=settings.cache_ttl,
        enabled=settings.cache_enabled,
    )
    await cache.connect()

    # ── Circuit breaker ───────────────────────────────────────────────────────
    circuit_breaker = CircuitBreaker(
        name="llama-service",
        failure_threshold=settings.circuit_breaker_failure_threshold,
        recovery_timeout=settings.circuit_breaker_recovery_timeout,
    )

    # ── LLM service ───────────────────────────────────────────────────────────
    llm_service = LLMService(
        adapter=adapter,
        queue=queue,
        cache=cache,
        circuit_breaker=circuit_breaker,
        settings=settings,
    )

    # Publish all components into app.state for endpoint access
    app.state.registry = registry
    app.state.adapter = adapter
    app.state.queue = queue
    app.state.cache = cache
    app.state.circuit_breaker = circuit_breaker
    app.state.llm_service = llm_service

    logger.info(
        "AI Inference Service ready",
        extra={
            "model": model_config.id,
            "max_concurrent": settings.max_concurrent_requests,
            "max_queue_size": settings.max_queue_size,
            "cache_enabled": settings.cache_enabled,
            "auth_enabled": settings.auth_enabled,
        },
    )

    yield  # ───── Application serving requests ─────────────────────────────

    # ── Graceful shutdown ─────────────────────────────────────────────────────
    # uvicorn handles SIGTERM and stops new connections; in-flight requests
    # complete naturally. We just need to clean up our resources.
    logger.info("Shutting down AI Inference Service...")
    await cache.disconnect()
    await adapter.close()
    logger.info("Shutdown complete")


# ── Application factory ───────────────────────────────────────────────────────

def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    settings = get_settings()

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=(
            "Centralized AI Inference Service — OpenAI-compatible REST API "
            "for self-hosted large language models. "
            "Serves as the single inference entry point for all internal AI applications."
        ),
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    # Make settings accessible before lifespan runs (for middleware)
    app.state.settings = settings

    # ── Middleware ────────────────────────────────────────────────────────────
    # Registration order matters: last registered = outermost (runs first).
    # Desired execution order: RequestContext → Auth → CORS → Routes

    # Innermost: CORS (runs last before routes)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
        expose_headers=["X-Request-ID"],
    )

    # Middle: Auth (checks API key, short-circuits if invalid)
    app.add_middleware(AuthMiddleware)

    # Outermost: Request context (sets request_id ContextVar, logs access)
    app.add_middleware(RequestContextMiddleware)

    # ── Routes ────────────────────────────────────────────────────────────────
    app.include_router(v1_router, prefix="/v1")

    @app.get("/health", tags=["Infrastructure"], summary="Service health check", include_in_schema=True)
    async def health(request: Request):
        from app.api.v1.endpoints.health import health_check
        return await health_check(request)

    @app.get("/test", tags=["Testing"], summary="Interactive API Playground", include_in_schema=True)
    async def playground():
        from fastapi.responses import HTMLResponse
        import pathlib
        html_path = pathlib.Path(__file__).parent / "ui" / "playground.html"
        try:
            return HTMLResponse(content=html_path.read_text(encoding="utf-8"))
        except Exception as e:
            return HTMLResponse(content=f"<h1>Playground HTML File Not Found</h1><p>{e}</p>", status_code=404)

    @app.get(
        "/metrics",
        tags=["Infrastructure"],
        summary="Prometheus metrics",
        description="Exposes all service metrics in Prometheus text exposition format.",
        include_in_schema=True,
    )
    async def metrics():
        return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)

    # ── Global exception handlers ─────────────────────────────────────────────

    @app.exception_handler(404)
    async def not_found_handler(request: Request, exc) -> JSONResponse:
        return JSONResponse(
            status_code=404,
            content={
                "error": {
                    "code": "NOT_FOUND",
                    "message": f"Endpoint '{request.url.path}' does not exist.",
                }
            },
        )

    @app.exception_handler(405)
    async def method_not_allowed_handler(request: Request, exc) -> JSONResponse:
        return JSONResponse(
            status_code=405,
            content={
                "error": {
                    "code": "METHOD_NOT_ALLOWED",
                    "message": f"Method '{request.method}' is not allowed on '{request.url.path}'.",
                }
            },
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled exception", extra={"path": request.url.path})
        return JSONResponse(
            status_code=500,
            content={
                "error": {
                    "code": "INTERNAL_ERROR",
                    "message": "An unexpected error occurred.",
                }
            },
        )

    return app


# ── Entry point ───────────────────────────────────────────────────────────────

app = create_app()
