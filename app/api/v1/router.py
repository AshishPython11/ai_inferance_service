"""V1 API router — aggregates all v1 endpoint sub-routers."""
from __future__ import annotations

from fastapi import APIRouter, Depends
from fastapi.security import APIKeyHeader

from app.api.v1.endpoints.chat import router as chat_router
from app.api.v1.endpoints.models import router as models_router

# Declare API Key security scheme for Swagger documentation (handled by AuthMiddleware at runtime)
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)

router = APIRouter(dependencies=[Depends(api_key_header)])

# Chat completions — the primary inference endpoint
router.include_router(chat_router, tags=["Inference"])

# Model listing — OpenAI-compatible /v1/models
router.include_router(models_router, tags=["Models"])
