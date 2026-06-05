"""GET /v1/models — OpenAI-compatible model listing endpoint."""
from __future__ import annotations

from fastapi import APIRouter, Request

from app.schemas.models import ModelCard, ModelListResponse

router = APIRouter()


@router.get(
    "/models",
    response_model=ModelListResponse,
    summary="List available models",
    description=(
        "Returns all enabled models registered in model_registry.yaml. "
        "Compatible with the OpenAI models list API."
    ),
)
async def list_models(request: Request) -> ModelListResponse:
    registry = request.app.state.registry
    enabled_models = registry.list_enabled()
    return ModelListResponse(
        data=[ModelCard(id=model.id) for model in enabled_models]
    )
