"""OpenAI-compatible model list schemas."""
from __future__ import annotations

import time
from pydantic import BaseModel, Field


class ModelCard(BaseModel):
    id: str
    object: str = "model"
    created: int = Field(default_factory=lambda: int(time.time()))
    owned_by: str = "ai-inference-service"


class ModelListResponse(BaseModel):
    object: str = "list"
    data: list[ModelCard]
