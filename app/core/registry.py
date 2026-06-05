"""
Model Registry.

Loads model definitions from model_registry.yaml at startup.
Provides a read-only lookup API used by the router and health endpoints.
Adding or disabling models requires only a YAML edit + service restart.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import yaml

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ModelConfig:
    """Immutable configuration for a single registered model."""

    id: str
    engine: str
    path: str
    enabled: bool = True
    context_length: int = 8192
    description: str = ""


class ModelRegistry:
    """
    Loads and caches the model_registry.yaml definitions.

    Usage:
        registry = ModelRegistry("model_registry.yaml")
        config = registry.get("qwen3-14b")   # -> ModelConfig | None
        enabled = registry.list_enabled()     # -> list[ModelConfig]
    """

    def __init__(self, registry_path: str) -> None:
        self._path = Path(registry_path)
        self._models: dict[str, ModelConfig] = {}
        self._load()

    def _load(self) -> None:
        if not self._path.exists():
            logger.warning(
                "model_registry.yaml not found — registry is empty",
                extra={"path": str(self._path)},
            )
            return

        with self._path.open("r", encoding="utf-8") as f:
            data: dict = yaml.safe_load(f) or {}

        for raw in data.get("models", []):
            cfg = ModelConfig(
                id=raw["id"],
                engine=raw["engine"],
                path=raw["path"],
                enabled=raw.get("enabled", True),
                context_length=raw.get("context_length", 8192),
                description=raw.get("description", ""),
            )
            self._models[cfg.id] = cfg

        logger.info(
            "Model registry loaded",
            extra={
                "total": len(self._models),
                "enabled": sum(1 for m in self._models.values() if m.enabled),
            },
        )

    def get(self, model_id: str) -> Optional[ModelConfig]:
        """Return the ModelConfig for the given model ID, or None."""
        return self._models.get(model_id)

    def list_enabled(self) -> list[ModelConfig]:
        """Return all enabled models."""
        return [m for m in self._models.values() if m.enabled]

    def list_all(self) -> list[ModelConfig]:
        """Return all registered models (including disabled)."""
        return list(self._models.values())
