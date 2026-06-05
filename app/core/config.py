"""
Application configuration.

All settings are loaded from environment variables (or a .env file).
The Settings object is a cached singleton — call get_settings() everywhere.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Any

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── Application ──────────────────────────────────────────────────────────
    app_name: str = "AI Inference Service"
    app_version: str = "1.0.0"
    debug: bool = False

    # ── API Server ────────────────────────────────────────────────────────────
    api_port: int = Field(default=8000, ge=1, le=65535)
    api_host: str = "0.0.0.0"

    # ── Authentication ────────────────────────────────────────────────────────
    auth_enabled: bool = True
    # Comma-separated list of valid API keys stored as a single env var
    api_keys: str = ""

    @property
    def api_keys_list(self) -> list[str]:
        """Return validated API keys as a list, stripping whitespace."""
        return [k.strip() for k in self.api_keys.split(",") if k.strip()]

    # ── Queue & Concurrency ───────────────────────────────────────────────────
    max_concurrent_requests: int = Field(default=10, ge=1, le=200)
    max_queue_size: int = Field(default=100, ge=1, le=2000)
    # Seconds a request waits for a free inference slot before HTTP 429
    queue_wait_timeout: float = Field(default=30.0, ge=1.0)

    # ── Inference ─────────────────────────────────────────────────────────────
    # Max seconds allowed for a single inference call
    request_timeout: float = Field(default=300.0, ge=1.0)

    # ── llama.cpp Backend ─────────────────────────────────────────────────────
    llama_host: str = "llama-service"
    llama_port: int = Field(default=8080, ge=1, le=65535)

    @property
    def llama_base_url(self) -> str:
        return f"http://{self.llama_host}:{self.llama_port}"

    # ── Redis Cache ───────────────────────────────────────────────────────────
    redis_url: str = "redis://redis:6379/0"
    cache_enabled: bool = True
    cache_ttl: int = Field(default=3600, ge=60)  # seconds

    # ── Model Registry ────────────────────────────────────────────────────────
    default_model: str = "qwen3-14b"
    model_registry_path: str = "model_registry.yaml"

    # ── Input Validation Limits ───────────────────────────────────────────────
    max_context_length: int = Field(default=8192, ge=512)
    max_output_tokens: int = Field(default=2048, ge=64)
    max_message_count: int = Field(default=100, ge=1)
    # Maximum allowed HTTP request body size in bytes (default 10 MB)
    max_body_size_bytes: int = Field(default=10 * 1024 * 1024)

    # ── Circuit Breaker ───────────────────────────────────────────────────────
    # Consecutive failures before circuit opens
    circuit_breaker_failure_threshold: int = Field(default=5, ge=1)
    # Seconds to wait before attempting a recovery probe
    circuit_breaker_recovery_timeout: float = Field(default=30.0, ge=1.0)

    # ── Logging ───────────────────────────────────────────────────────────────
    log_level: str = "INFO"

    @field_validator("log_level")
    @classmethod
    def validate_log_level(cls, v: str) -> str:
        valid = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        upper = v.upper()
        if upper not in valid:
            raise ValueError(f"log_level must be one of {valid}")
        return upper


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the cached Settings singleton."""
    return Settings()
