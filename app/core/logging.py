"""
Structured JSON logging.

All log records are emitted as single-line JSON to stdout, making them
compatible with any log aggregation pipeline (Loki, ELK, Datadog, etc.).

A ContextVar carries the current request_id throughout the async call chain,
so every log line emitted during a request includes its correlation ID.
"""
from __future__ import annotations

import json
import logging
import sys
from contextvars import ContextVar
from datetime import datetime, timezone
from typing import Any

# Per-request correlation ID — set by RequestContextMiddleware on every request
request_id_var: ContextVar[str] = ContextVar("request_id", default="")

# Attributes that are part of LogRecord internals — excluded from JSON output
_INTERNAL_ATTRS: frozenset[str] = frozenset(
    {
        "name",
        "msg",
        "args",
        "levelname",
        "levelno",
        "pathname",
        "filename",
        "module",
        "exc_info",
        "exc_text",
        "stack_info",
        "lineno",
        "funcName",
        "created",
        "msecs",
        "relativeCreated",
        "thread",
        "threadName",
        "processName",
        "process",
        "message",
        "taskName",
        "asctime",
    }
)


class JSONLogFormatter(logging.Formatter):
    """Format log records as JSON lines."""

    def format(self, record: logging.LogRecord) -> str:
        record.message = record.getMessage()

        entry: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.message,
            "request_id": request_id_var.get(""),
        }

        # Merge extra fields (e.g. logger.info("msg", extra={"latency_ms": 42}))
        for key, value in record.__dict__.items():
            if key not in _INTERNAL_ATTRS and not key.startswith("_"):
                entry[key] = value

        if record.exc_info:
            entry["exception"] = self.formatException(record.exc_info)

        return json.dumps(entry, default=str)


def configure_logging(log_level: str = "INFO") -> None:
    """
    Configure the root logger with JSON output.
    Call once at application startup (inside lifespan).
    """
    root = logging.getLogger()
    root.setLevel(getattr(logging, log_level, logging.INFO))

    # Clear any existing handlers (e.g. from uvicorn)
    root.handlers.clear()

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JSONLogFormatter())
    root.addHandler(handler)

    # Suppress noisy third-party loggers
    for noisy_logger in ("uvicorn.access", "httpx", "httpcore"):
        logging.getLogger(noisy_logger).setLevel(logging.WARNING)


def get_logger(name: str) -> logging.Logger:
    """Convenience wrapper — use in every module instead of logging.getLogger."""
    return logging.getLogger(name)
