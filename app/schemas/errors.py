"""
Standardized error response schema.

All error responses across the service use this envelope so clients
can write a single error-handling path regardless of error type.
"""
from __future__ import annotations

from typing import Optional
from pydantic import BaseModel


class ErrorDetail(BaseModel):
    code: str
    message: str
    type: Optional[str] = None
    param: Optional[str] = None


class ErrorResponse(BaseModel):
    error: ErrorDetail


# Predefined error codes
class ErrorCode:
    INVALID_REQUEST = "INVALID_REQUEST"
    UNAUTHORIZED = "UNAUTHORIZED"
    MODEL_BUSY = "MODEL_BUSY"
    MODEL_UNAVAILABLE = "MODEL_UNAVAILABLE"
    REQUEST_TIMEOUT = "REQUEST_TIMEOUT"
    INFERENCE_ERROR = "INFERENCE_ERROR"
    NOT_FOUND = "NOT_FOUND"
    INTERNAL_ERROR = "INTERNAL_ERROR"
