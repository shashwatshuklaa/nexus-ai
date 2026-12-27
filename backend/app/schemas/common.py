"""Shared API response schemas."""

from typing import Any

from pydantic import BaseModel


class ErrorDetail(BaseModel):
    """Structured error information returned on API failures."""

    code: str
    message: str
    request_id: str | None = None
    details: Any | None = None


class ErrorResponse(BaseModel):
    """Top-level JSON envelope for error responses."""

    error: ErrorDetail
