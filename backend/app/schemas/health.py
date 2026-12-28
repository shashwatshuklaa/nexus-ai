"""Health and local runtime connectivity schemas."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Backend service health and metadata payload (minimal in staging/production)."""

    status: Literal["ok"] = "ok"
    app_name: str
    version: str
    environment: str | None = None
    timestamp: datetime
    uptime_seconds: float | None = Field(default=None, ge=0.0)
    python_version: str | None = None


class DatabaseStatusResponse(BaseModel):
    """Non-destructive database connectivity probe response."""

    reachable: bool
    status: Literal["connected", "unavailable"]
    dialect: str | None = None
    latency_ms: float | None = Field(default=None, ge=0.0)
    detail: str | None = None


class OllamaModelInfo(BaseModel):
    """Metadata for a locally installed Ollama model."""

    name: str
    size_bytes: int | None = None
    family: str | None = None
    parameter_size: str | None = None
    quantization_level: str | None = None


class OllamaStatusResponse(BaseModel):
    """Sanitized non-destructive connectivity report for the local Ollama API."""

    reachable: bool
    status: Literal["connected", "unavailable", "error"]
    error_code: str | None = None
    model_count: int = Field(default=0, ge=0)
    models: list[OllamaModelInfo] = Field(default_factory=list)
    latency_ms: float | None = Field(default=None, ge=0.0)
    detail: str | None = None
