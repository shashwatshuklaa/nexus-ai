"""Health and local AI runtime connectivity schemas."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Backend service health and metadata payload."""

    status: Literal["ok"] = "ok"
    app_name: str
    version: str
    environment: str
    timestamp: datetime
    uptime_seconds: float = Field(ge=0.0)
    python_version: str


class OllamaModelInfo(BaseModel):
    """Metadata for a locally installed Ollama model."""

    name: str
    size_bytes: int | None = None
    family: str | None = None
    parameter_size: str | None = None
    quantization_level: str | None = None


class OllamaStatusResponse(BaseModel):
    """Non-destructive connectivity report for the local Ollama API."""

    reachable: bool
    status: Literal["connected", "unavailable", "error"]
    base_url: str
    model_count: int = Field(default=0, ge=0)
    models: list[OllamaModelInfo] = Field(default_factory=list)
    latency_ms: float | None = Field(default=None, ge=0.0)
    detail: str | None = None
