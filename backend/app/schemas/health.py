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


class ReadinessResponse(BaseModel):
    """Minimal production-safe readiness response (no URLs, versions, or stack traces)."""

    status: Literal["ready", "not_ready"]
    database: Literal["ready", "unavailable"]
    timestamp: datetime


class WorkerEntrySummary(BaseModel):
    """Sanitized active worker heartbeat entry (opaque ref only; no hostnames or PII)."""

    worker_ref: str
    status: Literal["starting", "idle", "busy", "stopping", "stopped"]
    is_stale: bool
    last_heartbeat_at: datetime
    age_seconds: float = Field(ge=0.0)
    uptime_seconds: float = Field(ge=0.0)
    version: str


class WorkerHealthSummary(BaseModel):
    """Aggregate worker liveness summary across registered background workers."""

    status: Literal["healthy", "degraded", "missing"]
    healthy_workers: int = Field(ge=0)
    stale_workers: int = Field(ge=0)
    stopped_workers: int = Field(ge=0)
    stale_after_seconds: int = Field(ge=1)
    workers: list[WorkerEntrySummary] = Field(default_factory=list)


class OrgQueueHealthSummary(BaseModel):
    """Organization-scoped aggregate document and ingestion queue counts."""

    pending_documents: int = Field(ge=0)
    processing_documents: int = Field(ge=0)
    ready_documents: int = Field(ge=0)
    failed_documents: int = Field(ge=0)
    queued_jobs: int = Field(ge=0)
    running_jobs: int = Field(ge=0)
    failed_jobs: int = Field(ge=0)
    succeeded_jobs: int = Field(ge=0)
    stale_running_jobs: int = Field(ge=0)


class AdminOpsHealthResponse(BaseModel):
    """Admin-only sanitized worker liveness and org-scoped queue health."""

    organization_id: str
    timestamp: datetime
    workers: WorkerHealthSummary
    queue: OrgQueueHealthSummary


class OperationalMetricsResponse(BaseModel):
    """Aggregate dev/test operational metrics (no PII, document content, or secrets)."""

    uptime_seconds: float = Field(ge=0.0)
    counters: dict[str, int]
    latencies_ms: dict[str, dict[str, float | int]]
    ingestion_queue: dict[str, int] | None = None
    workers: WorkerHealthSummary | None = None
