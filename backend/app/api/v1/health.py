"""Health and runtime connectivity endpoints."""

import platform
import time
import uuid
from datetime import UTC, datetime

from fastapi import APIRouter, Depends, Request, Response, status
from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.api.deps import (
    check_auth_rate_limit,
    check_user_rate_limit,
    get_app_settings,
    require_org_permission,
)
from app.core.config import Settings
from app.core.errors import AppError
from app.core.metrics import AppMetrics
from app.core.permissions import Permission
from app.db.session import check_database_health, get_db
from app.models.entities import Document, IngestionJob, OrganizationMembership
from app.schemas.health import (
    AdminOpsHealthResponse,
    DatabaseStatusResponse,
    HealthResponse,
    OllamaStatusResponse,
    OperationalMetricsResponse,
    ReadinessResponse,
    WorkerHealthSummary,
)
from app.services.ollama import OllamaService
from app.services.worker_health import get_admin_ops_health, summarize_workers

router = APIRouter(tags=["health"])


def get_ollama_service(settings: Settings = Depends(get_app_settings)) -> OllamaService:
    return OllamaService(
        base_url=settings.ollama_base_url,
        timeout_seconds=settings.ollama_timeout_seconds,
    )


def _require_non_production_diagnostics(settings: Settings) -> None:
    """Hide infrastructure diagnostics in staging/production."""
    if settings.environment in ("staging", "production"):
        raise AppError(
            "Not Found",
            code="not_found",
            status_code=status.HTTP_404_NOT_FOUND,
        )


@router.get(
    "/health",
    response_model=HealthResponse,
    response_model_exclude_none=True,
    summary="Service health check",
)
async def health_check(
    request: Request,
    settings: Settings = Depends(get_app_settings),
) -> HealthResponse:
    """Return minimal liveness in staging/production; full metadata in dev/test."""
    if settings.environment in ("staging", "production"):
        return HealthResponse(
            status="ok",
            app_name=settings.app_name,
            version=settings.app_version,
            timestamp=datetime.now(UTC),
        )

    started_at: float = request.app.state.started_at
    uptime_seconds = round(max(0.0, time.monotonic() - started_at), 3)
    return HealthResponse(
        status="ok",
        app_name=settings.app_name,
        version=settings.app_version,
        environment=settings.environment,
        timestamp=datetime.now(UTC),
        uptime_seconds=uptime_seconds,
        python_version=platform.python_version(),
    )


@router.get(
    "/health/ready",
    response_model=ReadinessResponse,
    summary="Minimal database readiness check",
)
def readiness_check(request: Request, response: Response) -> ReadinessResponse:
    """Return 200 when database connectivity is healthy, 503 otherwise (no internals)."""
    db_probe = check_database_health(getattr(request.app.state, "db_engine", None))
    is_ready = db_probe.reachable
    if not is_ready:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return ReadinessResponse(
        status="ready" if is_ready else "not_ready",
        database="ready" if is_ready else "unavailable",
        timestamp=datetime.now(UTC),
    )


@router.get(
    "/health/metrics",
    response_model=OperationalMetricsResponse,
    summary="Aggregate operational metrics and queue counts (dev/test only)",
)
def operational_metrics(
    request: Request,
    settings: Settings = Depends(get_app_settings),
) -> OperationalMetricsResponse:
    """Return non-sensitive aggregate counters, latency rings, and queue totals."""
    _require_non_production_diagnostics(settings)
    started_at: float = request.app.state.started_at
    uptime_seconds = round(max(0.0, time.monotonic() - started_at), 3)
    metrics: AppMetrics = request.app.state.metrics
    snap = metrics.snapshot()

    queue_counts: dict[str, int] | None = None
    worker_summary: WorkerHealthSummary | None = None
    session_factory = getattr(request.app.state, "session_factory", None)
    if session_factory is not None:
        now = datetime.now(UTC)
        try:
            with session_factory() as db:
                job_rows = db.execute(
                    select(IngestionJob.status, func.count(IngestionJob.id)).group_by(
                        IngestionJob.status
                    )
                ).all()
                by_status = {str(st): int(cnt) for st, cnt in job_rows}
                stale_running = int(
                    db.scalar(
                        select(func.count(IngestionJob.id)).where(
                            IngestionJob.status == "running",
                            IngestionJob.lease_expires_at.is_not(None),
                            IngestionJob.lease_expires_at <= now,
                        )
                    )
                    or 0
                )
                ready_docs = int(
                    db.scalar(select(func.count(Document.id)).where(Document.status == "ready"))
                    or 0
                )
                queue_counts = {
                    "queued_jobs": by_status.get("queued", 0),
                    "running_jobs": by_status.get("running", 0),
                    "failed_jobs": by_status.get("failed", 0),
                    "succeeded_jobs": by_status.get("succeeded", 0),
                    "stale_running_jobs": stale_running,
                    "ready_documents": ready_docs,
                }
                worker_summary = summarize_workers(
                    db,
                    stale_after_seconds=settings.worker_stale_after_seconds,
                    now=now,
                )
        except SQLAlchemyError:
            queue_counts = None
            worker_summary = None

    return OperationalMetricsResponse(
        uptime_seconds=uptime_seconds,
        counters=snap["counters"],
        latencies_ms=snap["latencies_ms"],
        ingestion_queue=queue_counts,
        workers=worker_summary,
    )


@router.get(
    "/organizations/{organization_id}/ops/health",
    response_model=AdminOpsHealthResponse,
    summary="Admin-only worker liveness and organization-scoped ingestion queue health",
    dependencies=[Depends(check_user_rate_limit("health_ops"))],
)
def organization_ops_health(
    organization_id: uuid.UUID,
    _membership: OrganizationMembership = Depends(require_org_permission(Permission.ORG_UPDATE)),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_app_settings),
) -> AdminOpsHealthResponse:
    """Return sanitized worker heartbeats and strictly org-scoped queue counts (admin only)."""
    return get_admin_ops_health(
        db,
        organization_id=organization_id,
        stale_after_seconds=settings.worker_stale_after_seconds,
    )


@router.get(
    "/health/db",
    response_model=DatabaseStatusResponse,
    summary="Database connectivity check (dev/test only)",
)
def database_health_check(
    request: Request,
    settings: Settings = Depends(get_app_settings),
) -> DatabaseStatusResponse:
    """Run a lightweight `SELECT 1` probe in development/test only."""
    _require_non_production_diagnostics(settings)
    engine = getattr(request.app.state, "db_engine", None)
    return check_database_health(engine)


@router.get(
    "/health/ollama",
    response_model=OllamaStatusResponse,
    summary="Ollama connectivity check (dev/test only, rate limited)",
    dependencies=[Depends(check_auth_rate_limit("health_ollama"))],
)
async def ollama_health_check(
    settings: Settings = Depends(get_app_settings),
    ollama_service: OllamaService = Depends(get_ollama_service),
) -> OllamaStatusResponse:
    """Check local Ollama reachability in dev/test without leaking URLs or raw errors."""
    _require_non_production_diagnostics(settings)
    return await ollama_service.check_status()
