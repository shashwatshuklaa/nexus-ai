"""Health and runtime connectivity endpoints."""

import platform
import time
from datetime import UTC, datetime

from fastapi import APIRouter, Depends, Request, status

from app.api.deps import check_auth_rate_limit, get_app_settings
from app.core.config import Settings
from app.core.errors import AppError
from app.db.session import check_database_health
from app.schemas.health import (
    DatabaseStatusResponse,
    HealthResponse,
    OllamaStatusResponse,
)
from app.services.ollama import OllamaService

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
