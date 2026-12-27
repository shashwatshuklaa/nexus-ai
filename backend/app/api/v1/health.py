"""Health and runtime connectivity endpoints."""

import platform
import time
from datetime import UTC, datetime

from fastapi import APIRouter, Depends, Request

from app.core.config import Settings
from app.schemas.health import HealthResponse, OllamaStatusResponse
from app.services.ollama import OllamaService

router = APIRouter(tags=["health"])


def get_app_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_ollama_service(settings: Settings = Depends(get_app_settings)) -> OllamaService:
    return OllamaService(
        base_url=settings.ollama_base_url,
        timeout_seconds=settings.ollama_timeout_seconds,
    )


@router.get("/health", response_model=HealthResponse, summary="Service health check")
async def health_check(
    request: Request,
    settings: Settings = Depends(get_app_settings),
) -> HealthResponse:
    """Return service liveness and basic metadata. Independent of Ollama availability."""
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
    "/health/ollama",
    response_model=OllamaStatusResponse,
    summary="Ollama connectivity check",
)
async def ollama_health_check(
    ollama_service: OllamaService = Depends(get_ollama_service),
) -> OllamaStatusResponse:
    """Check local Ollama reachability and list installed models without loading them."""
    return await ollama_service.check_status()
