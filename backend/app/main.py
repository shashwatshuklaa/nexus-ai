"""FastAPI application entry point for Nexus AI."""

import logging
import re
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware

from app.api.v1.router import api_v1_router
from app.core.concurrency import BoundedConcurrencyLimiter
from app.core.config import Settings, get_settings
from app.core.errors import register_exception_handlers
from app.core.logging import configure_logging, reset_log_context, set_log_context
from app.core.metrics import AppMetrics
from app.core.rate_limit import (
    InMemoryRateLimiter,
    build_default_bucket_limits,
    is_request_from_trusted_proxy,
)
from app.db.session import create_db_engine, create_session_factory
from app.services.storage import LocalDocumentStorage

logger = logging.getLogger(__name__)
_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
_API_CSP = "default-src 'none'; frame-ancestors 'none'; base-uri 'none'"


def _resolve_request_id(raw: str | None) -> str:
    if raw is not None and _REQUEST_ID_RE.fullmatch(raw):
        return raw
    return uuid.uuid4().hex


def _is_https_request(request: Request, settings: Settings) -> bool:
    if request.url.scheme.lower() == "https":
        return True
    if is_request_from_trusted_proxy(request, settings):
        forwarded_proto = request.headers.get("X-Forwarded-Proto", "")
        first_proto = forwarded_proto.split(",", 1)[0].strip().lower()
        return first_proto == "https"
    return False


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the Nexus AI FastAPI application."""
    app_settings = settings or get_settings()
    configure_logging(level=app_settings.log_level, log_format=app_settings.log_format)

    engine = create_db_engine(app_settings)
    session_factory = create_session_factory(engine)
    rate_limiter = InMemoryRateLimiter(
        max_requests=app_settings.auth_rate_limit_max_requests,
        window_seconds=app_settings.auth_rate_limit_window_seconds,
        max_keys=app_settings.auth_rate_limit_max_keys,
        hash_secret=app_settings.jwt_secret_key,
        bucket_limits=build_default_bucket_limits(app_settings.auth_rate_limit_max_keys),
    )

    # Disable interactive API documentation and OpenAPI schema in staging/production.
    docs_enabled = app_settings.environment in ("development", "test")

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.started_at = time.monotonic()
        logger.info(
            "Starting Nexus AI backend",
            extra={
                "app_name": app_settings.app_name,
                "version": app_settings.app_version,
                "environment": app_settings.environment,
                "database_configured": bool(app_settings.database_url),
            },
        )
        try:
            yield
        finally:
            if app.state.db_engine is not None:
                app.state.db_engine.dispose()
            logger.info("Shutting down Nexus AI backend")

    app = FastAPI(
        title=f"{app_settings.app_name} API",
        version=app_settings.app_version,
        description="Enterprise AI Knowledge Assistant — Database, Multi-Tenancy & Auth API",
        debug=app_settings.debug,
        docs_url="/docs" if docs_enabled else None,
        redoc_url="/redoc" if docs_enabled else None,
        openapi_url="/openapi.json" if docs_enabled else None,
        lifespan=lifespan,
    )
    app.state.settings = app_settings
    app.state.started_at = time.monotonic()
    app.state.db_engine = engine
    app.state.session_factory = session_factory
    app.state.auth_rate_limiter = rate_limiter
    app.state.metrics = AppMetrics()
    app.state.document_storage = LocalDocumentStorage(app_settings.document_storage_dir)
    app.state.ollama_embed_limiter = BoundedConcurrencyLimiter(
        max_concurrent=app_settings.ollama_max_concurrent_embed_requests,
        acquire_timeout_seconds=app_settings.ollama_concurrency_acquire_timeout_seconds,
    )
    app.state.ollama_chat_limiter = BoundedConcurrencyLimiter(
        max_concurrent=app_settings.ollama_max_concurrent_chat_requests,
        acquire_timeout_seconds=app_settings.ollama_concurrency_acquire_timeout_seconds,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=app_settings.cors_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=[
            "Authorization",
            "Content-Type",
            "Accept",
            "X-Request-ID",
            app_settings.csrf_header_name,
        ],
    )

    @app.middleware("http")
    async def request_context_middleware(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        request_id = _resolve_request_id(request.headers.get("X-Request-ID"))
        request.state.request_id = request_id
        log_tokens = set_log_context(request_id=request_id)
        started = time.perf_counter()

        try:
            response = await call_next(request)
            duration_ms = round((time.perf_counter() - started) * 1000.0, 2)
            status_class = f"{response.status_code // 100}xx"
            metrics: AppMetrics = request.app.state.metrics
            metrics.inc("http_requests_total")
            metrics.inc(f"http_requests_{status_class}")
            metrics.observe_ms("http_request_duration", duration_ms)

            response.headers["X-Request-ID"] = request_id
            response.headers["X-Content-Type-Options"] = "nosniff"
            response.headers["X-Frame-Options"] = "DENY"
            response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
            response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"

            if not (docs_enabled and request.url.path in ("/docs", "/redoc")):
                response.headers["Content-Security-Policy"] = _API_CSP

            if request.url.path.startswith(f"{app_settings.api_v1_prefix}/"):
                response.headers["Cache-Control"] = "no-store"
                response.headers["Pragma"] = "no-cache"
                response.headers["Expires"] = "0"

            if (
                app_settings.environment in ("staging", "production")
                and app_settings.cookie_secure
                and app_settings.enable_hsts
                and _is_https_request(request, app_settings)
            ):
                response.headers["Strict-Transport-Security"] = (
                    "max-age=31536000; includeSubDomains"
                )

            logger.info(
                "HTTP request completed",
                extra={
                    "request_id": request_id,
                    "method": request.method,
                    "path": request.url.path,
                    "status_code": response.status_code,
                    "duration_ms": duration_ms,
                },
            )
            return response
        finally:
            reset_log_context(log_tokens)

    register_exception_handlers(app)
    app.include_router(api_v1_router, prefix=app_settings.api_v1_prefix)
    return app


app = create_app()
