"""SQLAlchemy 2.x engine factory, session lifecycle, and DB health check."""

import logging
import time
from collections.abc import Generator
from typing import Any

from fastapi import Request, status
from sqlalchemy import Engine, create_engine, event, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings
from app.core.errors import AppError
from app.schemas.health import DatabaseStatusResponse

logger = logging.getLogger(__name__)


def create_db_engine(settings: Settings) -> Engine | None:
    """Create a configured SQLAlchemy engine if `database_url` is set."""
    if not settings.database_url:
        return None

    url = settings.database_url
    is_sqlite = url.startswith("sqlite")

    kwargs: dict[str, Any] = {
        "pool_pre_ping": True,
        "future": True,
    }
    if is_sqlite:
        kwargs["connect_args"] = {"check_same_thread": False, "timeout": 10.0}
    else:
        kwargs.update(
            {
                "pool_size": settings.db_pool_size,
                "max_overflow": settings.db_max_overflow,
                "pool_timeout": settings.db_pool_timeout_seconds,
                "pool_recycle": settings.db_pool_recycle_seconds,
                "connect_args": {
                    "options": (
                        f"-c statement_timeout={settings.db_statement_timeout_ms} "
                        f"-c lock_timeout={settings.db_lock_timeout_ms}"
                    )
                },
            }
        )

    engine = create_engine(url, **kwargs)

    if is_sqlite:
        # Enforce foreign key constraints and ON DELETE CASCADE in SQLite unit tests.
        @event.listens_for(engine, "connect")
        def _set_sqlite_pragma(dbapi_connection: Any, _connection_record: Any) -> None:
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

    return engine


def create_session_factory(engine: Engine | None) -> sessionmaker[Session] | None:
    """Create a sessionmaker bound to the provided engine."""
    if engine is None:
        return None
    return sessionmaker(
        bind=engine,
        class_=Session,
        autoflush=False,
        autocommit=False,
        expire_on_commit=False,
    )


def get_db(request: Request) -> Generator[Session, None, None]:
    """Yield a database session scoped to the current HTTP request."""
    session_factory: sessionmaker[Session] | None = getattr(
        request.app.state, "session_factory", None
    )
    if session_factory is None:
        raise AppError(
            "Database is not configured.",
            code="database_not_configured",
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        )

    session = session_factory()
    try:
        yield session
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def check_database_health(engine: Engine | None) -> DatabaseStatusResponse:
    """Execute a lightweight `SELECT 1` probe without exposing credentials."""
    if engine is None:
        return DatabaseStatusResponse(
            reachable=False,
            status="unavailable",
            detail="Database URL is not configured.",
        )

    started = time.perf_counter()
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
        return DatabaseStatusResponse(
            reachable=True,
            status="connected",
            dialect=engine.dialect.name,
            latency_ms=latency_ms,
        )
    except SQLAlchemyError:
        latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
        logger.warning("Database health check failed")
        return DatabaseStatusResponse(
            reachable=False,
            status="unavailable",
            dialect=engine.dialect.name,
            latency_ms=latency_ms,
            detail="Unable to connect to the database.",
        )
