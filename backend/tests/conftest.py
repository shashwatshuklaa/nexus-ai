"""Shared pytest fixtures for Nexus AI backend tests."""

import os
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine, text

from app.core.config import Settings
from app.db.base import Base
from app.main import create_app

TEST_JWT_SECRET = "test-only-jwt-secret-not-for-production-use-0123456789"


@pytest.fixture()
def test_db_url(tmp_path: Path) -> str:
    """Use NEXUS_TEST_DATABASE_URL (PostgreSQL) when set, else isolated SQLite file."""
    override = os.environ.get("NEXUS_TEST_DATABASE_URL")
    if override:
        return override
    return f"sqlite:///{tmp_path / 'test_nexus.db'}"


@pytest.fixture()
def test_settings(test_db_url: str, tmp_path: Path) -> Settings:
    return Settings(
        app_name="Nexus AI",
        app_version="0.2.0-test",
        environment="test",
        debug=False,
        log_level="WARNING",
        log_format="json",
        database_url=test_db_url,
        jwt_secret_key=TEST_JWT_SECRET,
        access_token_expire_minutes=15,
        refresh_token_expire_days=7,
        cookie_secure=False,
        cookie_samesite="lax",
        auth_rate_limit_enabled=True,
        auth_rate_limit_max_requests=50,
        auth_rate_limit_window_seconds=60,
        ollama_base_url="http://127.0.0.1:11434",
        ollama_timeout_seconds=1.0,
        document_storage_dir=str(tmp_path / "uploads"),
    )


@pytest.fixture()
def client(test_settings: Settings) -> Iterator[TestClient]:
    app = create_app(settings=test_settings)
    engine: Engine | None = app.state.db_engine
    assert engine is not None
    if engine.dialect.name == "postgresql":
        with engine.begin() as conn:
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    with TestClient(app, raise_server_exceptions=False) as test_client:
        yield test_client
    Base.metadata.drop_all(bind=engine)
