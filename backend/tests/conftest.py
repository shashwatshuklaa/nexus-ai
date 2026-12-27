"""Shared pytest fixtures for Nexus AI backend tests."""

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app


@pytest.fixture()
def test_settings() -> Settings:
    return Settings(
        app_name="Nexus AI",
        app_version="0.1.0-test",
        environment="test",
        debug=False,
        log_level="WARNING",
        log_format="json",
        ollama_base_url="http://127.0.0.1:11434",
        ollama_timeout_seconds=1.0,
    )


@pytest.fixture()
def client(test_settings: Settings) -> Iterator[TestClient]:
    app = create_app(settings=test_settings)
    with TestClient(app, raise_server_exceptions=False) as test_client:
        yield test_client
