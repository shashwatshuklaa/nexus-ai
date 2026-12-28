"""Tests for GET /api/v1/health and GET /api/v1/health/db."""

import httpx
from fastapi.testclient import TestClient

from app.api.v1.health import get_ollama_service
from app.core.config import Settings
from app.main import create_app
from app.services.ollama import OllamaService


def test_health_endpoint_returns_service_metadata(client: TestClient) -> None:
    response = client.get("/api/v1/health")
    assert response.status_code == 200

    data = response.json()
    assert data["status"] == "ok"
    assert data["app_name"] == "Nexus AI"
    assert data["version"] == "0.2.0-test"
    assert data["environment"] == "test"
    assert data["uptime_seconds"] >= 0.0
    assert isinstance(data["timestamp"], str)
    assert isinstance(data["python_version"], str)


def test_database_health_endpoint_reports_connected(client: TestClient) -> None:
    response = client.get("/api/v1/health/db")
    assert response.status_code == 200
    data = response.json()
    assert data["reachable"] is True
    assert data["status"] == "connected"
    assert data["dialect"] in ("sqlite", "postgresql")
    assert data["latency_ms"] is not None


def test_health_endpoint_independent_of_ollama_outage(test_settings: Settings) -> None:
    app = create_app(settings=test_settings)

    def offline_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused", request=request)

    app.dependency_overrides[get_ollama_service] = lambda: OllamaService(
        base_url="http://127.0.0.1:11434",
        transport=httpx.MockTransport(offline_handler),
    )

    with TestClient(app) as client:
        health = client.get("/api/v1/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        ollama = client.get("/api/v1/health/ollama")
        assert ollama.status_code == 200
        assert ollama.json()["reachable"] is False
        assert ollama.json()["status"] == "unavailable"
