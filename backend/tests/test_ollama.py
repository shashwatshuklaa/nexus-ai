"""Tests for Ollama connectivity endpoint using mocked HTTP responses."""

import httpx
from fastapi.testclient import TestClient

from app.api.v1.health import get_ollama_service
from app.core.config import Settings
from app.main import create_app
from app.services.ollama import OllamaService


def _build_client(
    test_settings: Settings,
    handler: httpx.MockTransport,
) -> TestClient:
    app = create_app(settings=test_settings)
    app.dependency_overrides[get_ollama_service] = lambda: OllamaService(
        base_url="http://127.0.0.1:11434",
        timeout_seconds=1.0,
        transport=handler,
    )
    return TestClient(app)


def test_ollama_connected_lists_models_without_loading(test_settings: Settings) -> None:
    seen_paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_paths.append(request.url.path)
        return httpx.Response(
            200,
            json={
                "models": [
                    {
                        "name": "qwen2.5:1.5b",
                        "size": 986061892,
                        "details": {
                            "family": "qwen2",
                            "parameter_size": "1.5B",
                            "quantization_level": "Q4_K_M",
                        },
                    }
                ]
            },
        )

    with _build_client(test_settings, httpx.MockTransport(handler)) as client:
        response = client.get("/api/v1/health/ollama")

    assert response.status_code == 200
    assert seen_paths == ["/api/tags"]
    data = response.json()
    assert data["reachable"] is True
    assert data["status"] == "connected"
    assert data["model_count"] == 1
    assert data["models"][0]["name"] == "qwen2.5:1.5b"
    assert data["models"][0]["parameter_size"] == "1.5B"
    assert data["models"][0]["quantization_level"] == "Q4_K_M"
    assert data["latency_ms"] is not None


def test_ollama_timeout_returns_unavailable(test_settings: Settings) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    with _build_client(test_settings, httpx.MockTransport(handler)) as client:
        response = client.get("/api/v1/health/ollama")

    assert response.status_code == 200
    data = response.json()
    assert data["reachable"] is False
    assert data["status"] == "unavailable"
    assert data["error_code"] == "ollama_timeout"
    assert "base_url" not in data
    assert "127.0.0.1" not in response.text
    assert "timed out" in data["detail"].lower()


def test_ollama_http_error_returns_error_status(test_settings: Settings) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="Service Unavailable")

    with _build_client(test_settings, httpx.MockTransport(handler)) as client:
        response = client.get("/api/v1/health/ollama")

    assert response.status_code == 200
    data = response.json()
    assert data["reachable"] is True
    assert data["status"] == "error"
    assert data["error_code"] == "ollama_http_error"
    assert "base_url" not in data
    assert "503" not in data["detail"]


def test_ollama_invalid_json_returns_error_status(test_settings: Settings) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="not-json", headers={"content-type": "application/json"})

    with _build_client(test_settings, httpx.MockTransport(handler)) as client:
        response = client.get("/api/v1/health/ollama")

    assert response.status_code == 200
    data = response.json()
    assert data["reachable"] is True
    assert data["status"] == "error"
    assert data["error_code"] == "ollama_invalid_response"
    assert "base_url" not in data
    assert "Expecting value" not in data["detail"]
    assert "invalid response payload" in data["detail"].lower()
