"""Application startup, middleware, and error handling tests."""

from fastapi import APIRouter, Query
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.core.errors import AppError
from app.main import create_app


def test_app_startup_and_openapi(client: TestClient) -> None:
    response = client.get("/openapi.json")
    assert response.status_code == 200
    spec = response.json()
    assert spec["info"]["title"] == "Nexus AI API"
    assert "/api/v1/health" in spec["paths"]
    assert "/api/v1/health/ollama" in spec["paths"]


def test_request_id_header_generated_and_propagated(client: TestClient) -> None:
    generated = client.get("/api/v1/health")
    assert generated.headers.get("X-Request-ID")

    propagated = client.get("/api/v1/health", headers={"X-Request-ID": "req-test-123"})
    assert propagated.headers.get("X-Request-ID") == "req-test-123"


def test_not_found_returns_structured_error(client: TestClient) -> None:
    response = client.get("/api/v1/nonexistent")
    assert response.status_code == 404
    body = response.json()
    assert body["error"]["code"] == "not_found"
    assert body["error"]["message"] == "Not Found"
    assert body["error"]["request_id"] == response.headers["X-Request-ID"]


def test_app_error_validation_error_and_unhandled_error(test_settings: Settings) -> None:
    app = create_app(settings=test_settings)
    test_router = APIRouter()

    @test_router.get("/__test/app-error")
    async def trigger_app_error() -> None:
        raise AppError(
            "Controlled failure",
            code="controlled_error",
            status_code=418,
            details={"hint": "test"},
        )

    @test_router.get("/__test/validation")
    async def trigger_validation(limit: int = Query(ge=1, le=10)) -> dict[str, int]:
        return {"limit": limit}

    @test_router.get("/__test/crash")
    async def trigger_crash() -> None:
        raise RuntimeError("secret internal failure")

    app.include_router(test_router)

    with TestClient(app, raise_server_exceptions=False) as client:
        app_err = client.get("/__test/app-error")
        assert app_err.status_code == 418
        assert app_err.json()["error"]["code"] == "controlled_error"
        assert app_err.json()["error"]["message"] == "Controlled failure"
        assert app_err.json()["error"]["details"] == {"hint": "test"}

        val_err = client.get("/__test/validation?limit=999")
        assert val_err.status_code == 422
        assert val_err.json()["error"]["code"] == "validation_error"
        assert isinstance(val_err.json()["error"]["details"], list)

        crash = client.get("/__test/crash")
        assert crash.status_code == 500
        assert crash.json()["error"]["code"] == "internal_server_error"
        assert "secret internal failure" not in crash.text


def test_cors_allows_configured_origin(client: TestClient) -> None:
    response = client.options(
        "/api/v1/health",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert response.status_code == 200
    assert response.headers.get("access-control-allow-origin") == "http://localhost:5173"
