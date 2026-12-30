"""Phase 4D tests: correlation IDs, bounded metrics, readiness, worker/RAG/ingestion logs."""

import json
import logging
import threading
import uuid
from pathlib import Path
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.core.logging import (
    ContextInjectionFilter,
    JsonFormatter,
    reset_log_context,
    set_log_context,
)
from app.core.metrics import AppMetrics
from app.db.base import Base
from app.db.session import create_db_engine, create_session_factory
from app.main import create_app
from app.models.entities import (
    EMBEDDING_DIMENSION,
    Document,
    IngestionJob,
    Organization,
    User,
)
from app.services.ingestion import process_next_job
from app.services.ollama import OllamaService
from app.services.rag import ask_knowledge_base
from app.services.storage import LocalDocumentStorage
from app.worker import run_worker


def _unit_vec() -> list[float]:
    v = [0.0] * EMBEDDING_DIMENSION
    v[0] = 1.0
    return v


def test_app_metrics_bounded_ring_and_summary() -> None:
    metrics = AppMetrics(max_samples=20)
    for i in range(50):
        metrics.inc("http_requests_total")
        metrics.observe_ms("rag_retrieval", float(i))

    snap = metrics.snapshot()
    assert snap["counters"]["http_requests_total"] == 50
    lat = snap["latencies_ms"]["rag_retrieval"]
    assert lat["count"] == 20
    assert lat["max_ms"] == 49.0
    assert lat["p50_ms"] >= 39.0


def test_json_logging_injects_request_and_worker_correlation_ids() -> None:
    filt = ContextInjectionFilter()
    formatter = JsonFormatter()
    tokens = set_log_context(request_id="req-abc-123", worker_id="wrk-xyz-9")
    try:
        record = logging.LogRecord(
            name="app.test",
            level=logging.INFO,
            pathname=__file__,
            lineno=1,
            msg="hello",
            args=(),
            exc_info=None,
        )
        assert filt.filter(record) is True
        payload = json.loads(formatter.format(record))
        assert payload["request_id"] == "req-abc-123"
        assert payload["worker_id"] == "wrk-xyz-9"
        assert payload["message"] == "hello"
    finally:
        reset_log_context(tokens)


def test_readiness_and_operational_metrics_endpoints(client: TestClient, tmp_path: Path) -> None:
    # /health/ready returns minimal safe 200 when DB is healthy.
    ready = client.get("/api/v1/health/ready")
    assert ready.status_code == 200
    body = ready.json()
    assert body["status"] == "ready"
    assert body["database"] == "ready"
    assert "sqlite" not in ready.text
    assert "postgresql" not in ready.text

    # /health/metrics works in test/dev and contains zero PII or document filenames.
    metrics_resp = client.get("/api/v1/health/metrics", headers={"X-Request-ID": "trace-4d-01"})
    assert metrics_resp.status_code == 200
    assert metrics_resp.headers["X-Request-ID"] == "trace-4d-01"
    m = metrics_resp.json()
    assert m["counters"]["http_requests_total"] >= 1
    assert "queued_jobs" in m["ingestion_queue"]
    assert "ready_documents" in m["ingestion_queue"]

    # Production mode keeps /health/ready minimal (no dialect/internals) and hides /health/metrics.
    prod = Settings(
        environment="production",
        debug=False,
        database_url=f"sqlite:///{tmp_path / 'prod4d.db'}",
        jwt_secret_key="p" * 10 + "Q" * 10 + "R" * 10 + "1234567890",
        cookie_secure=True,
        cors_origins=["https://nexus.example.com"],
        document_storage_dir=str(tmp_path / "uploads"),
    )
    prod_app = create_app(settings=prod)
    with TestClient(prod_app, raise_server_exceptions=False) as pc:
        assert pc.get("/api/v1/health/metrics").status_code == 404
        pr = pc.get("/api/v1/health/ready")
        assert pr.status_code == 200
        assert set(pr.json().keys()) == {"status", "database", "timestamp"}

    # Unconfigured DB returns 503 not_ready cleanly.
    nodb = Settings(
        environment="test",
        database_url=None,
        jwt_secret_key="t" * 40,
        document_storage_dir=str(tmp_path / "nodb"),
    )
    nodb_app = create_app(settings=nodb)
    with TestClient(nodb_app, raise_server_exceptions=False) as nc:
        nr = nc.get("/api/v1/health/ready")
        assert nr.status_code == 503
        assert nr.json()["status"] == "not_ready"
        assert nr.json()["database"] == "unavailable"


def test_rag_and_worker_observability_do_not_log_sensitive_content(
    tmp_path: Path, caplog, capsys
) -> None:
    secret_question = "UNIQUE_CONFIDENTIAL_QUESTION_XYZ_987"
    secret_doc_body = "UNIQUE_DOCUMENT_CONTENT_SECRET_654"
    settings = Settings(
        environment="test",
        database_url=f"sqlite:///{tmp_path / 'obs.db'}",
        jwt_secret_key="obs-test-secret-not-for-production-0123456789abcdef",
        document_storage_dir=str(tmp_path / "uploads"),
        worker_poll_interval_seconds=0.1,
    )
    engine = create_db_engine(settings)
    assert engine is not None
    session_factory = create_session_factory(engine)
    assert session_factory is not None
    Base.metadata.create_all(bind=engine)
    storage = LocalDocumentStorage(settings.document_storage_dir)
    vec = _unit_vec()

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/embed":
            import json as _json

            body = _json.loads(request.content.decode("utf-8"))
            return httpx.Response(200, json={"embeddings": [vec for _ in body["input"]]})
        if request.url.path == "/api/chat":
            return httpx.Response(
                200,
                json={"message": {"role": "assistant", "content": "Grounded [C1]."}},
            )
        return httpx.Response(404)

    mock_ollama = OllamaService(
        base_url="http://mock-ollama.local:11434",
        sync_transport=httpx.MockTransport(handler),
    )

    try:
        with session_factory() as db:
            org = Organization(name="Obs Org", slug="obs-org")
            user = User(email="obs@ex.com", password_hash="x", name="Obs", status="active")
            db.add_all([org, user])
            db.flush()
            doc_id = uuid.uuid4()
            stored = storage.save_bytes(
                organization_id=org.id,
                document_id=doc_id,
                file_extension="txt",
                data=secret_doc_body.encode("utf-8"),
            )
            doc = Document(
                id=doc_id,
                organization_id=org.id,
                uploaded_by_user_id=user.id,
                original_filename="secret-policy.txt",
                file_extension="txt",
                mime_type="text/plain",
                size_bytes=stored.size_bytes,
                content_hash=stored.content_hash,
                storage_key=stored.storage_key,
                status="pending",
            )
            db.add(doc)
            db.flush()
            db.add(
                IngestionJob(
                    organization_id=org.id,
                    document_id=doc.id,
                    job_type="ingest",
                    status="queued",
                )
            )
            db.commit()
            org_id = org.id

        with caplog.at_level(logging.INFO):
            outcome = process_next_job(
                session_factory,
                storage=storage,
                ollama_service=mock_ollama,
                settings=settings,
                worker_id="wrk-obs-1",
                run_stale_recovery=False,
            )
            assert outcome == "succeeded"

            metrics = AppMetrics()
            from app.schemas.rag import RagRetrievedChunk

            fake_chunk = RagRetrievedChunk(
                citation_id="C1",
                chunk_id=uuid.uuid4(),
                document_id=doc_id,
                original_filename="secret-policy.txt",
                chunk_index=0,
                content=secret_doc_body,
                cosine_distance=0.1,
                similarity_score=0.9,
            )
            with patch(
                "app.services.rag.retrieve_relevant_chunks",
                return_value=(secret_question, 3, [fake_chunk]),
            ):
                resp = ask_knowledge_base(
                    db=None,  # type: ignore[arg-type]
                    organization_id=org_id,
                    question=secret_question,
                    settings=settings,
                    ollama_service=mock_ollama,
                    metrics=metrics,
                )
            assert resp.insufficient_evidence is False

            # Worker lifecycle start/stop logs cleanly with stop_event.
            stop = threading.Event()
            stop.set()
            run_worker(settings=settings, stop_event=stop)

        snap = metrics.snapshot()
        assert snap["counters"]["rag_ask_total"] == 1
        assert snap["latencies_ms"]["rag_generation"]["count"] == 1
        assert snap["latencies_ms"]["rag_ask_total"]["count"] == 1

        app_logs = "\n".join(
            r.getMessage() + str(r.__dict__) for r in caplog.records if r.name.startswith("app.")
        )
        stdout_logs = capsys.readouterr().out
        assert "Ingestion pipeline timings recorded" in app_logs
        assert "RAG ask completed" in app_logs
        assert "Starting Nexus AI ingestion worker" in stdout_logs
        assert "Stopped Nexus AI ingestion worker" in stdout_logs
        # Sensitive data MUST never appear in application logs or worker output.
        for blob in (app_logs, stdout_logs):
            assert secret_question not in blob
            assert secret_doc_body not in blob
            assert "secret-policy.txt" not in blob
        assert "mock-ollama.local" not in app_logs
    finally:
        engine.dispose()
