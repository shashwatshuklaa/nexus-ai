"""Phase 3C tests: Document API, PostgreSQL job queue worker, and Ollama embeddings."""

import json
import os
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.exc import OperationalError

from app.core.config import Settings
from app.db.base import Base
from app.db.session import create_db_engine, create_session_factory
from app.models.entities import (
    EMBEDDING_DIMENSION,
    Document,
    DocumentChunk,
    IngestionJob,
    Organization,
    OrganizationMembership,
    User,
)
from app.services.documents import delete_document, retry_document_ingestion
from app.services.ingestion import claim_next_job, process_next_job, recover_stale_jobs
from app.services.ollama import OllamaEmbeddingError, OllamaService
from app.services.storage import LocalDocumentStorage
from tests.test_milestone3b_services import _make_docx, _make_pdf

PG_URL = os.environ.get("NEXUS_TEST_DATABASE_URL", "")
IS_POSTGRES = PG_URL.startswith("postgresql")


def _register_user(client: TestClient, email: str, name: str, org_name: str | None = None) -> dict:
    payload: dict[str, str] = {
        "email": email,
        "password": "StrongPassword!123",
        "name": name,
    }
    if org_name:
        payload["organization_name"] = org_name
    resp = client.post("/api/v1/auth/register", json=payload)
    assert resp.status_code == 201, resp.text
    return resp.json()


def _auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def _invite_and_accept(
    client: TestClient,
    *,
    org_id: str,
    admin_headers: dict[str, str],
    email: str,
    role: str,
    invitee_headers: dict[str, str],
) -> None:
    inv = client.post(
        f"/api/v1/organizations/{org_id}/invitations",
        json={"email": email, "role": role},
        headers=admin_headers,
    )
    assert inv.status_code == 201, inv.text
    acc = client.post(
        f"/api/v1/organizations/{org_id}/invitations/accept",
        json={"token": inv.json()["invitation_token"]},
        headers=invitee_headers,
    )
    assert acc.status_code == 200, acc.text


def _mock_embed_service(
    *,
    dim: int = EMBEDDING_DIMENSION,
    on_call=None,
    seen_batches: list[int] | None = None,
) -> OllamaService:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/embed"
        body = json.loads(request.content.decode("utf-8"))
        inputs = body["input"]
        if seen_batches is not None:
            seen_batches.append(len(inputs))
        if on_call is not None:
            on_call(inputs)
        vectors = [[float(idx + 1) / 100.0] + [0.0] * (dim - 1) for idx in range(len(inputs))]
        return httpx.Response(200, json={"embeddings": vectors})

    return OllamaService(
        base_url="http://127.0.0.1:11434",
        sync_transport=httpx.MockTransport(handler),
    )


def _upload_file(
    client: TestClient,
    org_id: str,
    headers: dict[str, str],
    filename: str,
    data: bytes,
    content_type: str,
):
    return client.post(
        f"/api/v1/organizations/{org_id}/documents",
        files={"file": (filename, data, content_type)},
        headers=headers,
    )


# ---------------------------------------------------------------------------
# 1. API authorization, isolation, duplicates, pagination, and DB cleanup
# ---------------------------------------------------------------------------


def test_document_api_rbac_and_cross_tenant_isolation(client: TestClient) -> None:
    admin_a = _register_user(client, "admin-a@docs.ex.com", "Admin A", "Docs Org A")
    viewer_a = _register_user(client, "viewer-a@docs.ex.com", "Viewer A")
    member_a = _register_user(client, "member-a@docs.ex.com", "Member A")
    admin_b = _register_user(client, "admin-b@docs.ex.com", "Admin B", "Docs Org B")

    org_a = admin_a["organizations"][0]["organization_id"]
    org_b = admin_b["organizations"][0]["organization_id"]
    hdr_admin_a = _auth(admin_a["access_token"])
    hdr_viewer_a = _auth(viewer_a["access_token"])
    hdr_member_a = _auth(member_a["access_token"])
    hdr_admin_b = _auth(admin_b["access_token"])

    _invite_and_accept(
        client,
        org_id=org_a,
        admin_headers=hdr_admin_a,
        email="viewer-a@docs.ex.com",
        role="viewer",
        invitee_headers=hdr_viewer_a,
    )
    _invite_and_accept(
        client,
        org_id=org_a,
        admin_headers=hdr_admin_a,
        email="member-a@docs.ex.com",
        role="member",
        invitee_headers=hdr_member_a,
    )

    # Unauthenticated rejected.
    assert client.get(f"/api/v1/organizations/{org_a}/documents").status_code == 401

    # Viewer cannot upload.
    assert (
        _upload_file(
            client, org_a, hdr_viewer_a, "v.txt", b"hello viewer", "text/plain"
        ).status_code
        == 403
    )

    # Member CAN upload.
    up = _upload_file(client, org_a, hdr_member_a, "notes.txt", b"Tenant A secret", "text/plain")
    assert up.status_code == 202, up.text
    body = up.json()
    doc_id = body["document"]["id"]
    assert body["document"]["status"] == "pending"
    assert body["job"]["status"] == "queued"
    assert "storage_key" not in body["document"]
    assert "uploads" not in up.text

    # Viewer CAN list and read detail, CANNOT retry or delete.
    assert (
        client.get(f"/api/v1/organizations/{org_a}/documents", headers=hdr_viewer_a).status_code
        == 200
    )
    detail = client.get(
        f"/api/v1/organizations/{org_a}/documents/{doc_id}",
        headers=hdr_viewer_a,
    )
    assert detail.status_code == 200
    assert detail.json()["latest_job"]["id"] == body["job"]["id"]
    assert "storage_key" not in detail.json()
    assert (
        client.post(
            f"/api/v1/organizations/{org_a}/documents/{doc_id}/retry",
            headers=hdr_viewer_a,
        ).status_code
        == 403
    )
    assert (
        client.delete(
            f"/api/v1/organizations/{org_a}/documents/{doc_id}",
            headers=hdr_viewer_a,
        ).status_code
        == 403
    )

    # Cross-tenant Org B admin gets 403 on Org A path and 404 when querying Org A doc under Org B.
    assert (
        client.get(f"/api/v1/organizations/{org_a}/documents", headers=hdr_admin_b).status_code
        == 403
    )
    assert (
        client.get(
            f"/api/v1/organizations/{org_b}/documents/{doc_id}",
            headers=hdr_admin_b,
        ).status_code
        == 404
    )
    assert (
        client.delete(
            f"/api/v1/organizations/{org_b}/documents/{doc_id}",
            headers=hdr_admin_b,
        ).status_code
        == 404
    )

    # Member CAN delete document; file and DB rows removed.
    storage: LocalDocumentStorage = client.app.state.document_storage
    org_dir = storage.root_dir / org_a
    assert len(list(org_dir.iterdir())) == 1
    deleted = client.delete(
        f"/api/v1/organizations/{org_a}/documents/{doc_id}", headers=hdr_member_a
    )
    assert deleted.status_code == 200
    assert list(org_dir.iterdir()) == []
    assert (
        client.get(
            f"/api/v1/organizations/{org_a}/documents/{doc_id}",
            headers=hdr_admin_a,
        ).status_code
        == 404
    )


def test_upload_duplicates_pagination_validation_and_db_failure_cleanup(client: TestClient) -> None:
    org_a_user = _register_user(client, "u1@pag.ex.com", "U1", "Pag Org A")
    org_b_user = _register_user(client, "u2@pag.ex.com", "U2", "Pag Org B")
    org_a = org_a_user["organizations"][0]["organization_id"]
    org_b = org_b_user["organizations"][0]["organization_id"]
    hdr_a = _auth(org_a_user["access_token"])
    hdr_b = _auth(org_b_user["access_token"])
    storage: LocalDocumentStorage = client.app.state.document_storage

    # Invalid file rejected with zero disk leftovers.
    bad = _upload_file(client, org_a, hdr_a, "bad.pdf", b"not a pdf", "application/pdf")
    assert bad.status_code == 400
    assert bad.json()["error"]["code"] == "invalid_file_signature"
    assert list((storage.root_dir / org_a).iterdir()) == []

    # Same content allowed across DIFFERENT organizations, rejected within SAME organization.
    shared = b"Shared enterprise policy text."
    r1 = _upload_file(client, org_a, hdr_a, "policy.txt", shared, "text/plain")
    assert r1.status_code == 202
    r_dup = _upload_file(client, org_a, hdr_a, "policy-copy.txt", shared, "text/plain")
    assert r_dup.status_code == 409
    assert r_dup.json()["error"]["code"] == "duplicate_document"
    assert len(list((storage.root_dir / org_a).iterdir())) == 1

    r_other_org = _upload_file(client, org_b, hdr_b, "policy.txt", shared, "text/plain")
    assert r_other_org.status_code == 202

    # Upload 2 more docs to verify pagination.
    _upload_file(client, org_a, hdr_a, "doc2.txt", b"Second document", "text/plain")
    _upload_file(client, org_a, hdr_a, "doc3.md", b"# Third\n\nMarkdown doc", "text/markdown")

    page1 = client.get(
        f"/api/v1/organizations/{org_a}/documents?limit=2&offset=0",
        headers=hdr_a,
    )
    assert page1.status_code == 200
    assert page1.json()["total"] == 3
    assert len(page1.json()["items"]) == 2
    page2 = client.get(
        f"/api/v1/organizations/{org_a}/documents?limit=2&offset=2",
        headers=hdr_a,
    )
    assert page2.status_code == 200
    assert len(page2.json()["items"]) == 1

    # DB failure during commit cleans up stored file immediately.
    before_count = len(list((storage.root_dir / org_a).iterdir()))
    with patch(
        "sqlalchemy.orm.session.Session.commit",
        side_effect=OperationalError("s", {}, Exception("boom")),
    ):
        fail_resp = _upload_file(
            client, org_a, hdr_a, "dbfail.txt", b"Should clean up", "text/plain"
        )
    assert fail_resp.status_code == 500
    assert fail_resp.json()["error"]["code"] == "document_creation_failed"
    assert len(list((storage.root_dir / org_a).iterdir())) == before_count


# ---------------------------------------------------------------------------
# 2. Ollama /api/embed integration tests
# ---------------------------------------------------------------------------


def test_ollama_embed_batches_and_error_validation() -> None:
    seen_batches: list[int] = []
    svc = _mock_embed_service(dim=4, seen_batches=seen_batches)
    vectors = svc.embed_texts_sync(
        [f"chunk {i}" for i in range(5)],
        model="nomic-embed-text",
        expected_dimension=4,
        batch_size=2,
    )
    assert len(vectors) == 5
    assert seen_batches == [2, 2, 1]
    assert all(len(v) == 4 for v in vectors)

    def _run_error(handler) -> OllamaEmbeddingError:
        bad_svc = OllamaService(
            base_url="http://internal-ollama.local:11434",
            sync_transport=httpx.MockTransport(handler),
        )
        with pytest.raises(OllamaEmbeddingError) as exc:
            bad_svc.embed_texts_sync(["hi"], model="nomic-embed-text", expected_dimension=4)
        assert "internal-ollama" not in exc.value.message
        return exc.value

    # Count mismatch (permanent).
    err = _run_error(lambda _r: httpx.Response(200, json={"embeddings": []}))
    assert err.code == "embedding_count_mismatch" and err.retryable is False

    # Dimension mismatch (permanent).
    err = _run_error(lambda _r: httpx.Response(200, json={"embeddings": [[0.1, 0.2]]}))
    assert err.code == "embedding_dimension_mismatch" and err.retryable is False

    # NaN/Inf/bool rejected (permanent).
    err = _run_error(lambda _r: httpx.Response(200, json={"embeddings": [[True, 0.0, 0.0, 0.0]]}))
    assert err.code == "embedding_invalid_value" and err.retryable is False
    err = _run_error(
        lambda _r: httpx.Response(
            200,
            content=b'{"embeddings": [[NaN, 0.0, 0.0, 0.0]]}',
            headers={"Content-Type": "application/json"},
        )
    )
    assert err.code == "embedding_invalid_value" and err.retryable is False

    # Malformed JSON (permanent).
    err = _run_error(lambda _r: httpx.Response(200, text="not-json"))
    assert err.code == "ollama_invalid_response" and err.retryable is False

    # Timeout and ConnectError (retryable).
    def timeout_handler(req: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timeout", request=req)

    err = _run_error(timeout_handler)
    assert err.code == "ollama_timeout" and err.retryable is True

    def connect_handler(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=req)

    err = _run_error(connect_handler)
    assert err.code == "ollama_unreachable" and err.retryable is True

    # 404 non-retryable vs 503 retryable.
    err = _run_error(lambda _r: httpx.Response(404, text="model not found"))
    assert err.code == "ollama_http_error" and err.retryable is False
    err = _run_error(lambda _r: httpx.Response(503, text="busy"))
    assert err.code == "ollama_http_error" and err.retryable is True


# ---------------------------------------------------------------------------
# 3. Full ingestion pipeline, retries, stale leases, and delete-during-run
# ---------------------------------------------------------------------------


def test_full_ingestion_all_four_formats_and_idempotent_retry(client: TestClient) -> None:
    admin = _register_user(client, "ing@ex.com", "Ing Admin", "Ingest Org")
    org_id = admin["organizations"][0]["organization_id"]
    hdr = _auth(admin["access_token"])
    storage: LocalDocumentStorage = client.app.state.document_storage
    settings: Settings = client.app.state.settings
    session_factory = client.app.state.session_factory
    ollama = _mock_embed_service()

    uploads = [
        (
            "sample.pdf",
            _make_pdf(["PDF page one content.", "PDF page two content."]),
            "application/pdf",
        ),
        (
            "sample.docx",
            _make_docx([("Section A", ["DOCX body paragraph."])]),
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        ),
        ("sample.txt", b"Plain text knowledge document.", "text/plain"),
        ("sample.md", b"# Heading\n\nMarkdown body content.", "text/markdown"),
    ]
    doc_ids: list[str] = []
    for fname, data, mime in uploads:
        r = _upload_file(client, org_id, hdr, fname, data, mime)
        assert r.status_code == 202, r.text
        doc_ids.append(r.json()["document"]["id"])

    for _ in uploads:
        outcome = process_next_job(
            session_factory,
            storage=storage,
            ollama_service=ollama,
            settings=settings,
            worker_id="w-test-1",
        )
        assert outcome == "succeeded"

    for did in doc_ids:
        detail = client.get(f"/api/v1/organizations/{org_id}/documents/{did}", headers=hdr)
        assert detail.status_code == 200
        assert detail.json()["status"] == "ready"
        assert detail.json()["chunk_count"] >= 1
        assert detail.json()["latest_job"]["status"] == "succeeded"

    # Retrying a ready document MUST fail with 409.
    assert (
        client.post(
            f"/api/v1/organizations/{org_id}/documents/{doc_ids[0]}/retry", headers=hdr
        ).status_code
        == 409
    )


def test_transient_retry_backoff_permanent_fail_and_partial_chunk_cleanup(
    client: TestClient,
) -> None:
    admin = _register_user(client, "ret@ex.com", "Ret Admin", "Retry Org")
    org_id = admin["organizations"][0]["organization_id"]
    hdr = _auth(admin["access_token"])
    storage: LocalDocumentStorage = client.app.state.document_storage
    settings: Settings = client.app.state.settings.model_copy(update={"worker_max_attempts": 2})
    session_factory = client.app.state.session_factory

    # 1. Permanent failure (blank PDF) fails immediately with NO retry.
    blank_up = _upload_file(client, org_id, hdr, "blank.pdf", _make_pdf([None]), "application/pdf")
    blank_id = blank_up.json()["document"]["id"]
    outcome = process_next_job(
        session_factory,
        storage=storage,
        ollama_service=_mock_embed_service(),
        settings=settings,
        worker_id="w1",
    )
    assert outcome == "failed"
    detail = client.get(f"/api/v1/organizations/{org_id}/documents/{blank_id}", headers=hdr).json()
    assert detail["status"] == "failed"
    assert detail["error_code"] == "no_extractable_text"
    assert detail["latest_job"]["attempt_count"] == 1

    # 2. Transient failure retries with backoff and cleans up partial chunks.
    txt_up = _upload_file(client, org_id, hdr, "retry.txt", b"Transient doc body.", "text/plain")
    txt_id = txt_up.json()["document"]["id"]
    txt_job_id = txt_up.json()["job"]["id"]
    with session_factory() as db:
        db.add(
            DocumentChunk(
                organization_id=uuid.UUID(org_id),
                document_id=uuid.UUID(txt_id),
                chunk_index=0,
                content="stale partial chunk",
                char_count=19,
                embedding_model="nomic-embed-text",
                embedding=[0.0] * EMBEDDING_DIMENSION,
            )
        )
        db.execute(
            IngestionJob.__table__.update()
            .where(IngestionJob.id == uuid.UUID(txt_job_id))
            .values(max_attempts=2)
        )
        db.commit()

    def timeout_handler(req: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timeout", request=req)

    timeout_ollama = OllamaService(
        base_url="http://127.0.0.1:11434",
        sync_transport=httpx.MockTransport(timeout_handler),
    )
    first_try = process_next_job(
        session_factory,
        storage=storage,
        ollama_service=timeout_ollama,
        settings=settings,
        worker_id="w1",
    )
    assert first_try == "retrying"

    # Partial chunk MUST be removed and next_run_at pushed into the future.
    with session_factory() as db:
        assert (
            db.scalar(
                select(func.count(DocumentChunk.id)).where(
                    DocumentChunk.document_id == uuid.UUID(txt_id)
                )
            )
            == 0
        )
        job = db.get(IngestionJob, uuid.UUID(txt_job_id))
        assert job is not None and job.status == "queued" and job.attempt_count == 1
        next_run = (
            job.next_run_at.replace(tzinfo=UTC)
            if job.next_run_at.tzinfo is None
            else job.next_run_at
        )
        assert next_run > datetime.now(UTC)
        # Fast-forward backoff to exhaust attempt 2.
        job.next_run_at = datetime.now(UTC) - timedelta(seconds=1)
        db.commit()

    second_try = process_next_job(
        session_factory,
        storage=storage,
        ollama_service=timeout_ollama,
        settings=settings,
        worker_id="w1",
    )
    assert second_try == "failed"

    # Explicit API retry requeues failed doc cleanly; succeeds when Ollama recovers.
    retry_resp = client.post(
        f"/api/v1/organizations/{org_id}/documents/{txt_id}/retry", headers=hdr
    )
    assert retry_resp.status_code == 202
    # Duplicate retry while document is pending/active rejected with 409.
    dup_retry = client.post(f"/api/v1/organizations/{org_id}/documents/{txt_id}/retry", headers=hdr)
    assert dup_retry.status_code == 409
    assert dup_retry.json()["error"]["code"] == "document_not_retryable"

    # Also verify defense-in-depth: even if document.status is failed, an active job blocks retry.
    with session_factory() as db:
        d = db.get(Document, uuid.UUID(txt_id))
        assert d is not None
        d.status = "failed"
        db.commit()
    active_guard = client.post(
        f"/api/v1/organizations/{org_id}/documents/{txt_id}/retry", headers=hdr
    )
    assert active_guard.status_code == 409
    assert active_guard.json()["error"]["code"] == "ingestion_job_already_active"
    with session_factory() as db:
        d = db.get(Document, uuid.UUID(txt_id))
        assert d is not None
        d.status = "pending"
        db.commit()

    ok_try = process_next_job(
        session_factory,
        storage=storage,
        ollama_service=_mock_embed_service(),
        settings=settings,
        worker_id="w1",
    )
    assert ok_try == "succeeded"


def test_stale_lease_recovery_and_delete_during_processing(client: TestClient) -> None:
    admin = _register_user(client, "lease@ex.com", "Lease Admin", "Lease Org")
    org_id = admin["organizations"][0]["organization_id"]
    hdr = _auth(admin["access_token"])
    storage: LocalDocumentStorage = client.app.state.document_storage
    settings: Settings = client.app.state.settings
    session_factory = client.app.state.session_factory

    up = _upload_file(client, org_id, hdr, "lease.txt", b"Lease test body.", "text/plain")
    doc_id = uuid.UUID(up.json()["document"]["id"])
    job_id = uuid.UUID(up.json()["job"]["id"])

    # Simulate crashed worker holding an expired lease.
    with session_factory() as db:
        job = db.get(IngestionJob, job_id)
        assert job is not None
        job.status = "running"
        job.attempt_count = 1
        job.max_attempts = 3
        job.locked_by = "dead-worker"
        job.lease_expires_at = datetime.now(UTC) - timedelta(seconds=10)
        db.commit()

    with session_factory() as db:
        assert recover_stale_jobs(db) == 1
        job = db.get(IngestionJob, job_id)
        assert job is not None and job.status == "queued" and job.locked_by is None

    # Simulate delete occurring while worker is in the middle of embedding.
    def delete_mid_flight(_inputs) -> None:
        with session_factory() as db:
            delete_document(
                db,
                storage=storage,
                organization_id=uuid.UUID(org_id),
                document_id=doc_id,
            )

    outcome = process_next_job(
        session_factory,
        storage=storage,
        ollama_service=_mock_embed_service(on_call=delete_mid_flight),
        settings=settings,
        worker_id="w-race",
    )
    assert outcome == "document_deleted"
    with session_factory() as db:
        assert db.get(Document, doc_id) is None
        assert (
            db.scalar(
                select(func.count(DocumentChunk.id)).where(DocumentChunk.document_id == doc_id)
            )
            == 0
        )


# ---------------------------------------------------------------------------
# 4. Real PostgreSQL (pgvector) concurrency tests
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not IS_POSTGRES, reason="Requires pgvector/pgvector:pg16 PostgreSQL.")
def test_postgres_concurrent_job_claims_and_retry_safety(tmp_path: Path) -> None:
    settings = Settings(
        environment="test",
        database_url=PG_URL,
        jwt_secret_key="pg-m3c-test-secret-not-for-production-0123456789abcdef",
        document_storage_dir=str(tmp_path / "uploads"),
    )
    engine = create_db_engine(settings)
    assert engine is not None
    session_factory = create_session_factory(engine)
    assert session_factory is not None

    with engine.begin() as conn:
        from sqlalchemy import text

        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)

    try:
        storage = LocalDocumentStorage(settings.document_storage_dir)
        with session_factory() as db:
            org = Organization(name="PG Queue Org", slug=f"pgq-{uuid.uuid4().hex[:6]}")
            user = User(email="pgq@ex.com", password_hash="x", name="PGQ")
            db.add_all([org, user])
            db.flush()
            db.add(
                OrganizationMembership(
                    user_id=user.id, organization_id=org.id, role="admin", status="active"
                )
            )
            doc_id = uuid.uuid4()
            stored = storage.save_bytes(
                organization_id=org.id,
                document_id=doc_id,
                file_extension="txt",
                data=b"Postgres SKIP LOCKED test.",
            )
            doc = Document(
                id=doc_id,
                organization_id=org.id,
                uploaded_by_user_id=user.id,
                original_filename="q.txt",
                file_extension="txt",
                mime_type="text/plain",
                size_bytes=stored.size_bytes,
                content_hash=stored.content_hash,
                storage_key=stored.storage_key,
                status="pending",
            )
            job = IngestionJob(
                organization_id=org.id,
                document_id=doc_id,
                job_type="ingest",
                status="queued",
                attempt_count=0,
                max_attempts=3,
            )
            db.add_all([doc, job])
            db.commit()
            org_id = org.id

        # 2 concurrent workers race for 1 job -> exactly 1 wins via FOR UPDATE SKIP LOCKED.
        barrier = threading.Barrier(2)

        def claim_worker(wid: str):
            with session_factory() as db:
                barrier.wait(timeout=5)
                return claim_next_job(db, worker_id=wid, lease_seconds=60)

        with ThreadPoolExecutor(max_workers=2) as pool:
            claims = list(pool.map(claim_worker, ["worker-a", "worker-b"]))

        non_null = [c for c in claims if c is not None]
        assert len(non_null) == 1

        # Concurrent retries on a failed document -> exactly 1 succeeds, 1 gets 409.
        with session_factory() as db:
            d = db.get(Document, doc_id)
            j = db.get(IngestionJob, non_null[0].job_id)
            assert d is not None and j is not None
            d.status = "failed"
            j.status = "failed"
            db.commit()

        barrier2 = threading.Barrier(2)

        def retry_worker(_: int) -> str:
            from app.core.errors import AppError

            with session_factory() as db:
                barrier2.wait(timeout=5)
                try:
                    retry_document_ingestion(
                        db,
                        organization_id=org_id,
                        document_id=doc_id,
                        settings=settings,
                    )
                    return "ok"
                except AppError as exc:
                    return f"{exc.status_code}:{exc.code}"

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(retry_worker, [1, 2]))

        assert results.count("ok") == 1, results
        assert results.count("409:document_not_retryable") == 1, results

        with session_factory() as db:
            active_jobs = db.scalar(
                select(func.count(IngestionJob.id)).where(
                    IngestionJob.document_id == doc_id,
                    IngestionJob.status.in_(("queued", "running")),
                )
            )
            assert active_jobs == 1
    finally:
        Base.metadata.drop_all(bind=engine)
        engine.dispose()
