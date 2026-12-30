"""Milestone 4 Phase 4A tests: bucket-isolated rate limits, lock ordering, DB integrity."""

import os
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select, text
from sqlalchemy.exc import IntegrityError

from app.core.config import Settings
from app.core.errors import AppError
from app.core.rate_limit import (
    InMemoryRateLimiter,
    build_default_bucket_limits,
    resolve_rate_limit_partition,
)
from app.db.base import Base
from app.db.session import create_db_engine, create_session_factory
from app.main import create_app
from app.models.entities import (
    EMBEDDING_DIMENSION,
    Document,
    DocumentChunk,
    IngestionJob,
    Organization,
    OrganizationMembership,
    User,
)
from app.services.documents import delete_document
from app.services.ingestion import claim_next_job, recover_stale_jobs
from app.services.storage import LocalDocumentStorage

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


# ---------------------------------------------------------------------------
# H-1: Per-bucket rate-limiter isolation under login saturation
# ---------------------------------------------------------------------------


def test_rate_limiter_partitions_isolate_login_flood_from_other_endpoints() -> None:
    max_keys = 100
    bucket_limits = build_default_bucket_limits(max_keys)
    assert sum(bucket_limits.values()) <= max_keys
    assert resolve_rate_limit_partition("doc_upload:ip") == "documents"
    assert resolve_rate_limit_partition("doc_retry:user") == "documents"
    assert resolve_rate_limit_partition("rag_ask:user") == "rag"
    assert resolve_rate_limit_partition("org_switch:ip") == "organizations"
    assert resolve_rate_limit_partition("member_manage:user") == "organizations"
    assert resolve_rate_limit_partition("health_ollama") == "health"

    limiter = InMemoryRateLimiter(
        max_requests=5,
        window_seconds=60,
        max_keys=max_keys,
        bucket_limits=bucket_limits,
    )

    # Flood all three login partitions past capacity.
    for idx in range(500):
        limiter.check(f"login_pair:203.0.113.{idx % 250}:{idx}", namespace="login_pair")
        limiter.check(f"login_acct:{idx}", namespace="login_acct")
        limiter.check(f"login_ip:203.0.113.{idx}", namespace="login_ip")

    # Login partitions must saturate and fail closed without exceeding max_keys.
    assert limiter.check("login_pair:new-legit", namespace="login_pair")[0] is False
    assert limiter.check("login_acct:new-legit", namespace="login_acct")[0] is False
    assert limiter.check("login_ip:new-legit", namespace="login_ip")[0] is False
    assert limiter.tracked_key_count <= max_keys

    # Non-login critical partitions MUST still serve legitimate users cleanly.
    for key, ns in (
        ("refresh:198.51.100.1", "refresh"),
        ("logout:198.51.100.1", "logout"),
        ("register:198.51.100.1", "register"),
        ("doc_upload:user:u1", "documents"),
        ("rag_ask:user:u1", "rag"),
        ("org_switch:user:u1", "organizations"),
        ("health_ollama:198.51.100.1", "health"),
    ):
        allowed, retry_after = limiter.check(key, namespace=ns)
        assert allowed is True, f"partition {ns} starved by login flood"
        assert retry_after == 0


# ---------------------------------------------------------------------------
# L-2: Dedicated retry bucket, polling-friendly read limits, and org limits
# ---------------------------------------------------------------------------


def test_dedicated_doc_retry_bucket_and_route_rate_limits(tmp_path: Path) -> None:
    tight = Settings(
        environment="test",
        database_url=f"sqlite:///{tmp_path / 'p4a_rl.db'}",
        jwt_secret_key="p4a-rl-test-secret-not-for-production-0123456789",
        auth_rate_limit_enabled=True,
        auth_rate_limit_max_requests=2,
        auth_rate_limit_window_seconds=60,
        document_storage_dir=str(tmp_path / "uploads"),
    )
    app = create_app(settings=tight)
    Base.metadata.create_all(bind=app.state.db_engine)
    session_factory = app.state.session_factory

    with TestClient(app, raise_server_exceptions=False) as tc:
        reg = _register_user(tc, "p4a@ex.com", "P4A User", "P4A Org")
        org_id = reg["organizations"][0]["organization_id"]
        hdr = _auth(reg["access_token"])

        # Exhaust doc_upload bucket (limit 2).
        r1 = tc.post(
            f"/api/v1/organizations/{org_id}/documents",
            files={"file": ("a.txt", b"Document A text", "text/plain")},
            headers=hdr,
        )
        r2 = tc.post(
            f"/api/v1/organizations/{org_id}/documents",
            files={"file": ("b.txt", b"Document B text", "text/plain")},
            headers=hdr,
        )
        r3 = tc.post(
            f"/api/v1/organizations/{org_id}/documents",
            files={"file": ("c.txt", b"Document C text", "text/plain")},
            headers=hdr,
        )
        assert r1.status_code == 202 and r2.status_code == 202
        assert r3.status_code == 429
        assert r3.headers.get("Retry-After")

        # Mark doc A failed so retry can run; doc_retry MUST NOT be blocked by doc_upload.
        doc_a_id = uuid.UUID(r1.json()["document"]["id"])
        job_a_id = uuid.UUID(r1.json()["job"]["id"])
        with session_factory() as db:
            doc_a = db.get(Document, doc_a_id)
            job_a = db.get(IngestionJob, job_a_id)
            assert doc_a is not None and job_a is not None
            doc_a.status = "failed"
            job_a.status = "failed"
            db.commit()

        retry_resp = tc.post(
            f"/api/v1/organizations/{org_id}/documents/{doc_a_id}/retry",
            headers=hdr,
        )
        assert retry_resp.status_code == 202, retry_resp.text

        # doc_read has a 3x multiplier (6 allowed here) so status polling stays responsive.
        read_statuses = [
            tc.get(f"/api/v1/organizations/{org_id}/documents", headers=hdr).status_code
            for _ in range(7)
        ]
        assert read_statuses[:6] == [200] * 6
        assert read_statuses[6] == 429

        # org_switch and org_update are rate limited cleanly.
        switch_statuses = [
            tc.post(
                "/api/v1/organizations/switch",
                json={"organization_id": org_id},
                headers=hdr,
            ).status_code
            for _ in range(3)
        ]
        assert switch_statuses == [200, 200, 429]

        update_statuses = [
            tc.patch(
                f"/api/v1/organizations/{org_id}",
                json={"name": f"P4A Org {i}"},
                headers=hdr,
            ).status_code
            for i in range(3)
        ]
        assert update_statuses == [200, 200, 429]


# ---------------------------------------------------------------------------
# M-4: Composite tenant foreign keys and partial unique active job index
# ---------------------------------------------------------------------------


def test_composite_tenant_fks_and_single_active_job_constraint(client: TestClient) -> None:
    session_factory = client.app.state.session_factory
    with session_factory() as db:
        org_a = Organization(name="Org A", slug="p4a-fk-a")
        org_b = Organization(name="Org B", slug="p4a-fk-b")
        user = User(email="fk@ex.com", password_hash="x", name="FK User")
        db.add_all([org_a, org_b, user])
        db.flush()

        doc_a = Document(
            organization_id=org_a.id,
            uploaded_by_user_id=user.id,
            original_filename="a.txt",
            file_extension="txt",
            mime_type="text/plain",
            size_bytes=5,
            content_hash="a" * 64,
            storage_key=f"{org_a.id}/{uuid.uuid4()}.txt",
            status="pending",
        )
        db.add(doc_a)
        db.commit()

        # Cross-tenant chunk pointing at Org A document with Org B organization_id MUST fail.
        with pytest.raises(IntegrityError):
            db.add(
                DocumentChunk(
                    organization_id=org_b.id,
                    document_id=doc_a.id,
                    chunk_index=0,
                    content="cross-tenant chunk",
                    char_count=18,
                    embedding_model="nomic-embed-text",
                    embedding=[0.0] * EMBEDDING_DIMENSION,
                )
            )
            db.commit()
        db.rollback()

        # Cross-tenant ingestion job pointing at Org A document with Org B org_id MUST fail.
        with pytest.raises(IntegrityError):
            db.add(
                IngestionJob(
                    organization_id=org_b.id,
                    document_id=doc_a.id,
                    job_type="ingest",
                    status="succeeded",
                    attempt_count=1,
                    max_attempts=3,
                )
            )
            db.commit()
        db.rollback()

        # First active job succeeds; second active job for same document MUST fail.
        job1 = IngestionJob(
            organization_id=org_a.id,
            document_id=doc_a.id,
            job_type="ingest",
            status="queued",
            attempt_count=0,
            max_attempts=3,
        )
        db.add(job1)
        db.commit()

        with pytest.raises(IntegrityError):
            db.add(
                IngestionJob(
                    organization_id=org_a.id,
                    document_id=doc_a.id,
                    job_type="ingest",
                    status="running",
                    attempt_count=1,
                    max_attempts=3,
                )
            )
            db.commit()
        db.rollback()

        # Terminal job + new queued job is allowed.
        j1_reloaded = db.get(IngestionJob, job1.id)
        assert j1_reloaded is not None
        j1_reloaded.status = "failed"
        db.commit()

        job2 = IngestionJob(
            organization_id=org_a.id,
            document_id=doc_a.id,
            job_type="ingest",
            status="queued",
            attempt_count=0,
            max_attempts=3,
        )
        db.add(job2)
        db.commit()
        assert job2.id != job1.id


# ---------------------------------------------------------------------------
# H-2: Real PostgreSQL deadlock-freedom & skip-locked document ordering
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not IS_POSTGRES, reason="Requires pgvector/pgvector:pg16 PostgreSQL.")
def test_postgres_claim_recover_and_delete_follow_deadlock_free_order(tmp_path: Path) -> None:
    settings = Settings(
        environment="test",
        database_url=PG_URL,
        jwt_secret_key="pg-p4a-test-secret-not-for-production-0123456789abcdef",
        document_storage_dir=str(tmp_path / "uploads"),
    )
    engine = create_db_engine(settings)
    assert engine is not None
    session_factory = create_session_factory(engine)
    assert session_factory is not None

    with engine.begin() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)

    try:
        storage = LocalDocumentStorage(settings.document_storage_dir)

        def _seed_doc(org_id: uuid.UUID, user_id: uuid.UUID, status: str, job_status: str):
            doc_id = uuid.uuid4()
            stored = storage.save_bytes(
                organization_id=org_id,
                document_id=doc_id,
                file_extension="txt",
                data=f"body-{doc_id}".encode(),
            )
            now = datetime.now(UTC)
            doc = Document(
                id=doc_id,
                organization_id=org_id,
                uploaded_by_user_id=user_id,
                original_filename=f"{doc_id.hex[:6]}.txt",
                file_extension="txt",
                mime_type="text/plain",
                size_bytes=stored.size_bytes,
                content_hash=stored.content_hash,
                storage_key=stored.storage_key,
                status=status,
            )
            job = IngestionJob(
                organization_id=org_id,
                document_id=doc_id,
                job_type="ingest",
                status=job_status,
                attempt_count=1 if job_status == "running" else 0,
                max_attempts=3,
                locked_by="old-worker" if job_status == "running" else None,
                lease_expires_at=(now - timedelta(seconds=30) if job_status == "running" else None),
            )
            return doc, job

        with session_factory() as db:
            org = Organization(name="PG Lock Org", slug=f"pgl-{uuid.uuid4().hex[:6]}")
            user = User(email="pgl@ex.com", password_hash="x", name="PGL")
            db.add_all([org, user])
            db.flush()
            db.add(
                OrganizationMembership(
                    user_id=user.id, organization_id=org.id, role="admin", status="active"
                )
            )
            doc1, job1 = _seed_doc(org.id, user.id, "pending", "queued")
            doc2, job2 = _seed_doc(org.id, user.id, "pending", "queued")
            db.add_all([doc1, doc2, job1, job2])
            db.commit()
            org_id, doc1_id, doc2_id = org.id, doc1.id, doc2.id
            user_id = user.id

        # 1. Locking doc1 in another tx causes claim_next_job to SKIP doc1 and claim doc2.
        with session_factory() as lock_db:
            locked = lock_db.scalar(
                select(Document).where(Document.id == doc1_id).with_for_update()
            )
            assert locked is not None
            with session_factory() as worker_db:
                claimed = claim_next_job(worker_db, worker_id="w-skip", lease_seconds=60)
                assert claimed is not None
                assert claimed.document_id == doc2_id
            lock_db.rollback()

        # 2. Concurrent delete_document vs claim_next_job + recover_stale_jobs: zero deadlocks.
        for _ in range(5):
            with session_factory() as db:
                d_claim, j_claim = _seed_doc(org_id, user_id, "pending", "queued")
                d_stale, j_stale = _seed_doc(org_id, user_id, "processing", "running")
                db.add_all([d_claim, d_stale, j_claim, j_stale])
                db.commit()
                claim_doc_id, stale_doc_id = d_claim.id, d_stale.id

            barrier = threading.Barrier(4)

            def _del(target_id: uuid.UUID, b: threading.Barrier = barrier) -> str:
                with session_factory() as db:
                    b.wait(timeout=5)
                    try:
                        delete_document(
                            db,
                            storage=storage,
                            organization_id=org_id,
                            document_id=target_id,
                        )
                        return "deleted"
                    except AppError as exc:
                        return f"err:{exc.code}"

            def _claim(b: threading.Barrier = barrier) -> str:
                with session_factory() as db:
                    b.wait(timeout=5)
                    res = claim_next_job(db, worker_id="w-race", lease_seconds=60)
                    return "claimed" if res is not None else "none"

            def _recover(b: threading.Barrier = barrier) -> str:
                with session_factory() as db:
                    b.wait(timeout=5)
                    count = recover_stale_jobs(db)
                    return f"recovered:{count}"

            with ThreadPoolExecutor(max_workers=4) as pool:
                f_del1 = pool.submit(_del, claim_doc_id)
                f_del2 = pool.submit(_del, stale_doc_id)
                f_claim = pool.submit(_claim)
                f_rec = pool.submit(_recover)
                outcomes = [f_del1.result(), f_del2.result(), f_claim.result(), f_rec.result()]

            assert outcomes[0] == "deleted", outcomes
            assert outcomes[1] == "deleted", outcomes
            with session_factory() as db:
                assert db.get(Document, claim_doc_id) is None
                assert db.get(Document, stale_doc_id) is None
    finally:
        Base.metadata.drop_all(bind=engine)
        engine.dispose()
