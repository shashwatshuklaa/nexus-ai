"""Milestone 5A tests: safe generation reindex, worker heartbeats, pgvector guard,
Ollama concurrency limiting, extraction lease renewal, and streaming/encrypted backups.
"""

from __future__ import annotations

import json
import os
import shutil
import threading
import time
import tracemalloc
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import MagicMock, patch

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sqlalchemy import and_, select, text
from sqlalchemy.exc import IntegrityError, SQLAlchemyError

from app.api.v1.rag import get_rag_ollama_service
from app.backup import (
    BACKUP_FORMAT_VERSION,
    BACKUP_FORMAT_VERSION_ENCRYPTED,
    BackupError,
    _archive_uploads,
    _encrypt_file,
    _sha256_file,
    prune_backups,
    verify_backup,
)
from app.core.concurrency import BoundedConcurrencyLimiter
from app.core.config import Settings
from app.core.security import create_access_token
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
    WorkerHeartbeat,
)
from app.ops import cleanup_obsolete_chunk_generations, enqueue_reindex_jobs
from app.services.chunking import TextChunk
from app.services.extraction import DocumentExtractionError, ExtractedDocument, ExtractedSegment
from app.services.ingestion import (
    _persist_ingestion_success,
    _validate_generation_payload,
    claim_next_job,
    process_next_job,
    recover_stale_jobs,
)
from app.services.ollama import OllamaChatError, OllamaEmbeddingError, OllamaService
from app.services.rag import (
    clear_pgvector_capability_cache,
    parse_pgvector_version,
    retrieve_relevant_chunks,
    supports_hnsw_iterative_scan,
)
from app.services.storage import LocalDocumentStorage
from app.services.worker_health import (
    build_worker_ref,
    record_worker_heartbeat,
    summarize_workers,
)
from app.worker import run_worker

PG_URL = os.environ.get("NEXUS_TEST_DATABASE_URL", "")
IS_POSTGRES = PG_URL.startswith("postgresql")


def _unit_vec(axis: int = 0) -> list[float]:
    v = [0.0] * EMBEDDING_DIMENSION
    v[axis] = 1.0
    return v


def _make_sqlite_env(tmp_path: Path, name: str = "m5a.db"):
    settings = Settings(
        environment="test",
        database_url=f"sqlite:///{tmp_path / name}",
        jwt_secret_key="m5a-test-secret-not-for-production-0123456789abcdef",
        document_storage_dir=str(tmp_path / "uploads"),
        worker_lease_seconds=60,
        worker_max_attempts=2,
        worker_heartbeat_interval_seconds=5.0,
        worker_stale_after_seconds=30,
    )
    engine = create_db_engine(settings)
    assert engine is not None
    Base.metadata.create_all(bind=engine)
    sf = create_session_factory(engine)
    assert sf is not None
    storage = LocalDocumentStorage(settings.document_storage_dir)
    return settings, engine, sf, storage


def _seed_ready_doc(
    db,
    storage: LocalDocumentStorage,
    *,
    org_id: uuid.UUID,
    user_id: uuid.UUID,
    body: str,
    model: str = "nomic-embed-text",
    active_gen: int = 1,
    chunk_texts: list[str] | None = None,
) -> Document:
    doc_id = uuid.uuid4()
    stored = storage.save_bytes(
        organization_id=org_id,
        document_id=doc_id,
        file_extension="txt",
        data=body.encode("utf-8"),
    )
    texts = chunk_texts or [body]
    doc = Document(
        id=doc_id,
        organization_id=org_id,
        uploaded_by_user_id=user_id,
        original_filename=f"doc-{doc_id.hex[:6]}.txt",
        file_extension="txt",
        mime_type="text/plain",
        size_bytes=stored.size_bytes,
        content_hash=stored.content_hash,
        storage_key=stored.storage_key,
        status="ready",
        active_generation=active_gen,
        chunk_count=len(texts),
        embedding_model=model,
    )
    db.add(doc)
    db.flush()
    for idx, t in enumerate(texts):
        db.add(
            DocumentChunk(
                organization_id=org_id,
                document_id=doc.id,
                generation=active_gen,
                chunk_index=idx,
                content=t,
                char_count=len(t),
                embedding_model=model,
                embedding=_unit_vec(0),
            )
        )
    db.flush()
    return doc


def _mock_embed_ollama(vec: list[float] | None = None, *, fail_status: int | None = None):
    chosen = vec or _unit_vec(1)

    def handler(request: httpx.Request) -> httpx.Response:
        if fail_status is not None:
            return httpx.Response(fail_status, json={"error": "simulated failure"})
        payload = json.loads(request.content.decode("utf-8"))
        return httpx.Response(200, json={"embeddings": [chosen for _ in payload["input"]]})

    return OllamaService(
        base_url="http://127.0.0.1:11434",
        sync_transport=httpx.MockTransport(handler),
    )


# ---------------------------------------------------------------------------
# 1. Config bounds validation
# ---------------------------------------------------------------------------


def test_m5a_config_bounds() -> None:
    with pytest.raises(ValidationError):
        Settings(environment="test", worker_lease_seconds=10)
    with pytest.raises(ValidationError):
        Settings(
            environment="test",
            worker_heartbeat_interval_seconds=20.0,
            worker_stale_after_seconds=30,
        )
    with pytest.raises(ValidationError):
        Settings(environment="test", ollama_max_concurrent_chat_requests=0)
    with pytest.raises(ValidationError):
        Settings(environment="test", backup_retention_keep_last=0)


# ---------------------------------------------------------------------------
# 2. Safe generation-based reindexing (failure, success, concurrency, cleanup)
# ---------------------------------------------------------------------------


def test_safe_reindex_failed_preserves_active_generation_and_ready_status(tmp_path: Path) -> None:
    settings, engine, sf, storage = _make_sqlite_env(tmp_path)
    try:
        with sf() as db:
            org = Organization(name="Reidx Org", slug="reidx-fail")
            user = User(email="rf@ex.com", password_hash="x", name="RF", status="active")
            db.add_all([org, user])
            db.flush()
            doc = _seed_ready_doc(
                db,
                storage,
                org_id=org.id,
                user_id=user.id,
                body="Original searchable handbook v1.",
                model="old-model",
                chunk_texts=["Chunk A v1", "Chunk B v1"],
            )
            db.commit()
            doc_id, org_id = doc.id, org.id

            report = enqueue_reindex_jobs(
                db,
                settings=settings,
                organization_id=org_id,
                only_stale_model=True,
                apply=True,
            )
            assert report.jobs_enqueued == 1
            reloaded = db.get(Document, doc_id)
            assert reloaded is not None and reloaded.status == "ready"
            assert reloaded.active_generation == 1

        # 2a. Transient failure (503) retries cleanly while preserving ready status & gen-1 chunks.
        outcome_retry = process_next_job(
            sf,
            storage=storage,
            ollama_service=_mock_embed_ollama(fail_status=503),
            settings=settings,
            worker_id="w-fail-1",
            run_stale_recovery=False,
        )
        assert outcome_retry == "retrying"
        with sf() as db:
            d = db.get(Document, doc_id)
            assert d is not None and d.status == "ready"
            assert d.active_generation == 1
            assert d.chunk_count == 2
            assert d.embedding_model == "old-model"
            chunks = list(
                db.scalars(select(DocumentChunk).where(DocumentChunk.document_id == doc_id)).all()
            )
            assert sorted(c.content for c in chunks) == ["Chunk A v1", "Chunk B v1"]
            assert all(c.generation == 1 for c in chunks)

        # Make retry eligible immediately and simulate permanent extraction failure.
        with sf() as db:
            job = db.scalar(select(IngestionJob).where(IngestionJob.document_id == doc_id))
            assert job is not None
            job.next_run_at = datetime.now(UTC) - timedelta(seconds=5)
            # Also seed partial staged gen-2 chunk to verify cleanup deletes ONLY gen 2.
            db.add(
                DocumentChunk(
                    organization_id=org_id,
                    document_id=doc_id,
                    generation=2,
                    chunk_index=0,
                    content="Partial staged gen 2",
                    char_count=20,
                    embedding_model="nomic-embed-text",
                    embedding=_unit_vec(1),
                )
            )
            db.commit()

        with patch(
            "app.services.ingestion.extract_document_text_isolated",
            side_effect=DocumentExtractionError("Corrupt v2", code="corrupt_document"),
        ):
            outcome_perm = process_next_job(
                sf,
                storage=storage,
                ollama_service=_mock_embed_ollama(),
                settings=settings,
                worker_id="w-fail-2",
                run_stale_recovery=False,
            )
        assert outcome_perm == "failed"

        with sf() as db:
            d = db.get(Document, doc_id)
            assert d is not None and d.status == "ready"
            assert d.active_generation == 1
            assert d.chunk_count == 2
            assert d.error_code is None
            chunks = list(
                db.scalars(select(DocumentChunk).where(DocumentChunk.document_id == doc_id)).all()
            )
            assert sorted(c.content for c in chunks) == ["Chunk A v1", "Chunk B v1"]
            assert all(c.generation == 1 for c in chunks)
            failed_job = db.scalar(select(IngestionJob).where(IngestionJob.document_id == doc_id))
            assert failed_job is not None and failed_job.status == "failed"
            assert failed_job.error_code == "corrupt_document"
    finally:
        engine.dispose()


def test_safe_reindex_success_atomically_activates_and_stale_recovery_preserves_gen1(
    tmp_path: Path,
) -> None:
    settings, engine, sf, storage = _make_sqlite_env(tmp_path)
    try:
        with sf() as db:
            org = Organization(name="Reidx OK", slug="reidx-ok")
            user = User(email="ro@ex.com", password_hash="x", name="RO", status="active")
            db.add_all([org, user])
            db.flush()
            doc = _seed_ready_doc(
                db,
                storage,
                org_id=org.id,
                user_id=user.id,
                body="Updated handbook v2 text.",
                model="old-model",
                chunk_texts=["Old chunk v1"],
            )
            db.commit()
            doc_id, org_id = doc.id, org.id

            enqueue_reindex_jobs(db, settings=settings, organization_id=org_id, apply=True)
            claimed = claim_next_job(db, worker_id="w-stale", lease_seconds=60)
            assert claimed is not None and claimed.target_generation == 2

            # Document stays `ready` while reindex job is `running`!
            assert db.get(Document, doc_id).status == "ready"  # type: ignore[union-attr]

            # Add staged gen-2 chunk and expire lease.
            db.add(
                DocumentChunk(
                    organization_id=org_id,
                    document_id=doc_id,
                    generation=2,
                    chunk_index=0,
                    content="Staged incomplete gen 2",
                    char_count=23,
                    embedding_model="nomic-embed-text",
                    embedding=_unit_vec(1),
                )
            )
            job = db.get(IngestionJob, claimed.job_id)
            assert job is not None
            job.lease_expires_at = datetime.now(UTC) - timedelta(seconds=10)
            db.commit()

            assert recover_stale_jobs(db) == 1
            d_after_rec = db.get(Document, doc_id)
            assert d_after_rec is not None and d_after_rec.status == "ready"
            assert d_after_rec.active_generation == 1
            rem = list(
                db.scalars(select(DocumentChunk).where(DocumentChunk.document_id == doc_id)).all()
            )
            assert [(c.generation, c.content) for c in rem] == [(1, "Old chunk v1")]

        # Now let the re-queued job succeed and atomically activate generation 2.
        outcome = process_next_job(
            sf,
            storage=storage,
            ollama_service=_mock_embed_ollama(_unit_vec(2)),
            settings=settings,
            worker_id="w-ok",
            run_stale_recovery=False,
        )
        assert outcome == "succeeded"

        with sf() as db:
            d = db.get(Document, doc_id)
            assert d is not None and d.status == "ready"
            assert d.active_generation == 2
            assert d.embedding_model == "nomic-embed-text"
            assert d.chunk_count == 1
            chunks = list(
                db.scalars(select(DocumentChunk).where(DocumentChunk.document_id == doc_id)).all()
            )
            assert [(c.generation, c.content) for c in chunks] == [(2, "Updated handbook v2 text.")]

            # Validation rejects bad payloads before activation.
            with pytest.raises(DocumentExtractionError):
                _validate_generation_payload(
                    [TextChunk(chunk_index=1, content="bad", char_count=3)],
                    [_unit_vec(0)],
                    expected_dimension=EMBEDDING_DIMENSION,
                )
            with pytest.raises(DocumentExtractionError):
                _validate_generation_payload(
                    [TextChunk(chunk_index=0, content="bad", char_count=3)],
                    [[float("nan")] * EMBEDDING_DIMENSION],
                    expected_dimension=EMBEDDING_DIMENSION,
                )

            # Orphaned non-active generation cleanup skips active-targeted gen and prunes orphans.
            d.active_generation = 2
            db.add(
                DocumentChunk(
                    organization_id=org_id,
                    document_id=doc_id,
                    generation=99,
                    chunk_index=0,
                    content="Orphan gen 99",
                    char_count=13,
                    embedding_model="nomic-embed-text",
                    embedding=_unit_vec(0),
                )
            )
            db.add(
                DocumentChunk(
                    organization_id=org_id,
                    document_id=doc_id,
                    generation=3,
                    chunk_index=0,
                    content="Active target gen 3",
                    char_count=19,
                    embedding_model="nomic-embed-text",
                    embedding=_unit_vec(0),
                )
            )
            db.add(
                IngestionJob(
                    organization_id=org_id,
                    document_id=doc_id,
                    job_type="reindex",
                    target_generation=3,
                    status="queued",
                )
            )
            db.commit()

            dry = cleanup_obsolete_chunk_generations(db, apply=False)
            assert dry.obsolete_chunks_found == 1
            assert dry.skipped_active_target_chunks == 1
            assert dry.obsolete_chunks_deleted == 0

            applied = cleanup_obsolete_chunk_generations(db, apply=True)
            assert applied.obsolete_chunks_deleted == 1
            gens = sorted(
                db.scalars(
                    select(DocumentChunk.generation).where(DocumentChunk.document_id == doc_id)
                ).all()
            )
            assert gens == [2, 3]
    finally:
        engine.dispose()


def test_concurrent_reindex_attempts_cannot_corrupt_document(tmp_path: Path) -> None:
    settings, engine, sf, storage = _make_sqlite_env(tmp_path)
    try:
        with sf() as db:
            org = Organization(name="Conc Org", slug="conc-reidx")
            user = User(email="conc@ex.com", password_hash="x", name="Conc", status="active")
            db.add_all([org, user])
            db.flush()
            doc = _seed_ready_doc(
                db,
                storage,
                org_id=org.id,
                user_id=user.id,
                body="Stable doc content",
            )
            db.commit()
            doc_id, org_id = doc.id, org.id

            r1 = enqueue_reindex_jobs(db, settings=settings, organization_id=org_id, apply=True)
            r2 = enqueue_reindex_jobs(db, settings=settings, organization_id=org_id, apply=True)
            assert r1.jobs_enqueued == 1
            assert r2.jobs_enqueued == 0
            assert r2.skipped_active_job == 1

            # Partial unique index also blocks a concurrent second active reindex row directly.
            with pytest.raises(IntegrityError):
                db.add(
                    IngestionJob(
                        organization_id=org_id,
                        document_id=doc_id,
                        job_type="reindex",
                        target_generation=3,
                        status="running",
                    )
                )
                db.commit()
            db.rollback()

            assert db.get(Document, doc_id).status == "ready"  # type: ignore[union-attr]
            assert (
                db.scalar(select(DocumentChunk.content).where(DocumentChunk.document_id == doc_id))
                == "Stable doc content"
            )
    finally:
        engine.dispose()


# ---------------------------------------------------------------------------
# 3. Worker heartbeats and admin-only ops/health endpoint
# ---------------------------------------------------------------------------


def test_worker_heartbeat_states_multiple_workers_and_admin_health_rbac(tmp_path: Path) -> None:
    settings, engine, sf, _storage = _make_sqlite_env(tmp_path)
    app = create_app(settings=settings)
    now = datetime.now(UTC)

    try:
        with sf() as db:
            # Missing workers initially.
            missing = summarize_workers(db, stale_after_seconds=60, now=now)
            assert missing.status == "missing"
            assert missing.healthy_workers == 0
            assert missing.stale_workers == 0

            # Two healthy workers with distinct opaque refs (raw hostnames never exposed).
            record_worker_heartbeat(
                db,
                worker_id="secret-prod-host-01-1234-aaa",
                status="idle",
                started_at=now - timedelta(minutes=5),
                version="0.2.0",
                now=now - timedelta(seconds=10),
            )
            record_worker_heartbeat(
                db,
                worker_id="secret-prod-host-02-5678-bbb",
                status="busy",
                started_at=now - timedelta(minutes=3),
                version="0.2.0",
                now=now - timedelta(seconds=5),
            )
            healthy = summarize_workers(db, stale_after_seconds=60, now=now)
            assert healthy.status == "healthy"
            assert healthy.healthy_workers == 2
            assert healthy.stale_workers == 0
            refs = {w.worker_ref for w in healthy.workers}
            assert refs == {
                build_worker_ref("secret-prod-host-01-1234-aaa"),
                build_worker_ref("secret-prod-host-02-5678-bbb"),
            }
            assert "secret-prod-host" not in healthy.model_dump_json()

            # Age worker 2 past threshold -> degraded.
            record_worker_heartbeat(
                db,
                worker_id="secret-prod-host-02-5678-bbb",
                status="busy",
                started_at=now - timedelta(minutes=5),
                version="0.2.0",
                now=now - timedelta(seconds=120),
            )
            degraded = summarize_workers(db, stale_after_seconds=60, now=now)
            assert degraded.status == "degraded"
            assert degraded.healthy_workers == 1
            assert degraded.stale_workers == 1

            # Stopped worker is excluded from active/stale counts.
            record_worker_heartbeat(
                db,
                worker_id="secret-prod-host-02-5678-bbb",
                status="stopped",
                started_at=now - timedelta(minutes=5),
                version="0.2.0",
                now=now - timedelta(seconds=120),
            )
            after_stop = summarize_workers(db, stale_after_seconds=60, now=now)
            assert after_stop.status == "healthy"
            assert after_stop.healthy_workers == 1
            assert after_stop.stopped_workers == 1

            # Seed Org A (admin, member, viewer) and Org B (admin) for RBAC & isolation checks.
            org_a = Organization(name="Ops A", slug="ops-a")
            org_b = Organization(name="Ops B", slug="ops-b")
            admin_a = User(email="admina@ex.com", password_hash="x", name="Admin A")
            member_a = User(email="mema@ex.com", password_hash="x", name="Mem A")
            viewer_a = User(email="viewa@ex.com", password_hash="x", name="View A")
            admin_b = User(email="adminb@ex.com", password_hash="x", name="Admin B")
            db.add_all([org_a, org_b, admin_a, member_a, viewer_a, admin_b])
            db.flush()
            db.add_all(
                [
                    OrganizationMembership(
                        user_id=admin_a.id, organization_id=org_a.id, role="admin", status="active"
                    ),
                    OrganizationMembership(
                        user_id=member_a.id,
                        organization_id=org_a.id,
                        role="member",
                        status="active",
                    ),
                    OrganizationMembership(
                        user_id=viewer_a.id,
                        organization_id=org_a.id,
                        role="viewer",
                        status="active",
                    ),
                    OrganizationMembership(
                        user_id=admin_b.id, organization_id=org_b.id, role="admin", status="active"
                    ),
                ]
            )
            # 1 doc in Org A, 3 docs in Org B (must NOT leak to Org A).
            doc_a = Document(
                organization_id=org_a.id,
                uploaded_by_user_id=admin_a.id,
                original_filename="secret-org-a.txt",
                file_extension="txt",
                mime_type="text/plain",
                size_bytes=5,
                content_hash="1" * 64,
                storage_key=f"{org_a.id}/{uuid.uuid4()}.txt",
                status="pending",
            )
            db.add(doc_a)
            db.flush()
            db.add(
                IngestionJob(
                    organization_id=org_a.id,
                    document_id=doc_a.id,
                    job_type="ingest",
                    status="queued",
                )
            )
            for idx in range(3):
                db.add(
                    Document(
                        organization_id=org_b.id,
                        uploaded_by_user_id=admin_b.id,
                        original_filename=f"orgb-{idx}.txt",
                        file_extension="txt",
                        mime_type="text/plain",
                        size_bytes=5,
                        content_hash=f"{idx + 2}" * 64,
                        storage_key=f"{org_b.id}/{uuid.uuid4()}.txt",
                        status="ready",
                    )
                )
            db.commit()
            org_a_id = org_a.id
            tok_admin_a, _ = create_access_token(user_id=admin_a.id, settings=settings)
            tok_member_a, _ = create_access_token(user_id=member_a.id, settings=settings)
            tok_viewer_a, _ = create_access_token(user_id=viewer_a.id, settings=settings)
            tok_admin_b, _ = create_access_token(user_id=admin_b.id, settings=settings)

        with TestClient(app) as client:
            url = f"/api/v1/organizations/{org_a_id}/ops/health"
            assert client.get(url).status_code == 401
            assert (
                client.get(url, headers={"Authorization": f"Bearer {tok_viewer_a}"}).status_code
                == 403
            )
            assert (
                client.get(url, headers={"Authorization": f"Bearer {tok_member_a}"}).status_code
                == 403
            )
            assert (
                client.get(url, headers={"Authorization": f"Bearer {tok_admin_b}"}).status_code
                == 403
            )

            ok = client.get(url, headers={"Authorization": f"Bearer {tok_admin_a}"})
            assert ok.status_code == 200
            body = ok.json()
            assert body["workers"]["status"] == "healthy"
            assert body["queue"]["pending_documents"] == 1
            assert body["queue"]["queued_jobs"] == 1
            # Org B's 3 ready docs MUST NOT leak into Org A's ops health counts.
            assert body["queue"]["ready_documents"] == 0
            raw_text = ok.text
            assert "secret-prod-host" not in raw_text
            assert "secret-org-a.txt" not in raw_text
            assert "orgb-" not in raw_text

            # Dev/test /health/metrics also exposes aggregate worker summary.
            m = client.get("/api/v1/health/metrics")
            assert m.status_code == 200
            assert m.json()["workers"]["healthy_workers"] == 1

        # Running the worker cleanly registers a stopped heartbeat row.
        stop = threading.Event()
        stop.set()
        run_worker(settings=settings, stop_event=stop)
        with sf() as db:
            stopped_rows = list(
                db.scalars(select(WorkerHeartbeat).where(WorkerHeartbeat.status == "stopped")).all()
            )
            assert len(stopped_rows) >= 2
    finally:
        engine.dispose()


# ---------------------------------------------------------------------------
# 4. pgvector version check & safe fallback
# ---------------------------------------------------------------------------


def test_pgvector_version_parsing_and_iterative_scan_fallback() -> None:
    assert parse_pgvector_version("0.8.0") == (0, 8, 0)
    assert parse_pgvector_version("0.8.1") == (0, 8, 1)
    assert parse_pgvector_version("0.7.4-rc1") == (0, 7, 4)
    assert parse_pgvector_version("0.6") == (0, 6, 0)
    assert parse_pgvector_version(None) is None
    assert parse_pgvector_version("not-a-version") is None

    class _DummyEngine:
        class dialect:
            name = "postgresql"

        def __init__(self, version_value: str | None = None, *, fail: bool = False) -> None:
            self._version = version_value
            self._fail = fail
            self.engine = self

        def connect(self):
            eng = self

            class _Ctx:
                def __enter__(self_inner):
                    if eng._fail:
                        raise SQLAlchemyError("simulated")
                    mock_conn = MagicMock()
                    mock_conn.execute.return_value.scalar_one_or_none.return_value = eng._version
                    return mock_conn

                def __exit__(self_inner, *_args):
                    return False

            return _Ctx()

    clear_pgvector_capability_cache()
    eng_old = _DummyEngine("0.7.4")
    db_old = MagicMock()
    db_old.get_bind.return_value = eng_old
    assert supports_hnsw_iterative_scan(db_old) is False

    eng_new = _DummyEngine("0.8.0")
    db_new = MagicMock()
    db_new.get_bind.return_value = eng_new
    assert supports_hnsw_iterative_scan(db_new) is True

    eng_err = _DummyEngine(fail=True)
    db_err = MagicMock()
    db_err.get_bind.return_value = eng_err
    assert supports_hnsw_iterative_scan(db_err) is False

    # Confirm retrieve_relevant_chunks skips SET LOCAL on older pgvector 0.7.4.
    executed_sql: list[str] = []
    db_old.execute.side_effect = lambda stmt, *_a, **_kw: (
        executed_sql.append(str(stmt)) or MagicMock(all=lambda: [])
    )
    settings = Settings(
        environment="test",
        rag_hybrid_enabled=False,
        jwt_secret_key="pgv-test-secret-not-for-production-0123456789abcdef",
    )
    retrieve_relevant_chunks(
        db_old,
        organization_id=uuid.uuid4(),
        question="test query",
        settings=settings,
        ollama_service=_mock_embed_ollama(_unit_vec(0)),
        top_k=3,
    )
    assert not any("hnsw.iterative_scan" in sql for sql in executed_sql)
    clear_pgvector_capability_cache()


# ---------------------------------------------------------------------------
# 5. Ollama bounded concurrency & release on timeout/exception
# ---------------------------------------------------------------------------


def test_ollama_bounded_concurrency_and_release_on_failure(client: TestClient) -> None:
    chat_limiter = BoundedConcurrencyLimiter(max_concurrent=2, acquire_timeout_seconds=0.15)
    embed_limiter = BoundedConcurrencyLimiter(max_concurrent=1, acquire_timeout_seconds=0.1)
    active = 0
    peak = 0
    lock = threading.Lock()
    entered = threading.Event()
    release = threading.Event()

    def slow_handler(request: httpx.Request) -> httpx.Response:
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
            if active >= 2:
                entered.set()
        try:
            release.wait(timeout=3.0)
            if request.url.path == "/api/embed":
                raise httpx.ReadTimeout("timeout", request=request)
            return httpx.Response(
                200,
                json={"message": {"role": "assistant", "content": "ok [C1]."}},
            )
        finally:
            with lock:
                active -= 1

    svc = OllamaService(
        base_url="http://127.0.0.1:11434",
        sync_transport=httpx.MockTransport(slow_handler),
        embed_limiter=embed_limiter,
        chat_limiter=chat_limiter,
    )

    def _call_chat() -> str:
        try:
            return svc.generate_chat_sync([{"role": "user", "content": "hi"}], model="m")
        except OllamaChatError as exc:
            return exc.code

    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(_call_chat) for _ in range(4)]
        assert entered.wait(timeout=2.0)
        time.sleep(0.25)
        release.set()
        results = [f.result() for f in futs]

    assert peak == 2
    assert results.count("ok [C1].") == 2
    assert results.count("ollama_overloaded") == 2
    assert chat_limiter.stats()["in_flight"] == 0
    assert chat_limiter.stats()["rejected_total"] == 2

    # Timeout inside slot() MUST release slot immediately.
    release.set()
    with pytest.raises(OllamaEmbeddingError) as emb_exc:
        svc.embed_texts_sync(["hello"], model="m", expected_dimension=EMBEDDING_DIMENSION)
    assert emb_exc.value.code == "ollama_timeout"
    assert embed_limiter.stats()["in_flight"] == 0

    # Verify HTTP route translates ollama_overloaded to 503 with Retry-After header.
    reg = client.post(
        "/api/v1/auth/register",
        json={
            "name": "Busy User",
            "email": "busy@ex.com",
            "password": "StrongPassword!123",
            "organization_name": "Busy Org",
        },
    )
    assert reg.status_code == 201
    token = reg.json()["access_token"]
    org_id = reg.json()["organizations"][0]["organization_id"]

    overloaded_svc = OllamaService(
        base_url="http://127.0.0.1:11434",
        embed_limiter=BoundedConcurrencyLimiter(max_concurrent=1, acquire_timeout_seconds=0.05),
    )
    assert overloaded_svc._embed_limiter is not None
    with overloaded_svc._embed_limiter.slot():
        client.app.dependency_overrides[get_rag_ollama_service] = lambda: overloaded_svc
        try:
            with patch(
                "app.api.v1.rag.search_knowledge_base",
                side_effect=lambda *_a, **_kw: overloaded_svc.embed_texts_sync(
                    ["test overload"],
                    model="m",
                    expected_dimension=EMBEDDING_DIMENSION,
                ),
            ):
                resp = client.post(
                    f"/api/v1/organizations/{org_id}/rag/search",
                    json={"question": "test overload"},
                    headers={"Authorization": f"Bearer {token}"},
                )
            assert resp.status_code == 503
            assert resp.json()["error"]["code"] == "ollama_overloaded"
            assert resp.headers.get("Retry-After") == "2"
        finally:
            client.app.dependency_overrides.clear()


# ---------------------------------------------------------------------------
# 6. Background lease renewal during slow extraction
# ---------------------------------------------------------------------------


def test_worker_lease_renewed_during_slow_extraction(tmp_path: Path) -> None:
    settings, engine, sf, storage = _make_sqlite_env(tmp_path)
    try:
        with sf() as db:
            org = Organization(name="Lease Org", slug="lease-ext")
            user = User(email="le@ex.com", password_hash="x", name="LE")
            db.add_all([org, user])
            db.flush()
            doc_id = uuid.uuid4()
            stored = storage.save_bytes(
                organization_id=org.id,
                document_id=doc_id,
                file_extension="txt",
                data=b"Valid slow extraction payload.",
            )
            db.add(
                Document(
                    id=doc_id,
                    organization_id=org.id,
                    uploaded_by_user_id=user.id,
                    original_filename="slow.txt",
                    file_extension="txt",
                    mime_type="text/plain",
                    size_bytes=stored.size_bytes,
                    content_hash=stored.content_hash,
                    storage_key=stored.storage_key,
                    status="pending",
                )
            )
            job = IngestionJob(
                organization_id=org.id,
                document_id=doc_id,
                job_type="ingest",
                target_generation=1,
                status="queued",
            )
            db.add(job)
            db.commit()
            job_id = job.id

        heartbeats_seen: list[uuid.UUID | None] = []
        original_renew = __import__(
            "app.services.ingestion", fromlist=["renew_job_lease"]
        ).renew_job_lease
        renew_calls = 0

        def tracking_renew(*args, **kwargs):
            nonlocal renew_calls
            renew_calls += 1
            return original_renew(*args, **kwargs)

        def slow_extract(*_args, **_kwargs):
            time.sleep(0.55)
            return ExtractedDocument(
                segments=[ExtractedSegment(text="Extracted slowly.")],
                total_chars=17,
            )

        with (
            patch("app.services.ingestion.renew_job_lease", side_effect=tracking_renew),
            patch(
                "app.services.ingestion.extract_document_text_isolated",
                side_effect=slow_extract,
            ),
        ):
            outcome = process_next_job(
                sf,
                storage=storage,
                ollama_service=_mock_embed_ollama(_unit_vec(0)),
                settings=settings,
                worker_id="w-slow-ext",
                run_stale_recovery=False,
                heartbeat_interval_seconds=0.15,
                on_heartbeat=lambda jid: heartbeats_seen.append(jid),
            )

        assert outcome == "succeeded"
        # At least 2 background lease renewals fired during the 0.55s extraction!
        assert renew_calls >= 2
        assert job_id in heartbeats_seen
    finally:
        engine.dispose()


# ---------------------------------------------------------------------------
# 7. Backup streaming memory bound, GPG encryption, age check, and retention
# ---------------------------------------------------------------------------


def test_backup_streaming_memory_bound_encryption_and_retention(tmp_path: Path) -> None:
    storage_dir = tmp_path / "uploads"
    storage = LocalDocumentStorage(storage_dir)
    org_id = uuid.uuid4()
    doc_id = uuid.uuid4()
    # 2 MiB file verifies _archive_uploads never loads whole payload via read_bytes().
    large_payload = b"N" * (2 * 1024 * 1024)
    storage.save_bytes(
        organization_id=org_id,
        document_id=doc_id,
        file_extension="txt",
        data=large_payload,
    )

    uploads_tar = tmp_path / "uploads.tar.gz"
    tracemalloc.start()
    try:
        with patch.object(
            LocalDocumentStorage,
            "read_bytes",
            side_effect=AssertionError("read_bytes must not be used during streaming backup"),
        ):
            count, total_bytes, skipped = _archive_uploads(storage, uploads_tar)
        _current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert (count, total_bytes, skipped) == (1, len(large_payload), 0)
    # Streaming peak allocation stays well below the 2 MiB payload size.
    assert peak < 1024 * 1024

    # Real GPG symmetric encryption + v2 verification (no passphrase on argv or manifest!).
    if shutil.which("gpg"):
        passphrase_env = "NEXUS_TEST_BACKUP_PASS"
        secret_pass = "test-only-gpg-passphrase-never-logged-9876"
        enc_dir = tmp_path / "nexus-backup-20261230T010000Z-enc"
        enc_dir.mkdir(mode=0o700)
        plain_dump = tmp_path / "plain.dump"
        plain_dump.write_bytes(b"PGDMP-stub-encrypted-check")
        enc_dump = enc_dir / "database.dump.gpg"
        enc_up = enc_dir / "uploads.tar.gz.gpg"

        with patch.dict(os.environ, {passphrase_env: secret_pass}):
            enc_meta = _encrypt_file(
                plain_dump, enc_dump, method="gpg", gpg_passphrase_env=passphrase_env
            )
            _encrypt_file(uploads_tar, enc_up, method="gpg", gpg_passphrase_env=passphrase_env)

            d_sha, d_size = _sha256_file(enc_dump)
            u_sha, u_size = _sha256_file(enc_up)
            manifest = {
                "format_version": BACKUP_FORMAT_VERSION_ENCRYPTED,
                "backup_id": enc_dir.name,
                "created_at": datetime.now(UTC).isoformat(),
                "app_version": "0.2.0",
                "alembic_revision": "0007_m5a_reindex_gen_heartbeats",
                "db_organization_count": 1,
                "db_document_count": 1,
                "db_dump": {"filename": enc_dump.name, "size_bytes": d_size, "sha256": d_sha},
                "uploads_archive": {
                    "filename": enc_up.name,
                    "size_bytes": u_size,
                    "sha256": u_sha,
                    "file_count": 1,
                    "total_bytes": len(large_payload),
                    "skipped_temp_files": 0,
                },
                "consistency_status": "consistent",
                "encryption": enc_meta,
            }
            manifest_text = json.dumps(manifest)
            assert secret_pass not in manifest_text
            (enc_dir / "manifest.json").write_text(manifest_text, encoding="utf-8")

            report = verify_backup(
                backup_dir=enc_dir,
                skip_pg_toc=True,
                gpg_passphrase_env=passphrase_env,
            )
            assert report.valid is True
            assert report.format_version == BACKUP_FORMAT_VERSION_ENCRYPTED
            assert report.encryption_method == "gpg"
            assert report.uploads_file_count == 1

            # Ciphertext-only verification works without decryption key.
            cipher_only = verify_backup(backup_dir=enc_dir, skip_decrypt=True)
            assert cipher_only.valid is True
            assert cipher_only.db_toc_entries is None

        # Wrong passphrase fails safely without leaking passphrase.
        with (
            patch.dict(os.environ, {passphrase_env: "wrong-passphrase"}),
            pytest.raises(BackupError, match="decryption failed"),
        ):
            verify_backup(backup_dir=enc_dir, skip_pg_toc=True, gpg_passphrase_env=passphrase_env)

    # age encryption validates recipient format safely.
    with pytest.raises(BackupError, match="age-recipient"):
        _encrypt_file(uploads_tar, tmp_path / "x.age", method="age", age_recipient="bad-key")

    # Retention pruning: dry-run default, keep_last >= 1 enforced, ignores non-canonical dirs.
    backup_root = tmp_path / "backups"
    backup_root.mkdir(mode=0o700)
    now = datetime(2026, 12, 30, 12, 0, tzinfo=UTC)
    for days_ago, name in (
        (60, "nexus-backup-20261031T120000Z"),
        (45, "nexus-backup-20261115T120000Z"),
        (10, "nexus-backup-20261220T120000Z"),
        (1, "nexus-backup-20261229T120000Z"),
    ):
        bdir = backup_root / name
        bdir.mkdir(mode=0o700)
        (bdir / "manifest.json").write_text(
            json.dumps(
                {
                    "format_version": BACKUP_FORMAT_VERSION,
                    "created_at": (now - timedelta(days=days_ago)).isoformat(),
                }
            ),
            encoding="utf-8",
        )
    unrelated = backup_root / "keep-this-folder"
    unrelated.mkdir()

    with pytest.raises(BackupError, match="keep_last"):
        prune_backups(backup_root=backup_root, keep_last=0)

    dry = prune_backups(backup_root=backup_root, keep_last=2, max_age_days=30, apply=False, now=now)
    assert dry["dry_run"] is True
    assert dry["candidates_for_deletion"] == [
        "nexus-backup-20261115T120000Z",
        "nexus-backup-20261031T120000Z",
    ]
    assert dry["deleted_count"] == 0
    assert (backup_root / "nexus-backup-20261031T120000Z").exists()

    applied = prune_backups(
        backup_root=backup_root, keep_last=2, max_age_days=30, apply=True, now=now
    )
    assert applied["deleted_count"] == 2
    assert not (backup_root / "nexus-backup-20261031T120000Z").exists()
    assert not (backup_root / "nexus-backup-20261115T120000Z").exists()
    assert (backup_root / "nexus-backup-20261220T120000Z").exists()
    assert (backup_root / "nexus-backup-20261229T120000Z").exists()
    assert unrelated.exists()


# ---------------------------------------------------------------------------
# 8. Real PostgreSQL (pgvector) generation isolation during live reindex
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not IS_POSTGRES, reason="Requires pgvector/pgvector:pg16 PostgreSQL.")
def test_postgres_retrieval_serves_only_active_generation_during_reindex(tmp_path: Path) -> None:
    settings = Settings(
        environment="test",
        database_url=PG_URL,
        jwt_secret_key="pg-m5a-test-secret-not-for-production-0123456789abcdef",
        document_storage_dir=str(tmp_path / "uploads"),
        rag_hybrid_enabled=True,
    )
    engine = create_db_engine(settings)
    assert engine is not None
    sf = create_session_factory(engine)
    assert sf is not None
    storage = LocalDocumentStorage(settings.document_storage_dir)

    with engine.begin() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    with engine.begin() as conn:
        conn.execute(
            text(
                "CREATE INDEX ix_document_chunks_fts_simple ON document_chunks "
                "USING gin (to_tsvector('simple', "
                "translate(coalesce(section_title, '') || ' ' || content, '-_/:.', '     ')))"
            )
        )
        conn.execute(
            text(
                "CREATE INDEX ix_document_chunks_fts_english ON document_chunks "
                "USING gin (to_tsvector('english', coalesce(section_title, '') || ' ' || content))"
            )
        )

    clear_pgvector_capability_cache()
    try:
        with sf() as db:
            # Verify live pgvector/pgvector:pg16 iterative_scan capability probe.
            assert supports_hnsw_iterative_scan(db) is True

            org = Organization(name="Gen PG", slug="gen-pg")
            user = User(email="gp@ex.com", password_hash="x", name="GP")
            db.add_all([org, user])
            db.flush()
            doc = _seed_ready_doc(
                db,
                storage,
                org_id=org.id,
                user_id=user.id,
                body="ACTIVE_GEN_ONE policy warranty 24 months",
                chunk_texts=["ACTIVE_GEN_ONE policy warranty 24 months"],
            )
            # Stage generation 2 chunk with identical keyword + better vector.
            db.add(
                DocumentChunk(
                    organization_id=org.id,
                    document_id=doc.id,
                    generation=2,
                    chunk_index=0,
                    content="STAGED_GEN_TWO secret policy warranty 99 months",
                    char_count=47,
                    embedding_model=settings.ollama_embed_model,
                    embedding=_unit_vec(0),
                )
            )
            job = IngestionJob(
                organization_id=org.id,
                document_id=doc.id,
                job_type="reindex",
                target_generation=2,
                status="running",
                locked_by="w-pg-gen",
            )
            db.add(job)
            db.commit()

            # Retrieval MUST return ONLY active generation 1, never staged generation 2!
            _nq, _tk, before = retrieve_relevant_chunks(
                db,
                organization_id=org.id,
                question="warranty policy",
                settings=settings,
                ollama_service=_mock_embed_ollama(_unit_vec(0)),
                top_k=5,
            )
            assert len(before) == 1
            assert "ACTIVE_GEN_ONE" in before[0].content
            assert "STAGED_GEN_TWO" not in before[0].content

            # Atomic activation flips active_generation to 2 and removes generation 1.
            claimed = claim_snapshot = __import__(
                "app.services.ingestion", fromlist=["ClaimedJob"]
            ).ClaimedJob(
                job_id=job.id,
                organization_id=org.id,
                document_id=doc.id,
                storage_key=doc.storage_key,
                file_extension="txt",
                attempt_count=1,
                max_attempts=3,
                job_type="reindex",
                target_generation=2,
            )
            res = _persist_ingestion_success(
                db,
                claimed=claimed,
                worker_id="w-pg-gen",
                chunks=[
                    TextChunk(
                        chunk_index=0,
                        content="ACTIVATED_GEN_TWO policy warranty 36 months",
                        char_count=43,
                    )
                ],
                embeddings=[_unit_vec(0)],
                embedding_model=settings.ollama_embed_model,
                expected_dimension=EMBEDDING_DIMENSION,
            )
            assert res == "succeeded"
            assert claim_snapshot.target_generation == 2

            _nq2, _tk2, after = retrieve_relevant_chunks(
                db,
                organization_id=org.id,
                question="warranty policy",
                settings=settings,
                ollama_service=_mock_embed_ollama(_unit_vec(0)),
                top_k=5,
            )
            assert len(after) == 1
            assert "ACTIVATED_GEN_TWO" in after[0].content
            remaining = db.scalars(
                select(DocumentChunk.generation).where(
                    and_(
                        DocumentChunk.document_id == doc.id,
                        DocumentChunk.organization_id == org.id,
                    )
                )
            ).all()
            assert list(remaining) == [2]
    finally:
        clear_pgvector_capability_cache()
        Base.metadata.drop_all(bind=engine)
        engine.dispose()
