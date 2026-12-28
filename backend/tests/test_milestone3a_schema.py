"""Phase 3A tests: config validation, document/chunk/job constraints, and pgvector schema."""

import os
import pathlib
import re
import uuid

import pytest
from pydantic import ValidationError
from sqlalchemy import inspect, select, text
from sqlalchemy.exc import IntegrityError

from app.core.config import Settings
from app.models.entities import (
    EMBEDDING_DIMENSION,
    Document,
    DocumentChunk,
    IngestionJob,
    Organization,
)

PG_URL = os.environ.get("NEXUS_TEST_DATABASE_URL", "")
IS_POSTGRES = PG_URL.startswith("postgresql")


def test_phase3a_config_validation_and_env_parity() -> None:
    settings = Settings(environment="test")
    assert settings.ollama_embed_model == "nomic-embed-text"
    assert settings.ollama_chat_model == "qwen2.5:1.5b"
    assert settings.ollama_embed_dimension == 768

    bad_cases = [
        {"chunk_size_chars": 500, "chunk_overlap_chars": 500},
        {"chunk_size_chars": 500, "chunk_overlap_chars": 600},
        {"rag_top_k_default": 12, "rag_top_k_max": 10},
        {
            "document_max_upload_bytes": 20 * 1024 * 1024,
            "document_max_docx_uncompressed_bytes": 10 * 1024 * 1024,
        },
        {"ollama_embed_model": "   "},
        {"ollama_chat_model": ""},
        {"document_storage_dir": "  "},
    ]
    for override in bad_cases:
        with pytest.raises(ValidationError):
            Settings(environment="test", **override)

    # Confirm .env.example covers every Settings field (no drift).
    env_example = pathlib.Path(__file__).resolve().parents[2] / ".env.example"
    env_keys = set(re.findall(r"^(NEXUS_[A-Z0-9_]+)=", env_example.read_text(), flags=re.M))
    model_keys = {"NEXUS_" + k.upper() for k in Settings.model_fields}
    assert sorted(model_keys - env_keys) == []
    assert sorted(env_keys - model_keys) == []


def test_document_chunk_and_job_constraints_and_cascades(client) -> None:
    session_factory = client.app.state.session_factory
    with session_factory() as db:
        org_a = Organization(name="Org A", slug="org-a-doc")
        org_b = Organization(name="Org B", slug="org-b-doc")
        db.add_all([org_a, org_b])
        db.commit()
        db.refresh(org_a)
        db.refresh(org_b)

        shared_hash = "a" * 64
        doc_a = Document(
            organization_id=org_a.id,
            original_filename="handbook.pdf",
            file_extension="pdf",
            mime_type="application/pdf",
            size_bytes=2048,
            content_hash=shared_hash,
            storage_key=f"{org_a.id}/{uuid.uuid4()}.pdf",
            status="pending",
        )
        # Same content_hash in a DIFFERENT org MUST succeed (tenant-isolated dedup).
        doc_b = Document(
            organization_id=org_b.id,
            original_filename="handbook.pdf",
            file_extension="pdf",
            mime_type="application/pdf",
            size_bytes=2048,
            content_hash=shared_hash,
            storage_key=f"{org_b.id}/{uuid.uuid4()}.pdf",
            status="pending",
        )
        db.add_all([doc_a, doc_b])
        db.commit()
        db.refresh(doc_a)

        # Duplicate content_hash in the SAME org MUST fail.
        db.add(
            Document(
                organization_id=org_a.id,
                original_filename="dup.pdf",
                file_extension="pdf",
                mime_type="application/pdf",
                size_bytes=1024,
                content_hash=shared_hash,
                storage_key=f"{org_a.id}/{uuid.uuid4()}.pdf",
                status="pending",
            )
        )
        with pytest.raises(IntegrityError):
            db.commit()
        db.rollback()

        # Invalid extension rejected.
        db.add(
            Document(
                organization_id=org_a.id,
                original_filename="evil.exe",
                file_extension="exe",
                mime_type="application/octet-stream",
                size_bytes=100,
                content_hash="b" * 64,
                storage_key=f"{org_a.id}/{uuid.uuid4()}.exe",
                status="pending",
            )
        )
        with pytest.raises(IntegrityError):
            db.commit()
        db.rollback()

        # Valid chunk + job linked to doc_a.
        vec = [0.0] * EMBEDDING_DIMENSION
        vec[0] = 1.0
        chunk = DocumentChunk(
            organization_id=org_a.id,
            document_id=doc_a.id,
            chunk_index=0,
            content="Hello Nexus RAG",
            char_count=15,
            page_number=1,
            embedding_model="nomic-embed-text",
            embedding=vec,
        )
        job = IngestionJob(
            organization_id=org_a.id,
            document_id=doc_a.id,
            job_type="ingest",
            status="queued",
            attempt_count=0,
            max_attempts=3,
        )
        db.add_all([chunk, job])
        db.commit()

        # Duplicate (document_id, chunk_index) rejected.
        db.add(
            DocumentChunk(
                organization_id=org_a.id,
                document_id=doc_a.id,
                chunk_index=0,
                content="Duplicate index",
                char_count=15,
                embedding_model="nomic-embed-text",
                embedding=vec,
            )
        )
        with pytest.raises(IntegrityError):
            db.commit()
        db.rollback()

        # Deleting the document cascades to chunks and ingestion jobs.
        doc_a_reloaded = db.get(Document, doc_a.id)
        assert doc_a_reloaded is not None
        db.delete(doc_a_reloaded)
        db.commit()
        assert db.scalar(select(DocumentChunk).where(DocumentChunk.document_id == doc_a.id)) is None
        assert db.scalar(select(IngestionJob).where(IngestionJob.document_id == doc_a.id)) is None


@pytest.mark.skipif(not IS_POSTGRES, reason="Requires pgvector/pgvector:pg16 PostgreSQL.")
def test_pgvector_column_hnsw_index_and_cosine_query(client) -> None:
    engine = client.app.state.db_engine
    session_factory = client.app.state.session_factory

    with engine.connect() as conn:
        ext = conn.execute(
            text("SELECT extname FROM pg_extension WHERE extname = 'vector'")
        ).scalar_one_or_none()
        assert ext == "vector"

        col_type = conn.execute(
            text(
                "SELECT format_type(a.atttypid, a.atttypmod) "
                "FROM pg_attribute a "
                "JOIN pg_class c ON c.oid = a.attrelid "
                "WHERE c.relname = 'document_chunks' AND a.attname = 'embedding'"
            )
        ).scalar_one()
        assert col_type == f"vector({EMBEDDING_DIMENSION})"

        idx_def = conn.execute(
            text(
                "SELECT indexdef FROM pg_indexes "
                "WHERE tablename = 'document_chunks' "
                "AND indexname = 'ix_document_chunks_embedding_hnsw'"
            )
        ).scalar_one()
        assert "hnsw" in idx_def.lower()
        assert "vector_cosine_ops" in idx_def.lower()

    inspector = inspect(engine)
    assert {"documents", "document_chunks", "ingestion_jobs"}.issubset(
        set(inspector.get_table_names())
    )

    with session_factory() as db:
        org_a = Organization(name="Vec A", slug=f"vec-a-{uuid.uuid4().hex[:6]}")
        org_b = Organization(name="Vec B", slug=f"vec-b-{uuid.uuid4().hex[:6]}")
        db.add_all([org_a, org_b])
        db.flush()

        doc_a = Document(
            organization_id=org_a.id,
            original_filename="a.txt",
            file_extension="txt",
            mime_type="text/plain",
            size_bytes=10,
            content_hash="1" * 64,
            storage_key=f"{org_a.id}/{uuid.uuid4()}.txt",
            status="ready",
        )
        doc_b = Document(
            organization_id=org_b.id,
            original_filename="b.txt",
            file_extension="txt",
            mime_type="text/plain",
            size_bytes=10,
            content_hash="2" * 64,
            storage_key=f"{org_b.id}/{uuid.uuid4()}.txt",
            status="ready",
        )
        db.add_all([doc_a, doc_b])
        db.flush()

        v_target = [0.0] * EMBEDDING_DIMENSION
        v_target[0] = 1.0
        v_other = [0.0] * EMBEDDING_DIMENSION
        v_other[1] = 1.0

        db.add_all(
            [
                DocumentChunk(
                    organization_id=org_a.id,
                    document_id=doc_a.id,
                    chunk_index=0,
                    content="Org A secret matching chunk",
                    char_count=27,
                    embedding_model="nomic-embed-text",
                    embedding=v_target,
                ),
                DocumentChunk(
                    organization_id=org_b.id,
                    document_id=doc_b.id,
                    chunk_index=0,
                    content="Org B unrelated chunk",
                    char_count=21,
                    embedding_model="nomic-embed-text",
                    embedding=v_other,
                ),
            ]
        )
        db.commit()

        # Tenant-scoped cosine search for Org B MUST NOT return Org A's exact match.
        results = list(
            db.scalars(
                select(DocumentChunk)
                .where(DocumentChunk.organization_id == org_b.id)
                .order_by(DocumentChunk.embedding.cosine_distance(v_target))
                .limit(5)
            ).all()
        )
        assert len(results) == 1
        assert results[0].organization_id == org_b.id
        assert "Org A" not in results[0].content
