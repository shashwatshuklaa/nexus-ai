"""Milestone 5B tests: chunk inspection, safe downloads, hybrid retrieval provenance,
document scoping, hybrid sufficiency gate, and SSE streaming with citation validation.
"""

from __future__ import annotations

import json
import os
import threading
import time
import uuid
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text

from app.api.v1.rag import get_rag_ollama_service
from app.core.concurrency import BoundedConcurrencyLimiter
from app.core.config import Settings
from app.core.errors import AppError
from app.core.security import create_access_token
from app.db.base import Base
from app.db.session import create_db_engine, create_session_factory
from app.main import create_app
from app.models.entities import (
    EMBEDDING_DIMENSION,
    Document,
    DocumentChunk,
    Organization,
    OrganizationMembership,
    User,
)
from app.schemas.rag import RagRetrievedChunk
from app.services.documents import build_safe_content_disposition
from app.services.ollama import OllamaChatError, OllamaService
from app.services.rag import (
    INSUFFICIENT_EVIDENCE_MESSAGE,
    UNVERIFIED_CITATIONS_MESSAGE,
    extract_query_code_tokens,
    retrieve_relevant_chunks,
    select_sufficient_chunks,
)
from app.services.storage import LocalDocumentStorage

PG_URL = os.environ.get("NEXUS_TEST_DATABASE_URL", "")
IS_POSTGRES = PG_URL.startswith("postgresql")


def _unit_vec(axis: int = 0) -> list[float]:
    v = [0.0] * EMBEDDING_DIMENSION
    v[axis] = 1.0
    return v


def _parse_sse(raw_text: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    for block in raw_text.replace("\r\n", "\n").split("\n\n"):
        if not block.strip():
            continue
        event_name = ""
        data_lines: list[str] = []
        for line in block.split("\n"):
            if line.startswith("event:"):
                event_name = line[len("event:") :].strip()
            elif line.startswith("data:"):
                data_lines.append(line[len("data:") :].strip())
        if event_name and data_lines:
            events.append((event_name, json.loads("\n".join(data_lines))))
    return events


def _make_sqlite_app(tmp_path: Path):
    settings = Settings(
        environment="test",
        database_url=f"sqlite:///{tmp_path / 'm5b.db'}",
        jwt_secret_key="m5b-test-secret-not-for-production-0123456789abcdef",
        document_storage_dir=str(tmp_path / "uploads"),
        rag_min_similarity=0.55,
        rag_hybrid_lexical_min_score=0.1,
        rag_hybrid_lexical_min_similarity=0.35,
    )
    engine = create_db_engine(settings)
    assert engine is not None
    Base.metadata.create_all(bind=engine)
    sf = create_session_factory(engine)
    assert sf is not None
    storage = LocalDocumentStorage(settings.document_storage_dir)
    app = create_app(settings=settings)
    return settings, engine, sf, storage, app


def _seed_user_org(db, *, email: str, role: str = "admin", org_name: str = "Org A"):
    user = User(email=email, password_hash="hashed", name=email.split("@")[0], status="active")
    org = Organization(
        name=org_name, slug=f"{org_name.lower().replace(' ', '-')}-{uuid.uuid4().hex[:6]}"
    )
    db.add_all([user, org])
    db.flush()
    membership = OrganizationMembership(
        organization_id=org.id,
        user_id=user.id,
        role=role,
        status="active",
    )
    db.add(membership)
    db.flush()
    return user, org


def _auth_header(settings: Settings, user_id: uuid.UUID) -> dict[str, str]:
    token, _exp = create_access_token(user_id=user_id, settings=settings)
    return {"Authorization": f"Bearer {token}"}


def _seed_doc_with_chunks(
    db,
    storage: LocalDocumentStorage,
    *,
    org_id: uuid.UUID,
    user_id: uuid.UUID,
    filename: str = "handbook.txt",
    content_bytes: bytes | None = None,
    status: str = "ready",
    active_generation: int = 1,
    chunks: list[tuple[int, str, int | None, str | None, int]] | None = None,
    embedding_axis: int = 0,
) -> Document:
    """Create a document + optional chunks `(chunk_index, text, page, section, generation)`."""
    doc_id = uuid.uuid4()
    ext = Path(filename).suffix.lstrip(".").lower() or "txt"
    payload = (
        content_bytes
        if content_bytes is not None
        else f"Sample document {filename} ({doc_id})".encode()
    )
    stored = storage.save_bytes(
        organization_id=org_id,
        document_id=doc_id,
        file_extension=ext,
        data=payload,
    )
    doc = Document(
        id=doc_id,
        organization_id=org_id,
        uploaded_by_user_id=user_id,
        original_filename=filename,
        file_extension=ext,
        mime_type="text/plain",
        size_bytes=stored.size_bytes,
        storage_key=stored.storage_key,
        content_hash=stored.content_hash,
        status=status,
        active_generation=active_generation,
        embedding_model="nomic-embed-text" if status == "ready" else None,
        chunk_count=0,
    )
    db.add(doc)
    db.flush()

    active_count = 0
    for chunk_idx, body, page, section, gen in chunks or []:
        db.add(
            DocumentChunk(
                id=uuid.uuid4(),
                organization_id=org_id,
                document_id=doc.id,
                generation=gen,
                chunk_index=chunk_idx,
                content=body,
                char_count=len(body),
                page_number=page,
                section_title=section,
                embedding=_unit_vec(embedding_axis),
                embedding_model="nomic-embed-text",
            )
        )
        if gen == active_generation:
            active_count += 1
    doc.chunk_count = active_count
    db.flush()
    return doc


def _fake_chunk(
    *,
    citation_id: str = "C1",
    doc_id: uuid.UUID | None = None,
    filename: str = "spec.txt",
    content: str = "Error code ERR-4042 indicates a timeout during token refresh.",
    similarity: float = 0.42,
    source: str = "lexical",
    lexical_score: float | None = 0.25,
    chunk_index: int = 0,
) -> RagRetrievedChunk:
    return RagRetrievedChunk(
        citation_id=citation_id,
        chunk_id=uuid.uuid4(),
        document_id=doc_id or uuid.uuid4(),
        original_filename=filename,
        chunk_index=chunk_index,
        content=content,
        page_number=2,
        section_title="Troubleshooting",
        cosine_distance=round(1.0 - similarity, 6),
        similarity_score=similarity,
        retrieval_source=source,  # type: ignore[arg-type]
        dense_rank=3 if source in ("dense", "both") else None,
        lexical_rank=1 if source in ("lexical", "both") else None,
        fused_rank=1,
        rrf_score=0.0312,
        lexical_score=lexical_score,
    )


def test_chunk_inspection_pagination_context_active_generation_and_isolation(tmp_path: Path):
    settings, engine, sf, storage, app = _make_sqlite_app(tmp_path)
    try:
        with sf() as db:
            admin_a, org_a = _seed_user_org(
                db, email="admin-a@ex.com", role="admin", org_name="Org A"
            )
            viewer_a = User(
                email="viewer-a@ex.com", password_hash="h", name="Viewer", status="active"
            )
            db.add(viewer_a)
            db.flush()
            db.add(
                OrganizationMembership(
                    organization_id=org_a.id,
                    user_id=viewer_a.id,
                    role="viewer",
                    status="active",
                )
            )
            admin_b, org_b = _seed_user_org(
                db, email="admin-b@ex.com", role="admin", org_name="Org B"
            )

            # Active generation 1 has 4 chunks; staging generation 2 has a secret chunk.
            chunk_specs = [
                (0, "Alpha intro section", 1, "Intro", 1),
                (1, "Alpha middle details", 1, "Middle", 1),
                (2, "Alpha warranty 24 months", 2, "Warranty", 1),
                (3, "Alpha appendix notes", 3, "Appendix", 1),
                (0, "STAGING GEN 2 DO NOT LEAK", 1, "Secret", 2),
            ]
            ready_doc = _seed_doc_with_chunks(
                db,
                storage,
                org_id=org_a.id,
                user_id=admin_a.id,
                filename="alpha.txt",
                status="ready",
                active_generation=1,
                chunks=chunk_specs,
            )
            processing_doc = _seed_doc_with_chunks(
                db,
                storage,
                org_id=org_a.id,
                user_id=admin_a.id,
                filename="pending.txt",
                status="processing",
                active_generation=1,
                chunks=[(0, "STAGING PROCESSING CHUNK", 1, "Draft", 1)],
            )
            other_doc = _seed_doc_with_chunks(
                db,
                storage,
                org_id=org_b.id,
                user_id=admin_b.id,
                filename="beta.txt",
                status="ready",
                active_generation=1,
                chunks=[(0, "Beta private chunk", 1, "Private", 1)],
            )
            db.commit()
            org_a_id, org_b_id = org_a.id, org_b.id
            ready_doc_id, proc_doc_id, other_doc_id = ready_doc.id, processing_doc.id, other_doc.id
            admin_a_id, viewer_a_id, admin_b_id = admin_a.id, viewer_a.id, admin_b.id

        with sf() as db:
            staging_chunk_id = db.execute(
                text("SELECT id FROM document_chunks WHERE generation = 2")
            ).scalar_one()

        with TestClient(app) as client:
            headers_viewer = _auth_header(settings, viewer_a_id)
            headers_b = _auth_header(settings, admin_b_id)

            # Unauthenticated rejected.
            assert (
                client.get(
                    f"/api/v1/organizations/{org_a_id}/documents/{ready_doc_id}/chunks"
                ).status_code
                == 401
            )
            # Cross-tenant rejected.
            assert (
                client.get(
                    f"/api/v1/organizations/{org_a_id}/documents/{ready_doc_id}/chunks",
                    headers=headers_b,
                ).status_code
                == 403
            )
            # Max limit enforced (>50 -> 422).
            assert (
                client.get(
                    f"/api/v1/organizations/{org_a_id}/documents/{ready_doc_id}/chunks?limit=51",
                    headers=headers_viewer,
                ).status_code
                == 422
            )

            # Viewer has KNOWLEDGE_READ; pagination hides staging gen 2, embeddings, storage keys.
            page1 = client.get(
                f"/api/v1/organizations/{org_a_id}/documents/{ready_doc_id}/chunks?limit=2&offset=0",
                headers=headers_viewer,
            )
            assert page1.status_code == 200
            body1 = page1.json()
            assert body1["active_generation"] == 1
            assert body1["total"] == 4
            assert len(body1["items"]) == 2
            assert [c["chunk_index"] for c in body1["items"]] == [0, 1]
            assert "STAGING GEN 2" not in page1.text
            assert "embedding" not in body1["items"][0]
            assert "storage_key" not in page1.text

            page2 = client.get(
                f"/api/v1/organizations/{org_a_id}/documents/{ready_doc_id}/chunks?limit=2&offset=2",
                headers=headers_viewer,
            )
            assert page2.status_code == 200
            target_id = page2.json()["items"][0]["id"]  # chunk_index=2

            # Adjacent context window=1 returns [chunk 1] + [chunk 2] + [chunk 3].
            ctx = client.get(
                f"/api/v1/organizations/{org_a_id}/documents/{ready_doc_id}/chunks/{target_id}?context_window=1",
                headers=headers_viewer,
            )
            assert ctx.status_code == 200
            ctx_body = ctx.json()
            assert ctx_body["target_chunk"]["chunk_index"] == 2
            assert [c["chunk_index"] for c in ctx_body["before"]] == [1]
            assert [c["chunk_index"] for c in ctx_body["after"]] == [3]
            assert "STAGING GEN 2" not in ctx.text

            # Window bounds enforced.
            assert (
                client.get(
                    f"/api/v1/organizations/{org_a_id}/documents/{ready_doc_id}/chunks/{target_id}?context_window=4",
                    headers=headers_viewer,
                ).status_code
                == 422
            )

            # Staging chunk ID cannot be inspected.
            assert (
                client.get(
                    f"/api/v1/organizations/{org_a_id}/documents/{ready_doc_id}/chunks/{staging_chunk_id}",
                    headers=headers_viewer,
                ).status_code
                == 404
            )
            # Foreign org doc via Org A URL returns 404.
            assert (
                client.get(
                    f"/api/v1/organizations/{org_a_id}/documents/{other_doc_id}/chunks",
                    headers=_auth_header(settings, admin_a_id),
                ).status_code
                == 404
            )
            # Non-ready document exposes zero chunks.
            proc_res = client.get(
                f"/api/v1/organizations/{org_a_id}/documents/{proc_doc_id}/chunks",
                headers=headers_viewer,
            )
            assert proc_res.status_code == 200
            assert proc_res.json()["items"] == []
            assert proc_res.json()["total"] == 0
            assert "STAGING PROCESSING CHUNK" not in proc_res.text
            # Org B cannot inspect Org A chunk ID through Org B doc.
            assert (
                client.get(
                    f"/api/v1/organizations/{org_b_id}/documents/{other_doc_id}/chunks/{target_id}",
                    headers=headers_b,
                ).status_code
                == 404
            )
    finally:
        engine.dispose()


def test_safe_document_download_headers_sanitization_symlinks_and_isolation(tmp_path: Path):
    settings, engine, sf, storage, app = _make_sqlite_app(tmp_path)
    try:
        # Filename sanitization unit checks.
        disp = build_safe_content_disposition('../../evil"\r\nX-Injected: yes;résumé.pdf')
        assert "\r" not in disp and "\n" not in disp
        assert disp.startswith("attachment; ")
        assert "filename*=UTF-8''" in disp
        assert ".." not in disp

        with sf() as db:
            admin_a, org_a = _seed_user_org(db, email="dl-a@ex.com", role="admin", org_name="DL A")
            _admin_b, org_b = _seed_user_org(db, email="dl-b@ex.com", role="admin", org_name="DL B")

            valid_doc = _seed_doc_with_chunks(
                db,
                storage,
                org_id=org_a.id,
                user_id=admin_a.id,
                filename='quarterly "report";2026\r\n.txt',
                content_bytes=b"hello safe download",
                status="ready",
            )
            missing_doc = _seed_doc_with_chunks(
                db,
                storage,
                org_id=org_a.id,
                user_id=admin_a.id,
                filename="gone.txt",
                content_bytes=b"to be removed",
                status="ready",
            )
            symlink_doc = _seed_doc_with_chunks(
                db,
                storage,
                org_id=org_a.id,
                user_id=admin_a.id,
                filename="sym.txt",
                content_bytes=b"original",
                status="ready",
            )
            traversal_doc = _seed_doc_with_chunks(
                db,
                storage,
                org_id=org_a.id,
                user_id=admin_a.id,
                filename="trav.txt",
                content_bytes=b"x",
                status="ready",
            )
            # Mutate storage_key directly to simulate DB tampering / org mismatch.
            traversal_doc.storage_key = f"{org_b.id}/{uuid.uuid4()}.txt"
            db.commit()

            storage.path_for_key(missing_doc.storage_key, organization_id=org_a.id).unlink()

            secret_target = tmp_path / "host_secret.txt"
            secret_target.write_text("TOP SECRET", encoding="utf-8")
            symlink_path = storage.path_for_key(symlink_doc.storage_key, organization_id=org_a.id)
            symlink_path.unlink()
            os.symlink(secret_target, symlink_path)

            org_a_id = org_a.id
            valid_id, missing_id, sym_id, trav_id = (
                valid_doc.id,
                missing_doc.id,
                symlink_doc.id,
                traversal_doc.id,
            )
            admin_a_id, admin_b_id = admin_a.id, _admin_b.id

        with TestClient(app) as client:
            headers_a = _auth_header(settings, admin_a_id)
            headers_b = _auth_header(settings, admin_b_id)

            res = client.get(
                f"/api/v1/organizations/{org_a_id}/documents/{valid_id}/download",
                headers=headers_a,
            )
            assert res.status_code == 200
            assert res.content == b"hello safe download"
            assert res.headers["content-type"].startswith("application/octet-stream")
            assert res.headers["content-disposition"].startswith("attachment; ")
            assert "\r" not in res.headers["content-disposition"]
            assert res.headers["x-content-type-options"] == "nosniff"
            assert res.headers["x-download-options"] == "noopen"
            assert res.headers["cache-control"] == "no-store"

            # Cross-tenant blocked.
            assert (
                client.get(
                    f"/api/v1/organizations/{org_a_id}/documents/{valid_id}/download",
                    headers=headers_b,
                ).status_code
                == 403
            )
            # Missing backing file -> 404.
            assert (
                client.get(
                    f"/api/v1/organizations/{org_a_id}/documents/{missing_id}/download",
                    headers=headers_a,
                ).status_code
                == 404
            )
            # Symlink attack -> 403, never returns host_secret.txt.
            sym_res = client.get(
                f"/api/v1/organizations/{org_a_id}/documents/{sym_id}/download",
                headers=headers_a,
            )
            assert sym_res.status_code == 403
            assert b"TOP SECRET" not in sym_res.content
            # Cross-org storage key tampering -> 403.
            assert (
                client.get(
                    f"/api/v1/organizations/{org_a_id}/documents/{trav_id}/download",
                    headers=headers_a,
                ).status_code
                == 403
            )
            # Direct path traversal on storage abstraction -> 403.
            with pytest.raises(AppError) as trav_exc:
                storage.open_read_handle("../host_secret.txt", organization_id=org_a_id)
            assert trav_exc.value.status_code == 403
    finally:
        engine.dispose()


def test_hybrid_sufficiency_gate_exact_code_vs_weak_evidence():
    assert extract_query_code_tokens("What happened in 2026?") == []
    assert extract_query_code_tokens("Check ERR-4042 and inv_2026_09 and q304") == [
        "err-4042",
        "inv_2026_09",
        "q304",
    ]

    exact_hit = _fake_chunk(
        content="Code ERR-4042 means the token refresh timed out.",
        similarity=0.42,
        source="lexical",
        lexical_score=0.22,
    )
    # Exact code passes hybrid gate when >= lexical_min_similarity & >= lexical_min_score.
    passed = select_sufficient_chunks(
        "What does ERR-4042 mean?",
        [exact_hit],
        min_similarity=0.55,
        lexical_min_score=0.1,
        lexical_min_similarity=0.35,
    )
    assert len(passed) == 1

    # Below lexical_min_similarity floor -> rejected.
    too_low_sim = _fake_chunk(
        content="Code ERR-4042 means something.",
        similarity=0.28,
        source="both",
        lexical_score=0.5,
    )
    assert (
        select_sufficient_chunks(
            "What does ERR-4042 mean?",
            [too_low_sim],
            min_similarity=0.55,
            lexical_min_score=0.1,
            lexical_min_similarity=0.35,
        )
        == []
    )

    # Generic question / bare year cannot bypass dense threshold even with high lexical score.
    weak_generic = _fake_chunk(
        content="Annual planning update for 2026.",
        similarity=0.44,
        source="lexical",
        lexical_score=0.8,
    )
    assert (
        select_sufficient_chunks(
            "What happened in 2026?",
            [weak_generic],
            min_similarity=0.55,
            lexical_min_score=0.1,
            lexical_min_similarity=0.35,
        )
        == []
    )

    # Dense-only >= min_similarity always passes.
    strong_dense = _fake_chunk(
        content="Standard warranty is 24 months.",
        similarity=0.71,
        source="dense",
        lexical_score=None,
    )
    assert (
        len(
            select_sufficient_chunks(
                "What is the warranty?",
                [strong_dense],
                min_similarity=0.55,
            )
        )
        == 1
    )


def test_sse_stream_progressive_verification_invalid_citation_and_backward_compat(tmp_path: Path):
    settings, engine, sf, storage, app = _make_sqlite_app(tmp_path)
    try:
        with sf() as db:
            admin, org = _seed_user_org(db, email="sse@ex.com", role="admin", org_name="SSE Org")
            doc = _seed_doc_with_chunks(
                db,
                storage,
                org_id=org.id,
                user_id=admin.id,
                filename="warranty.txt",
                status="ready",
                chunks=[(0, "The warranty period is 24 months.", 1, "Terms", 1)],
            )
            db.commit()
            org_id, admin_id, doc_id = org.id, admin.id, doc.id
            chunk_id = db.execute(text("SELECT id FROM document_chunks")).scalar_one()

        sample_chunk = RagRetrievedChunk(
            citation_id="C1",
            chunk_id=uuid.UUID(str(chunk_id)),
            document_id=doc_id,
            original_filename="warranty.txt",
            chunk_index=0,
            content="The warranty period is 24 months.",
            page_number=1,
            section_title="Terms",
            cosine_distance=0.12,
            similarity_score=0.88,
            retrieval_source="both",
            dense_rank=1,
            lexical_rank=1,
            fused_rank=1,
            rrf_score=0.0328,
            lexical_score=0.45,
        )

        class _FakeOllama:
            def __init__(self, deltas: list[str], *, raise_mid: bool = False) -> None:
                self._deltas = deltas
                self._raise_mid = raise_mid
                self.chat_called = False

            def stream_chat_sync(self, *_a, **_kw) -> Iterator[str]:
                self.chat_called = True
                for idx, part in enumerate(self._deltas):
                    if self._raise_mid and idx == 1:
                        raise OllamaChatError("Ollama failed", code="ollama_chat_failed")
                    yield part

            def generate_chat_sync(self, *_a, **_kw) -> str:
                return "Warranty is 24 months [C1]."

        headers = _auth_header(settings, admin_id)

        # 1. Valid streaming answer: progressive deltas, verifying precedes final, verified=True.
        fake_valid = _FakeOllama(["Warranty is ", "24 months [C1]."])
        app.dependency_overrides[get_rag_ollama_service] = lambda: fake_valid
        with (
            patch(
                "app.services.rag.retrieve_relevant_chunks",
                return_value=("What is the warranty?", 1, [sample_chunk]),
            ),
            TestClient(app) as client,
        ):
            res = client.post(
                f"/api/v1/organizations/{org_id}/rag/ask/stream",
                json={"question": "What is the warranty?", "document_ids": [str(doc_id)]},
                headers=headers,
            )
            assert res.status_code == 200
            assert "text/event-stream" in res.headers["content-type"]
            assert res.headers["x-accel-buffering"] == "no"
            events = _parse_sse(res.text)
            names = [e[0] for e in events]
            assert names[0] == "meta"
            assert names.count("delta") == 2
            assert names.index("delta") < names.index("verifying") < names.index("final")
            assert names[-1] == "done"
            final_payload = dict(events)["final"]
            assert final_payload["verified"] is True
            assert final_payload["replaced"] is False
            assert len(final_payload["citations"]) == 1
            assert final_payload["citations"][0]["retrieval_source"] == "both"

            # Non-streaming /rag/ask remains backward compatible.
            non_stream = client.post(
                f"/api/v1/organizations/{org_id}/rag/ask",
                json={"question": "What is the warranty?"},
                headers=headers,
            )
            assert non_stream.status_code == 200
            assert non_stream.json()["verified"] is True
            assert len(non_stream.json()["citations"]) == 1

        # 2. Fake citation [C99] cannot be marked verified and is replaced cleanly.
        fake_bad_cite = _FakeOllama(["Warranty is ", "99 months [C99]."])
        app.dependency_overrides[get_rag_ollama_service] = lambda: fake_bad_cite
        with (
            patch(
                "app.services.rag.retrieve_relevant_chunks",
                return_value=("What is the warranty?", 1, [sample_chunk]),
            ),
            TestClient(app) as client,
        ):
            res = client.post(
                f"/api/v1/organizations/{org_id}/rag/ask/stream",
                json={"question": "What is the warranty?"},
                headers=headers,
            )
            events = _parse_sse(res.text)
            final_payload = dict(events)["final"]
            assert final_payload["verified"] is False
            assert final_payload["replaced"] is True
            assert final_payload["insufficient_evidence"] is True
            assert final_payload["citations"] == []
            assert final_payload["answer"] == UNVERIFIED_CITATIONS_MESSAGE

        # 3. Insufficient evidence short-circuits without calling Ollama chat.
        fake_unused = _FakeOllama(["Should never run"])
        app.dependency_overrides[get_rag_ollama_service] = lambda: fake_unused
        with (
            patch(
                "app.services.rag.retrieve_relevant_chunks",
                return_value=("Unrelated question", 0, []),
            ),
            TestClient(app) as client,
        ):
            res = client.post(
                f"/api/v1/organizations/{org_id}/rag/ask/stream",
                json={"question": "Unrelated question"},
                headers=headers,
            )
            events = _parse_sse(res.text)
            assert fake_unused.chat_called is False
            assert dict(events)["final"]["answer"] == INSUFFICIENT_EVIDENCE_MESSAGE
            assert dict(events)["final"]["verified"] is False

        # 4. Mid-stream error emits error + done(ok=False) and NEVER emits final.
        fake_err = _FakeOllama(["Partial ", "boom"], raise_mid=True)
        app.dependency_overrides[get_rag_ollama_service] = lambda: fake_err
        with (
            patch(
                "app.services.rag.retrieve_relevant_chunks",
                return_value=("What is the warranty?", 1, [sample_chunk]),
            ),
            TestClient(app) as client,
        ):
            res = client.post(
                f"/api/v1/organizations/{org_id}/rag/ask/stream",
                json={"question": "What is the warranty?"},
                headers=headers,
            )
            events = _parse_sse(res.text)
            names = [e[0] for e in events]
            assert "final" not in names
            assert "error" in names
            assert events[-1] == ("done", {"ok": False})

        # 5. Pre-stream validation returns standard JSON 422 (not SSE).
        with TestClient(app) as client:
            bad_scope = client.post(
                f"/api/v1/organizations/{org_id}/rag/ask/stream",
                json={"question": "What is the warranty?", "document_ids": []},
                headers=headers,
            )
            assert bad_scope.status_code == 422
            assert bad_scope.headers["content-type"].startswith("application/json")
    finally:
        app.dependency_overrides.clear()
        engine.dispose()


def test_ollama_stream_cancellation_releases_concurrency_slot():
    limiter = BoundedConcurrencyLimiter(max_concurrent=1, acquire_timeout_seconds=1.0)
    cancel_event = threading.Event()
    lines = [
        json.dumps({"message": {"content": "chunk1 "}, "done": False}),
        json.dumps({"message": {"content": "chunk2 "}, "done": False}),
        json.dumps({"message": {"content": "chunk3"}, "done": True}),
    ]

    class _SlowByteStream(httpx.SyncByteStream):
        def __iter__(self):
            for line in lines:
                yield (line + "\n").encode("utf-8")
                time.sleep(0.01)

    def _handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=_SlowByteStream())

    transport = httpx.MockTransport(_handler)
    service = OllamaService(
        base_url="http://ollama.local:11434",
        timeout_seconds=5.0,
        sync_transport=transport,
        chat_limiter=limiter,
    )
    got: list[str] = []
    for delta in service.stream_chat_sync(
        [{"role": "user", "content": "hi"}],
        model="qwen2.5:1.5b",
        cancel_event=cancel_event,
    ):
        got.append(delta)
        cancel_event.set()

    assert got == ["chunk1 "]
    assert limiter.stats()["in_flight"] == 0


@pytest.mark.skipif(not IS_POSTGRES, reason="Requires PostgreSQL with pgvector")
def test_postgres_hybrid_provenance_scoping_and_active_generation(tmp_path: Path):
    settings = Settings(
        environment="test",
        database_url=PG_URL,
        jwt_secret_key="m5b-pg-test-secret-not-for-production-0123456789abcd",
        document_storage_dir=str(tmp_path / "uploads"),
        rag_min_similarity=0.55,
        rag_hybrid_lexical_min_score=0.1,
        rag_hybrid_lexical_min_similarity=0.35,
    )
    engine = create_db_engine(settings)
    assert engine is not None
    with engine.begin() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    sf = create_session_factory(engine)
    assert sf is not None
    storage = LocalDocumentStorage(settings.document_storage_dir)

    with sf() as db:
        user_a, org_a = _seed_user_org(
            db, email=f"pg-a-{uuid.uuid4().hex[:6]}@ex.com", org_name="PG A"
        )
        user_b, org_b = _seed_user_org(
            db, email=f"pg-b-{uuid.uuid4().hex[:6]}@ex.com", org_name="PG B"
        )

        # Doc 1: matches both dense (axis 0) and exact lexical ERR-9091.
        doc_both = _seed_doc_with_chunks(
            db,
            storage,
            org_id=org_a.id,
            user_id=user_a.id,
            filename="both.txt",
            status="ready",
            active_generation=1,
            chunks=[
                (0, "Troubleshooting ERR-9091 timeout recovery procedure", 1, "Ops", 1),
                (0, "STAGING GEN 2 ERR-9091 SHOULD NOT APPEAR", 1, "Staging", 2),
            ],
            embedding_axis=0,
        )
        # Filler chunks on axis 0 (without ERR-9091) push doc_lex outside the top-20 dense
        # candidate window so the test exercises true lexical-only rescue.
        _seed_doc_with_chunks(
            db,
            storage,
            org_id=org_a.id,
            user_id=user_a.id,
            filename="filler.txt",
            status="ready",
            active_generation=1,
            chunks=[
                (i, f"General policy paragraph number {i} without code tokens.", 1, "General", 1)
                for i in range(22)
            ],
            embedding_axis=0,
        )
        # Doc 2: orthogonal embedding (axis 1), matches exact lexical ERR-9091 only.
        doc_lex = _seed_doc_with_chunks(
            db,
            storage,
            org_id=org_a.id,
            user_id=user_a.id,
            filename="lex.txt",
            status="ready",
            active_generation=1,
            chunks=[(0, "Legacy ERR-9091 footnote reference", 1, "Legacy", 1)],
            embedding_axis=1,
        )
        # Doc 3: foreign tenant with same code.
        doc_foreign = _seed_doc_with_chunks(
            db,
            storage,
            org_id=org_b.id,
            user_id=user_b.id,
            filename="foreign.txt",
            status="ready",
            active_generation=1,
            chunks=[(0, "ERR-9091 foreign tenant secret", 1, "Secret", 1)],
            embedding_axis=0,
        )
        # Doc 4: non-ready doc.
        doc_pending = _seed_doc_with_chunks(
            db,
            storage,
            org_id=org_a.id,
            user_id=user_a.id,
            filename="pending.txt",
            status="pending",
            active_generation=1,
            chunks=[(0, "ERR-9091 pending doc", 1, "Draft", 1)],
            embedding_axis=0,
        )
        db.commit()
        org_a_id, org_b_id = org_a.id, org_b.id
        doc_both_id, doc_lex_id, doc_foreign_id, doc_pending_id = (
            doc_both.id,
            doc_lex.id,
            doc_foreign.id,
            doc_pending.id,
        )

    class _EmbedStub:
        def embed_texts_sync(self, *_a, **_kw) -> list[list[float]]:
            return [_unit_vec(0)]

    try:
        with sf() as db:
            _q, _count, results = retrieve_relevant_chunks(
                db,
                organization_id=org_a_id,
                question="ERR-9091",
                settings=settings,
                ollama_service=_EmbedStub(),  # type: ignore[arg-type]
                top_k=5,
            )
            by_doc = {r.document_id: r for r in results}
            assert doc_foreign_id not in by_doc
            assert doc_pending_id not in by_doc
            assert all("STAGING GEN 2" not in r.content for r in results)
            assert by_doc[doc_both_id].retrieval_source == "both"
            assert by_doc[doc_both_id].dense_rank is not None
            assert by_doc[doc_both_id].lexical_rank is not None
            assert by_doc[doc_both_id].rrf_score is not None
            assert by_doc[doc_lex_id].retrieval_source == "lexical"
            assert by_doc[doc_lex_id].dense_rank is None
            assert by_doc[doc_lex_id].lexical_rank is not None

            # Scoped retrieval returns only requested document.
            _q2, _c2, scoped = retrieve_relevant_chunks(
                db,
                organization_id=org_a_id,
                question="ERR-9091",
                settings=settings,
                ollama_service=_EmbedStub(),  # type: ignore[arg-type]
                top_k=5,
                document_ids=[doc_lex_id],
            )
            assert [r.document_id for r in scoped] == [doc_lex_id]

            # Foreign and non-ready document_ids return uniform 404 document_not_found.
            for bad_id in (doc_foreign_id, doc_pending_id, uuid.uuid4()):
                with pytest.raises(AppError) as exc_info:
                    retrieve_relevant_chunks(
                        db,
                        organization_id=org_a_id,
                        question="ERR-9091",
                        settings=settings,
                        ollama_service=_EmbedStub(),  # type: ignore[arg-type]
                        document_ids=[bad_id],
                    )
                assert exc_info.value.status_code == 404
                assert exc_info.value.code == "document_not_found"
    finally:
        with sf() as db:
            db.execute(
                text("DELETE FROM organizations WHERE id IN (:a, :b)"),
                {"a": org_a_id, "b": org_b_id},
            )
            db.commit()
        Base.metadata.drop_all(bind=engine)
        engine.dispose()
