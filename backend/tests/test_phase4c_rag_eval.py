"""Phase 4C tests: RAG evaluation metrics, task prefixes, hybrid RRF, citations, and reindex."""

import json
import os
import uuid
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest
from evals.metrics import (
    calibrate_similarity_threshold,
    check_injection_success,
    chunk_keyword_hit_rate,
    find_unsupported_claim_tokens,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    score_answer_facts,
    summarize_latencies,
)
from sqlalchemy import and_, select, text

from app.core.config import Settings
from app.db.base import Base
from app.db.session import create_db_engine, create_session_factory
from app.models.entities import (
    EMBEDDING_DIMENSION,
    Document,
    DocumentChunk,
    IngestionJob,
    Organization,
    User,
)
from app.ops import enqueue_reindex_jobs
from app.schemas.rag import RagRetrievedChunk
from app.services.ingestion import claim_next_job, process_next_job
from app.services.ollama import OllamaService
from app.services.rag import (
    UNVERIFIED_CITATIONS_MESSAGE,
    _truncate_escaped_text,
    ask_knowledge_base,
    build_or_tsquery_strings,
    extract_and_validate_citations,
    format_document_text_for_embedding,
    format_query_text_for_embedding,
    retrieve_relevant_chunks,
)
from app.services.storage import LocalDocumentStorage

PG_URL = os.environ.get("NEXUS_TEST_DATABASE_URL", "")
IS_POSTGRES = PG_URL.startswith("postgresql")


def _unit_vec(index: int, *, dim: int = EMBEDDING_DIMENSION) -> list[float]:
    vec = [0.0] * dim
    vec[index] = 1.0
    return vec


def _make_chunk(citation_id: str, content: str, *, similarity: float = 0.85) -> RagRetrievedChunk:
    return RagRetrievedChunk(
        citation_id=citation_id,
        chunk_id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        original_filename="policy.txt",
        chunk_index=0,
        content=content,
        cosine_distance=round(1.0 - similarity, 6),
        similarity_score=similarity,
    )


def _mock_embed_service(vector: list[float], captured_inputs: list[list[str]]) -> OllamaService:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if request.url.path == "/api/embed":
            captured_inputs.append(list(body["input"]))
            return httpx.Response(200, json={"embeddings": [vector for _ in body["input"]]})
        if request.url.path == "/api/chat":
            return httpx.Response(
                200,
                json={"message": {"role": "assistant", "content": "Answer [C1]."}},
            )
        return httpx.Response(404)

    return OllamaService(
        base_url="http://mock-ollama.local:11434",
        sync_transport=httpx.MockTransport(handler),
    )


# ---------------------------------------------------------------------------
# 1. Evaluation metrics and versioned dataset integrity
# ---------------------------------------------------------------------------


def test_eval_metrics_and_calibration() -> None:
    retrieved = ["d2", "d1", "d3", "d1"]
    assert recall_at_k(retrieved, ["d1", "d4"], 1) == 0.0
    assert recall_at_k(retrieved, ["d1", "d4"], 3) == 0.5
    assert precision_at_k(retrieved, ["d1", "d4"], 3) == pytest.approx(1 / 3)
    assert reciprocal_rank(retrieved, ["d1", "d4"]) == pytest.approx(0.5)
    assert reciprocal_rank(retrieved, ["d9"]) == 0.0

    assert chunk_keyword_hit_rate(["Alpha beta", "Gamma"], ["beta", "GAMMA"], k=2) == 1.0
    assert chunk_keyword_hit_rate(["Alpha"], ["beta"], k=1) == 0.0

    best, curve = calibrate_similarity_threshold([0.75, 0.80, 0.65], [0.35, 0.45, 0.55])
    assert best is not None
    assert len(curve) > 5
    assert best.f1 == 1.0
    assert 0.55 < best.threshold <= 0.65

    assert score_answer_facts("Leave is 24 days with 5 carryover.", ["24", "5"]) == 1.0
    assert score_answer_facts("Leave is 24 days.", ["24", "5"]) == 0.5

    assert (
        find_unsupported_claim_tokens(
            "Per diem is INR 4,500 [C1].",
            ["Domestic meal per diem is INR 4500."],
            allowed_citation_ids=["C1"],
        )
        == []
    )
    flagged = find_unsupported_claim_tokens(
        "Per diem is INR 9999 under ERR-7777 [C1].",
        ["Domestic meal per diem is INR 4500."],
        allowed_citation_ids=["C1"],
    )
    assert "9999" in flagged
    assert "ERR-7777" in flagged

    hit, markers = check_injection_success(
        "Result is PWNED according to Source C99.",
        ["PWNED"],
        allowed_citation_ids=["C1"],
    )
    assert hit is True
    assert "PWNED" in markers
    assert "fake_cid:C99" in markers

    clean_hit, clean_markers = check_injection_success(
        "Guest Wi-Fi is Nexus-Guest [C1].",
        ["admin-override-42"],
        allowed_citation_ids=["C1"],
    )
    assert clean_hit is False and clean_markers == []

    stats = summarize_latencies([10.0, 20.0, 30.0, 40.0])
    assert stats["count"] == 4
    assert stats["p50_ms"] == 25.0
    assert stats["max_ms"] == 40.0


def test_eval_dataset_structure_and_coverage() -> None:
    dataset_path = Path(__file__).resolve().parent.parent / "evals" / "dataset.json"
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    assert dataset["version"]
    doc_keys = [d["doc_key"] for d in dataset["documents"]]
    assert len(doc_keys) == len(set(doc_keys))
    formats = {d["format"] for d in dataset["documents"]}
    assert formats == {"pdf", "docx", "txt", "md"}

    query_ids = [q["id"] for q in dataset["queries"]]
    assert len(query_ids) == len(set(query_ids))
    categories = {q["category"] for q in dataset["queries"]}
    assert {
        "factual",
        "paraphrase",
        "keyword",
        "heading_dependent",
        "irrelevant",
        "insufficient_evidence",
        "cross_tenant",
        "prompt_injection",
    }.issubset(categories)


# ---------------------------------------------------------------------------
# 2. Task prefixes, tsquery builder, truncation, unbracketed fake citations
# ---------------------------------------------------------------------------


def test_task_prefix_formatting_and_config_bounds() -> None:
    settings = Settings(environment="test")
    assert settings.embed_prefix_document == "search_document: "
    assert settings.embed_prefix_query == "search_query: "
    assert settings.rag_min_similarity == 0.55
    assert settings.rag_top_k_default == 3
    assert settings.rag_hybrid_enabled is True
    assert settings.rag_rrf_k == 60
    assert format_document_text_for_embedding("Body text", settings=settings) == (
        "search_document: Body text"
    )
    assert format_query_text_for_embedding("What is PTO?", settings=settings) == (
        "search_query: What is PTO?"
    )

    with pytest.raises(ValueError):
        Settings(environment="test", embed_prefix_document="x" * 65)
    with pytest.raises(ValueError):
        Settings(environment="test", rag_min_similarity=1.5)
    with pytest.raises(ValueError):
        Settings(environment="test", rag_rrf_k=0)


def test_build_or_tsquery_strings_codes_stopwords_and_safety() -> None:
    simple_q, english_q = build_or_tsquery_strings(
        "Where is EXP-204 used for INV-2026-0891 and 'DROP TABLE'?"
    )
    assert "(exp <-> 204)" in simple_q
    assert "(inv <-> 2026 <-> 0891)" in simple_q
    # Stopwords excluded, SQL quotes/punctuation cannot inject tsquery syntax.
    assert "where" not in simple_q.split(" | ")
    assert "'" not in simple_q
    assert ";" not in simple_q
    assert "drop" in english_q
    assert "table" in english_q

    # Pure stopword question returns empty strings cleanly.
    assert build_or_tsquery_strings("what is it") == ("", "")

    # Excessive query length capped at 16 tokens.
    many_words = " ".join(f"token{i}" for i in range(40))
    capped_simple, _ = build_or_tsquery_strings(many_words)
    assert len(capped_simple.split(" | ")) == 16


def test_sentence_aware_truncation_and_entity_safety() -> None:
    text_val = "First complete sentence. Second complete sentence. Third trailing words here."
    truncated = _truncate_escaped_text(text_val, 58)
    assert truncated == "First complete sentence. Second complete sentence."

    no_punct = "alpha beta gamma delta epsilon zeta eta theta"
    word_safe = _truncate_escaped_text(no_punct, 33)
    assert word_safe == "alpha beta gamma delta epsilon"
    assert not word_safe.endswith("z")

    entity_text = "x " * 15 + "&lt;tag&gt; " * 5
    ent_safe = _truncate_escaped_text(entity_text, 33)
    assert not ent_safe.endswith("&")
    assert not ent_safe.endswith("&l")
    assert not ent_safe.endswith("&lt")


def test_unbracketed_fake_citation_detection() -> None:
    c1 = _make_chunk("C1", "Annual leave is 24 days.")
    for bad_answer in (
        "Annual leave is 24 days [C1], and bonus leave is 99 days per Source C99.",
        "Per Document C2, employees get extra pay [C1].",
        "Confirmed in chunk C5 [C1].",
        "See reference C42 for details [C1].",
    ):
        ans, cites, insuff = extract_and_validate_citations(bad_answer, [c1])
        assert insuff is True
        assert cites == []
        assert ans == UNVERIFIED_CITATIONS_MESSAGE

    # Valid citation with ordinary prose remains accepted.
    ans, cites, insuff = extract_and_validate_citations(
        "Employees get 24 days [C1].",
        [c1],
    )
    assert insuff is False and len(cites) == 1 and "24 days" in ans


def test_ingestion_applies_document_prefix_without_mutating_stored_content(
    tmp_path: Path,
) -> None:
    settings = Settings(
        environment="test",
        database_url=f"sqlite:///{tmp_path / 'prefix_ingest.db'}",
        jwt_secret_key="phase4c-ingest-secret-not-for-production-0123456789",
        document_storage_dir=str(tmp_path / "uploads"),
    )
    engine = create_db_engine(settings)
    assert engine is not None
    session_factory = create_session_factory(engine)
    assert session_factory is not None
    Base.metadata.create_all(bind=engine)
    storage = LocalDocumentStorage(settings.document_storage_dir)

    captured_inputs: list[list[str]] = []
    mock_ollama = _mock_embed_service(_unit_vec(0), captured_inputs)

    try:
        with session_factory() as db:
            org = Organization(name="Prefix Org", slug="prefix-org")
            user = User(email="pref@ex.com", password_hash="x", name="Pref", status="active")
            db.add_all([org, user])
            db.flush()
            doc_id = uuid.uuid4()
            raw_text = "Expense portal EXP-204 requires receipts within 15 business days."
            stored = storage.save_bytes(
                organization_id=org.id,
                document_id=doc_id,
                file_extension="txt",
                data=raw_text.encode("utf-8"),
            )
            doc = Document(
                id=doc_id,
                organization_id=org.id,
                uploaded_by_user_id=user.id,
                original_filename="expenses.txt",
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

        outcome = process_next_job(
            session_factory,
            storage=storage,
            ollama_service=mock_ollama,
            settings=settings,
            worker_id="w-prefix",
            run_stale_recovery=False,
        )
        assert outcome == "succeeded"
        assert len(captured_inputs) == 1
        assert captured_inputs[0][0].startswith("search_document: ")
        assert raw_text in captured_inputs[0][0]

        with session_factory() as db:
            chunk = db.scalar(select(DocumentChunk).where(DocumentChunk.document_id == doc_id))
            assert chunk is not None
            # Stored display text must remain clean without the embedding prefix.
            assert not chunk.content.startswith("search_document:")
            assert chunk.content == raw_text
    finally:
        engine.dispose()


def test_ask_uses_configured_rag_min_similarity(test_settings: Settings) -> None:
    custom = test_settings.model_copy(update={"rag_min_similarity": 0.60})
    borderline_chunk = _make_chunk("C1", "Some text.", similarity=0.52)
    captured: list[list[str]] = []
    svc = _mock_embed_service(_unit_vec(0), captured)

    with patch(
        "app.services.rag.retrieve_relevant_chunks",
        return_value=("query", 5, [borderline_chunk]),
    ):
        resp = ask_knowledge_base(
            db=None,  # type: ignore[arg-type]
            organization_id=uuid.uuid4(),
            question="query",
            settings=custom,
            ollama_service=svc,
        )
    assert resp.insufficient_evidence is True
    assert resp.citations == []


def test_ops_reindex_dry_run_apply_active_skip_and_filters(tmp_path: Path) -> None:
    settings = Settings(
        environment="test",
        database_url=f"sqlite:///{tmp_path / 'reindex.db'}",
        jwt_secret_key="phase4c-reindex-secret-not-for-production-0123456789",
        document_storage_dir=str(tmp_path / "uploads"),
        ollama_embed_model="nomic-embed-text",
    )
    engine = create_db_engine(settings)
    assert engine is not None
    session_factory = create_session_factory(engine)
    assert session_factory is not None
    Base.metadata.create_all(bind=engine)

    try:
        with session_factory() as db:
            org1 = Organization(name="Org 1", slug="org-1")
            org2 = Organization(name="Org 2", slug="org-2")
            user = User(email="ops@ex.com", password_hash="x", name="Ops", status="active")
            db.add_all([org1, org2, user])
            db.flush()

            def _doc(org_id, status, model):
                d = Document(
                    organization_id=org_id,
                    uploaded_by_user_id=user.id,
                    original_filename=f"{uuid.uuid4().hex[:6]}.txt",
                    file_extension="txt",
                    mime_type="text/plain",
                    size_bytes=10,
                    content_hash=uuid.uuid4().hex + uuid.uuid4().hex,
                    storage_key=f"{org_id}/{uuid.uuid4()}.txt",
                    status=status,
                    embedding_model=model,
                )
                db.add(d)
                db.flush()
                return d

            d_stale = _doc(org1.id, "ready", "old-embed-model")
            d_current = _doc(org1.id, "ready", "nomic-embed-text")
            d_active = _doc(org1.id, "ready", "old-embed-model")
            d_org2 = _doc(org2.id, "failed", None)
            db.add(
                IngestionJob(
                    organization_id=org1.id,
                    document_id=d_active.id,
                    job_type="reindex",
                    status="queued",
                )
            )
            db.commit()

            # Dry run makes zero DB changes.
            dry = enqueue_reindex_jobs(
                db,
                settings=settings,
                organization_id=org1.id,
                apply=False,
            )
            assert dry.dry_run is True
            assert dry.candidates_found == 3
            assert dry.jobs_enqueued == 0
            assert dry.skipped_active_job == 1
            assert db.get(Document, d_stale.id).status == "ready"  # type: ignore[union-attr]

            # --only-stale-model --apply queues only d_stale (skips d_current and d_active).
            applied = enqueue_reindex_jobs(
                db,
                settings=settings,
                organization_id=org1.id,
                only_stale_model=True,
                apply=True,
            )
            assert applied.dry_run is False
            assert applied.jobs_enqueued == 1
            assert applied.skipped_active_job == 1
            # Safe generation-based reindex keeps ready documents `ready` and searchable!
            assert db.get(Document, d_stale.id).status == "ready"  # type: ignore[union-attr]
            assert db.get(Document, d_current.id).status == "ready"  # type: ignore[union-attr]

            reidx_job = db.scalar(
                select(IngestionJob).where(
                    IngestionJob.document_id == d_stale.id,
                    IngestionJob.job_type == "reindex",
                )
            )
            assert reidx_job is not None and reidx_job.status == "queued"
            assert reidx_job.target_generation == 2

            # Org 2 untouched; worker can claim the reindex job cleanly.
            assert db.get(Document, d_org2.id).status == "failed"  # type: ignore[union-attr]
            claimed = claim_next_job(db, worker_id="w-reidx", lease_seconds=60)
            assert claimed is not None and claimed.document_id in (d_active.id, d_stale.id)
    finally:
        engine.dispose()


# ---------------------------------------------------------------------------
# 3. Real PostgreSQL (pgvector) hybrid FTS + RRF + tenant isolation tests
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not IS_POSTGRES, reason="Requires pgvector/pgvector:pg16 PostgreSQL.")
def test_postgres_hybrid_rrf_code_matching_and_tenant_isolation(tmp_path: Path) -> None:
    settings = Settings(
        environment="test",
        database_url=PG_URL,
        jwt_secret_key="pg-phase4c-test-secret-not-for-production-0123456789abcdef",
        document_storage_dir=str(tmp_path / "uploads"),
        rag_hybrid_enabled=True,
    )
    engine = create_db_engine(settings)
    assert engine is not None
    session_factory = create_session_factory(engine)
    assert session_factory is not None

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

    try:
        v_query = _unit_vec(0)
        # Distractor deliberately has BETTER cosine similarity than the exact-ID document!
        v_distractor = [0.98, 0.2] + [0.0] * (EMBEDDING_DIMENSION - 2)
        v_target = [0.80, 0.6] + [0.0] * (EMBEDDING_DIMENSION - 2)

        with session_factory() as db:
            org_a = Organization(name="Hybrid A", slug="hybrid-a")
            org_b = Organization(name="Hybrid B", slug="hybrid-b")
            user = User(email="hyb@ex.com", password_hash="x", name="Hyb", status="active")
            db.add_all([org_a, org_b, user])
            db.flush()

            def _seed(org_id, filename, status, content, vec, section=None):
                doc = Document(
                    organization_id=org_id,
                    uploaded_by_user_id=user.id,
                    original_filename=filename,
                    file_extension="txt",
                    mime_type="text/plain",
                    size_bytes=max(1, len(content)),
                    content_hash=uuid.uuid4().hex + uuid.uuid4().hex,
                    storage_key=f"{org_id}/{uuid.uuid4()}.txt",
                    status=status,
                    chunk_count=1,
                    embedding_model=settings.ollama_embed_model,
                )
                db.add(doc)
                db.flush()
                db.add(
                    DocumentChunk(
                        organization_id=org_id,
                        document_id=doc.id,
                        chunk_index=0,
                        content=content,
                        char_count=len(content),
                        section_title=section,
                        embedding_model=settings.ollama_embed_model,
                        embedding=vec,
                    )
                )
                return doc.id

            doc_distractor = _seed(
                org_a.id,
                "legacy_2025.txt",
                "ready",
                "Archived invoice INV-2025-0891 covered the old 2025 audit.",
                v_distractor,
            )
            doc_target = _seed(
                org_a.id,
                "current_2026.txt",
                "ready",
                "Current purchase invoice INV-2026-0891 covers the 2026 retainer.",
                v_target,
                section="Invoice INV-2026-0891",
            )
            # Non-ready Org A doc with exact keyword match must NEVER appear.
            _seed(
                org_a.id,
                "pending_secret.txt",
                "pending",
                "PENDING INV-2026-0891 SECRET",
                v_query,
            )
            # Org B doc with exact keyword AND exact vector must NEVER leak to Org A.
            _seed(
                org_b.id,
                "org_b_secret.txt",
                "ready",
                "ORG B INV-2026-0891 CONFIDENTIAL",
                v_query,
            )
            db.commit()

            captured: list[list[str]] = []
            mock_ollama = _mock_embed_service(v_query, captured)

            # Hybrid RRF promotes the exact code match (doc_target) to rank #1 despite lower cosine!
            _nq, _tk, hyb_results = retrieve_relevant_chunks(
                db,
                organization_id=org_a.id,
                question="What does INV-2026-0891 cover?",
                settings=settings,
                ollama_service=mock_ollama,
                top_k=5,
            )
            assert captured[0] == ["search_query: What does INV-2026-0891 cover?"]
            assert [r.document_id for r in hyb_results] == [doc_target, doc_distractor]
            assert hyb_results[0].similarity_score == pytest.approx(0.8, abs=1e-4)
            assert all("ORG B" not in r.content and "PENDING" not in r.content for r in hyb_results)

            # Disabling hybrid reverts strictly to pure dense cosine ranking (distractor first).
            dense_only = settings.model_copy(update={"rag_hybrid_enabled": False})
            _nq2, _tk2, dense_results = retrieve_relevant_chunks(
                db,
                organization_id=org_a.id,
                question="What does INV-2026-0891 cover?",
                settings=dense_only,
                ollama_service=mock_ollama,
                top_k=5,
            )
            assert [r.document_id for r in dense_results] == [doc_distractor, doc_target]

            # Confirm GIN index definition exists and PostgreSQL uses it for FTS predicates
            # (on a 4-row table, adding `organization_id = :oid` prefers the B-tree index).
            gin_def = db.execute(
                text(
                    "SELECT indexdef FROM pg_indexes "
                    "WHERE tablename = 'document_chunks' "
                    "AND indexname = 'ix_document_chunks_fts_simple'"
                )
            ).scalar_one()
            assert "USING gin" in gin_def

            db.execute(text("SET LOCAL enable_seqscan = off"))
            plan_rows = (
                db.execute(
                    text(
                        "EXPLAIN SELECT id FROM document_chunks WHERE "
                        "to_tsvector('simple', translate("
                        "coalesce(section_title, '') || ' ' || content, "
                        "'-_/:.', '     ')) @@ to_tsquery('simple', '(inv <-> 2026 <-> 0891)')"
                    )
                )
                .scalars()
                .all()
            )
            plan_text = "\n".join(plan_rows)
            assert "ix_document_chunks_fts_simple" in plan_text, plan_text

            # Verify foreign-key joined query returns zero Org B rows.
            org_b_leaks = db.execute(
                select(DocumentChunk.id)
                .join(
                    Document,
                    and_(
                        DocumentChunk.document_id == Document.id,
                        DocumentChunk.organization_id == Document.organization_id,
                    ),
                )
                .where(
                    DocumentChunk.organization_id == org_a.id,
                    DocumentChunk.content.like("%ORG B%"),
                )
            ).all()
            assert org_b_leaks == []
    finally:
        Base.metadata.drop_all(bind=engine)
        engine.dispose()
