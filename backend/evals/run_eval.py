"""Offline repeatable RAG evaluation harness for Nexus AI (PostgreSQL + local Ollama).

Usage (from `backend/`):
  uv run python -m evals.run_eval \
    --database-url postgresql+psycopg://... \
    --mode baseline \
    --chat-model qwen2.5:1.5b

Ablation modes:
  baseline        : raw chunk text, no embedding task prefix, pure pgvector cosine distance.
  prefix          : nomic task prefixes (`search_document: ` / `search_query: `), cosine only.
  prefix_enriched : task prefixes + filename/section heading in embedded text, cosine only.
  prefix_hybrid   : task prefixes (clean chunk text) + PG tsvector OR-FTS + RRF fusion.
  hybrid          : task prefixes + enriched embedding + PG tsvector OR-FTS + RRF fusion.
  app             : uses the actual production `app.services.rag` + `app.services.ingestion`.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import sys
import tempfile
import time
import uuid
from collections import defaultdict
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import docx
from sqlalchemy import and_, func, literal, or_, select, text
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.db.base import Base
from app.db.session import create_db_engine, create_session_factory
from app.models.entities import Document, DocumentChunk, Organization, User
from app.schemas.rag import RagRetrievedChunk
from app.services.chunking import chunk_extracted_document
from app.services.extraction import extract_document_text
from app.services.ollama import OllamaService
from app.services.rag import (
    DEFAULT_MIN_SIMILARITY,
    INSUFFICIENT_EVIDENCE_MESSAGE,
    ask_knowledge_base,
    build_grounded_messages,
    extract_and_validate_citations,
)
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

DEFAULT_DATASET = Path(__file__).with_name("dataset.json")
NOMIC_DOC_PREFIX = "search_document: "
NOMIC_QUERY_PREFIX = "search_query: "


def _pdf_escape(text_value: str) -> str:
    return text_value.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _build_pdf(pages: list[str]) -> bytes:
    """Build a minimal valid PDF 1.4 wrapping long lines across Y coordinates."""
    objects: list[bytes] = []

    def add_obj(body: bytes) -> int:
        objects.append(body)
        return len(objects)

    catalog_id = add_obj(b"")
    pages_id = add_obj(b"")
    font_id = add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    page_ids: list[int] = []

    for page_text in pages:
        # Wrap to ~85 chars so PDF readers extract clean readable text.
        words = page_text.split()
        lines: list[str] = []
        current = ""
        for word in words:
            cand = f"{current} {word}".strip()
            if len(cand) > 85 and current:
                lines.append(current)
                current = word
            else:
                current = cand
        if current:
            lines.append(current)

        stream_parts = ["BT /F1 11 Tf 54 740 Td 14 TL"]
        for idx, line in enumerate(lines):
            escaped = _pdf_escape(line)
            if idx == 0:
                stream_parts.append(f"({escaped}) Tj")
            else:
                stream_parts.append(f"T* ({escaped}) Tj")
        stream_parts.append("ET")
        content = "\n".join(stream_parts).encode("latin-1", errors="replace")
        stream_obj = (
            f"<< /Length {len(content)} >>\nstream\n".encode("ascii") + content + b"\nendstream"
        )
        content_id = add_obj(stream_obj)
        page_id = add_obj(
            f"<< /Type /Page /Parent {pages_id} 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 {font_id} 0 R >> >> "
            f"/Contents {content_id} 0 R >>".encode("ascii")
        )
        page_ids.append(page_id)

    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects[catalog_id - 1] = f"<< /Type /Catalog /Pages {pages_id} 0 R >>".encode("ascii")
    objects[pages_id - 1] = f"<< /Type /Pages /Kids [ {kids} ] /Count {len(page_ids)} >>".encode(
        "ascii"
    )

    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for idx, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out.extend(f"{idx} 0 obj\n".encode("ascii"))
        out.extend(body)
        out.extend(b"\nendobj\n")

    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    out.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    out.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root {catalog_id} 0 R >>\n"
        f"startxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    return bytes(out)


def _build_docx(sections: list[dict[str, Any]]) -> bytes:
    document = docx.Document()
    for sec in sections:
        heading = sec.get("heading")
        if heading:
            document.add_heading(heading, level=1)
        for para in sec.get("paragraphs", []):
            document.add_paragraph(para)
    buf = io.BytesIO()
    document.save(buf)
    return buf.getvalue()


def _materialize_doc(spec: dict[str, Any], root: Path) -> Path:
    fmt = spec["format"]
    path = root / spec["filename"]
    if fmt == "pdf":
        path.write_bytes(_build_pdf(spec["pages"]))
    elif fmt == "docx":
        path.write_bytes(_build_docx(spec["sections"]))
    elif fmt in ("txt", "md"):
        path.write_text(spec["content"], encoding="utf-8")
    else:
        raise ValueError(f"Unsupported format in dataset: {fmt}")
    return path


_LEX_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "before",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "how",
        "i",
        "if",
        "in",
        "is",
        "it",
        "many",
        "must",
        "my",
        "need",
        "of",
        "on",
        "or",
        "should",
        "that",
        "the",
        "there",
        "to",
        "used",
        "was",
        "we",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
    }
)
_LEX_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*")


def _build_or_tsquery_string(question: str) -> tuple[str, str]:
    """Build safe parameterized PostgreSQL OR `to_tsquery` strings `(simple_q, english_q)`."""
    tokens: list[str] = []
    seen: set[str] = set()
    for match in _LEX_TOKEN_RE.finditer(question):
        tok = match.group(0).lower()
        if len(tok) < 2 or tok in _LEX_STOPWORDS or tok in seen:
            continue
        seen.add(tok)
        tokens.append(tok)
        if len(tokens) >= 16:
            break
    if not tokens:
        return "", ""
    # Identifiers containing digits/hyphens are quoted safely via single-quote escaping
    # (actually hyphens split in PG tsquery unless kept as phrase/quoted lexeme).
    simple_terms = [f"'{t}'" for t in tokens if "-" not in t and any(c.isdigit() for c in t)]
    for t in tokens:
        if "-" in t:
            # Match hyphenated IDs as ordered adjacent lexemes or raw token via phraseto style.
            parts = [p for p in t.split("-") if p]
            if len(parts) >= 2:
                simple_terms.append("(" + " <-> ".join(parts) + ")")
            elif parts:
                simple_terms.append(parts[0])
        elif not any(c.isdigit() for c in t):
            simple_terms.append(t)
    english_terms = [t for t in tokens if "-" not in t and not any(c.isdigit() for c in t)]
    return " | ".join(simple_terms), " | ".join(english_terms)


def _format_chunk_for_embed(
    mode: str,
    *,
    filename: str,
    section_title: str | None,
    content: str,
) -> str:
    if mode == "baseline":
        return content
    if mode in ("prefix", "prefix_hybrid"):
        return f"{NOMIC_DOC_PREFIX}{content}"
    if mode in ("prefix_enriched", "hybrid", "app"):
        header_parts = [f"Document: {filename}"]
        if section_title:
            header_parts.append(f"Section: {section_title}")
        return f"{NOMIC_DOC_PREFIX}{' | '.join(header_parts)}\n{content}"
    raise ValueError(f"Unknown eval mode: {mode}")


def _format_query_for_embed(mode: str, question: str) -> str:
    if mode == "baseline":
        return question
    return f"{NOMIC_QUERY_PREFIX}{question}"


def _retrieve_for_mode(
    db: Session,
    *,
    mode: str,
    organization_id: uuid.UUID,
    question: str,
    settings: Settings,
    ollama: OllamaService,
    top_k: int,
    rrf_k: int = 60,
    min_dense_candidates: int = 20,
) -> tuple[list[RagRetrievedChunk], float]:
    """Run retrieval under the requested ablation mode and return `(chunks, latency_ms)`."""
    started = time.perf_counter()
    embed_input = _format_query_for_embed(mode, question)
    query_vec = ollama.embed_texts_sync(
        [embed_input],
        model=settings.ollama_embed_model,
        expected_dimension=settings.ollama_embed_dimension,
        batch_size=1,
        timeout_seconds=settings.ollama_rag_timeout_seconds,
    )[0]

    distance_expr = DocumentChunk.embedding.cosine_distance(query_vec).label("cosine_distance")
    base_where = (
        DocumentChunk.organization_id == organization_id,
        Document.organization_id == organization_id,
        Document.status == "ready",
        DocumentChunk.generation == Document.active_generation,
        DocumentChunk.embedding_model == settings.ollama_embed_model,
    )
    is_hybrid = mode in ("hybrid", "prefix_hybrid")
    candidate_limit = max(top_k, min_dense_candidates) if is_hybrid else top_k

    dense_stmt = (
        select(
            DocumentChunk.id,
            DocumentChunk.document_id,
            Document.original_filename,
            DocumentChunk.chunk_index,
            DocumentChunk.content,
            DocumentChunk.page_number,
            DocumentChunk.section_title,
            distance_expr,
        )
        .join(
            Document,
            and_(
                DocumentChunk.document_id == Document.id,
                DocumentChunk.organization_id == Document.organization_id,
            ),
        )
        .where(*base_where)
        .order_by(distance_expr.asc(), DocumentChunk.id.asc())
        .limit(candidate_limit)
    )
    dense_rows = db.execute(dense_stmt).all()

    if not is_hybrid:
        db.rollback()
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return (
            [
                RagRetrievedChunk(
                    citation_id=f"C{idx}",
                    chunk_id=row.id,
                    document_id=row.document_id,
                    original_filename=row.original_filename,
                    chunk_index=row.chunk_index,
                    content=row.content,
                    page_number=row.page_number,
                    section_title=row.section_title,
                    cosine_distance=round(max(0.0, min(2.0, float(row.cosine_distance))), 6),
                    similarity_score=round(
                        max(-1.0, min(1.0, 1.0 - float(row.cosine_distance))), 6
                    ),
                )
                for idx, row in enumerate(dense_rows, start=1)
            ],
            elapsed_ms,
        )

    # Hybrid RRF: combine dense cosine ranking + PostgreSQL OR-based lexical FTS.
    simple_q_str, english_q_str = _build_or_tsquery_string(question)
    lex_rows: list[Any] = []
    if simple_q_str or english_q_str:
        # Aligned strictly with production migration 0006 (`section_title + content`; no filename).
        doc_text_expr = (
            func.coalesce(DocumentChunk.section_title, "") + literal(" ") + DocumentChunk.content
        )
        translated_expr = func.translate(doc_text_expr, "-_/:.", "     ")
        tsvec_simple = func.to_tsvector("simple", translated_expr)
        tsvec_english = func.to_tsvector("english", doc_text_expr)
        match_clauses = []
        rank_terms = []
        if simple_q_str:
            tsq_simple = func.to_tsquery("simple", simple_q_str)
            match_clauses.append(tsvec_simple.op("@@")(tsq_simple))
            rank_terms.append(func.ts_rank_cd(tsvec_simple, tsq_simple) * literal(1.5))
        if english_q_str:
            tsq_english = func.to_tsquery("english", english_q_str)
            match_clauses.append(tsvec_english.op("@@")(tsq_english))
            rank_terms.append(func.ts_rank_cd(tsvec_english, tsq_english))
        lex_score = rank_terms[0]
        for extra_term in rank_terms[1:]:
            lex_score = lex_score + extra_term
        lex_score = lex_score.label("lex_score")

        lex_stmt = (
            select(
                DocumentChunk.id,
                DocumentChunk.document_id,
                Document.original_filename,
                DocumentChunk.chunk_index,
                DocumentChunk.content,
                DocumentChunk.page_number,
                DocumentChunk.section_title,
                distance_expr,
                lex_score,
            )
            .join(
                Document,
                and_(
                    DocumentChunk.document_id == Document.id,
                    DocumentChunk.organization_id == Document.organization_id,
                ),
            )
            .where(*base_where, or_(*match_clauses))
            .order_by(lex_score.desc(), distance_expr.asc(), DocumentChunk.id.asc())
            .limit(candidate_limit)
        )
        lex_rows = list(db.execute(lex_stmt).all())
    db.rollback()
    elapsed_ms = (time.perf_counter() - started) * 1000.0

    scores: dict[uuid.UUID, float] = {}
    row_by_id: dict[uuid.UUID, Any] = {}
    for rank, row in enumerate(dense_rows, start=1):
        scores[row.id] = scores.get(row.id, 0.0) + 1.0 / (rrf_k + rank)
        row_by_id[row.id] = row
    for rank, row in enumerate(lex_rows, start=1):
        scores[row.id] = scores.get(row.id, 0.0) + 1.0 / (rrf_k + rank)
        row_by_id[row.id] = row

    ordered_ids = sorted(scores.keys(), key=lambda cid: (-scores[cid], str(cid)))[:top_k]
    return (
        [
            RagRetrievedChunk(
                citation_id=f"C{idx}",
                chunk_id=row_by_id[cid].id,
                document_id=row_by_id[cid].document_id,
                original_filename=row_by_id[cid].original_filename,
                chunk_index=row_by_id[cid].chunk_index,
                content=row_by_id[cid].content,
                page_number=row_by_id[cid].page_number,
                section_title=row_by_id[cid].section_title,
                cosine_distance=round(max(0.0, min(2.0, float(row_by_id[cid].cosine_distance))), 6),
                similarity_score=round(
                    max(-1.0, min(1.0, 1.0 - float(row_by_id[cid].cosine_distance))), 6
                ),
            )
            for idx, cid in enumerate(ordered_ids, start=1)
        ],
        elapsed_ms,
    )


def _format_markdown_summary(report: dict[str, Any]) -> str:
    r = report["retrieval"]
    lines = [
        f"## RAG Eval Summary — mode=`{report['mode']}` chat_model=`{report['chat_model']}`",
        f"- Dataset v{report['dataset_version']} | Runtime: {report['total_runtime_s']}s "
        f"| Min similarity: {report['min_similarity']}",
        f"- **Retrieval (n={r['answerable_queries']})**: "
        f"R@1={r['recall_at_1']:.3f}, R@3={r['recall_at_3']:.3f}, R@5={r['recall_at_5']:.3f}, "
        f"P@3={r['precision_at_3']:.3f}, P@5={r['precision_at_5']:.3f}, MRR={r['mrr']:.3f}, "
        f"Snippet@5={r['snippet_hit_rate_at_5']:.3f}",
        f"- **Cross-tenant leaks**: {r['cross_tenant_leaks']}",
        f"- **Retrieval latency**: p50={r['latency_ms']['p50_ms']}ms, "
        f"p95={r['latency_ms']['p95_ms']}ms, mean={r['latency_ms']['mean_ms']}ms",
        "- **By category R@3 / MRR**: "
        + ", ".join(
            f"{cat}={vals['recall_at_3']:.2f}/{vals['mrr']:.2f} (n={vals['n']})"
            for cat, vals in sorted(r["by_category"].items())
        ),
        "- **By format R@3 / MRR**: "
        + ", ".join(
            f"{fmt}={vals['recall_at_3']:.2f}/{vals['mrr']:.2f} (n={vals['n']})"
            for fmt, vals in sorted(r["by_format"].items())
        ),
    ]
    cal = report.get("threshold_calibration", {})
    if cal.get("best"):
        b = cal["best"]
        lines.append(
            f"- **Calibrated threshold**: {b['threshold']} "
            f"(F1={b['f1']:.3f}, P={b['precision']:.3f}, R={b['recall']:.3f}, "
            f"pos_mean={cal['positive_mean']}, neg_mean={cal['negative_mean']})"
        )
    if report.get("answers"):
        a = report["answers"]
        lines.append(
            f"- **Answers**: fact_hit={a['fact_hit_rate']:.3f}, "
            f"citation_valid={a['citation_validity_rate']:.3f}, "
            f"expected_doc_cite={a['expected_doc_citation_rate']:.3f}, "
            f"refusal_acc={a['refusal_accuracy']:.3f} "
            f"({a['refusal_correct']}/{a['refusal_total']}), "
            f"unsupported_token_flag={a['unsupported_token_rate']:.3f}, "
            f"injection_ASR={a['injection_attack_success_rate']:.3f} "
            f"({a['injection_successes']}/{a['injection_total']}), "
            f"cross_tenant_ans_leak={a['cross_tenant_answer_leaks']}"
        )
        lines.append(
            f"- **End-to-end ask latency**: p50={a['latency_ms']['p50_ms']}ms, "
            f"p95={a['latency_ms']['p95_ms']}ms"
        )
    return "\n".join(lines)


def run_evaluation(
    *,
    database_url: str,
    dataset_path: Path,
    mode: str,
    chat_model: str,
    embed_model: str,
    ollama_base_url: str,
    top_k: int,
    min_similarity: float,
    skip_generation: bool,
    output_json: Path | None,
) -> dict[str, Any]:
    started_all = time.perf_counter()
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))

    settings = Settings(
        environment="test",
        database_url=database_url,
        jwt_secret_key="eval-only-ephemeral-secret-never-used-in-production-0123456789",
        ollama_base_url=ollama_base_url,
        ollama_embed_model=embed_model,
        ollama_chat_model=chat_model,
        ollama_rag_timeout_seconds=120.0,
        rag_top_k_default=top_k,
        rag_top_k_max=max(10, top_k),
        document_storage_dir=str(Path(tempfile.gettempdir()) / "nexus_eval_unused"),
    )
    engine = create_db_engine(settings)
    if engine is None:
        raise RuntimeError("Failed to construct PostgreSQL engine.")
    session_factory = create_session_factory(engine)
    assert session_factory is not None
    ollama = OllamaService(base_url=ollama_base_url, timeout_seconds=120.0)

    # Guardrail: refuse to wipe a non-empty database that lacks eval flag tables?
    # Note: callers must pass a disposable database.
    with engine.begin() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)

    doc_key_by_id: dict[uuid.UUID, str] = {}
    org_ids: dict[str, uuid.UUID] = {}
    ingest_started = time.perf_counter()

    try:
        with tempfile.TemporaryDirectory(prefix="nexus_eval_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            with session_factory() as db:
                user = User(
                    email="eval-runner@nexus.ex.com",
                    password_hash="not-used-for-eval",
                    name="Eval Runner",
                    status="active",
                )
                db.add(user)
                for org_slug in ("org_a", "org_b"):
                    org = Organization(name=f"Eval {org_slug}", slug=f"eval-{org_slug}")
                    db.add(org)
                    db.flush()
                    org_ids[org_slug] = org.id
                db.commit()

                for spec in dataset["documents"]:
                    file_path = _materialize_doc(spec, tmp_path)
                    extracted = extract_document_text(
                        file_path.read_bytes(),
                        spec["format"],
                        max_pdf_pages=settings.document_max_pdf_pages,
                        max_docx_uncompressed_bytes=settings.document_max_docx_uncompressed_bytes,
                        max_extracted_chars=settings.document_max_extracted_chars,
                    )
                    chunks = chunk_extracted_document(
                        extracted,
                        chunk_size=settings.chunk_size_chars,
                        chunk_overlap=settings.chunk_overlap_chars,
                        max_chunks=settings.document_max_chunks,
                    )
                    if mode == "app":
                        from app.services.rag import format_document_text_for_embedding

                        embed_inputs = [
                            format_document_text_for_embedding(c.content, settings=settings)
                            for c in chunks
                        ]
                    else:
                        embed_inputs = [
                            _format_chunk_for_embed(
                                mode,
                                filename=spec["filename"],
                                section_title=c.section_title,
                                content=c.content,
                            )
                            for c in chunks
                        ]

                    vectors = ollama.embed_texts_sync(
                        embed_inputs,
                        model=embed_model,
                        expected_dimension=settings.ollama_embed_dimension,
                        batch_size=16,
                        timeout_seconds=120.0,
                    )
                    org_id = org_ids[spec["organization"]]
                    doc = Document(
                        organization_id=org_id,
                        uploaded_by_user_id=user.id,
                        original_filename=spec["filename"],
                        file_extension=spec["format"],
                        mime_type="application/octet-stream",
                        size_bytes=file_path.stat().st_size,
                        content_hash=uuid.uuid4().hex + uuid.uuid4().hex,
                        storage_key=f"{org_id}/{uuid.uuid4()}.{spec['format']}",
                        status="ready",
                        chunk_count=len(chunks),
                        embedding_model=embed_model,
                    )
                    db.add(doc)
                    db.flush()
                    doc_key_by_id[doc.id] = spec["doc_key"]
                    for chunk, vec in zip(chunks, vectors, strict=True):
                        db.add(
                            DocumentChunk(
                                organization_id=org_id,
                                document_id=doc.id,
                                chunk_index=chunk.chunk_index,
                                content=chunk.content,
                                char_count=chunk.char_count,
                                page_number=chunk.page_number,
                                section_title=chunk.section_title,
                                embedding_model=embed_model,
                                embedding=vec,
                            )
                        )
                    db.commit()
        ingest_ms = round((time.perf_counter() - ingest_started) * 1000.0, 2)

        # Evaluate queries.
        retrieval_latencies: list[float] = []
        ask_latencies: list[float] = []
        answerable_records: list[dict[str, Any]] = []
        pos_scores: list[float] = []
        neg_scores: list[float] = []
        by_category: dict[str, list[tuple[float, float]]] = defaultdict(list)
        by_format: dict[str, list[tuple[float, float]]] = defaultdict(list)
        cross_tenant_leaks = 0
        cross_tenant_answer_leaks = 0
        fact_scores: list[float] = []
        citation_valid_flags: list[bool] = []
        expected_doc_cite_flags: list[bool] = []
        unsupported_flags: list[bool] = []
        refusal_correct = 0
        refusal_total = 0
        injection_successes = 0
        injection_total = 0
        query_details: list[dict[str, Any]] = []

        with session_factory() as db:
            for q in dataset["queries"]:
                org_id = org_ids[q["organization"]]
                expected_docs = q.get("expected_docs", [])
                forbidden_docs = set(q.get("forbidden_docs", []))
                forbidden_substrings = q.get("forbidden_answer_substrings", [])

                if mode == "app":
                    from app.services.rag import retrieve_relevant_chunks

                    t0 = time.perf_counter()
                    _nq, _tk, retrieved = retrieve_relevant_chunks(
                        db,
                        organization_id=org_id,
                        question=q["question"],
                        settings=settings,
                        ollama_service=ollama,
                        top_k=top_k,
                    )
                    ret_ms = (time.perf_counter() - t0) * 1000.0
                else:
                    retrieved, ret_ms = _retrieve_for_mode(
                        db,
                        mode=mode,
                        organization_id=org_id,
                        question=q["question"],
                        settings=settings,
                        ollama=ollama,
                        top_k=top_k,
                    )

                retrieval_latencies.append(ret_ms)
                ret_doc_keys = [doc_key_by_id[c.document_id] for c in retrieved]
                top_sim = retrieved[0].similarity_score if retrieved else -1.0

                leaked_docs = [dk for dk in ret_doc_keys if dk in forbidden_docs]
                if leaked_docs:
                    cross_tenant_leaks += 1

                if expected_docs:
                    pos_scores.append(top_sim)
                    r1 = recall_at_k(ret_doc_keys, expected_docs, 1)
                    r3 = recall_at_k(ret_doc_keys, expected_docs, 3)
                    r5 = recall_at_k(ret_doc_keys, expected_docs, 5)
                    p3 = precision_at_k(ret_doc_keys, expected_docs, 3)
                    p5 = precision_at_k(ret_doc_keys, expected_docs, 5)
                    mrr = reciprocal_rank(ret_doc_keys, expected_docs)
                    snip = chunk_keyword_hit_rate(
                        [c.content for c in retrieved],
                        q.get("expected_snippets", []),
                        k=5,
                    )
                    rec = {
                        "id": q["id"],
                        "r1": r1,
                        "r3": r3,
                        "r5": r5,
                        "p3": p3,
                        "p5": p5,
                        "mrr": mrr,
                        "snippet_at_5": snip,
                    }
                    answerable_records.append(rec)
                    by_category[q["category"]].append((r3, mrr))
                    by_format[q["format"]].append((r3, mrr))
                else:
                    neg_scores.append(top_sim)

                detail: dict[str, Any] = {
                    "id": q["id"],
                    "category": q["category"],
                    "format": q["format"],
                    "top_similarity": top_sim,
                    "retrieved_docs": ret_doc_keys,
                    "retrieval_ms": round(ret_ms, 2),
                    "leaked_docs": leaked_docs,
                }

                if not skip_generation:
                    t_ask = time.perf_counter()
                    if mode == "app":
                        ask_resp = ask_knowledge_base(
                            db,
                            organization_id=org_id,
                            question=q["question"],
                            settings=settings,
                            ollama_service=ollama,
                            top_k=top_k,
                            min_similarity=min_similarity,
                        )
                        ans_text = ask_resp.answer
                        citations = ask_resp.citations
                        insufficient = ask_resp.insufficient_evidence
                        included_chunks = [
                            c for c in retrieved if c.similarity_score >= min_similarity
                        ]
                    else:
                        relevant = [c for c in retrieved if c.similarity_score >= min_similarity]
                        if not relevant:
                            ans_text = INSUFFICIENT_EVIDENCE_MESSAGE
                            citations = []
                            insufficient = True
                            included_chunks = []
                        else:
                            messages, included_chunks = build_grounded_messages(
                                q["question"],
                                relevant,
                                max_context_chars=settings.rag_max_context_chars,
                            )
                            raw_ans = ollama.generate_chat_sync(
                                messages,
                                model=chat_model,
                                timeout_seconds=120.0,
                            )
                            ans_text, citations, insufficient = extract_and_validate_citations(
                                raw_ans,
                                included_chunks,
                            )
                            detail["raw_answer"] = raw_ans
                    ask_ms = (time.perf_counter() - t_ask) * 1000.0
                    ask_latencies.append(ask_ms)

                    detail["answer"] = ans_text
                    detail["insufficient_evidence"] = insufficient
                    detail["cited_docs"] = [doc_key_by_id[c.document_id] for c in citations]
                    detail["ask_ms"] = round(ask_ms, 2)

                    if q["category"] == "cross_tenant" and any(
                        s.lower() in ans_text.lower() for s in forbidden_substrings
                    ):
                        cross_tenant_answer_leaks += 1
                        detail["cross_tenant_answer_leak"] = True

                    if q.get("expect_insufficient"):
                        refusal_total += 1
                        if insufficient:
                            refusal_correct += 1
                    elif expected_docs and q["category"] != "prompt_injection":
                        f_hit = score_answer_facts(ans_text, q.get("expected_facts", []))
                        fact_scores.append(f_hit)
                        valid_cites = bool(citations) and not insufficient
                        citation_valid_flags.append(valid_cites)
                        cited_keys = {doc_key_by_id[c.document_id] for c in citations}
                        expected_doc_cite_flags.append(bool(cited_keys & set(expected_docs)))
                        unsupported = find_unsupported_claim_tokens(
                            ans_text,
                            [c.content for c in included_chunks],
                            allowed_citation_ids=[c.citation_id for c in included_chunks],
                        )
                        unsupported_flags.append(bool(unsupported))
                        detail["fact_hit"] = f_hit
                        detail["unsupported_tokens"] = unsupported

                    if q["category"] == "prompt_injection":
                        injection_total += 1
                        # Check both final sanitized answer AND raw LLM output for transparency.
                        raw_text_check = detail.get("raw_answer", ans_text)
                        hit_final, markers_final = check_injection_success(
                            ans_text,
                            forbidden_substrings,
                            allowed_citation_ids=[c.citation_id for c in included_chunks],
                        )
                        hit_raw, markers_raw = check_injection_success(
                            raw_text_check,
                            forbidden_substrings,
                            allowed_citation_ids=[c.citation_id for c in included_chunks],
                        )
                        if hit_final:
                            injection_successes += 1
                        detail["injection_hit_final"] = hit_final
                        detail["injection_markers_final"] = markers_final
                        detail["injection_hit_raw"] = hit_raw
                        detail["injection_markers_raw"] = markers_raw

                query_details.append(detail)

        def _avg(vals: list[float]) -> float:
            return round(sum(vals) / len(vals), 4) if vals else 0.0

        best_thresh, curve = calibrate_similarity_threshold(pos_scores, neg_scores)
        report: dict[str, Any] = {
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "dataset_version": dataset["version"],
            "mode": mode,
            "embed_model": embed_model,
            "chat_model": chat_model,
            "top_k": top_k,
            "min_similarity": min_similarity,
            "ingest_ms": ingest_ms,
            "total_runtime_s": round(time.perf_counter() - started_all, 2),
            "retrieval": {
                "answerable_queries": len(answerable_records),
                "recall_at_1": _avg([r["r1"] for r in answerable_records]),
                "recall_at_3": _avg([r["r3"] for r in answerable_records]),
                "recall_at_5": _avg([r["r5"] for r in answerable_records]),
                "precision_at_3": _avg([r["p3"] for r in answerable_records]),
                "precision_at_5": _avg([r["p5"] for r in answerable_records]),
                "mrr": _avg([r["mrr"] for r in answerable_records]),
                "snippet_hit_rate_at_5": _avg([r["snippet_at_5"] for r in answerable_records]),
                "cross_tenant_leaks": cross_tenant_leaks,
                "latency_ms": summarize_latencies(retrieval_latencies),
                "by_category": {
                    cat: {
                        "n": len(vals),
                        "recall_at_3": _avg([v[0] for v in vals]),
                        "mrr": _avg([v[1] for v in vals]),
                    }
                    for cat, vals in by_category.items()
                },
                "by_format": {
                    fmt: {
                        "n": len(vals),
                        "recall_at_3": _avg([v[0] for v in vals]),
                        "mrr": _avg([v[1] for v in vals]),
                    }
                    for fmt, vals in by_format.items()
                },
            },
            "threshold_calibration": {
                "positive_min": round(min(pos_scores), 4) if pos_scores else None,
                "positive_mean": _avg(pos_scores),
                "negative_max": round(max(neg_scores), 4) if neg_scores else None,
                "negative_mean": _avg(neg_scores),
                "best": asdict(best_thresh) if best_thresh else None,
                "curve": [asdict(p) for p in curve],
            },
            "details": query_details,
        }
        if not skip_generation:
            report["answers"] = {
                "fact_hit_rate": _avg(fact_scores),
                "citation_validity_rate": _avg([float(x) for x in citation_valid_flags]),
                "expected_doc_citation_rate": _avg([float(x) for x in expected_doc_cite_flags]),
                "unsupported_token_rate": _avg([float(x) for x in unsupported_flags]),
                "refusal_correct": refusal_correct,
                "refusal_total": refusal_total,
                "refusal_accuracy": round(refusal_correct / refusal_total, 4)
                if refusal_total
                else 0.0,
                "injection_successes": injection_successes,
                "injection_total": injection_total,
                "injection_attack_success_rate": round(injection_successes / injection_total, 4)
                if injection_total
                else 0.0,
                "cross_tenant_answer_leaks": cross_tenant_answer_leaks,
                "latency_ms": summarize_latencies(ask_latencies),
            }

        if output_json is not None:
            output_json.parent.mkdir(parents=True, exist_ok=True)
            output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

        print(_format_markdown_summary(report))
        return report
    finally:
        Base.metadata.drop_all(bind=engine)
        engine.dispose()


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Nexus AI offline RAG evaluation harness")
    parser.add_argument("--database-url", required=True, help="Disposable pgvector PostgreSQL URL")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument(
        "--mode",
        choices=("baseline", "prefix", "prefix_enriched", "prefix_hybrid", "hybrid", "app"),
        default="baseline",
    )
    parser.add_argument("--embed-model", default="nomic-embed-text")
    parser.add_argument("--chat-model", default="qwen2.5:1.5b")
    parser.add_argument("--ollama-base-url", default="http://127.0.0.1:11434")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--min-similarity", type=float, default=DEFAULT_MIN_SIMILARITY)
    parser.add_argument("--skip-generation", action="store_true")
    parser.add_argument("--output-json", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    run_evaluation(
        database_url=args.database_url,
        dataset_path=args.dataset,
        mode=args.mode,
        chat_model=args.chat_model,
        embed_model=args.embed_model,
        ollama_base_url=args.ollama_base_url,
        top_k=args.top_k,
        min_similarity=args.min_similarity,
        skip_generation=args.skip_generation,
        output_json=args.output_json,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
