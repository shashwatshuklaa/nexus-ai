"""Organization-scoped hybrid retrieval, grounded RAG, and SSE streaming endpoints."""

import asyncio
import json
import logging
import queue
import threading
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any

import anyio
from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from app.api.deps import check_user_rate_limit, get_app_settings, require_org_permission
from app.core.config import Settings
from app.core.errors import AppError
from app.core.metrics import AppMetrics
from app.core.permissions import Permission
from app.db.session import get_db
from app.models.entities import OrganizationMembership
from app.schemas.rag import RagAskResponse, RagQueryRequest, RagSearchResponse
from app.services.ollama import OllamaService
from app.services.rag import (
    INSUFFICIENT_EVIDENCE_MESSAGE,
    _build_citation_excerpt,
    ask_knowledge_base,
    extract_and_validate_citations,
    prepare_grounded_ask,
    search_knowledge_base,
)

router = APIRouter(prefix="/organizations/{organization_id}/rag", tags=["rag"])
logger = logging.getLogger(__name__)
_STREAM_POLL_SLEEP_SECONDS = 0.015


def get_rag_ollama_service(
    request: Request,
    settings: Settings = Depends(get_app_settings),
) -> OllamaService:
    """Construct the local Ollama client bounded by app-scoped concurrency limiters."""
    return OllamaService(
        base_url=settings.ollama_base_url,
        timeout_seconds=settings.ollama_rag_timeout_seconds,
        embed_limiter=getattr(request.app.state, "ollama_embed_limiter", None),
        chat_limiter=getattr(request.app.state, "ollama_chat_limiter", None),
    )


def get_app_metrics(request: Request) -> AppMetrics | None:
    return getattr(request.app.state, "metrics", None)


def _format_sse(event: str, payload: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, default=str)}\n\n"


@router.post(
    "/search",
    response_model=RagSearchResponse,
    summary="Search organization ready documents via hybrid pgvector + FTS (RRF)",
    dependencies=[Depends(check_user_rate_limit("rag_search"))],
)
def rag_search(
    organization_id: uuid.UUID,
    payload: RagQueryRequest,
    _membership: OrganizationMembership = Depends(
        require_org_permission(Permission.KNOWLEDGE_READ)
    ),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_app_settings),
    ollama_service: OllamaService = Depends(get_rag_ollama_service),
    metrics: AppMetrics | None = Depends(get_app_metrics),
) -> RagSearchResponse:
    return search_knowledge_base(
        db,
        organization_id=organization_id,
        question=payload.question,
        settings=settings,
        ollama_service=ollama_service,
        top_k=payload.top_k,
        document_ids=payload.document_ids,
        metrics=metrics,
    )


@router.post(
    "/ask",
    response_model=RagAskResponse,
    summary="Answer a question grounded solely in organization ready documents",
    dependencies=[Depends(check_user_rate_limit("rag_ask"))],
)
def rag_ask(
    organization_id: uuid.UUID,
    payload: RagQueryRequest,
    _membership: OrganizationMembership = Depends(
        require_org_permission(Permission.KNOWLEDGE_READ)
    ),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_app_settings),
    ollama_service: OllamaService = Depends(get_rag_ollama_service),
    metrics: AppMetrics | None = Depends(get_app_metrics),
) -> RagAskResponse:
    return ask_knowledge_base(
        db,
        organization_id=organization_id,
        question=payload.question,
        settings=settings,
        ollama_service=ollama_service,
        top_k=payload.top_k,
        document_ids=payload.document_ids,
        metrics=metrics,
    )


@router.post(
    "/ask/stream",
    summary="Stream a grounded RAG answer via SSE with mandatory final citation validation",
    dependencies=[Depends(check_user_rate_limit("rag_ask"))],
)
async def rag_ask_stream(
    organization_id: uuid.UUID,
    payload: RagQueryRequest,
    request: Request,
    _membership: OrganizationMembership = Depends(
        require_org_permission(Permission.KNOWLEDGE_READ)
    ),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_app_settings),
    ollama_service: OllamaService = Depends(get_rag_ollama_service),
    metrics: AppMetrics | None = Depends(get_app_metrics),
) -> StreamingResponse:
    """Stream grounded draft deltas via SSE and validate citations before `final`.

    SSE event protocol:
    - `meta`: retrieved candidate source metadata (not yet verified citations)
    - `delta`: progressive unverified draft text chunks
    - `verifying`: emitted before server-side citation validation runs
    - `final`: validated authoritative answer (`verified`, `replaced`, `citations`)
    - `error`: sanitized runtime error
    - `cancelled`: emitted when client disconnects or cancels
    - `done`: terminal stream marker
    """
    ask_started = time.perf_counter()
    request_id = getattr(request.state, "request_id", None)
    if metrics is not None:
        metrics.inc("rag_ask_total")
        metrics.inc("rag_ask_stream_total")

    # Run auth-scoped retrieval & sufficiency gate before opening SSE so HTTP 404/422/503
    # return standard JSON error envelopes cleanly.
    (
        normalized_question,
        messages,
        included_chunks,
        retrieved_count,
    ) = await anyio.to_thread.run_sync(
        lambda: prepare_grounded_ask(
            db,
            organization_id=organization_id,
            question=payload.question,
            settings=settings,
            ollama_service=ollama_service,
            top_k=payload.top_k,
            document_ids=payload.document_ids,
            metrics=metrics,
        )
    )

    candidate_sources = [
        {
            "citation_id": chunk.citation_id,
            "document_id": str(chunk.document_id),
            "original_filename": chunk.original_filename,
            "chunk_id": str(chunk.chunk_id),
            "chunk_index": chunk.chunk_index,
            "page_number": chunk.page_number,
            "section_title": chunk.section_title,
            "excerpt": _build_citation_excerpt(chunk.content),
            "retrieval_source": chunk.retrieval_source,
            "dense_rank": chunk.dense_rank,
            "lexical_rank": chunk.lexical_rank,
            "fused_rank": chunk.fused_rank,
            "similarity_score": chunk.similarity_score,
            "rrf_score": chunk.rrf_score,
        }
        for chunk in included_chunks
    ]

    async def _event_stream() -> AsyncIterator[str]:
        yield _format_sse(
            "meta",
            {
                "request_id": request_id,
                "question": normalized_question,
                "model": settings.ollama_chat_model,
                "retrieved_count": retrieved_count,
                "sources": candidate_sources,
            },
        )

        if not included_chunks:
            if metrics is not None:
                metrics.inc("rag_insufficient_evidence_total")
                metrics.observe_ms(
                    "rag_ask_total", round((time.perf_counter() - ask_started) * 1000.0, 2)
                )
            yield _format_sse("verifying", {"status": "validating_citations"})
            yield _format_sse(
                "final",
                {
                    "question": normalized_question,
                    "answer": INSUFFICIENT_EVIDENCE_MESSAGE,
                    "citations": [],
                    "insufficient_evidence": True,
                    "verified": False,
                    "replaced": False,
                    "model": settings.ollama_chat_model,
                    "retrieved_count": retrieved_count,
                },
            )
            yield _format_sse("done", {"ok": True})
            return

        cancel_event = threading.Event()
        events_queue: queue.Queue[tuple[str, Any]] = queue.Queue()
        t_gen = time.perf_counter()

        def _produce() -> None:
            try:
                for delta in ollama_service.stream_chat_sync(
                    messages,
                    model=settings.ollama_chat_model,
                    timeout_seconds=settings.ollama_rag_timeout_seconds,
                    cancel_event=cancel_event,
                ):
                    if cancel_event.is_set():
                        return
                    events_queue.put(("delta", delta))
                if not cancel_event.is_set():
                    events_queue.put(("eof", None))
            except AppError as exc:
                if not cancel_event.is_set():
                    events_queue.put(("app_error", (exc.code, exc.message)))
            except Exception:
                logger.exception(
                    "Unexpected error during RAG SSE generation",
                    extra={"organization_id": str(organization_id), "request_id": request_id},
                )
                if not cancel_event.is_set():
                    events_queue.put(
                        (
                            "app_error",
                            ("internal_error", "Answer generation failed unexpectedly."),
                        )
                    )

        producer = threading.Thread(
            target=_produce,
            name=f"nexus-rag-stream-{uuid.uuid4().hex[:8]}",
            daemon=True,
        )
        producer.start()

        draft_parts: list[str] = []
        completed_cleanly = False
        try:
            while True:
                if await request.is_disconnected():
                    cancel_event.set()
                    yield _format_sse("cancelled", {"reason": "client_disconnected"})
                    return
                try:
                    kind, value = events_queue.get_nowait()
                except queue.Empty:
                    await asyncio.sleep(_STREAM_POLL_SLEEP_SECONDS)
                    continue

                if kind == "delta":
                    draft_parts.append(value)
                    yield _format_sse("delta", {"text": value})
                elif kind == "eof":
                    completed_cleanly = True
                    break
                elif kind == "app_error":
                    code, message = value
                    yield _format_sse(
                        "error",
                        {"code": code, "message": message, "request_id": request_id},
                    )
                    yield _format_sse("done", {"ok": False})
                    return

            if not completed_cleanly:
                return

            generation_ms = round((time.perf_counter() - t_gen) * 1000.0, 2)
            raw_answer = "".join(draft_parts)
            yield _format_sse("verifying", {"status": "validating_citations"})
            final_answer, citations, insufficient = extract_and_validate_citations(
                raw_answer,
                included_chunks,
            )
            verified = not insufficient and bool(citations)
            replaced = final_answer != raw_answer.strip()
            total_ms = round((time.perf_counter() - ask_started) * 1000.0, 2)

            if metrics is not None:
                metrics.observe_ms("rag_generation", generation_ms)
                metrics.observe_ms("rag_ask_total", total_ms)
                if insufficient:
                    metrics.inc("rag_insufficient_evidence_total")

            logger.info(
                "RAG stream ask completed",
                extra={
                    "organization_id": str(organization_id),
                    "model": settings.ollama_chat_model,
                    "retrieved_count": retrieved_count,
                    "included_context_count": len(included_chunks),
                    "citation_count": len(citations),
                    "insufficient_evidence": insufficient,
                    "verified": verified,
                    "replaced": replaced,
                    "generation_ms": generation_ms,
                    "total_ms": total_ms,
                },
            )
            yield _format_sse(
                "final",
                {
                    "question": normalized_question,
                    "answer": final_answer,
                    "citations": [c.model_dump(mode="json") for c in citations],
                    "insufficient_evidence": insufficient,
                    "verified": verified,
                    "replaced": replaced,
                    "model": settings.ollama_chat_model,
                    "retrieved_count": retrieved_count,
                },
            )
            yield _format_sse("done", {"ok": True})
        finally:
            cancel_event.set()
            producer.join(timeout=2.0)

    return StreamingResponse(
        _event_stream(),
        media_type="text/event-stream; charset=utf-8",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
