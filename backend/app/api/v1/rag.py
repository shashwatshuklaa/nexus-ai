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

from app.api.deps import (
    check_user_rate_limit,
    get_app_settings,
    get_current_user,
    require_org_permission,
)
from app.core.config import Settings
from app.core.errors import AppError
from app.core.metrics import AppMetrics
from app.core.permissions import Permission
from app.db.session import get_db
from app.models.entities import OrganizationMembership, User
from app.schemas.rag import RagAskResponse, RagQueryRequest, RagSearchResponse
from app.services.conversations import (
    PERSISTENCE_FAILURE_MESSAGE,
    PersistedExchangeResult,
    compute_verification_status,
    find_existing_exchange,
    find_existing_first_turn_exchange,
    get_recent_conversation_history,
    persist_rag_exchange,
    verify_conversation_access,
)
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


def _persist_with_fresh_session(
    session_factory,
    **kwargs: Any,
) -> PersistedExchangeResult:
    if session_factory is None:
        return PersistedExchangeResult(
            persisted=False,
            persistence_error=PERSISTENCE_FAILURE_MESSAGE,
        )
    session = session_factory()
    try:
        return persist_rag_exchange(session, **kwargs)
    finally:
        session.close()


def _build_final_payload(
    *,
    question: str,
    answer: str,
    citations: list[Any],
    insufficient_evidence: bool,
    replaced: bool,
    model: str,
    retrieved_count: int,
    saved: PersistedExchangeResult,
    fallback_v_status: str,
) -> dict[str, Any]:
    if saved.reused_existing:
        v_status = saved.verification_status or "unverified"
        return {
            "question": question,
            "answer": saved.answer or "",
            "citations": [c.model_dump(mode="json") for c in (saved.citations or [])],
            "insufficient_evidence": bool(saved.insufficient_evidence),
            "verified": v_status == "verified",
            "verification_status": v_status,
            "replaced": bool(saved.replaced),
            "model": saved.model or model,
            "retrieved_count": (
                saved.retrieved_count if saved.retrieved_count is not None else retrieved_count
            ),
            "conversation_id": str(saved.conversation_id) if saved.conversation_id else None,
            "conversation_title": saved.conversation_title,
            "user_message_id": str(saved.user_message_id) if saved.user_message_id else None,
            "assistant_message_id": (
                str(saved.assistant_message_id) if saved.assistant_message_id else None
            ),
            "persisted": saved.persisted,
            "persistence_error": saved.persistence_error,
        }
    v_status = saved.verification_status or fallback_v_status
    return {
        "question": question,
        "answer": answer,
        "citations": [c.model_dump(mode="json") for c in citations],
        "insufficient_evidence": insufficient_evidence,
        "verified": v_status == "verified",
        "verification_status": v_status,
        "replaced": replaced,
        "model": model,
        "retrieved_count": retrieved_count,
        "conversation_id": str(saved.conversation_id) if saved.conversation_id else None,
        "conversation_title": saved.conversation_title,
        "user_message_id": str(saved.user_message_id) if saved.user_message_id else None,
        "assistant_message_id": (
            str(saved.assistant_message_id) if saved.assistant_message_id else None
        ),
        "persisted": saved.persisted,
        "persistence_error": saved.persistence_error,
    }


def _response_from_existing(question: str, existing: PersistedExchangeResult) -> RagAskResponse:
    v_status = existing.verification_status or "unverified"
    return RagAskResponse(
        question=question,
        answer=existing.answer or "",
        citations=existing.citations or [],
        insufficient_evidence=bool(existing.insufficient_evidence),
        verified=v_status == "verified",
        verification_status=v_status,
        replaced=bool(existing.replaced),
        model=existing.model or "",
        retrieved_count=existing.retrieved_count or 0,
        conversation_id=existing.conversation_id,
        conversation_title=existing.conversation_title,
        user_message_id=existing.user_message_id,
        assistant_message_id=existing.assistant_message_id,
        persisted=True,
        persistence_error=None,
    )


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
    current_user: User = Depends(get_current_user),
    _membership: OrganizationMembership = Depends(
        require_org_permission(Permission.KNOWLEDGE_READ)
    ),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_app_settings),
    ollama_service: OllamaService = Depends(get_rag_ollama_service),
    metrics: AppMetrics | None = Depends(get_app_metrics),
) -> RagAskResponse:
    history: list[dict[str, str]] = []
    if payload.conversation_id is not None:
        verify_conversation_access(
            db,
            organization_id=organization_id,
            user_id=current_user.id,
            conversation_id=payload.conversation_id,
        )
        if payload.client_request_id is not None:
            existing = find_existing_exchange(
                db,
                organization_id=organization_id,
                user_id=current_user.id,
                conversation_id=payload.conversation_id,
                client_request_id=payload.client_request_id,
            )
            if existing is not None:
                return _response_from_existing(payload.question, existing)
        history = get_recent_conversation_history(
            db,
            organization_id=organization_id,
            user_id=current_user.id,
            conversation_id=payload.conversation_id,
            max_messages=settings.rag_history_max_messages,
            max_chars=settings.rag_history_max_chars,
        )
    elif payload.client_request_id is not None:
        existing_first = find_existing_first_turn_exchange(
            db,
            organization_id=organization_id,
            user_id=current_user.id,
            client_request_id=payload.client_request_id,
        )
        if existing_first is not None:
            return _response_from_existing(payload.question, existing_first)

    response = ask_knowledge_base(
        db,
        organization_id=organization_id,
        question=payload.question,
        settings=settings,
        ollama_service=ollama_service,
        top_k=payload.top_k,
        document_ids=payload.document_ids,
        history=history,
        metrics=metrics,
    )
    saved = persist_rag_exchange(
        db,
        organization_id=organization_id,
        user_id=current_user.id,
        conversation_id=payload.conversation_id,
        client_request_id=payload.client_request_id,
        question=response.question,
        answer=response.answer,
        citations=response.citations,
        insufficient_evidence=response.insufficient_evidence,
        replaced=response.replaced,
        model=response.model,
        retrieved_count=response.retrieved_count,
    )
    if saved.reused_existing:
        return _response_from_existing(response.question, saved)
    v_status = saved.verification_status or compute_verification_status(
        insufficient_evidence=response.insufficient_evidence,
        citations=response.citations,
    )
    return response.model_copy(
        update={
            "verified": v_status == "verified",
            "verification_status": v_status,
            "conversation_id": saved.conversation_id,
            "conversation_title": saved.conversation_title,
            "user_message_id": saved.user_message_id,
            "assistant_message_id": saved.assistant_message_id,
            "persisted": saved.persisted,
            "persistence_error": saved.persistence_error,
        }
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
    current_user: User = Depends(get_current_user),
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
    - `final`: validated authoritative answer (`verified`, `replaced`, `citations`, persistence)
    - `error`: sanitized runtime error
    - `cancelled`: emitted when client disconnects or cancels
    - `done`: terminal stream marker
    """
    ask_started = time.perf_counter()
    request_id = getattr(request.state, "request_id", None)
    session_factory = getattr(request.app.state, "session_factory", None)
    if metrics is not None:
        metrics.inc("rag_ask_total")
        metrics.inc("rag_ask_stream_total")

    # Pre-stream conversation ownership check, idempotency replay, and history load.
    def _prepare_with_history() -> tuple[
        PersistedExchangeResult | None,
        str,
        list[dict[str, str]],
        list[Any],
        int,
    ]:
        history: list[dict[str, str]] = []
        if payload.conversation_id is not None:
            verify_conversation_access(
                db,
                organization_id=organization_id,
                user_id=current_user.id,
                conversation_id=payload.conversation_id,
            )
            if payload.client_request_id is not None:
                existing = find_existing_exchange(
                    db,
                    organization_id=organization_id,
                    user_id=current_user.id,
                    conversation_id=payload.conversation_id,
                    client_request_id=payload.client_request_id,
                )
                if existing is not None:
                    return existing, payload.question.strip(), [], [], existing.retrieved_count or 0
            history = get_recent_conversation_history(
                db,
                organization_id=organization_id,
                user_id=current_user.id,
                conversation_id=payload.conversation_id,
                max_messages=settings.rag_history_max_messages,
                max_chars=settings.rag_history_max_chars,
            )
        elif payload.client_request_id is not None:
            existing_first = find_existing_first_turn_exchange(
                db,
                organization_id=organization_id,
                user_id=current_user.id,
                client_request_id=payload.client_request_id,
            )
            if existing_first is not None:
                return (
                    existing_first,
                    payload.question.strip(),
                    [],
                    [],
                    existing_first.retrieved_count or 0,
                )

        norm_q, msgs, inc_chunks, ret_count = prepare_grounded_ask(
            db,
            organization_id=organization_id,
            question=payload.question,
            settings=settings,
            ollama_service=ollama_service,
            top_k=payload.top_k,
            document_ids=payload.document_ids,
            history=history,
            metrics=metrics,
        )
        return None, norm_q, msgs, inc_chunks, ret_count

    (
        replayed,
        normalized_question,
        messages,
        included_chunks,
        retrieved_count,
    ) = await anyio.to_thread.run_sync(_prepare_with_history)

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
        if replayed is not None:
            v_status = replayed.verification_status or "unverified"
            yield _format_sse(
                "meta",
                {
                    "request_id": request_id,
                    "question": normalized_question,
                    "model": replayed.model or settings.ollama_chat_model,
                    "retrieved_count": replayed.retrieved_count or 0,
                    "sources": [],
                    "conversation_id": (
                        str(replayed.conversation_id) if replayed.conversation_id else None
                    ),
                },
            )
            yield _format_sse("verifying", {"status": "validating_citations"})
            yield _format_sse(
                "final",
                {
                    "question": normalized_question,
                    "answer": replayed.answer or "",
                    "citations": [c.model_dump(mode="json") for c in (replayed.citations or [])],
                    "insufficient_evidence": bool(replayed.insufficient_evidence),
                    "verified": v_status == "verified",
                    "verification_status": v_status,
                    "replaced": bool(replayed.replaced),
                    "model": replayed.model or settings.ollama_chat_model,
                    "retrieved_count": replayed.retrieved_count or 0,
                    "conversation_id": (
                        str(replayed.conversation_id) if replayed.conversation_id else None
                    ),
                    "conversation_title": replayed.conversation_title,
                    "user_message_id": (
                        str(replayed.user_message_id) if replayed.user_message_id else None
                    ),
                    "assistant_message_id": (
                        str(replayed.assistant_message_id)
                        if replayed.assistant_message_id
                        else None
                    ),
                    "persisted": True,
                    "persistence_error": None,
                },
            )
            yield _format_sse("done", {"ok": True})
            return

        yield _format_sse(
            "meta",
            {
                "request_id": request_id,
                "question": normalized_question,
                "model": settings.ollama_chat_model,
                "retrieved_count": retrieved_count,
                "sources": candidate_sources,
                "conversation_id": (
                    str(payload.conversation_id) if payload.conversation_id else None
                ),
            },
        )

        if not included_chunks:
            if metrics is not None:
                metrics.inc("rag_insufficient_evidence_total")
                metrics.observe_ms(
                    "rag_ask_total", round((time.perf_counter() - ask_started) * 1000.0, 2)
                )
            yield _format_sse("verifying", {"status": "validating_citations"})
            saved = await anyio.to_thread.run_sync(
                lambda: _persist_with_fresh_session(
                    session_factory,
                    organization_id=organization_id,
                    user_id=current_user.id,
                    conversation_id=payload.conversation_id,
                    client_request_id=payload.client_request_id,
                    question=normalized_question,
                    answer=INSUFFICIENT_EVIDENCE_MESSAGE,
                    citations=[],
                    insufficient_evidence=True,
                    replaced=False,
                    model=settings.ollama_chat_model,
                    retrieved_count=retrieved_count,
                )
            )
            yield _format_sse(
                "final",
                _build_final_payload(
                    question=normalized_question,
                    answer=INSUFFICIENT_EVIDENCE_MESSAGE,
                    citations=[],
                    insufficient_evidence=True,
                    replaced=False,
                    model=settings.ollama_chat_model,
                    retrieved_count=retrieved_count,
                    saved=saved,
                    fallback_v_status="insufficient_evidence",
                ),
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
            replaced = final_answer != raw_answer.strip()
            v_status = compute_verification_status(
                insufficient_evidence=insufficient,
                citations=citations,
            )
            total_ms = round((time.perf_counter() - ask_started) * 1000.0, 2)

            if metrics is not None:
                metrics.observe_ms("rag_generation", generation_ms)
                metrics.observe_ms("rag_ask_total", total_ms)
                if insufficient:
                    metrics.inc("rag_insufficient_evidence_total")

            saved = await anyio.to_thread.run_sync(
                lambda: _persist_with_fresh_session(
                    session_factory,
                    organization_id=organization_id,
                    user_id=current_user.id,
                    conversation_id=payload.conversation_id,
                    client_request_id=payload.client_request_id,
                    question=normalized_question,
                    answer=final_answer,
                    citations=citations,
                    insufficient_evidence=insufficient,
                    replaced=replaced,
                    model=settings.ollama_chat_model,
                    retrieved_count=retrieved_count,
                )
            )
            final_payload = _build_final_payload(
                question=normalized_question,
                answer=final_answer,
                citations=citations,
                insufficient_evidence=insufficient,
                replaced=replaced,
                model=settings.ollama_chat_model,
                retrieved_count=retrieved_count,
                saved=saved,
                fallback_v_status=v_status,
            )
            logger.info(
                "RAG stream ask completed",
                extra={
                    "organization_id": str(organization_id),
                    "model": final_payload["model"],
                    "retrieved_count": final_payload["retrieved_count"],
                    "included_context_count": len(included_chunks),
                    "citation_count": len(final_payload["citations"]),
                    "insufficient_evidence": final_payload["insufficient_evidence"],
                    "verified": final_payload["verified"],
                    "replaced": final_payload["replaced"],
                    "persisted": final_payload["persisted"],
                    "generation_ms": generation_ms,
                    "total_ms": total_ms,
                },
            )
            yield _format_sse("final", final_payload)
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
