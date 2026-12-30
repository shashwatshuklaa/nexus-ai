"""PostgreSQL-backed document ingestion worker service.

Transaction discipline: database locks/transactions are NEVER held during
filesystem reads, PDF/DOCX extraction, chunking, or Ollama embedding calls.
"""

import logging
import time
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from sqlalchemy import delete, select, update
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings
from app.core.errors import AppError
from app.models.entities import Document, DocumentChunk, IngestionJob
from app.services.chunking import chunk_extracted_document
from app.services.extraction import (
    DocumentExtractionError,
    extract_document_text_isolated,
)
from app.services.ollama import OllamaEmbeddingError, OllamaService
from app.services.rag import format_document_text_for_embedding
from app.services.storage import LocalDocumentStorage

logger = logging.getLogger(__name__)
_MAX_ERROR_MESSAGE_LENGTH = 500
_MAX_BACKOFF_SECONDS = 300
_BASE_BACKOFF_SECONDS = 5
_EMBED_BATCH_SIZE = 16


def _utcnow() -> datetime:
    return datetime.now(UTC)


def _sanitize_error_message(message: str) -> str:
    return message.strip()[:_MAX_ERROR_MESSAGE_LENGTH]


def _compute_backoff_seconds(attempt_count: int) -> int:
    exponent = max(0, attempt_count - 1)
    return min(_MAX_BACKOFF_SECONDS, _BASE_BACKOFF_SECONDS * (2**exponent))


class _LeaseLostError(Exception):
    """Internal signal raised when a worker loses its job lease mid-processing."""


@dataclass(frozen=True, slots=True)
class ClaimedJob:
    """Immutable snapshot of a claimed job held outside DB transactions."""

    job_id: uuid.UUID
    organization_id: uuid.UUID
    document_id: uuid.UUID
    storage_key: str
    file_extension: str
    attempt_count: int
    max_attempts: int


def recover_stale_jobs(db: Session, *, now: datetime | None = None) -> int:
    """Recover running jobs whose lease has expired in strict Document -> Job -> Chunk order.

    Acquiring locks in the same global order as `delete_document`, `retry_document_ingestion`,
    and `_persist_ingestion_*` prevents PostgreSQL deadlocks.
    """
    current = now or _utcnow()
    candidates = db.execute(
        select(
            IngestionJob.id,
            IngestionJob.organization_id,
            IngestionJob.document_id,
        )
        .where(
            IngestionJob.status == "running",
            IngestionJob.lease_expires_at.is_not(None),
            IngestionJob.lease_expires_at <= current,
        )
        .order_by(IngestionJob.lease_expires_at.asc(), IngestionJob.id.asc())
        .limit(50)
    ).all()
    if not candidates:
        return 0

    recovered = 0
    for job_id, org_id, doc_id in candidates:
        doc_exists = db.scalar(
            select(Document.id).where(
                Document.id == doc_id,
                Document.organization_id == org_id,
            )
        )
        if doc_exists is None:
            orphan_job = db.scalar(
                select(IngestionJob)
                .where(
                    IngestionJob.id == job_id,
                    IngestionJob.organization_id == org_id,
                    IngestionJob.status == "running",
                    IngestionJob.lease_expires_at.is_not(None),
                    IngestionJob.lease_expires_at <= current,
                )
                .with_for_update(skip_locked=True)
            )
            if orphan_job is None:
                db.rollback()
                continue
            orphan_job.status = "cancelled"
            orphan_job.locked_by = None
            orphan_job.lease_expires_at = None
            orphan_job.finished_at = current
            orphan_job.updated_at = current
            db.commit()
            recovered += 1
            continue

        # Lock Document FIRST (global lock order: Document -> IngestionJob -> DocumentChunk).
        document = db.scalar(
            select(Document)
            .where(
                Document.id == doc_id,
                Document.organization_id == org_id,
            )
            .with_for_update(skip_locked=True)
        )
        if document is None:
            # Document is currently locked by another transaction or was just deleted.
            db.rollback()
            continue

        job = db.scalar(
            select(IngestionJob)
            .where(
                IngestionJob.id == job_id,
                IngestionJob.organization_id == org_id,
                IngestionJob.document_id == doc_id,
                IngestionJob.status == "running",
                IngestionJob.lease_expires_at.is_not(None),
                IngestionJob.lease_expires_at <= current,
            )
            .with_for_update(skip_locked=True)
        )
        if job is None:
            db.rollback()
            continue

        # Remove any partial chunks before re-queueing or failing.
        db.execute(
            delete(DocumentChunk).where(
                DocumentChunk.organization_id == org_id,
                DocumentChunk.document_id == doc_id,
            )
        )

        if job.attempt_count >= job.max_attempts:
            job.status = "failed"
            job.locked_by = None
            job.lease_expires_at = None
            job.error_code = "worker_lease_expired"
            job.error_message = "Ingestion timed out after maximum retry attempts."
            job.finished_at = current
            job.updated_at = current
            if document.status != "ready":
                document.status = "failed"
                document.chunk_count = 0
                document.error_code = job.error_code
                document.error_message = job.error_message
                document.updated_at = current
        else:
            job.status = "queued"
            job.locked_by = None
            job.lease_expires_at = None
            job.next_run_at = current
            job.error_code = "worker_lease_expired"
            job.error_message = "Previous worker lease expired; re-queued for processing."
            job.updated_at = current
            if document.status == "processing":
                document.status = "pending"
                document.updated_at = current

        db.commit()
        recovered += 1

    if recovered:
        logger.warning("Recovered stale ingestion jobs", extra={"count": recovered})
    return recovered


def claim_next_job(
    db: Session,
    *,
    worker_id: str,
    lease_seconds: int,
    now: datetime | None = None,
) -> ClaimedJob | None:
    """Claim one eligible queued job in strict Document -> IngestionJob lock order."""
    current = now or _utcnow()
    lease_until = current + timedelta(seconds=lease_seconds)

    candidates = db.execute(
        select(
            IngestionJob.id,
            IngestionJob.organization_id,
            IngestionJob.document_id,
        )
        .where(
            IngestionJob.status == "queued",
            IngestionJob.next_run_at <= current,
        )
        .order_by(IngestionJob.next_run_at.asc(), IngestionJob.created_at.asc())
        .limit(20)
    ).all()
    if not candidates:
        return None

    for job_id, org_id, doc_id in candidates:
        doc_exists = db.scalar(
            select(Document.id).where(
                Document.id == doc_id,
                Document.organization_id == org_id,
            )
        )
        if doc_exists is None:
            orphan = db.execute(
                update(IngestionJob)
                .where(
                    IngestionJob.id == job_id,
                    IngestionJob.organization_id == org_id,
                    IngestionJob.status == "queued",
                )
                .values(
                    status="cancelled",
                    locked_by=None,
                    lease_expires_at=None,
                    finished_at=current,
                    updated_at=current,
                )
            )
            if orphan.rowcount == 1:
                db.commit()
            else:
                db.rollback()
            continue

        # Lock Document FIRST (global lock order: Document -> IngestionJob).
        document = db.scalar(
            select(Document)
            .where(
                Document.id == doc_id,
                Document.organization_id == org_id,
            )
            .with_for_update(skip_locked=True)
        )
        if document is None:
            db.rollback()
            continue

        candidate = db.scalar(
            select(IngestionJob)
            .where(
                IngestionJob.id == job_id,
                IngestionJob.organization_id == org_id,
                IngestionJob.document_id == doc_id,
                IngestionJob.status == "queued",
                IngestionJob.next_run_at <= current,
            )
            .with_for_update(skip_locked=True)
        )
        if candidate is None:
            db.rollback()
            continue

        # Conditional UPDATE protects against double-claim even if SKIP LOCKED is a no-op (SQLite).
        claimed_result = db.execute(
            update(IngestionJob)
            .where(
                IngestionJob.id == candidate.id,
                IngestionJob.status == "queued",
            )
            .values(
                status="running",
                attempt_count=IngestionJob.attempt_count + 1,
                locked_by=worker_id,
                lease_expires_at=lease_until,
                started_at=candidate.started_at or current,
                updated_at=current,
            )
        )
        if claimed_result.rowcount != 1:
            db.rollback()
            continue

        db.refresh(candidate)
        document.status = "processing"
        document.error_code = None
        document.error_message = None
        document.updated_at = current

        snapshot = ClaimedJob(
            job_id=candidate.id,
            organization_id=candidate.organization_id,
            document_id=document.id,
            storage_key=document.storage_key,
            file_extension=document.file_extension,
            attempt_count=candidate.attempt_count,
            max_attempts=candidate.max_attempts,
        )
        db.commit()
        return snapshot

    return None


def _persist_ingestion_success(
    db: Session,
    *,
    claimed: ClaimedJob,
    worker_id: str,
    chunks: list,
    embeddings: list[list[float]],
    embedding_model: str,
) -> str:
    """Atomically replace chunks and mark document ready + job succeeded."""
    now = _utcnow()
    document = db.scalar(
        select(Document)
        .where(
            Document.id == claimed.document_id,
            Document.organization_id == claimed.organization_id,
        )
        .with_for_update()
    )
    if document is None:
        db.rollback()
        logger.info(
            "Skipping ingestion commit because document was deleted",
            extra={
                "organization_id": str(claimed.organization_id),
                "document_id": str(claimed.document_id),
                "job_id": str(claimed.job_id),
            },
        )
        return "document_deleted"

    job = db.scalar(
        select(IngestionJob)
        .where(
            IngestionJob.id == claimed.job_id,
            IngestionJob.organization_id == claimed.organization_id,
        )
        .with_for_update()
    )
    if job is None or job.status != "running" or job.locked_by != worker_id:
        db.rollback()
        logger.warning(
            "Skipping ingestion commit because worker lease is no longer owned",
            extra={"job_id": str(claimed.job_id), "worker_id": worker_id},
        )
        return "lease_lost"

    # Idempotently clear any prior partial chunks before inserting the new complete set.
    db.execute(
        delete(DocumentChunk).where(
            DocumentChunk.organization_id == claimed.organization_id,
            DocumentChunk.document_id == claimed.document_id,
        )
    )

    chunk_rows = [
        DocumentChunk(
            organization_id=claimed.organization_id,
            document_id=claimed.document_id,
            chunk_index=chunk.chunk_index,
            content=chunk.content,
            char_count=chunk.char_count,
            page_number=chunk.page_number,
            section_title=chunk.section_title,
            embedding_model=embedding_model,
            embedding=vector,
            created_at=now,
        )
        for chunk, vector in zip(chunks, embeddings, strict=True)
    ]
    db.add_all(chunk_rows)

    document.status = "ready"
    document.chunk_count = len(chunk_rows)
    document.embedding_model = embedding_model
    document.error_code = None
    document.error_message = None
    document.processed_at = now
    document.updated_at = now

    job.status = "succeeded"
    job.locked_by = None
    job.lease_expires_at = None
    job.error_code = None
    job.error_message = None
    job.finished_at = now
    job.updated_at = now

    db.commit()
    logger.info(
        "Document ingestion succeeded",
        extra={
            "organization_id": str(claimed.organization_id),
            "document_id": str(claimed.document_id),
            "job_id": str(claimed.job_id),
            "chunk_count": len(chunk_rows),
        },
    )
    return "succeeded"


def _persist_ingestion_failure(
    db: Session,
    *,
    claimed: ClaimedJob,
    worker_id: str,
    error_code: str,
    error_message: str,
    retryable: bool,
) -> str:
    """Clean up partial chunks and either schedule retry with backoff or mark failed."""
    now = _utcnow()
    safe_code = error_code[:64]
    safe_message = _sanitize_error_message(error_message)

    document = db.scalar(
        select(Document)
        .where(
            Document.id == claimed.document_id,
            Document.organization_id == claimed.organization_id,
        )
        .with_for_update()
    )
    if document is None:
        db.rollback()
        return "document_deleted"

    job = db.scalar(
        select(IngestionJob)
        .where(
            IngestionJob.id == claimed.job_id,
            IngestionJob.organization_id == claimed.organization_id,
        )
        .with_for_update()
    )
    if job is None or job.status != "running" or job.locked_by != worker_id:
        db.rollback()
        return "lease_lost"

    db.execute(
        delete(DocumentChunk).where(
            DocumentChunk.organization_id == claimed.organization_id,
            DocumentChunk.document_id == claimed.document_id,
        )
    )

    if retryable and claimed.attempt_count < claimed.max_attempts:
        delay = _compute_backoff_seconds(claimed.attempt_count)
        job.status = "queued"
        job.locked_by = None
        job.lease_expires_at = None
        job.next_run_at = now + timedelta(seconds=delay)
        job.error_code = safe_code
        job.error_message = safe_message
        job.updated_at = now

        document.status = "pending"
        document.chunk_count = 0
        document.error_code = safe_code
        document.error_message = safe_message
        document.updated_at = now
        db.commit()
        logger.warning(
            "Transient ingestion failure; scheduled retry",
            extra={
                "organization_id": str(claimed.organization_id),
                "document_id": str(claimed.document_id),
                "job_id": str(claimed.job_id),
                "error_code": safe_code,
                "attempt_count": claimed.attempt_count,
                "retry_delay_seconds": delay,
            },
        )
        return "retrying"

    job.status = "failed"
    job.locked_by = None
    job.lease_expires_at = None
    job.error_code = safe_code
    job.error_message = safe_message
    job.finished_at = now
    job.updated_at = now

    document.status = "failed"
    document.chunk_count = 0
    document.error_code = safe_code
    document.error_message = safe_message
    document.updated_at = now
    db.commit()
    logger.warning(
        "Ingestion job failed permanently",
        extra={
            "organization_id": str(claimed.organization_id),
            "document_id": str(claimed.document_id),
            "job_id": str(claimed.job_id),
            "error_code": safe_code,
            "attempt_count": claimed.attempt_count,
        },
    )
    return "failed"


def renew_job_lease(
    db: Session,
    *,
    claimed: ClaimedJob,
    worker_id: str,
    lease_seconds: int,
    now: datetime | None = None,
) -> bool:
    """Extend a running job's lease in strict Document -> IngestionJob lock order."""
    current = now or _utcnow()
    lease_until = current + timedelta(seconds=lease_seconds)

    document = db.scalar(
        select(Document.id)
        .where(
            Document.id == claimed.document_id,
            Document.organization_id == claimed.organization_id,
        )
        .with_for_update()
    )
    if document is None:
        db.rollback()
        return False

    result = db.execute(
        update(IngestionJob)
        .where(
            IngestionJob.id == claimed.job_id,
            IngestionJob.organization_id == claimed.organization_id,
            IngestionJob.document_id == claimed.document_id,
            IngestionJob.status == "running",
            IngestionJob.locked_by == worker_id,
        )
        .values(lease_expires_at=lease_until, updated_at=current)
    )
    if result.rowcount != 1:
        db.rollback()
        return False
    db.commit()
    return True


def process_next_job(
    session_factory: sessionmaker[Session],
    *,
    storage: LocalDocumentStorage,
    ollama_service: OllamaService,
    settings: Settings,
    worker_id: str,
    run_stale_recovery: bool = True,
    heartbeat_interval_seconds: float | None = None,
) -> str | None:
    """Execute one poll cycle: recover stale jobs, claim one job, process outside DB tx."""
    if run_stale_recovery:
        with session_factory() as db:
            recover_stale_jobs(db)

    with session_factory() as db:
        claimed = claim_next_job(
            db,
            worker_id=worker_id,
            lease_seconds=settings.worker_lease_seconds,
        )

    if claimed is None:
        return None

    effective_heartbeat = (
        max(5.0, min(60.0, settings.worker_lease_seconds / 3.0))
        if heartbeat_interval_seconds is None
        else max(0.0, heartbeat_interval_seconds)
    )
    last_heartbeat = time.monotonic()

    def _heartbeat_if_due(*, force: bool = False) -> None:
        nonlocal last_heartbeat
        now_mono = time.monotonic()
        if not force and (now_mono - last_heartbeat) < effective_heartbeat:
            return
        with session_factory() as hb_db:
            still_owned = renew_job_lease(
                hb_db,
                claimed=claimed,
                worker_id=worker_id,
                lease_seconds=settings.worker_lease_seconds,
            )
        if not still_owned:
            raise _LeaseLostError()
        last_heartbeat = now_mono

    def _on_embed_batch(_completed: int, _total: int) -> None:
        _heartbeat_if_due(force=False)

    # Heavy work (isolated parsing, chunking, Ollama HTTP) runs with ZERO DB locks held.
    job_started = time.perf_counter()
    extract_ms = 0.0
    chunk_ms = 0.0
    embed_ms = 0.0
    try:
        file_path = storage.path_for_key(
            claimed.storage_key,
            organization_id=claimed.organization_id,
        )
        if not file_path.exists():
            raise AppError(
                "Stored document file was not found.",
                code="document_file_missing",
                status_code=404,
            )
        extraction_timeout = max(10.0, min(120.0, settings.worker_lease_seconds / 2.0))
        t_extract = time.perf_counter()
        extracted = extract_document_text_isolated(
            file_path,
            claimed.file_extension,
            max_upload_bytes=settings.document_max_upload_bytes,
            max_pdf_pages=settings.document_max_pdf_pages,
            max_docx_uncompressed_bytes=settings.document_max_docx_uncompressed_bytes,
            max_extracted_chars=settings.document_max_extracted_chars,
            timeout_seconds=extraction_timeout,
            max_cpu_seconds=max(10, int(extraction_timeout)),
        )
        extract_ms = round((time.perf_counter() - t_extract) * 1000.0, 2)

        t_chunk = time.perf_counter()
        chunks = chunk_extracted_document(
            extracted,
            chunk_size=settings.chunk_size_chars,
            chunk_overlap=settings.chunk_overlap_chars,
            max_chunks=settings.document_max_chunks,
        )
        chunk_ms = round((time.perf_counter() - t_chunk) * 1000.0, 2)
        if not chunks:
            raise DocumentExtractionError(
                "No extractable text chunks were produced from the document.",
                code="no_extractable_text",
                retryable=False,
            )
        _heartbeat_if_due(force=True)
        embed_inputs = [
            format_document_text_for_embedding(chunk.content, settings=settings) for chunk in chunks
        ]
        t_embed = time.perf_counter()
        embeddings = ollama_service.embed_texts_sync(
            embed_inputs,
            model=settings.ollama_embed_model,
            expected_dimension=settings.ollama_embed_dimension,
            batch_size=_EMBED_BATCH_SIZE,
            timeout_seconds=settings.ollama_rag_timeout_seconds,
            on_batch_complete=_on_embed_batch,
        )
        embed_ms = round((time.perf_counter() - t_embed) * 1000.0, 2)
    except _LeaseLostError:
        logger.warning(
            "Aborting ingestion because worker lease was lost or document was deleted",
            extra={
                "organization_id": str(claimed.organization_id),
                "document_id": str(claimed.document_id),
                "job_id": str(claimed.job_id),
                "worker_id": worker_id,
            },
        )
        return "lease_lost"
    except (DocumentExtractionError, OllamaEmbeddingError) as exc:
        with session_factory() as db:
            return _persist_ingestion_failure(
                db,
                claimed=claimed,
                worker_id=worker_id,
                error_code=exc.code,
                error_message=exc.message,
                retryable=exc.retryable,
            )
    except AppError as exc:
        with session_factory() as db:
            return _persist_ingestion_failure(
                db,
                claimed=claimed,
                worker_id=worker_id,
                error_code=exc.code,
                error_message=exc.message,
                retryable=False,
            )
    except Exception:
        logger.exception(
            "Unexpected error during document ingestion",
            extra={
                "organization_id": str(claimed.organization_id),
                "document_id": str(claimed.document_id),
                "job_id": str(claimed.job_id),
            },
        )
        with session_factory() as db:
            return _persist_ingestion_failure(
                db,
                claimed=claimed,
                worker_id=worker_id,
                error_code="ingestion_internal_error",
                error_message="Document processing failed unexpectedly.",
                retryable=False,
            )

    with session_factory() as db:
        result = _persist_ingestion_success(
            db,
            claimed=claimed,
            worker_id=worker_id,
            chunks=chunks,
            embeddings=embeddings,
            embedding_model=settings.ollama_embed_model,
        )
    total_ms = round((time.perf_counter() - job_started) * 1000.0, 2)
    logger.info(
        "Ingestion pipeline timings recorded",
        extra={
            "organization_id": str(claimed.organization_id),
            "document_id": str(claimed.document_id),
            "job_id": str(claimed.job_id),
            "worker_id": worker_id,
            "file_extension": claimed.file_extension,
            "attempt_count": claimed.attempt_count,
            "chunk_count": len(chunks),
            "outcome": result,
            "extract_ms": extract_ms,
            "chunk_ms": chunk_ms,
            "embed_ms": embed_ms,
            "total_ms": total_ms,
        },
    )
    return result
