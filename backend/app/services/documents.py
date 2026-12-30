"""Organization-scoped document management business logic."""

import contextlib
import logging
import re
import uuid
from collections.abc import Iterable
from datetime import UTC, datetime
from typing import BinaryIO
from urllib.parse import quote

from fastapi import status
from sqlalchemy import delete, func, select
from sqlalchemy.exc import DBAPIError, IntegrityError, OperationalError
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.errors import AppError
from app.models.entities import Document, DocumentChunk, IngestionJob, User
from app.schemas.document import (
    DocumentChunkContextResponse,
    DocumentChunkListResponse,
    DocumentChunkResponse,
    DocumentDetailResponse,
    DocumentListResponse,
    DocumentRetryResponse,
    DocumentSummaryResponse,
    DocumentUploadResponse,
    IngestionJobSummaryResponse,
)
from app.services.document_validation import sanitize_display_filename, validate_and_store_upload
from app.services.storage import LocalDocumentStorage

logger = logging.getLogger(__name__)
_ACTIVE_JOB_STATUSES = ("queued", "running")
_DISPOSITION_UNSAFE_RE = re.compile(r'[\x00-\x1f\x7f"\\;]+')


def _utcnow() -> datetime:
    return datetime.now(UTC)


def _ensure_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def to_job_summary(job: IngestionJob) -> IngestionJobSummaryResponse:
    return IngestionJobSummaryResponse(
        id=job.id,
        document_id=job.document_id,
        job_type=job.job_type,  # type: ignore[arg-type]
        target_generation=job.target_generation,
        status=job.status,  # type: ignore[arg-type]
        attempt_count=job.attempt_count,
        max_attempts=job.max_attempts,
        error_code=job.error_code,
        error_message=job.error_message,
        next_run_at=_ensure_utc(job.next_run_at),
        started_at=_ensure_utc(job.started_at) if job.started_at is not None else None,
        finished_at=_ensure_utc(job.finished_at) if job.finished_at is not None else None,
        created_at=_ensure_utc(job.created_at),
        updated_at=_ensure_utc(job.updated_at),
    )


def to_document_summary(document: Document) -> DocumentSummaryResponse:
    return DocumentSummaryResponse(
        id=document.id,
        organization_id=document.organization_id,
        uploaded_by_user_id=document.uploaded_by_user_id,
        original_filename=document.original_filename,
        file_extension=document.file_extension,  # type: ignore[arg-type]
        mime_type=document.mime_type,
        size_bytes=document.size_bytes,
        content_hash=document.content_hash,
        status=document.status,  # type: ignore[arg-type]
        active_generation=document.active_generation,
        chunk_count=document.chunk_count,
        embedding_model=document.embedding_model,
        error_code=document.error_code,
        error_message=document.error_message,
        created_at=_ensure_utc(document.created_at),
        updated_at=_ensure_utc(document.updated_at),
        processed_at=_ensure_utc(document.processed_at) if document.processed_at else None,
    )


def _safe_delete_stored_file(
    storage: LocalDocumentStorage,
    storage_key: str,
    organization_id: uuid.UUID,
) -> None:
    try:
        storage.delete(storage_key, organization_id=organization_id)
    except Exception:
        logger.warning(
            "Failed to delete stored document file during cleanup",
            extra={"organization_id": str(organization_id)},
        )


def upload_document(
    db: Session,
    *,
    storage: LocalDocumentStorage,
    settings: Settings,
    organization_id: uuid.UUID,
    uploader: User,
    filename: str | None,
    content_type: str | None,
    chunks: Iterable[bytes],
) -> DocumentUploadResponse:
    """Validate, stream to disk, and atomically create Document + queued IngestionJob."""
    document_id = uuid.uuid4()
    validated = validate_and_store_upload(
        storage,
        organization_id=organization_id,
        document_id=document_id,
        filename=filename,
        content_type=content_type,
        chunks=chunks,
        max_upload_bytes=settings.document_max_upload_bytes,
        max_docx_uncompressed_bytes=settings.document_max_docx_uncompressed_bytes,
    )
    stored_file = validated.stored_file

    try:
        existing_id = db.scalar(
            select(Document.id).where(
                Document.organization_id == organization_id,
                Document.content_hash == stored_file.content_hash,
            )
        )
        if existing_id is not None:
            _safe_delete_stored_file(storage, stored_file.storage_key, organization_id)
            raise AppError(
                "A document with identical content already exists in this organization.",
                code="duplicate_document",
                status_code=status.HTTP_409_CONFLICT,
            )

        now = _utcnow()
        document = Document(
            id=document_id,
            organization_id=organization_id,
            uploaded_by_user_id=uploader.id,
            original_filename=validated.original_filename,
            file_extension=validated.file_extension,
            mime_type=validated.mime_type,
            size_bytes=stored_file.size_bytes,
            content_hash=stored_file.content_hash,
            storage_key=stored_file.storage_key,
            status="pending",
            active_generation=1,
            chunk_count=0,
            created_at=now,
            updated_at=now,
        )
        job = IngestionJob(
            organization_id=organization_id,
            document_id=document_id,
            job_type="ingest",
            target_generation=1,
            status="queued",
            attempt_count=0,
            max_attempts=settings.worker_max_attempts,
            next_run_at=now,
            created_at=now,
            updated_at=now,
        )
        db.add(document)
        db.flush()
        db.add(job)
        db.commit()
        db.refresh(document)
        db.refresh(job)
    except AppError:
        with contextlib.suppress(Exception):
            db.rollback()
        _safe_delete_stored_file(storage, stored_file.storage_key, organization_id)
        raise
    except IntegrityError as exc:
        db.rollback()
        _safe_delete_stored_file(storage, stored_file.storage_key, organization_id)
        raise AppError(
            "A document with identical content already exists in this organization.",
            code="duplicate_document",
            status_code=status.HTTP_409_CONFLICT,
        ) from exc
    except (OperationalError, DBAPIError, Exception) as exc:
        db.rollback()
        _safe_delete_stored_file(storage, stored_file.storage_key, organization_id)
        logger.exception(
            "Failed to persist uploaded document records",
            extra={"organization_id": str(organization_id), "document_id": str(document_id)},
        )
        raise AppError(
            "Unable to register uploaded document.",
            code="document_creation_failed",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        ) from exc

    logger.info(
        "Document uploaded and ingestion job queued",
        extra={
            "organization_id": str(organization_id),
            "document_id": str(document.id),
            "job_id": str(job.id),
            "file_extension": document.file_extension,
            "size_bytes": document.size_bytes,
        },
    )
    return DocumentUploadResponse(
        document=to_document_summary(document),
        job=to_job_summary(job),
    )


def list_documents(
    db: Session,
    *,
    organization_id: uuid.UUID,
    limit: int = 20,
    offset: int = 0,
    status_filter: str | None = None,
) -> DocumentListResponse:
    """List documents strictly scoped to `organization_id` with pagination."""
    conditions = [Document.organization_id == organization_id]
    if status_filter is not None:
        conditions.append(Document.status == status_filter)

    total = int(db.scalar(select(func.count(Document.id)).where(*conditions)) or 0)
    rows = list(
        db.scalars(
            select(Document)
            .where(*conditions)
            .order_by(Document.created_at.desc(), Document.id.desc())
            .offset(offset)
            .limit(limit)
        ).all()
    )
    return DocumentListResponse(
        items=[to_document_summary(doc) for doc in rows],
        total=total,
        limit=limit,
        offset=offset,
    )


def get_document_detail(
    db: Session,
    *,
    organization_id: uuid.UUID,
    document_id: uuid.UUID,
) -> DocumentDetailResponse:
    """Return safe document metadata and its latest ingestion job status."""
    document = db.scalar(
        select(Document).where(
            Document.id == document_id,
            Document.organization_id == organization_id,
        )
    )
    if document is None:
        raise AppError(
            "Document not found in this organization.",
            code="document_not_found",
            status_code=status.HTTP_404_NOT_FOUND,
        )

    latest_job = db.scalar(
        select(IngestionJob)
        .where(
            IngestionJob.organization_id == organization_id,
            IngestionJob.document_id == document_id,
        )
        .order_by(IngestionJob.created_at.desc(), IngestionJob.id.desc())
        .limit(1)
    )
    summary = to_document_summary(document)
    return DocumentDetailResponse(
        **summary.model_dump(),
        latest_job=to_job_summary(latest_job) if latest_job is not None else None,
    )


def retry_document_ingestion(
    db: Session,
    *,
    organization_id: uuid.UUID,
    document_id: uuid.UUID,
    settings: Settings,
) -> DocumentRetryResponse:
    """Re-queue ingestion for a failed document while preventing duplicate active jobs."""
    try:
        document = db.scalar(
            select(Document)
            .where(
                Document.id == document_id,
                Document.organization_id == organization_id,
            )
            .with_for_update()
        )
        if document is None:
            raise AppError(
                "Document not found in this organization.",
                code="document_not_found",
                status_code=status.HTTP_404_NOT_FOUND,
            )

        if document.status != "failed":
            raise AppError(
                "Only failed documents can be retried.",
                code="document_not_retryable",
                status_code=status.HTTP_409_CONFLICT,
            )

        active_job = db.scalar(
            select(IngestionJob.id).where(
                IngestionJob.organization_id == organization_id,
                IngestionJob.document_id == document_id,
                IngestionJob.status.in_(_ACTIVE_JOB_STATUSES),
            )
        )
        if active_job is not None:
            raise AppError(
                "An ingestion job is already queued or running for this document.",
                code="ingestion_job_already_active",
                status_code=status.HTTP_409_CONFLICT,
            )

        # Ensure retries start clean with zero partial chunks.
        db.execute(
            delete(DocumentChunk).where(
                DocumentChunk.organization_id == organization_id,
                DocumentChunk.document_id == document_id,
            )
        )

        now = _utcnow()
        document.status = "pending"
        document.active_generation = 1
        document.chunk_count = 0
        document.embedding_model = None
        document.error_code = None
        document.error_message = None
        document.processed_at = None
        document.updated_at = now

        job = IngestionJob(
            organization_id=organization_id,
            document_id=document.id,
            job_type="ingest",
            target_generation=1,
            status="queued",
            attempt_count=0,
            max_attempts=settings.worker_max_attempts,
            next_run_at=now,
            created_at=now,
            updated_at=now,
        )
        db.add(job)
        db.commit()
        db.refresh(document)
        db.refresh(job)
    except (OperationalError, IntegrityError, DBAPIError) as exc:
        db.rollback()
        logger.warning(
            "Database concurrency conflict while retrying document ingestion",
            extra={"organization_id": str(organization_id), "document_id": str(document_id)},
        )
        raise AppError(
            "Document retry could not be queued due to a concurrent request. Please retry.",
            code="document_conflict",
            status_code=status.HTTP_409_CONFLICT,
        ) from exc

    logger.info(
        "Document ingestion retry queued",
        extra={
            "organization_id": str(organization_id),
            "document_id": str(document.id),
            "job_id": str(job.id),
        },
    )
    return DocumentRetryResponse(
        document=to_document_summary(document),
        job=to_job_summary(job),
    )


def delete_document(
    db: Session,
    *,
    storage: LocalDocumentStorage,
    organization_id: uuid.UUID,
    document_id: uuid.UUID,
) -> None:
    """Delete a document (cascading chunks & jobs) and remove its file after commit."""
    storage_key: str | None = None
    try:
        document = db.scalar(
            select(Document)
            .where(
                Document.id == document_id,
                Document.organization_id == organization_id,
            )
            .with_for_update()
        )
        if document is None:
            raise AppError(
                "Document not found in this organization.",
                code="document_not_found",
                status_code=status.HTTP_404_NOT_FOUND,
            )
        storage_key = document.storage_key
        db.delete(document)
        db.commit()
    except (OperationalError, IntegrityError, DBAPIError) as exc:
        db.rollback()
        logger.warning(
            "Database concurrency conflict while deleting document",
            extra={"organization_id": str(organization_id), "document_id": str(document_id)},
        )
        raise AppError(
            "Document could not be deleted due to a concurrent request. Please retry.",
            code="document_conflict",
            status_code=status.HTTP_409_CONFLICT,
        ) from exc

    if storage_key is not None:
        _safe_delete_stored_file(storage, storage_key, organization_id)

    logger.info(
        "Document deleted",
        extra={"organization_id": str(organization_id), "document_id": str(document_id)},
    )


def to_chunk_response(chunk: DocumentChunk) -> DocumentChunkResponse:
    return DocumentChunkResponse(
        id=chunk.id,
        document_id=chunk.document_id,
        chunk_index=chunk.chunk_index,
        content=chunk.content,
        char_count=chunk.char_count,
        page_number=chunk.page_number,
        section_title=chunk.section_title,
        embedding_model=chunk.embedding_model,
        created_at=_ensure_utc(chunk.created_at),
    )


def _get_org_document_or_404(
    db: Session,
    *,
    organization_id: uuid.UUID,
    document_id: uuid.UUID,
) -> Document:
    document = db.scalar(
        select(Document).where(
            Document.id == document_id,
            Document.organization_id == organization_id,
        )
    )
    if document is None:
        raise AppError(
            "Document not found in this organization.",
            code="document_not_found",
            status_code=status.HTTP_404_NOT_FOUND,
        )
    return document


def list_document_chunks(
    db: Session,
    *,
    organization_id: uuid.UUID,
    document_id: uuid.UUID,
    limit: int = 20,
    offset: int = 0,
) -> DocumentChunkListResponse:
    """List paginated active-generation chunks for a tenant-scoped document."""
    document = _get_org_document_or_404(
        db,
        organization_id=organization_id,
        document_id=document_id,
    )
    if document.status != "ready":
        # Never expose partial ingestion or staging reindex chunks on non-ready documents.
        return DocumentChunkListResponse(
            document_id=document.id,
            original_filename=document.original_filename,
            document_status=document.status,  # type: ignore[arg-type]
            active_generation=document.active_generation,
            items=[],
            total=0,
            limit=limit,
            offset=offset,
        )

    conditions = (
        DocumentChunk.organization_id == organization_id,
        DocumentChunk.document_id == document.id,
        DocumentChunk.generation == document.active_generation,
    )
    total = int(db.scalar(select(func.count(DocumentChunk.id)).where(*conditions)) or 0)
    rows = list(
        db.scalars(
            select(DocumentChunk)
            .where(*conditions)
            .order_by(DocumentChunk.chunk_index.asc())
            .offset(offset)
            .limit(limit)
        ).all()
    )
    return DocumentChunkListResponse(
        document_id=document.id,
        original_filename=document.original_filename,
        document_status=document.status,  # type: ignore[arg-type]
        active_generation=document.active_generation,
        items=[to_chunk_response(row) for row in rows],
        total=total,
        limit=limit,
        offset=offset,
    )


def get_document_chunk_context(
    db: Session,
    *,
    organization_id: uuid.UUID,
    document_id: uuid.UUID,
    chunk_id: uuid.UUID,
    context_window: int = 1,
) -> DocumentChunkContextResponse:
    """Return one active-generation chunk plus bounded adjacent chunks from the same doc."""
    document = _get_org_document_or_404(
        db,
        organization_id=organization_id,
        document_id=document_id,
    )
    if document.status != "ready":
        raise AppError(
            "Chunk not found in this document.",
            code="chunk_not_found",
            status_code=status.HTTP_404_NOT_FOUND,
        )

    safe_window = max(0, min(context_window, 3))
    target = db.scalar(
        select(DocumentChunk).where(
            DocumentChunk.id == chunk_id,
            DocumentChunk.organization_id == organization_id,
            DocumentChunk.document_id == document.id,
            DocumentChunk.generation == document.active_generation,
        )
    )
    if target is None:
        raise AppError(
            "Chunk not found in this document.",
            code="chunk_not_found",
            status_code=status.HTTP_404_NOT_FOUND,
        )

    lower = max(0, target.chunk_index - safe_window)
    upper = target.chunk_index + safe_window
    neighbors = list(
        db.scalars(
            select(DocumentChunk)
            .where(
                DocumentChunk.organization_id == organization_id,
                DocumentChunk.document_id == document.id,
                DocumentChunk.generation == document.active_generation,
                DocumentChunk.chunk_index >= lower,
                DocumentChunk.chunk_index <= upper,
            )
            .order_by(DocumentChunk.chunk_index.asc())
        ).all()
    )
    before = [to_chunk_response(c) for c in neighbors if c.chunk_index < target.chunk_index]
    after = [to_chunk_response(c) for c in neighbors if c.chunk_index > target.chunk_index]
    return DocumentChunkContextResponse(
        document_id=document.id,
        original_filename=document.original_filename,
        document_status=document.status,  # type: ignore[arg-type]
        active_generation=document.active_generation,
        target_chunk=to_chunk_response(target),
        before=before,
        after=after,
    )


def build_safe_content_disposition(raw_filename: str | None) -> str:
    """Build an RFC 5987 `attachment` Content-Disposition header immune to header injection."""
    cleaned = sanitize_display_filename(raw_filename)
    cleaned = _DISPOSITION_UNSAFE_RE.sub("_", cleaned).strip()
    if not cleaned or cleaned in (".", ".."):
        cleaned = "document"
    ascii_fallback = "".join(ch if 32 <= ord(ch) <= 126 else "_" for ch in cleaned).strip(". ")
    if not ascii_fallback:
        ascii_fallback = "document"
    ascii_fallback = ascii_fallback[:180]
    utf8_encoded = quote(cleaned, safe="")
    return f"attachment; filename=\"{ascii_fallback}\"; filename*=UTF-8''{utf8_encoded}"


def open_document_download(
    db: Session,
    *,
    storage: LocalDocumentStorage,
    organization_id: uuid.UUID,
    document_id: uuid.UUID,
) -> tuple[Document, BinaryIO, int]:
    """Authorize tenant scope and open a document via safe `O_NOFOLLOW` descriptor."""
    document = _get_org_document_or_404(
        db,
        organization_id=organization_id,
        document_id=document_id,
    )
    handle, size_bytes = storage.open_read_handle(
        document.storage_key,
        organization_id=organization_id,
    )
    return document, handle, size_bytes
