"""Document metadata and ingestion job API schemas (never exposes storage paths)."""

import uuid
from datetime import datetime
from typing import Literal

from pydantic import BaseModel

DocumentExtension = Literal["pdf", "docx", "txt", "md"]
DocumentStatus = Literal["pending", "processing", "ready", "failed"]
IngestionJobType = Literal["ingest", "reindex"]
IngestionJobStatus = Literal["queued", "running", "succeeded", "failed", "cancelled"]


class IngestionJobSummaryResponse(BaseModel):
    """Safe status view of an asynchronous ingestion job."""

    id: uuid.UUID
    document_id: uuid.UUID
    job_type: IngestionJobType
    target_generation: int | None = None
    status: IngestionJobStatus
    attempt_count: int
    max_attempts: int
    error_code: str | None = None
    error_message: str | None = None
    next_run_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None
    created_at: datetime
    updated_at: datetime


class DocumentSummaryResponse(BaseModel):
    """Safe organization-scoped document metadata (no filesystem paths or storage keys)."""

    id: uuid.UUID
    organization_id: uuid.UUID
    uploaded_by_user_id: uuid.UUID | None = None
    original_filename: str
    file_extension: DocumentExtension
    mime_type: str
    size_bytes: int
    content_hash: str
    status: DocumentStatus
    active_generation: int = 1
    chunk_count: int
    embedding_model: str | None = None
    error_code: str | None = None
    error_message: str | None = None
    created_at: datetime
    updated_at: datetime
    processed_at: datetime | None = None


class DocumentDetailResponse(DocumentSummaryResponse):
    """Document metadata enriched with the latest ingestion job summary."""

    latest_job: IngestionJobSummaryResponse | None = None


class DocumentUploadResponse(BaseModel):
    """Accepted upload response containing created document and queued job identifiers."""

    document: DocumentSummaryResponse
    job: IngestionJobSummaryResponse


class DocumentRetryResponse(BaseModel):
    """Accepted retry response containing updated document and new queued job."""

    document: DocumentSummaryResponse
    job: IngestionJobSummaryResponse


class DocumentListResponse(BaseModel):
    """Paginated organization-scoped document listing."""

    items: list[DocumentSummaryResponse]
    total: int
    limit: int
    offset: int


class DocumentChunkResponse(BaseModel):
    """Active-generation document chunk view (never exposes embeddings or storage keys)."""

    id: uuid.UUID
    document_id: uuid.UUID
    chunk_index: int
    content: str
    char_count: int
    page_number: int | None = None
    section_title: str | None = None
    embedding_model: str
    created_at: datetime


class DocumentChunkListResponse(BaseModel):
    """Paginated active-generation chunks for one organization-scoped document."""

    document_id: uuid.UUID
    original_filename: str
    document_status: DocumentStatus
    active_generation: int
    items: list[DocumentChunkResponse]
    total: int
    limit: int
    offset: int


class DocumentChunkContextResponse(BaseModel):
    """Selected active-generation chunk with bounded adjacent context."""

    document_id: uuid.UUID
    original_filename: str
    document_status: DocumentStatus
    active_generation: int
    target_chunk: DocumentChunkResponse
    before: list[DocumentChunkResponse]
    after: list[DocumentChunkResponse]
