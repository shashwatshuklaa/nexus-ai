"""Organization-scoped document upload, listing, detail, retry, and deletion endpoints."""

import uuid
from collections.abc import Iterator
from typing import Literal

from fastapi import APIRouter, Depends, File, Query, Request, UploadFile, status
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from app.api.deps import (
    check_user_rate_limit,
    get_app_settings,
    get_current_user,
    require_org_permission,
)
from app.core.config import Settings
from app.core.permissions import Permission
from app.db.session import get_db
from app.models.entities import OrganizationMembership, User
from app.schemas.document import (
    DocumentChunkContextResponse,
    DocumentChunkListResponse,
    DocumentDetailResponse,
    DocumentListResponse,
    DocumentRetryResponse,
    DocumentUploadResponse,
)
from app.schemas.organization import MessageResponse
from app.services.documents import (
    build_safe_content_disposition,
    delete_document,
    get_document_chunk_context,
    get_document_detail,
    list_document_chunks,
    list_documents,
    open_document_download,
    retry_document_ingestion,
    upload_document,
)
from app.services.storage import LocalDocumentStorage

router = APIRouter(prefix="/organizations/{organization_id}/documents", tags=["documents"])
_UPLOAD_STREAM_CHUNK_BYTES = 64 * 1024
_DOWNLOAD_STREAM_CHUNK_BYTES = 64 * 1024


def get_document_storage(request: Request) -> LocalDocumentStorage:
    return request.app.state.document_storage


def _iter_upload_chunks(upload_file: UploadFile) -> Iterator[bytes]:
    while True:
        chunk = upload_file.file.read(_UPLOAD_STREAM_CHUNK_BYTES)
        if not chunk:
            break
        yield chunk


@router.post(
    "",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Upload a document and queue asynchronous ingestion",
    dependencies=[Depends(check_user_rate_limit("doc_upload"))],
)
def upload_org_document(
    organization_id: uuid.UUID,
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
    _membership: OrganizationMembership = Depends(
        require_org_permission(Permission.KNOWLEDGE_WRITE)
    ),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_app_settings),
    storage: LocalDocumentStorage = Depends(get_document_storage),
) -> DocumentUploadResponse:
    try:
        return upload_document(
            db,
            storage=storage,
            settings=settings,
            organization_id=organization_id,
            uploader=current_user,
            filename=file.filename,
            content_type=file.content_type,
            chunks=_iter_upload_chunks(file),
        )
    finally:
        file.file.close()


@router.get(
    "",
    response_model=DocumentListResponse,
    summary="List organization documents (paginated)",
    dependencies=[Depends(check_user_rate_limit("doc_read", max_requests_multiplier=3))],
)
def list_org_documents(
    organization_id: uuid.UUID,
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    status_filter: Literal["pending", "processing", "ready", "failed"] | None = Query(
        default=None, alias="status"
    ),
    _membership: OrganizationMembership = Depends(
        require_org_permission(Permission.KNOWLEDGE_READ)
    ),
    db: Session = Depends(get_db),
) -> DocumentListResponse:
    return list_documents(
        db,
        organization_id=organization_id,
        limit=limit,
        offset=offset,
        status_filter=status_filter,
    )


@router.get(
    "/{document_id}",
    response_model=DocumentDetailResponse,
    summary="Get document metadata and latest ingestion job status",
    dependencies=[Depends(check_user_rate_limit("doc_read", max_requests_multiplier=3))],
)
def get_org_document(
    organization_id: uuid.UUID,
    document_id: uuid.UUID,
    _membership: OrganizationMembership = Depends(
        require_org_permission(Permission.KNOWLEDGE_READ)
    ),
    db: Session = Depends(get_db),
) -> DocumentDetailResponse:
    return get_document_detail(
        db,
        organization_id=organization_id,
        document_id=document_id,
    )


@router.get(
    "/{document_id}/chunks",
    response_model=DocumentChunkListResponse,
    summary="List paginated active-generation chunks for an organization document",
    dependencies=[Depends(check_user_rate_limit("doc_read", max_requests_multiplier=3))],
)
def list_org_document_chunks(
    organization_id: uuid.UUID,
    document_id: uuid.UUID,
    limit: int = Query(default=20, ge=1, le=50),
    offset: int = Query(default=0, ge=0),
    _membership: OrganizationMembership = Depends(
        require_org_permission(Permission.KNOWLEDGE_READ)
    ),
    db: Session = Depends(get_db),
) -> DocumentChunkListResponse:
    return list_document_chunks(
        db,
        organization_id=organization_id,
        document_id=document_id,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/{document_id}/chunks/{chunk_id}",
    response_model=DocumentChunkContextResponse,
    summary="Inspect an active-generation chunk with bounded adjacent context",
    dependencies=[Depends(check_user_rate_limit("doc_read", max_requests_multiplier=3))],
)
def get_org_document_chunk_context(
    organization_id: uuid.UUID,
    document_id: uuid.UUID,
    chunk_id: uuid.UUID,
    context_window: int = Query(default=1, ge=0, le=3),
    _membership: OrganizationMembership = Depends(
        require_org_permission(Permission.KNOWLEDGE_READ)
    ),
    db: Session = Depends(get_db),
) -> DocumentChunkContextResponse:
    return get_document_chunk_context(
        db,
        organization_id=organization_id,
        document_id=document_id,
        chunk_id=chunk_id,
        context_window=context_window,
    )


@router.get(
    "/{document_id}/download",
    summary="Safely download an uploaded document as an attachment",
    dependencies=[Depends(check_user_rate_limit("doc_download"))],
)
def download_org_document(
    organization_id: uuid.UUID,
    document_id: uuid.UUID,
    _membership: OrganizationMembership = Depends(
        require_org_permission(Permission.KNOWLEDGE_READ)
    ),
    db: Session = Depends(get_db),
    storage: LocalDocumentStorage = Depends(get_document_storage),
) -> StreamingResponse:
    document, handle, size_bytes = open_document_download(
        db,
        storage=storage,
        organization_id=organization_id,
        document_id=document_id,
    )

    def _stream_file() -> Iterator[bytes]:
        try:
            while True:
                chunk = handle.read(_DOWNLOAD_STREAM_CHUNK_BYTES)
                if not chunk:
                    break
                yield chunk
        finally:
            handle.close()

    headers = {
        "Content-Disposition": build_safe_content_disposition(document.original_filename),
        "Content-Length": str(size_bytes),
        "X-Content-Type-Options": "nosniff",
        "X-Download-Options": "noopen",
    }
    # Always serve as octet-stream attachment so untrusted documents never execute inline.
    return StreamingResponse(
        _stream_file(),
        media_type="application/octet-stream",
        headers=headers,
    )


@router.post(
    "/{document_id}/retry",
    response_model=DocumentRetryResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Retry ingestion for a failed document",
    dependencies=[Depends(check_user_rate_limit("doc_retry"))],
)
def retry_org_document(
    organization_id: uuid.UUID,
    document_id: uuid.UUID,
    _membership: OrganizationMembership = Depends(
        require_org_permission(Permission.KNOWLEDGE_WRITE)
    ),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_app_settings),
) -> DocumentRetryResponse:
    return retry_document_ingestion(
        db,
        organization_id=organization_id,
        document_id=document_id,
        settings=settings,
    )


@router.delete(
    "/{document_id}",
    response_model=MessageResponse,
    summary="Delete a document, its chunks, jobs, and stored file",
    dependencies=[Depends(check_user_rate_limit("doc_delete"))],
)
def delete_org_document(
    organization_id: uuid.UUID,
    document_id: uuid.UUID,
    _membership: OrganizationMembership = Depends(
        require_org_permission(Permission.KNOWLEDGE_WRITE)
    ),
    db: Session = Depends(get_db),
    storage: LocalDocumentStorage = Depends(get_document_storage),
) -> MessageResponse:
    delete_document(
        db,
        storage=storage,
        organization_id=organization_id,
        document_id=document_id,
    )
    return MessageResponse(message="Document deleted.")
