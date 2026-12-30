"""Organization-scoped document upload, listing, detail, retry, and deletion endpoints."""

import uuid
from collections.abc import Iterator
from typing import Literal

from fastapi import APIRouter, Depends, File, Query, Request, UploadFile, status
from sqlalchemy.orm import Session

from app.api.deps import check_user_rate_limit, get_app_settings, require_org_permission
from app.core.config import Settings
from app.core.permissions import Permission
from app.db.session import get_db
from app.models.entities import OrganizationMembership, User
from app.schemas.document import (
    DocumentDetailResponse,
    DocumentListResponse,
    DocumentRetryResponse,
    DocumentUploadResponse,
)
from app.schemas.organization import MessageResponse
from app.services.documents import (
    delete_document,
    get_document_detail,
    list_documents,
    retry_document_ingestion,
    upload_document,
)
from app.services.storage import LocalDocumentStorage

router = APIRouter(prefix="/organizations/{organization_id}/documents", tags=["documents"])
_UPLOAD_STREAM_CHUNK_BYTES = 64 * 1024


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
    membership: OrganizationMembership = Depends(
        require_org_permission(Permission.KNOWLEDGE_WRITE)
    ),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_app_settings),
    storage: LocalDocumentStorage = Depends(get_document_storage),
) -> DocumentUploadResponse:
    # Load uploader record bound to the verified membership.
    uploader = db.get(User, membership.user_id)
    try:
        return upload_document(
            db,
            storage=storage,
            settings=settings,
            organization_id=organization_id,
            uploader=uploader,  # type: ignore[arg-type]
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
