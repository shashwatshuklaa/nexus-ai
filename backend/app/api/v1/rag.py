"""Organization-scoped vector retrieval and grounded RAG endpoints."""

import uuid

from fastapi import APIRouter, Depends, Request
from sqlalchemy.orm import Session

from app.api.deps import check_user_rate_limit, get_app_settings, require_org_permission
from app.core.config import Settings
from app.core.metrics import AppMetrics
from app.core.permissions import Permission
from app.db.session import get_db
from app.models.entities import OrganizationMembership
from app.schemas.rag import RagAskResponse, RagQueryRequest, RagSearchResponse
from app.services.ollama import OllamaService
from app.services.rag import ask_knowledge_base, search_knowledge_base

router = APIRouter(prefix="/organizations/{organization_id}/rag", tags=["rag"])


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
        metrics=metrics,
    )
