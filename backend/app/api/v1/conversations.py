"""Authenticated, private user-owned conversation management and feedback endpoints."""

import uuid

from fastapi import APIRouter, Depends, Query, status
from sqlalchemy.orm import Session

from app.api.deps import check_user_rate_limit, get_current_user, require_org_permission
from app.core.permissions import Permission
from app.db.session import get_db
from app.models.entities import OrganizationMembership, User
from app.schemas.conversation import (
    MAX_CONVERSATIONS_PAGE_SIZE,
    MAX_MESSAGES_PAGE_SIZE,
    ConversationCreateRequest,
    ConversationDetailResponse,
    ConversationListResponse,
    ConversationMessageResponse,
    ConversationSummaryResponse,
    ConversationUpdateRequest,
    MessageFeedbackRequest,
)
from app.services.conversations import (
    create_conversation,
    delete_conversation,
    get_conversation_detail,
    list_conversations,
    rename_conversation,
    set_message_feedback,
)

router = APIRouter(
    prefix="/organizations/{organization_id}/conversations",
    tags=["conversations"],
)


@router.post(
    "",
    response_model=ConversationSummaryResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a new private conversation owned by the current user",
    dependencies=[Depends(check_user_rate_limit("conv_write"))],
)
def create_org_conversation(
    organization_id: uuid.UUID,
    payload: ConversationCreateRequest,
    current_user: User = Depends(get_current_user),
    _membership: OrganizationMembership = Depends(
        require_org_permission(Permission.KNOWLEDGE_READ)
    ),
    db: Session = Depends(get_db),
) -> ConversationSummaryResponse:
    return create_conversation(
        db,
        organization_id=organization_id,
        user_id=current_user.id,
        title=payload.title,
    )


@router.get(
    "",
    response_model=ConversationListResponse,
    summary="List the current user's private conversations within an organization",
    dependencies=[Depends(check_user_rate_limit("conv_read", max_requests_multiplier=3))],
)
def list_org_conversations(
    organization_id: uuid.UUID,
    limit: int = Query(default=20, ge=1, le=MAX_CONVERSATIONS_PAGE_SIZE),
    offset: int = Query(default=0, ge=0),
    current_user: User = Depends(get_current_user),
    _membership: OrganizationMembership = Depends(
        require_org_permission(Permission.KNOWLEDGE_READ)
    ),
    db: Session = Depends(get_db),
) -> ConversationListResponse:
    return list_conversations(
        db,
        organization_id=organization_id,
        user_id=current_user.id,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/{conversation_id}",
    response_model=ConversationDetailResponse,
    summary="Retrieve an owned conversation and its paginated messages",
    dependencies=[Depends(check_user_rate_limit("conv_read", max_requests_multiplier=3))],
)
def get_org_conversation_detail(
    organization_id: uuid.UUID,
    conversation_id: uuid.UUID,
    limit: int = Query(default=50, ge=1, le=MAX_MESSAGES_PAGE_SIZE),
    offset: int = Query(default=0, ge=0),
    current_user: User = Depends(get_current_user),
    _membership: OrganizationMembership = Depends(
        require_org_permission(Permission.KNOWLEDGE_READ)
    ),
    db: Session = Depends(get_db),
) -> ConversationDetailResponse:
    return get_conversation_detail(
        db,
        organization_id=organization_id,
        user_id=current_user.id,
        conversation_id=conversation_id,
        limit=limit,
        offset=offset,
    )


@router.patch(
    "/{conversation_id}",
    response_model=ConversationSummaryResponse,
    summary="Rename an owned conversation",
    dependencies=[Depends(check_user_rate_limit("conv_write"))],
)
def rename_org_conversation(
    organization_id: uuid.UUID,
    conversation_id: uuid.UUID,
    payload: ConversationUpdateRequest,
    current_user: User = Depends(get_current_user),
    _membership: OrganizationMembership = Depends(
        require_org_permission(Permission.KNOWLEDGE_READ)
    ),
    db: Session = Depends(get_db),
) -> ConversationSummaryResponse:
    return rename_conversation(
        db,
        organization_id=organization_id,
        user_id=current_user.id,
        conversation_id=conversation_id,
        title=payload.title,
    )


@router.delete(
    "/{conversation_id}",
    summary="Delete an owned conversation and all of its messages",
    dependencies=[Depends(check_user_rate_limit("conv_write"))],
)
def delete_org_conversation(
    organization_id: uuid.UUID,
    conversation_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    _membership: OrganizationMembership = Depends(
        require_org_permission(Permission.KNOWLEDGE_READ)
    ),
    db: Session = Depends(get_db),
) -> dict[str, str]:
    delete_conversation(
        db,
        organization_id=organization_id,
        user_id=current_user.id,
        conversation_id=conversation_id,
    )
    return {"message": "Conversation deleted."}


@router.put(
    "/{conversation_id}/messages/{message_id}/feedback",
    response_model=ConversationMessageResponse,
    summary="Submit, update, or clear owner feedback on an assistant message",
    dependencies=[Depends(check_user_rate_limit("conv_write"))],
)
def update_assistant_message_feedback(
    organization_id: uuid.UUID,
    conversation_id: uuid.UUID,
    message_id: uuid.UUID,
    payload: MessageFeedbackRequest,
    current_user: User = Depends(get_current_user),
    _membership: OrganizationMembership = Depends(
        require_org_permission(Permission.KNOWLEDGE_READ)
    ),
    db: Session = Depends(get_db),
) -> ConversationMessageResponse:
    return set_message_feedback(
        db,
        organization_id=organization_id,
        user_id=current_user.id,
        conversation_id=conversation_id,
        message_id=message_id,
        feedback=payload.feedback,
    )
