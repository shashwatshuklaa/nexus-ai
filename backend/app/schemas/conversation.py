"""Request and response schemas for private persistent RAG conversations and feedback."""

import uuid
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.schemas.rag import RagCitation

MAX_CONVERSATION_TITLE_CHARS = 160
MAX_CONVERSATIONS_PAGE_SIZE = 50
MAX_MESSAGES_PAGE_SIZE = 100
MessageRole = Literal["user", "assistant"]
VerificationStatus = Literal[
    "not_applicable",
    "verified",
    "insufficient_evidence",
    "unverified",
]
MessageFeedback = Literal["helpful", "not_helpful"]


def normalize_title(raw: str) -> str:
    cleaned = " ".join(raw.replace("\x00", " ").split()).strip()
    if not cleaned:
        raise ValueError("Conversation title must not be empty.")
    if len(cleaned) > MAX_CONVERSATION_TITLE_CHARS:
        raise ValueError(
            f"Conversation title must not exceed {MAX_CONVERSATION_TITLE_CHARS} characters."
        )
    return cleaned


class ConversationCreateRequest(BaseModel):
    """Payload to create a new private conversation in the active organization."""

    model_config = ConfigDict(extra="forbid")

    title: str | None = Field(default=None, max_length=MAX_CONVERSATION_TITLE_CHARS)

    @field_validator("title")
    @classmethod
    def validate_title(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return normalize_title(value)


class ConversationUpdateRequest(BaseModel):
    """Payload to rename an existing owned conversation."""

    model_config = ConfigDict(extra="forbid")

    title: str = Field(..., min_length=1, max_length=MAX_CONVERSATION_TITLE_CHARS)

    @field_validator("title")
    @classmethod
    def validate_title(cls, value: str) -> str:
        return normalize_title(value)


class MessageFeedbackRequest(BaseModel):
    """Owner-only feedback update for an assistant message (`null` clears feedback)."""

    model_config = ConfigDict(extra="forbid")

    feedback: MessageFeedback | None = None


class ConversationSummaryResponse(BaseModel):
    """Lightweight conversation listing item scoped strictly to `(organization_id, user_id)`."""

    id: uuid.UUID
    organization_id: uuid.UUID
    user_id: uuid.UUID
    title: str
    message_count: int
    last_message_preview: str | None = None
    created_at: datetime
    updated_at: datetime


class ConversationListResponse(BaseModel):
    """Paginated list of the current user's private conversations in an organization."""

    items: list[ConversationSummaryResponse]
    total: int
    limit: int
    offset: int


class ConversationMessageResponse(BaseModel):
    """Persisted user or validated assistant message (never exposes embeddings/paths)."""

    id: uuid.UUID
    conversation_id: uuid.UUID
    role: MessageRole
    sequence_number: int
    content: str
    verification_status: VerificationStatus
    insufficient_evidence: bool
    replaced: bool
    citations: list[RagCitation]
    model: str | None = None
    retrieved_count: int | None = None
    feedback: MessageFeedback | None = None
    feedback_updated_at: datetime | None = None
    created_at: datetime


class ConversationDetailResponse(BaseModel):
    """Conversation metadata with deterministically ordered paginated messages."""

    conversation: ConversationSummaryResponse
    items: list[ConversationMessageResponse]
    total: int
    limit: int
    offset: int
