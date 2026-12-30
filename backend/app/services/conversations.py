"""Private user-owned conversation persistence, multi-turn history, and feedback service.

Privacy invariant:
- Every conversation belongs strictly to `(organization_id, user_id)`.
- Organization roles (including `admin`) do NOT grant visibility into another user's
  conversations or message feedback.
- All missing/foreign/cross-user lookups return a uniform `404 conversation_not_found`
  so IDs cannot be probed across users or tenants.
"""

from __future__ import annotations

import logging
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime

from fastapi import status
from pydantic import ValidationError
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session

from app.core.errors import AppError
from app.models.entities import Conversation, ConversationMessage
from app.schemas.conversation import (
    MAX_CONVERSATION_TITLE_CHARS,
    MAX_CONVERSATIONS_PAGE_SIZE,
    MAX_MESSAGES_PAGE_SIZE,
    ConversationDetailResponse,
    ConversationListResponse,
    ConversationMessageResponse,
    ConversationSummaryResponse,
    MessageFeedback,
)
from app.schemas.rag import (
    MAX_RAG_QUESTION_CHARS,
    AskVerificationStatus,
    RagCitation,
)

logger = logging.getLogger(__name__)

DEFAULT_CONVERSATION_TITLE = "New conversation"
MAX_AUTO_TITLE_CHARS = 80
MAX_PREVIEW_CHARS = 120
MAX_ASSISTANT_MESSAGE_CHARS = 16_000
PERSISTENCE_FAILURE_MESSAGE = (
    "The answer was generated, but could not be saved to conversation history."
)


@dataclass(frozen=True, slots=True)
class PersistedExchangeResult:
    """Result returned by atomic `(user, assistant)` persistence after RAG validation."""

    persisted: bool
    conversation_id: uuid.UUID | None = None
    conversation_title: str | None = None
    user_message_id: uuid.UUID | None = None
    assistant_message_id: uuid.UUID | None = None
    answer: str | None = None
    citations: list[RagCitation] | None = None
    insufficient_evidence: bool | None = None
    verified: bool | None = None
    verification_status: AskVerificationStatus | None = None
    replaced: bool | None = None
    model: str | None = None
    retrieved_count: int | None = None
    persistence_error: str | None = None
    reused_existing: bool = False


def derive_conversation_title(question: str) -> str:
    """Derive a clean, bounded conversation title from an initial user question."""
    compact = " ".join(question.replace("\x00", " ").split()).strip()
    if not compact:
        return DEFAULT_CONVERSATION_TITLE
    if len(compact) <= MAX_AUTO_TITLE_CHARS:
        return compact[:MAX_CONVERSATION_TITLE_CHARS]
    sliced = compact[:MAX_AUTO_TITLE_CHARS]
    last_space = sliced.rfind(" ")
    if last_space >= MAX_AUTO_TITLE_CHARS // 2:
        sliced = sliced[:last_space]
    return sliced.rstrip(" ,;:") + "…"


def _truncate_preview(content: str) -> str:
    compact = " ".join(content.split()).strip()
    if len(compact) <= MAX_PREVIEW_CHARS:
        return compact
    sliced = compact[:MAX_PREVIEW_CHARS]
    last_space = sliced.rfind(" ")
    if last_space >= MAX_PREVIEW_CHARS // 2:
        sliced = sliced[:last_space]
    return sliced.rstrip(" ,;:") + "…"


def compute_verification_status(
    *,
    insufficient_evidence: bool,
    citations: Sequence[RagCitation],
) -> AskVerificationStatus:
    """Compute canonical persisted verification status from validated RAG outputs."""
    if not insufficient_evidence and citations:
        return "verified"
    if insufficient_evidence and not citations:
        return "insufficient_evidence"
    return "unverified"


def _parse_citations_json(raw: object) -> list[RagCitation]:
    if not raw or not isinstance(raw, list):
        return []
    parsed: list[RagCitation] = []
    for item in raw:
        try:
            parsed.append(RagCitation.model_validate(item))
        except ValidationError:
            logger.warning("Skipped malformed persisted citation entry during serialization")
    return parsed


def to_message_response(msg: ConversationMessage) -> ConversationMessageResponse:
    return ConversationMessageResponse(
        id=msg.id,
        conversation_id=msg.conversation_id,
        role=msg.role,  # type: ignore[arg-type]
        sequence_number=msg.sequence_number,
        content=msg.content,
        verification_status=msg.verification_status,  # type: ignore[arg-type]
        insufficient_evidence=msg.insufficient_evidence,
        replaced=msg.replaced,
        citations=_parse_citations_json(msg.citations_json),
        model=msg.model,
        retrieved_count=msg.retrieved_count,
        feedback=msg.feedback,  # type: ignore[arg-type]
        feedback_updated_at=msg.feedback_updated_at,
        created_at=msg.created_at,
    )


def _get_owned_conversation_or_404(
    db: Session,
    *,
    organization_id: uuid.UUID,
    user_id: uuid.UUID,
    conversation_id: uuid.UUID,
    for_update: bool = False,
) -> Conversation:
    stmt = select(Conversation).where(
        Conversation.id == conversation_id,
        Conversation.organization_id == organization_id,
        Conversation.user_id == user_id,
    )
    if for_update and db.get_bind().dialect.name == "postgresql":
        stmt = stmt.with_for_update()
    conversation = db.scalar(stmt)
    if conversation is None:
        # Uniform 404 prevents probing conversations owned by other users or orgs.
        raise AppError(
            "Conversation not found in this organization.",
            code="conversation_not_found",
            status_code=status.HTTP_404_NOT_FOUND,
        )
    return conversation


def _build_summary(
    db: Session,
    conversation: Conversation,
) -> ConversationSummaryResponse:
    msg_count = int(
        db.scalar(
            select(func.count(ConversationMessage.id)).where(
                ConversationMessage.conversation_id == conversation.id,
                ConversationMessage.organization_id == conversation.organization_id,
                ConversationMessage.user_id == conversation.user_id,
            )
        )
        or 0
    )
    last_content = db.scalar(
        select(ConversationMessage.content)
        .where(
            ConversationMessage.conversation_id == conversation.id,
            ConversationMessage.organization_id == conversation.organization_id,
            ConversationMessage.user_id == conversation.user_id,
        )
        .order_by(ConversationMessage.sequence_number.desc())
        .limit(1)
    )
    return ConversationSummaryResponse(
        id=conversation.id,
        organization_id=conversation.organization_id,
        user_id=conversation.user_id,
        title=conversation.title,
        message_count=msg_count,
        last_message_preview=_truncate_preview(last_content) if last_content else None,
        created_at=conversation.created_at,
        updated_at=conversation.updated_at,
    )


def create_conversation(
    db: Session,
    *,
    organization_id: uuid.UUID,
    user_id: uuid.UUID,
    title: str | None = None,
) -> ConversationSummaryResponse:
    conversation = Conversation(
        organization_id=organization_id,
        user_id=user_id,
        title=title or DEFAULT_CONVERSATION_TITLE,
    )
    db.add(conversation)
    db.commit()
    db.refresh(conversation)
    return ConversationSummaryResponse(
        id=conversation.id,
        organization_id=conversation.organization_id,
        user_id=conversation.user_id,
        title=conversation.title,
        message_count=0,
        last_message_preview=None,
        created_at=conversation.created_at,
        updated_at=conversation.updated_at,
    )


def list_conversations(
    db: Session,
    *,
    organization_id: uuid.UUID,
    user_id: uuid.UUID,
    limit: int = 20,
    offset: int = 0,
) -> ConversationListResponse:
    safe_limit = max(1, min(limit, MAX_CONVERSATIONS_PAGE_SIZE))
    safe_offset = max(0, offset)
    base_filter = (
        Conversation.organization_id == organization_id,
        Conversation.user_id == user_id,
    )
    total = int(db.scalar(select(func.count(Conversation.id)).where(*base_filter)) or 0)
    conversations = list(
        db.scalars(
            select(Conversation)
            .where(*base_filter)
            .order_by(Conversation.updated_at.desc(), Conversation.id.desc())
            .limit(safe_limit)
            .offset(safe_offset)
        ).all()
    )
    if not conversations:
        return ConversationListResponse(
            items=[],
            total=total,
            limit=safe_limit,
            offset=safe_offset,
        )

    conv_ids = [c.id for c in conversations]
    count_rows = db.execute(
        select(
            ConversationMessage.conversation_id,
            func.count(ConversationMessage.id),
            func.max(ConversationMessage.sequence_number),
        )
        .where(
            ConversationMessage.organization_id == organization_id,
            ConversationMessage.user_id == user_id,
            ConversationMessage.conversation_id.in_(conv_ids),
        )
        .group_by(ConversationMessage.conversation_id)
    ).all()
    counts_by_conv: dict[uuid.UUID, int] = {}
    max_seq_by_conv: dict[uuid.UUID, int] = {}
    for cid, cnt, max_seq in count_rows:
        counts_by_conv[cid] = int(cnt)
        if max_seq is not None:
            max_seq_by_conv[cid] = int(max_seq)

    previews: dict[uuid.UUID, str] = {}
    if max_seq_by_conv:
        last_rows = db.execute(
            select(
                ConversationMessage.conversation_id,
                ConversationMessage.sequence_number,
                ConversationMessage.content,
            ).where(
                ConversationMessage.organization_id == organization_id,
                ConversationMessage.user_id == user_id,
                ConversationMessage.conversation_id.in_(list(max_seq_by_conv.keys())),
            )
        ).all()
        for cid, seq, content in last_rows:
            if max_seq_by_conv.get(cid) == seq:
                previews[cid] = _truncate_preview(content)

    items = [
        ConversationSummaryResponse(
            id=c.id,
            organization_id=c.organization_id,
            user_id=c.user_id,
            title=c.title,
            message_count=counts_by_conv.get(c.id, 0),
            last_message_preview=previews.get(c.id),
            created_at=c.created_at,
            updated_at=c.updated_at,
        )
        for c in conversations
    ]
    return ConversationListResponse(
        items=items,
        total=total,
        limit=safe_limit,
        offset=safe_offset,
    )


def get_conversation_detail(
    db: Session,
    *,
    organization_id: uuid.UUID,
    user_id: uuid.UUID,
    conversation_id: uuid.UUID,
    limit: int = 50,
    offset: int = 0,
) -> ConversationDetailResponse:
    safe_limit = max(1, min(limit, MAX_MESSAGES_PAGE_SIZE))
    safe_offset = max(0, offset)
    conversation = _get_owned_conversation_or_404(
        db,
        organization_id=organization_id,
        user_id=user_id,
        conversation_id=conversation_id,
    )
    msg_filter = (
        ConversationMessage.conversation_id == conversation.id,
        ConversationMessage.organization_id == organization_id,
        ConversationMessage.user_id == user_id,
    )
    total = int(db.scalar(select(func.count(ConversationMessage.id)).where(*msg_filter)) or 0)
    rows = list(
        db.scalars(
            select(ConversationMessage)
            .where(*msg_filter)
            .order_by(ConversationMessage.sequence_number.asc())
            .limit(safe_limit)
            .offset(safe_offset)
        ).all()
    )
    summary = _build_summary(db, conversation)
    return ConversationDetailResponse(
        conversation=summary,
        items=[to_message_response(row) for row in rows],
        total=total,
        limit=safe_limit,
        offset=safe_offset,
    )


def rename_conversation(
    db: Session,
    *,
    organization_id: uuid.UUID,
    user_id: uuid.UUID,
    conversation_id: uuid.UUID,
    title: str,
) -> ConversationSummaryResponse:
    conversation = _get_owned_conversation_or_404(
        db,
        organization_id=organization_id,
        user_id=user_id,
        conversation_id=conversation_id,
        for_update=True,
    )
    conversation.title = title
    conversation.updated_at = datetime.now(UTC)
    db.commit()
    db.refresh(conversation)
    return _build_summary(db, conversation)


def delete_conversation(
    db: Session,
    *,
    organization_id: uuid.UUID,
    user_id: uuid.UUID,
    conversation_id: uuid.UUID,
) -> None:
    conversation = _get_owned_conversation_or_404(
        db,
        organization_id=organization_id,
        user_id=user_id,
        conversation_id=conversation_id,
        for_update=True,
    )
    db.delete(conversation)
    db.commit()


def set_message_feedback(
    db: Session,
    *,
    organization_id: uuid.UUID,
    user_id: uuid.UUID,
    conversation_id: uuid.UUID,
    message_id: uuid.UUID,
    feedback: MessageFeedback | None,
) -> ConversationMessageResponse:
    # Ensure caller owns the conversation before checking message existence.
    _get_owned_conversation_or_404(
        db,
        organization_id=organization_id,
        user_id=user_id,
        conversation_id=conversation_id,
    )
    msg = db.scalar(
        select(ConversationMessage).where(
            ConversationMessage.id == message_id,
            ConversationMessage.conversation_id == conversation_id,
            ConversationMessage.organization_id == organization_id,
            ConversationMessage.user_id == user_id,
        )
    )
    if msg is None:
        raise AppError(
            "Message not found in this conversation.",
            code="message_not_found",
            status_code=status.HTTP_404_NOT_FOUND,
        )
    if msg.role != "assistant":
        raise AppError(
            "Feedback can only be submitted for assistant messages.",
            code="invalid_feedback_target",
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        )
    msg.feedback = feedback
    msg.feedback_updated_at = datetime.now(UTC) if feedback is not None else None
    db.commit()
    db.refresh(msg)
    return to_message_response(msg)


def verify_conversation_access(
    db: Session,
    *,
    organization_id: uuid.UUID,
    user_id: uuid.UUID,
    conversation_id: uuid.UUID,
) -> Conversation:
    """Validate that `conversation_id` belongs strictly to `(organization_id, user_id)`."""
    return _get_owned_conversation_or_404(
        db,
        organization_id=organization_id,
        user_id=user_id,
        conversation_id=conversation_id,
    )


def _build_exchange_result_from_rows(
    conversation: Conversation,
    rows: Sequence[ConversationMessage],
) -> PersistedExchangeResult | None:
    user_msg = next((r for r in rows if r.role == "user"), None)
    assistant_msg = next((r for r in rows if r.role == "assistant"), None)
    if user_msg is None or assistant_msg is None:
        return None
    citations = _parse_citations_json(assistant_msg.citations_json)
    v_status: AskVerificationStatus = (
        assistant_msg.verification_status  # type: ignore[assignment]
        if assistant_msg.verification_status in ("verified", "insufficient_evidence", "unverified")
        else "unverified"
    )
    return PersistedExchangeResult(
        persisted=True,
        conversation_id=conversation.id,
        conversation_title=conversation.title,
        user_message_id=user_msg.id,
        assistant_message_id=assistant_msg.id,
        answer=assistant_msg.content,
        citations=citations,
        insufficient_evidence=assistant_msg.insufficient_evidence,
        verified=v_status == "verified",
        verification_status=v_status,
        replaced=assistant_msg.replaced,
        model=assistant_msg.model,
        retrieved_count=assistant_msg.retrieved_count or 0,
        reused_existing=True,
    )


def find_existing_exchange(
    db: Session,
    *,
    organization_id: uuid.UUID,
    user_id: uuid.UUID,
    conversation_id: uuid.UUID,
    client_request_id: str,
) -> PersistedExchangeResult | None:
    """Return an already-persisted `(user, assistant)` exchange for idempotent retries."""
    conversation = _get_owned_conversation_or_404(
        db,
        organization_id=organization_id,
        user_id=user_id,
        conversation_id=conversation_id,
    )
    rows = list(
        db.scalars(
            select(ConversationMessage)
            .where(
                ConversationMessage.conversation_id == conversation.id,
                ConversationMessage.organization_id == organization_id,
                ConversationMessage.user_id == user_id,
                ConversationMessage.client_request_id == client_request_id,
            )
            .order_by(ConversationMessage.sequence_number.asc())
        ).all()
    )
    return _build_exchange_result_from_rows(conversation, rows)


def find_existing_first_turn_exchange(
    db: Session,
    *,
    organization_id: uuid.UUID,
    user_id: uuid.UUID,
    client_request_id: str,
) -> PersistedExchangeResult | None:
    """Return an already-persisted first-turn exchange scoped to `(org, user, request_id)`."""
    conversation = db.scalar(
        select(Conversation).where(
            Conversation.organization_id == organization_id,
            Conversation.user_id == user_id,
            Conversation.creation_request_id == client_request_id,
        )
    )
    if conversation is None:
        return None
    rows = list(
        db.scalars(
            select(ConversationMessage)
            .where(
                ConversationMessage.conversation_id == conversation.id,
                ConversationMessage.organization_id == organization_id,
                ConversationMessage.user_id == user_id,
                ConversationMessage.client_request_id == client_request_id,
            )
            .order_by(ConversationMessage.sequence_number.asc())
        ).all()
    )
    return _build_exchange_result_from_rows(conversation, rows)


def get_recent_conversation_history(
    db: Session,
    *,
    organization_id: uuid.UUID,
    user_id: uuid.UUID,
    conversation_id: uuid.UUID,
    max_messages: int,
    max_chars: int,
) -> list[dict[str, str]]:
    """Load bounded, validated multi-turn history in chronological order.

    Excludes unverified/replaced assistant messages (and their paired user prompt so
    rejected prompt-injection turns do not leak into subsequent turns) as well as
    insufficient-evidence assistant refusals.
    """
    if max_messages <= 0 or max_chars <= 0:
        return []
    _get_owned_conversation_or_404(
        db,
        organization_id=organization_id,
        user_id=user_id,
        conversation_id=conversation_id,
    )
    fetch_limit = max(max_messages * 4, 20)
    recent_desc = list(
        db.scalars(
            select(ConversationMessage)
            .where(
                ConversationMessage.conversation_id == conversation_id,
                ConversationMessage.organization_id == organization_id,
                ConversationMessage.user_id == user_id,
            )
            .order_by(ConversationMessage.sequence_number.desc())
            .limit(fetch_limit)
        ).all()
    )
    if not recent_desc:
        return []

    chronological = list(reversed(recent_desc))
    eligible: list[dict[str, str]] = []
    idx = 0
    while idx < len(chronological):
        current = chronological[idx]
        if current.role == "user":
            next_msg = chronological[idx + 1] if idx + 1 < len(chronological) else None
            if next_msg is not None and next_msg.role == "assistant":
                # Include the user prompt + assistant answer ONLY when assistant passed
                # verification cleanly (never unverified/replaced replies or refusals).
                if next_msg.verification_status == "verified" and not next_msg.replaced:
                    eligible.append({"role": "user", "content": current.content})
                    eligible.append({"role": "assistant", "content": next_msg.content})
                idx += 2
                continue
            eligible.append({"role": "user", "content": current.content})
            idx += 1
            continue
        if (
            current.role == "assistant"
            and current.verification_status == "verified"
            and not current.replaced
        ):
            eligible.append({"role": "assistant", "content": current.content})
        idx += 1

    # Keep the newest messages fitting strictly within both max_messages and max_chars.
    selected_reversed: list[dict[str, str]] = []
    used_chars = 0
    for item in reversed(eligible):
        if len(selected_reversed) >= max_messages:
            break
        cost = len(item["content"])
        if used_chars + cost > max_chars:
            if not selected_reversed:
                # Never drop history entirely if the latest single message slightly exceeds
                # budget: trim cleanly at a boundary.
                clipped = item["content"][:max_chars].rstrip()
                if clipped:
                    selected_reversed.append({"role": item["role"], "content": clipped})
            break
        selected_reversed.append(item)
        used_chars += cost
    selected_reversed.reverse()
    return selected_reversed


def persist_rag_exchange(
    db: Session,
    *,
    organization_id: uuid.UUID,
    user_id: uuid.UUID,
    conversation_id: uuid.UUID | None,
    client_request_id: str | None,
    question: str,
    answer: str,
    citations: Sequence[RagCitation],
    insufficient_evidence: bool,
    replaced: bool,
    model: str,
    retrieved_count: int,
) -> PersistedExchangeResult:
    """Atomically persist `(conversation?, user_msg, assistant_msg)` exactly once.

    Never throws on DB persistence failure after generation succeeded: instead rolls back
    and returns `persisted=False` with a sanitized `persistence_error`.
    """
    safe_question = question.strip()[:MAX_RAG_QUESTION_CHARS]
    safe_answer = answer.strip()[:MAX_ASSISTANT_MESSAGE_CHARS]
    if not safe_question or not safe_answer:
        return PersistedExchangeResult(
            persisted=False,
            persistence_error="Message content was empty and could not be saved.",
        )

    v_status = compute_verification_status(
        insufficient_evidence=insufficient_evidence,
        citations=citations,
    )
    stored_citations = (
        [c.model_dump(mode="json") for c in citations] if v_status == "verified" else None
    )

    try:
        if conversation_id is None:
            conversation = Conversation(
                organization_id=organization_id,
                user_id=user_id,
                creation_request_id=client_request_id,
                title=derive_conversation_title(safe_question),
            )
            db.add(conversation)
            db.flush()
        else:
            stmt = select(Conversation).where(
                Conversation.id == conversation_id,
                Conversation.organization_id == organization_id,
                Conversation.user_id == user_id,
            )
            if db.get_bind().dialect.name == "postgresql":
                stmt = stmt.with_for_update()
            conversation = db.scalar(stmt)
            if conversation is None:
                db.rollback()
                return PersistedExchangeResult(
                    persisted=False,
                    persistence_error=(
                        "Target conversation is no longer available; response was not saved."
                    ),
                )

        if client_request_id is not None:
            existing = list(
                db.scalars(
                    select(ConversationMessage)
                    .where(
                        ConversationMessage.conversation_id == conversation.id,
                        ConversationMessage.organization_id == organization_id,
                        ConversationMessage.user_id == user_id,
                        ConversationMessage.client_request_id == client_request_id,
                    )
                    .order_by(ConversationMessage.sequence_number.asc())
                ).all()
            )
            ex_user = next((m for m in existing if m.role == "user"), None)
            ex_asst = next((m for m in existing if m.role == "assistant"), None)
            if ex_user is not None and ex_asst is not None:
                db.rollback()
                return PersistedExchangeResult(
                    persisted=True,
                    conversation_id=conversation.id,
                    conversation_title=conversation.title,
                    user_message_id=ex_user.id,
                    assistant_message_id=ex_asst.id,
                    answer=ex_asst.content,
                    citations=_parse_citations_json(ex_asst.citations_json),
                    insufficient_evidence=ex_asst.insufficient_evidence,
                    verified=ex_asst.verification_status == "verified",
                    verification_status=ex_asst.verification_status,  # type: ignore[arg-type]
                    replaced=ex_asst.replaced,
                    model=ex_asst.model,
                    retrieved_count=ex_asst.retrieved_count or 0,
                    reused_existing=True,
                )

        max_seq = int(
            db.scalar(
                select(func.max(ConversationMessage.sequence_number)).where(
                    ConversationMessage.conversation_id == conversation.id
                )
            )
            or 0
        )
        user_msg = ConversationMessage(
            conversation_id=conversation.id,
            organization_id=organization_id,
            user_id=user_id,
            role="user",
            sequence_number=max_seq + 1,
            content=safe_question,
            client_request_id=client_request_id,
            verification_status="not_applicable",
            insufficient_evidence=False,
            replaced=False,
            citations_json=None,
            model=None,
            retrieved_count=None,
        )
        assistant_msg = ConversationMessage(
            conversation_id=conversation.id,
            organization_id=organization_id,
            user_id=user_id,
            role="assistant",
            sequence_number=max_seq + 2,
            content=safe_answer,
            client_request_id=client_request_id,
            verification_status=v_status,
            insufficient_evidence=insufficient_evidence,
            replaced=replaced,
            citations_json=stored_citations,
            model=model,
            retrieved_count=max(0, retrieved_count),
        )
        conversation.updated_at = datetime.now(UTC)
        db.add_all([user_msg, assistant_msg])
        db.commit()
        return PersistedExchangeResult(
            persisted=True,
            conversation_id=conversation.id,
            conversation_title=conversation.title,
            user_message_id=user_msg.id,
            assistant_message_id=assistant_msg.id,
            answer=safe_answer,
            citations=list(citations) if v_status == "verified" else [],
            insufficient_evidence=insufficient_evidence,
            verified=v_status == "verified",
            verification_status=v_status,
            replaced=replaced,
            model=model,
            retrieved_count=max(0, retrieved_count),
        )
    except IntegrityError:
        db.rollback()
        if client_request_id is not None:
            try:
                if conversation_id is not None:
                    found = find_existing_exchange(
                        db,
                        organization_id=organization_id,
                        user_id=user_id,
                        conversation_id=conversation_id,
                        client_request_id=client_request_id,
                    )
                else:
                    found = find_existing_first_turn_exchange(
                        db,
                        organization_id=organization_id,
                        user_id=user_id,
                        client_request_id=client_request_id,
                    )
                if found is not None:
                    return found
            except AppError:
                pass
        logger.warning(
            "Conversation persistence hit integrity conflict",
            extra={"organization_id": str(organization_id)},
        )
        return PersistedExchangeResult(
            persisted=False,
            persistence_error=PERSISTENCE_FAILURE_MESSAGE,
        )
    except SQLAlchemyError:
        db.rollback()
        logger.exception(
            "Failed to persist RAG conversation exchange",
            extra={"organization_id": str(organization_id)},
        )
        return PersistedExchangeResult(
            persisted=False,
            persistence_error=PERSISTENCE_FAILURE_MESSAGE,
        )
