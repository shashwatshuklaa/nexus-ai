"""Request and response schemas for tenant-scoped hybrid search, citations, and streaming RAG."""

import uuid
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

MAX_RAG_QUESTION_CHARS = 2000
MAX_RAG_DOCUMENT_SCOPE_IDS = 50
MAX_CLIENT_REQUEST_ID_CHARS = 128
RetrievalSource = Literal["dense", "lexical", "both"]
AskVerificationStatus = Literal["verified", "insufficient_evidence", "unverified"]


class RagQueryRequest(BaseModel):
    """User query payload for RAG search and grounded question answering."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(..., min_length=1, max_length=MAX_RAG_QUESTION_CHARS)
    top_k: int | None = Field(default=None, ge=1, le=50)
    document_ids: list[uuid.UUID] | None = Field(
        default=None,
        max_length=MAX_RAG_DOCUMENT_SCOPE_IDS,
    )
    conversation_id: uuid.UUID | None = None
    client_request_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=MAX_CLIENT_REQUEST_ID_CHARS,
        pattern=r"^[A-Za-z0-9._:-]+$",
    )


class RagRetrievedChunk(BaseModel):
    """Retrieved document chunk with provenance metadata (never exposes embeddings or paths)."""

    citation_id: str
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    original_filename: str
    chunk_index: int
    content: str
    page_number: int | None = None
    section_title: str | None = None
    cosine_distance: float
    similarity_score: float
    retrieval_source: RetrievalSource = "dense"
    dense_rank: int | None = None
    lexical_rank: int | None = None
    fused_rank: int = 1
    rrf_score: float | None = None
    lexical_score: float | None = None


class RagSearchResponse(BaseModel):
    """Hybrid search response for an organization's ready documents."""

    question: str
    top_k: int
    results: list[RagRetrievedChunk]


class RagCitation(BaseModel):
    """Validated citation referencing an authoritative retrieved document chunk."""

    citation_id: str
    document_id: uuid.UUID
    original_filename: str
    chunk_id: uuid.UUID
    chunk_index: int | None = None
    page_number: int | None = None
    section_title: str | None = None
    excerpt: str | None = None
    retrieval_source: RetrievalSource | None = None


class RagAskResponse(BaseModel):
    """Grounded RAG answer response with strictly validated citations and persistence state."""

    question: str
    answer: str
    citations: list[RagCitation]
    insufficient_evidence: bool
    verified: bool = False
    verification_status: AskVerificationStatus = "insufficient_evidence"
    replaced: bool = False
    model: str
    retrieved_count: int
    conversation_id: uuid.UUID | None = None
    conversation_title: str | None = None
    user_message_id: uuid.UUID | None = None
    assistant_message_id: uuid.UUID | None = None
    persisted: bool = False
    persistence_error: str | None = None
