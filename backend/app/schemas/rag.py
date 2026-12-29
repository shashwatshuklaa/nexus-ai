"""Request and response schemas for tenant-scoped vector search and grounded RAG."""

import uuid

from pydantic import BaseModel, ConfigDict, Field

MAX_RAG_QUESTION_CHARS = 2000


class RagQueryRequest(BaseModel):
    """User query payload for RAG search and grounded question answering."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(..., min_length=1, max_length=MAX_RAG_QUESTION_CHARS)
    top_k: int | None = Field(default=None, ge=1, le=50)


class RagRetrievedChunk(BaseModel):
    """Retrieved document chunk with source metadata (never exposes embeddings or paths)."""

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


class RagSearchResponse(BaseModel):
    """Semantic search response for an organization's ready documents."""

    question: str
    top_k: int
    results: list[RagRetrievedChunk]


class RagCitation(BaseModel):
    """Validated citation referencing an authoritative retrieved document chunk."""

    citation_id: str
    document_id: uuid.UUID
    original_filename: str
    chunk_id: uuid.UUID
    page_number: int | None = None
    section_title: str | None = None


class RagAskResponse(BaseModel):
    """Grounded RAG answer response with strictly validated citations."""

    question: str
    answer: str
    citations: list[RagCitation]
    insufficient_evidence: bool
    model: str
    retrieved_count: int
