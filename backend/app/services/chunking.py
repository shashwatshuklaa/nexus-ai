"""Paragraph-aware deterministic text chunking preserving source metadata."""

import re
from dataclasses import dataclass

from app.services.extraction import DocumentExtractionError, ExtractedDocument

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True, slots=True)
class TextChunk:
    """Structured document chunk ready for embedding and pgvector persistence."""

    chunk_index: int
    content: str
    char_count: int
    page_number: int | None = None
    section_title: str | None = None


def _split_oversized_text(text: str, max_size: int) -> list[str]:
    """Deterministically split text longer than `max_size` preferring clean boundaries."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_size:
        return [cleaned]

    pieces: list[str] = []
    # First split by sentences, then lines, then words, then hard slice as last resort.
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(cleaned) if s.strip()]
    for sentence in sentences:
        if len(sentence) <= max_size:
            pieces.append(sentence)
            continue
        lines = [ln.strip() for ln in sentence.split("\n") if ln.strip()]
        for line in lines:
            if len(line) <= max_size:
                pieces.append(line)
                continue
            words = line.split(" ")
            current = ""
            for word in words:
                if not word:
                    continue
                if len(word) > max_size:
                    if current:
                        pieces.append(current)
                        current = ""
                    for start in range(0, len(word), max_size):
                        pieces.append(word[start : start + max_size])
                    continue
                candidate = f"{current} {word}" if current else word
                if len(candidate) <= max_size:
                    current = candidate
                else:
                    pieces.append(current)
                    current = word
            if current:
                pieces.append(current)
    return pieces


def _extract_overlap_tail(previous_chunk: str, max_overlap: int) -> str:
    """Return a bounded word-aligned tail strictly shorter than `previous_chunk`."""
    if max_overlap <= 0 or not previous_chunk:
        return ""
    if len(previous_chunk) <= max_overlap:
        # Never carry over an entire previous chunk verbatim.
        return ""
    tail = previous_chunk[-max_overlap:]
    # Snap forward to the first whitespace boundary if one exists inside the tail.
    first_space = tail.find(" ")
    if first_space != -1 and first_space < len(tail) - 1:
        tail = tail[first_space + 1 :]
    return tail.strip()


def _chunk_segment_text(
    text: str,
    *,
    chunk_size: int,
    chunk_overlap: int,
) -> list[str]:
    """Chunk a single segment while preserving paragraph boundaries and bounded overlap."""
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    pieces: list[tuple[str, str]] = []  # (content, separator_before_if_appending)
    for paragraph in paragraphs:
        sub_pieces = _split_oversized_text(paragraph, chunk_size)
        for idx, sub in enumerate(sub_pieces):
            sep = "\n\n" if idx == 0 else " "
            pieces.append((sub, sep))

    chunks: list[str] = []
    current = ""
    has_new_content = False

    for piece, sep in pieces:
        if not current:
            current = piece
            has_new_content = True
            continue

        candidate = f"{current}{sep}{piece}"
        if len(candidate) <= chunk_size:
            current = candidate
            has_new_content = True
            continue

        if has_new_content:
            chunks.append(current)
        overlap = _extract_overlap_tail(current, chunk_overlap)
        if overlap and len(overlap) + 1 + len(piece) <= chunk_size:
            current = f"{overlap} {piece}"
        elif overlap and len(overlap) < chunk_size and len(piece) <= chunk_size:
            # Piece alone fits while overlap + piece would not: drop overlap for clean progress.
            current = piece
        else:
            current = piece
        has_new_content = True

    if current and has_new_content:
        chunks.append(current)

    return [c.strip() for c in chunks if c.strip()]


def chunk_extracted_document(
    document: ExtractedDocument,
    *,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
    max_chunks: int = 2000,
) -> list[TextChunk]:
    """Deterministically chunk an extracted document without crossing page/section bounds."""
    if chunk_size < 1:
        raise ValueError("chunk_size must be at least 1.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must satisfy 0 <= chunk_overlap < chunk_size.")
    if max_chunks < 1:
        raise ValueError("max_chunks must be at least 1.")

    result: list[TextChunk] = []
    for segment in document.segments:
        raw_chunks = _chunk_segment_text(
            segment.text,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        for text in raw_chunks:
            if len(result) >= max_chunks:
                raise DocumentExtractionError(
                    f"Document exceeds the maximum allowed chunk count ({max_chunks}).",
                    code="chunk_limit_exceeded",
                )
            result.append(
                TextChunk(
                    chunk_index=len(result),
                    content=text,
                    char_count=len(text),
                    page_number=segment.page_number,
                    section_title=segment.section_title,
                )
            )
    return result
