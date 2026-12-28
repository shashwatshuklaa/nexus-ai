"""Text extraction and normalization for PDF, DOCX, TXT, and MD documents."""

import io
import re
import zipfile
from dataclasses import dataclass

import docx
from docx.opc.exceptions import PackageNotFoundError
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph
from fastapi import status
from lxml.etree import XMLSyntaxError
from pypdf import PdfReader
from pypdf.errors import PdfReadError, PdfStreamError

from app.core.errors import AppError
from app.services.document_validation import validate_docx_archive, validate_text_bytes

_UNSAFE_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_TRAILING_SPACES_RE = re.compile(r"[ \t]+\n")
_MULTI_BLANK_LINES_RE = re.compile(r"\n{3,}")
_MD_HEADING_RE = re.compile(r"^#{1,6}[ \t]+(.+?)[ \t]*#*[ \t]*$")
_MD_FENCE_RE = re.compile(r"^[ \t]*(`{3,}|~{3,})")
_MAX_SECTION_TITLE_LENGTH = 255


class DocumentExtractionError(AppError):
    """Structured non-retryable or retryable extraction error."""

    def __init__(
        self,
        message: str,
        *,
        code: str,
        status_code: int = status.HTTP_422_UNPROCESSABLE_CONTENT,
        retryable: bool = False,
    ) -> None:
        super().__init__(message, code=code, status_code=status_code)
        self.retryable = retryable


@dataclass(frozen=True, slots=True)
class ExtractedSegment:
    """Normalized text segment retaining source page or section metadata."""

    text: str
    page_number: int | None = None
    section_title: str | None = None


@dataclass(frozen=True, slots=True)
class ExtractedDocument:
    """Extracted document representation ready for deterministic chunking."""

    segments: list[ExtractedSegment]
    total_chars: int
    page_count: int | None = None


def normalize_text(raw: str) -> str:
    """Normalize line endings and strip unsafe control characters cleanly."""
    normalized = raw.replace("\r\n", "\n").replace("\r", "\n")
    normalized = _UNSAFE_CONTROL_RE.sub("", normalized)
    normalized = normalized.replace("\t", " ")
    normalized = _TRAILING_SPACES_RE.sub("\n", normalized)
    normalized = _MULTI_BLANK_LINES_RE.sub("\n\n", normalized)
    return normalized.strip()


def _truncate_title(title: str | None) -> str | None:
    if not title:
        return None
    cleaned = normalize_text(title).replace("\n", " ").strip()
    if not cleaned:
        return None
    return cleaned[:_MAX_SECTION_TITLE_LENGTH]


def _check_char_limit(total_chars: int, max_extracted_chars: int) -> None:
    if total_chars > max_extracted_chars:
        raise DocumentExtractionError(
            "Extracted text exceeds the maximum allowed character limit.",
            code="extracted_text_too_large",
        )


def extract_pdf(
    data: bytes,
    *,
    max_pdf_pages: int = 200,
    max_extracted_chars: int = 500_000,
) -> ExtractedDocument:
    """Extract normalized text per page from a PDF using pypdf."""
    if not data.startswith(b"%PDF-"):
        raise DocumentExtractionError(
            "File content is not a valid PDF document.",
            code="corrupt_document",
        )

    try:
        reader = PdfReader(io.BytesIO(data), strict=False)
        if reader.is_encrypted:
            raise DocumentExtractionError(
                "Encrypted PDF documents are not supported.",
                code="encrypted_document",
            )
        page_count = len(reader.pages)
        if page_count == 0:
            raise DocumentExtractionError(
                "No extractable text was found in the PDF document.",
                code="no_extractable_text",
            )
        if page_count > max_pdf_pages:
            raise DocumentExtractionError(
                f"PDF exceeds the maximum allowed page limit ({max_pdf_pages}).",
                code="pdf_page_limit_exceeded",
            )

        segments: list[ExtractedSegment] = []
        total_chars = 0
        for page_index, page in enumerate(reader.pages, start=1):
            raw_text = page.extract_text() or ""
            cleaned = normalize_text(raw_text)
            if not cleaned:
                continue
            total_chars += len(cleaned)
            _check_char_limit(total_chars, max_extracted_chars)
            segments.append(ExtractedSegment(text=cleaned, page_number=page_index))
    except DocumentExtractionError:
        raise
    except (PdfReadError, PdfStreamError, ValueError, KeyError, TypeError, OSError) as exc:
        raise DocumentExtractionError(
            "PDF document is malformed or corrupted.",
            code="corrupt_document",
        ) from exc

    if not segments:
        raise DocumentExtractionError(
            "No extractable text was found in the PDF (image-only PDFs require OCR).",
            code="no_extractable_text",
        )

    return ExtractedDocument(segments=segments, total_chars=total_chars, page_count=page_count)


def extract_docx(
    data: bytes,
    *,
    max_docx_uncompressed_bytes: int = 50 * 1024 * 1024,
    max_extracted_chars: int = 500_000,
) -> ExtractedDocument:
    """Validate DOCX archive and extract paragraphs/tables with heading context."""
    try:
        validate_docx_archive(data, max_uncompressed_bytes=max_docx_uncompressed_bytes)
    except AppError as exc:
        raise DocumentExtractionError(exc.message, code=exc.code) from exc

    try:
        document = docx.Document(io.BytesIO(data))
        segments: list[ExtractedSegment] = []
        current_heading: str | None = None
        buffer: list[str] = []
        total_chars = 0

        def flush_buffer() -> None:
            if not buffer:
                return
            combined = normalize_text("\n\n".join(buffer))
            buffer.clear()
            if combined:
                segments.append(ExtractedSegment(text=combined, section_title=current_heading))

        for child in document.element.body.iterchildren():
            if isinstance(child, CT_P):
                para = Paragraph(child, document)
                text = normalize_text(para.text or "")
                if not text:
                    continue
                style_name = (para.style.name or "").strip().lower() if para.style else ""
                is_heading = style_name.startswith("heading") or style_name == "title"
                if is_heading:
                    flush_buffer()
                    current_heading = _truncate_title(text)
                    total_chars += len(text)
                    _check_char_limit(total_chars, max_extracted_chars)
                    buffer.append(text)
                else:
                    total_chars += len(text)
                    _check_char_limit(total_chars, max_extracted_chars)
                    buffer.append(text)
            elif isinstance(child, CT_Tbl):
                table = Table(child, document)
                table_lines: list[str] = []
                for row in table.rows:
                    cells = [normalize_text(cell.text).replace("\n", " ") for cell in row.cells]
                    row_text = " | ".join(c for c in cells if c)
                    if row_text:
                        table_lines.append(row_text)
                if table_lines:
                    joined = "\n".join(table_lines)
                    total_chars += len(joined)
                    _check_char_limit(total_chars, max_extracted_chars)
                    buffer.append(joined)

        flush_buffer()
    except DocumentExtractionError:
        raise
    except (
        PackageNotFoundError,
        zipfile.BadZipFile,
        XMLSyntaxError,
        AttributeError,
        KeyError,
        ValueError,
        TypeError,
        OSError,
    ) as exc:
        raise DocumentExtractionError(
            "DOCX document is malformed or corrupted.",
            code="corrupt_document",
        ) from exc

    if not segments:
        raise DocumentExtractionError(
            "No extractable text was found in the DOCX document.",
            code="no_extractable_text",
        )

    return ExtractedDocument(segments=segments, total_chars=total_chars)


def extract_txt(
    data: bytes,
    *,
    max_extracted_chars: int = 500_000,
) -> ExtractedDocument:
    """Decode strict UTF-8 plain text and normalize."""
    try:
        validate_text_bytes(data)
    except AppError as exc:
        raise DocumentExtractionError(exc.message, code=exc.code) from exc

    cleaned = normalize_text(data.decode("utf-8", errors="strict"))
    if not cleaned:
        raise DocumentExtractionError(
            "No extractable text was found in the text document.",
            code="no_extractable_text",
        )
    _check_char_limit(len(cleaned), max_extracted_chars)
    return ExtractedDocument(segments=[ExtractedSegment(text=cleaned)], total_chars=len(cleaned))


def extract_markdown(
    data: bytes,
    *,
    max_extracted_chars: int = 500_000,
) -> ExtractedDocument:
    """Decode strict UTF-8 Markdown while tracking ATX heading context."""
    try:
        validate_text_bytes(data)
    except AppError as exc:
        raise DocumentExtractionError(exc.message, code=exc.code) from exc

    normalized = normalize_text(data.decode("utf-8", errors="strict"))
    if not normalized:
        raise DocumentExtractionError(
            "No extractable text was found in the Markdown document.",
            code="no_extractable_text",
        )
    _check_char_limit(len(normalized), max_extracted_chars)

    segments: list[ExtractedSegment] = []
    current_heading: str | None = None
    buffer: list[str] = []
    in_fence = False
    fence_char: str | None = None
    total_chars = 0

    def flush_buffer() -> None:
        nonlocal total_chars
        if not buffer:
            return
        combined = normalize_text("\n".join(buffer))
        buffer.clear()
        if combined:
            total_chars += len(combined)
            segments.append(ExtractedSegment(text=combined, section_title=current_heading))

    for line in normalized.split("\n"):
        fence_match = _MD_FENCE_RE.match(line)
        if fence_match:
            marker_char = fence_match.group(1)[0]
            if not in_fence:
                in_fence = True
                fence_char = marker_char
            elif marker_char == fence_char:
                in_fence = False
                fence_char = None
            buffer.append(line)
            continue

        if not in_fence:
            heading_match = _MD_HEADING_RE.match(line)
            if heading_match:
                flush_buffer()
                current_heading = _truncate_title(heading_match.group(1))
                buffer.append(line)
                continue

        buffer.append(line)

    flush_buffer()
    if not segments:
        raise DocumentExtractionError(
            "No extractable text was found in the Markdown document.",
            code="no_extractable_text",
        )
    return ExtractedDocument(segments=segments, total_chars=total_chars)


def extract_document_text(
    data: bytes,
    file_extension: str,
    *,
    max_pdf_pages: int = 200,
    max_docx_uncompressed_bytes: int = 50 * 1024 * 1024,
    max_extracted_chars: int = 500_000,
) -> ExtractedDocument:
    """Dispatch text extraction by allowlisted lowercase file extension."""
    ext = file_extension.strip().lower().lstrip(".")
    if ext == "pdf":
        return extract_pdf(
            data,
            max_pdf_pages=max_pdf_pages,
            max_extracted_chars=max_extracted_chars,
        )
    if ext == "docx":
        return extract_docx(
            data,
            max_docx_uncompressed_bytes=max_docx_uncompressed_bytes,
            max_extracted_chars=max_extracted_chars,
        )
    if ext == "txt":
        return extract_txt(data, max_extracted_chars=max_extracted_chars)
    if ext == "md":
        return extract_markdown(data, max_extracted_chars=max_extracted_chars)
    raise DocumentExtractionError(
        "Unsupported file type for text extraction.",
        code="unsupported_file_type",
        status_code=status.HTTP_400_BAD_REQUEST,
    )
