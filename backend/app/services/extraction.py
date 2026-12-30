"""Text extraction and normalization for PDF, DOCX, TXT, and MD documents."""

import contextlib
import io
import json
import multiprocessing
import os
import re
import signal
import stat
import tempfile
import threading
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path

import docx
from docx.opc.exceptions import PackageNotFoundError
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph
from fastapi import status
from lxml.etree import XMLSyntaxError
from pypdf import PdfReader, apply_configuration
from pypdf.errors import LimitReachedError, PdfReadError, PdfStreamError

from app.core.errors import AppError
from app.services.document_validation import validate_docx_archive, validate_text_bytes

_UNSAFE_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_TRAILING_SPACES_RE = re.compile(r"[ \t]+\n")
_MULTI_BLANK_LINES_RE = re.compile(r"\n{3,}")
_MD_HEADING_RE = re.compile(r"^#{1,6}[ \t]+(.+?)[ \t]*#*[ \t]*$")
_MD_FENCE_RE = re.compile(r"^[ \t]*(`{3,}|~{3,})")
_MAX_SECTION_TITLE_LENGTH = 255
DEFAULT_PDF_MAX_STREAM_BYTES = 16 * 1024 * 1024
DEFAULT_EXTRACTION_MAX_MEMORY_BYTES = 512 * 1024 * 1024


def _pypdf_safe_limits(max_stream_bytes: int = DEFAULT_PDF_MAX_STREAM_BYTES):
    """Context manager tightening pypdf 7.x decompression, work, and nesting limits."""
    safe_limit = max(64 * 1024, int(max_stream_bytes))
    return apply_configuration(
        maximum_declared_stream_length=safe_limit,
        array_based_stream_maximum_output_length=safe_limit,
        zlib_maximum_output_length=safe_limit,
        lzw_maximum_output_length=safe_limit,
        run_length_maximum_output_length=safe_limit,
        jbig2_maximum_output_length=safe_limit,
        brotli_maximum_output_length=safe_limit,
        ascii85_maximum_output_length=safe_limit,
        image_maximum_buffer_size=safe_limit,
        stream_decoding_work_maximum_length=safe_limit * 4,
        stream_filters_maximum_length=8,
        page_tree_maximum_depth=64,
        xmp_maximum_nesting_depth=64,
    )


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
    max_pdf_stream_bytes: int = DEFAULT_PDF_MAX_STREAM_BYTES,
) -> ExtractedDocument:
    """Extract normalized text per page from a PDF using pypdf with tightened limits."""
    if not data.startswith(b"%PDF-"):
        raise DocumentExtractionError(
            "File content is not a valid PDF document.",
            code="corrupt_document",
        )

    try:
        with _pypdf_safe_limits(max_pdf_stream_bytes):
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
                # Trigger pypdf stream-limit checks directly because extract_text() swallows
                # LimitReachedError on some malformed/bomb content streams.
                contents = page.get_contents()
                if contents is not None:
                    _ = contents.get_data()
                raw_text = page.extract_text() or ""
                cleaned = normalize_text(raw_text)
                if not cleaned:
                    continue
                total_chars += len(cleaned)
                _check_char_limit(total_chars, max_extracted_chars)
                segments.append(ExtractedSegment(text=cleaned, page_number=page_index))
    except DocumentExtractionError:
        raise
    except LimitReachedError as exc:
        raise DocumentExtractionError(
            "PDF stream exceeded safe decompression limits.",
            code="pdf_decompression_limit",
        ) from exc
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
    max_pdf_stream_bytes: int = DEFAULT_PDF_MAX_STREAM_BYTES,
) -> ExtractedDocument:
    """Dispatch text extraction by allowlisted lowercase file extension."""
    ext = file_extension.strip().lower().lstrip(".")
    if ext == "pdf":
        return extract_pdf(
            data,
            max_pdf_pages=max_pdf_pages,
            max_extracted_chars=max_extracted_chars,
            max_pdf_stream_bytes=max_pdf_stream_bytes,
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


def _isolated_extraction_worker(
    input_path: str,
    output_path: str,
    file_extension: str,
    max_upload_bytes: int,
    max_pdf_pages: int,
    max_docx_uncompressed_bytes: int,
    max_extracted_chars: int,
    max_cpu_seconds: int,
    max_memory_bytes: int,
    max_pdf_stream_bytes: int,
) -> None:
    """Child-process entrypoint enforcing CPU/memory/stream limits and JSON-only output."""
    with contextlib.suppress(ImportError, OSError, ValueError):
        import resource

        resource.setrlimit(resource.RLIMIT_CPU, (max_cpu_seconds, max_cpu_seconds))
        if max_memory_bytes > 0:
            # Cap virtual address space (RLIMIT_AS) inside the isolated child only so
            # runaway PDF/DOCX decompression bombs fail safely without affecting the worker.
            resource.setrlimit(resource.RLIMIT_AS, (max_memory_bytes, max_memory_bytes))

    try:
        fd = os.open(input_path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        with os.fdopen(fd, "rb") as handle:
            st = os.fstat(handle.fileno())
            if not stat.S_ISREG(st.st_mode):
                raise DocumentExtractionError(
                    "Stored document path is not a regular file.",
                    code="storage_access_denied",
                    status_code=status.HTTP_403_FORBIDDEN,
                )
            data = handle.read(max_upload_bytes + 1)
        if len(data) > max_upload_bytes:
            raise DocumentExtractionError(
                "Stored document exceeds the maximum allowed size.",
                code="file_too_large",
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            )
        extracted = extract_document_text(
            data,
            file_extension,
            max_pdf_pages=max_pdf_pages,
            max_docx_uncompressed_bytes=max_docx_uncompressed_bytes,
            max_extracted_chars=max_extracted_chars,
            max_pdf_stream_bytes=max_pdf_stream_bytes,
        )
        payload = {
            "ok": True,
            "total_chars": extracted.total_chars,
            "page_count": extracted.page_count,
            "segments": [
                {
                    "text": seg.text,
                    "page_number": seg.page_number,
                    "section_title": seg.section_title,
                }
                for seg in extracted.segments
            ],
        }
    except DocumentExtractionError as exc:
        payload = {
            "ok": False,
            "code": exc.code,
            "message": exc.message,
            "status_code": exc.status_code,
            "retryable": exc.retryable,
        }
    except MemoryError:
        payload = {
            "ok": False,
            "code": "extraction_memory_limit",
            "message": "Document parsing exceeded safe memory limits.",
            "status_code": status.HTTP_422_UNPROCESSABLE_CONTENT,
            "retryable": False,
        }
    except Exception:
        payload = {
            "ok": False,
            "code": "corrupt_document",
            "message": "Document could not be parsed safely.",
            "status_code": status.HTTP_422_UNPROCESSABLE_CONTENT,
            "retryable": False,
        }

    with open(output_path, "w", encoding="utf-8") as out:
        json.dump(payload, out)


def extract_document_text_isolated(
    file_path: Path,
    file_extension: str,
    *,
    max_upload_bytes: int,
    max_pdf_pages: int = 200,
    max_docx_uncompressed_bytes: int = 50 * 1024 * 1024,
    max_extracted_chars: int = 500_000,
    timeout_seconds: float = 60.0,
    max_cpu_seconds: int = 60,
    max_memory_bytes: int = DEFAULT_EXTRACTION_MAX_MEMORY_BYTES,
    max_pdf_stream_bytes: int = DEFAULT_PDF_MAX_STREAM_BYTES,
    cancel_event: threading.Event | None = None,
) -> ExtractedDocument:
    """Run extraction in a spawn subprocess with wall-clock, CPU, memory, and stream limits."""
    safe_timeout = max(0.5, timeout_seconds)
    safe_cpu = max(1, int(max_cpu_seconds))
    safe_memory = max(0, int(max_memory_bytes))
    safe_stream = max(64 * 1024, int(max_pdf_stream_bytes))
    out_fd, out_name = tempfile.mkstemp(prefix="nexus_extract_", suffix=".json")
    os.close(out_fd)
    with contextlib.suppress(OSError):
        os.chmod(out_name, 0o600)

    ctx = multiprocessing.get_context("spawn")
    proc = ctx.Process(
        target=_isolated_extraction_worker,
        args=(
            str(file_path),
            out_name,
            file_extension,
            max_upload_bytes,
            max_pdf_pages,
            max_docx_uncompressed_bytes,
            max_extracted_chars,
            safe_cpu,
            safe_memory,
            safe_stream,
        ),
        daemon=True,
    )
    try:
        proc.start()
        deadline = time.monotonic() + safe_timeout
        while proc.is_alive():
            if cancel_event is not None and cancel_event.is_set():
                proc.terminate()
                proc.join(timeout=2.0)
                if proc.is_alive():
                    proc.kill()
                    proc.join(timeout=2.0)
                raise DocumentExtractionError(
                    "Document text extraction aborted because the worker lease was lost.",
                    code="worker_lease_lost",
                    retryable=False,
                )
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            proc.join(timeout=min(0.25, remaining))
        if proc.is_alive():
            proc.terminate()
            proc.join(timeout=2.0)
            if proc.is_alive():
                proc.kill()
                proc.join(timeout=2.0)
            raise DocumentExtractionError(
                "Document text extraction timed out.",
                code="extraction_timeout",
                retryable=False,
            )

        if proc.exitcode != 0:
            if proc.exitcode is not None and proc.exitcode < 0:
                sig = -proc.exitcode
                if sig == getattr(signal, "SIGXCPU", -1):
                    raise DocumentExtractionError(
                        "Document text extraction exceeded CPU time limits.",
                        code="extraction_timeout",
                        retryable=False,
                    )
                if sig in (
                    getattr(signal, "SIGKILL", -1),
                    getattr(signal, "SIGABRT", -1),
                    getattr(signal, "SIGSEGV", -1),
                ):
                    raise DocumentExtractionError(
                        "Document parsing exceeded safe resource limits.",
                        code="extraction_resource_limit",
                        retryable=False,
                    )
            raise DocumentExtractionError(
                "Document parser terminated unexpectedly while processing this file.",
                code="corrupt_document",
                retryable=False,
            )

        with open(out_name, encoding="utf-8") as out:
            payload = json.load(out)
    except DocumentExtractionError:
        raise
    except Exception as exc:
        raise DocumentExtractionError(
            "Document text extraction failed safely.",
            code="corrupt_document",
            retryable=False,
        ) from exc
    finally:
        with contextlib.suppress(OSError):
            os.unlink(out_name)

    if not isinstance(payload, dict):
        raise DocumentExtractionError(
            "Document parser returned an invalid result.",
            code="corrupt_document",
            retryable=False,
        )
    if not payload.get("ok"):
        raise DocumentExtractionError(
            str(payload.get("message") or "Document could not be parsed."),
            code=str(payload.get("code") or "corrupt_document"),
            status_code=int(payload.get("status_code") or status.HTTP_422_UNPROCESSABLE_CONTENT),
            retryable=bool(payload.get("retryable", False)),
        )

    segments = [
        ExtractedSegment(
            text=str(seg["text"]),
            page_number=seg.get("page_number"),
            section_title=seg.get("section_title"),
        )
        for seg in payload["segments"]
    ]
    return ExtractedDocument(
        segments=segments,
        total_chars=int(payload["total_chars"]),
        page_count=payload.get("page_count"),
    )
