"""Upload validation for PDF, DOCX, TXT, and MD documents."""

import codecs
import hashlib
import io
import os
import re
import uuid
import zipfile
from collections.abc import Iterable
from dataclasses import dataclass
from typing import BinaryIO

from fastapi import status

from app.core.errors import AppError
from app.services.storage import LocalDocumentStorage, StoredFile

ALLOWED_EXTENSIONS = frozenset({"pdf", "docx", "txt", "md"})
ALLOWED_MIME_TYPES: dict[str, frozenset[str]] = {
    "pdf": frozenset({"application/pdf"}),
    "docx": frozenset({"application/vnd.openxmlformats-officedocument.wordprocessingml.document"}),
    "txt": frozenset({"text/plain"}),
    "md": frozenset({"text/markdown", "text/x-markdown", "text/plain"}),
}

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]+")
_WHITESPACE_RE = re.compile(r"\s+")
_MAX_DISPLAY_FILENAME_LENGTH = 255
_DOCX_REQUIRED_ENTRIES = frozenset({"[Content_Types].xml", "word/document.xml"})
_DOCX_MAX_ENTRIES = 1000
_DOCX_MAX_COMPRESSION_RATIO = 100.0
_DOCX_RATIO_CHECK_THRESHOLD_BYTES = 1024 * 1024
_ZIP_STREAM_CHUNK_BYTES = 64 * 1024
_XML_DANGEROUS_MARKERS = (b"<!entity", b"<!doctype")
_XML_UTF16_DANGEROUS_MARKERS = (
    b"<!entity".decode("ascii").encode("utf-16-le"),
    b"<!doctype".decode("ascii").encode("utf-16-le"),
    b"<!entity".decode("ascii").encode("utf-16-be"),
    b"<!doctype".decode("ascii").encode("utf-16-be"),
)
_XML_MARKER_OVERLAP_BYTES = 32
_ZIP_MAGICS = (b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08")


@dataclass(frozen=True, slots=True)
class ValidatedDocument:
    """Validated upload metadata and payload ready for safe storage."""

    original_filename: str
    file_extension: str
    mime_type: str
    size_bytes: int
    content_hash: str
    content: bytes


@dataclass(frozen=True, slots=True)
class ValidatedStoredDocument:
    """Validated upload metadata after atomic persistence to local storage."""

    original_filename: str
    file_extension: str
    mime_type: str
    stored_file: StoredFile


def sanitize_display_filename(raw_filename: str | None) -> str:
    """Sanitize a client-supplied filename strictly for display metadata."""
    if not raw_filename:
        return "document"
    # Strip both POSIX and Windows directory prefixes.
    basename = raw_filename.replace("\\", "/").rsplit("/", 1)[-1]
    cleaned = _CONTROL_CHARS_RE.sub("", basename)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    if not cleaned or cleaned in (".", ".."):
        return "document"
    if len(cleaned) > _MAX_DISPLAY_FILENAME_LENGTH:
        dot = cleaned.rfind(".")
        if 0 < dot < len(cleaned) - 1:
            ext = cleaned[dot:]
            max_stem = max(1, _MAX_DISPLAY_FILENAME_LENGTH - len(ext))
            cleaned = f"{cleaned[:max_stem]}{ext}"
        else:
            cleaned = cleaned[:_MAX_DISPLAY_FILENAME_LENGTH]
    return cleaned


def extract_and_validate_extension(filename: str) -> str:
    """Extract and validate an allowlisted lowercase extension."""
    dot = filename.rfind(".")
    if dot <= 0 or dot == len(filename) - 1:
        raise AppError(
            "File must have a supported extension (.pdf, .docx, .txt, or .md).",
            code="unsupported_file_type",
            status_code=status.HTTP_400_BAD_REQUEST,
        )
    ext = filename[dot + 1 :].strip().lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise AppError(
            "Unsupported file type. Allowed formats: PDF, DOCX, TXT, and MD.",
            code="unsupported_file_type",
            status_code=status.HTTP_400_BAD_REQUEST,
        )
    return ext


def normalize_and_validate_mime_type(file_extension: str, content_type: str | None) -> str:
    """Normalize declared MIME type and verify it matches the file extension."""
    if not content_type:
        raise AppError(
            "Content-Type header is required for document uploads.",
            code="mime_type_mismatch",
            status_code=status.HTTP_400_BAD_REQUEST,
        )
    normalized = content_type.split(";", 1)[0].strip().lower()
    allowed = ALLOWED_MIME_TYPES.get(file_extension, frozenset())
    if normalized not in allowed:
        raise AppError(
            "Declared MIME type does not match the file extension.",
            code="mime_type_mismatch",
            status_code=status.HTTP_400_BAD_REQUEST,
        )
    return normalized


def read_and_hash_stream(
    chunks: Iterable[bytes],
    *,
    max_bytes: int,
) -> tuple[bytes, str, int]:
    """Read an upload stream with a strict byte cap while computing SHA-256."""
    hasher = hashlib.sha256()
    buffer = bytearray()
    total = 0

    for chunk in chunks:
        if not chunk:
            continue
        total += len(chunk)
        if total > max_bytes:
            raise AppError(
                "Uploaded file exceeds the maximum allowed size.",
                code="file_too_large",
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            )
        hasher.update(chunk)
        buffer.extend(chunk)

    if total == 0:
        raise AppError(
            "Uploaded file is empty.",
            code="empty_file",
            status_code=status.HTTP_400_BAD_REQUEST,
        )

    return bytes(buffer), hasher.hexdigest(), total


def _validate_zip_central_directory(
    archive: zipfile.ZipFile,
    *,
    max_uncompressed_bytes: int,
    max_entries: int,
) -> list[zipfile.ZipInfo]:
    """Validate ZIP metadata without decompressing member payloads into RAM."""
    infos = archive.infolist()
    if len(infos) == 0:
        raise AppError(
            "DOCX archive is empty.",
            code="malformed_document",
            status_code=status.HTTP_400_BAD_REQUEST,
        )
    if len(infos) > max_entries:
        raise AppError(
            "DOCX archive contains too many entries.",
            code="docx_too_many_entries",
            status_code=status.HTTP_400_BAD_REQUEST,
        )

    entry_names: set[str] = set()
    declared_total = 0
    for info in infos:
        name = info.filename
        entry_names.add(name)
        if info.flag_bits & 0x1:
            raise AppError(
                "Encrypted DOCX files are not supported.",
                code="encrypted_document",
                status_code=status.HTTP_400_BAD_REQUEST,
            )
        if (
            "\x00" in name
            or name.startswith(("/", "\\"))
            or "\\" in name
            or ".." in name.split("/")
            or (len(name) >= 2 and name[1] == ":")
        ):
            raise AppError(
                "DOCX archive contains unsafe entry paths.",
                code="malformed_document",
                status_code=status.HTTP_400_BAD_REQUEST,
            )
        if info.file_size < 0:
            raise AppError(
                "DOCX archive contains invalid entry metadata.",
                code="malformed_document",
                status_code=status.HTTP_400_BAD_REQUEST,
            )
        declared_total += info.file_size
        if declared_total > max_uncompressed_bytes:
            raise AppError(
                "DOCX archive exceeds the maximum allowed uncompressed size.",
                code="docx_zip_bomb",
                status_code=status.HTTP_400_BAD_REQUEST,
            )

    if not _DOCX_REQUIRED_ENTRIES.issubset(entry_names):
        raise AppError(
            "File content is missing required DOCX document structures.",
            code="invalid_file_signature",
            status_code=status.HTTP_400_BAD_REQUEST,
        )
    return infos


def _validate_docx_header_handle(
    handle: BinaryIO,
    *,
    max_uncompressed_bytes: int,
    max_entries: int = _DOCX_MAX_ENTRIES,
) -> None:
    """Fast upload-time DOCX check inspecting magic bytes and central directory only."""
    handle.seek(0)
    magic = handle.read(4)
    if not magic.startswith(_ZIP_MAGICS):
        raise AppError(
            "File content does not match a valid DOCX document signature.",
            code="invalid_file_signature",
            status_code=status.HTTP_400_BAD_REQUEST,
        )
    handle.seek(0)
    try:
        with zipfile.ZipFile(handle, "r") as archive:
            _validate_zip_central_directory(
                archive,
                max_uncompressed_bytes=max_uncompressed_bytes,
                max_entries=max_entries,
            )
    except AppError:
        raise
    except (zipfile.BadZipFile, zipfile.LargeZipFile, EOFError, ValueError, RuntimeError) as exc:
        raise AppError(
            "File content is not a valid DOCX archive.",
            code="malformed_document",
            status_code=status.HTTP_400_BAD_REQUEST,
        ) from exc


def validate_docx_archive(
    data: bytes,
    *,
    max_uncompressed_bytes: int,
    max_entries: int = _DOCX_MAX_ENTRIES,
    max_compression_ratio: float = _DOCX_MAX_COMPRESSION_RATIO,
) -> None:
    """Validate DOCX ZIP structure, stream-decompress size bounds, and block XML DTD/ENTITY."""
    if not data.startswith(_ZIP_MAGICS):
        raise AppError(
            "File content does not match a valid DOCX document signature.",
            code="invalid_file_signature",
            status_code=status.HTTP_400_BAD_REQUEST,
        )

    try:
        with zipfile.ZipFile(io.BytesIO(data), "r") as archive:
            infos = _validate_zip_central_directory(
                archive,
                max_uncompressed_bytes=max_uncompressed_bytes,
                max_entries=max_entries,
            )

            # Stream-decompress each member to defeat forged central-directory sizes and
            # reject XML DTD/ENTITY declarations (XXE / billion-laughs defenses).
            actual_total = 0
            compressed_size = max(1, len(data))
            for info in infos:
                if info.is_dir():
                    continue
                is_xml_member = info.filename.lower().endswith((".xml", ".rels"))
                xml_tail = b""
                with archive.open(info, "r") as member:
                    while True:
                        block = member.read(_ZIP_STREAM_CHUNK_BYTES)
                        if not block:
                            break
                        actual_total += len(block)
                        if actual_total > max_uncompressed_bytes:
                            raise AppError(
                                "DOCX archive exceeds the maximum allowed uncompressed size.",
                                code="docx_zip_bomb",
                                status_code=status.HTTP_400_BAD_REQUEST,
                            )
                        if (
                            actual_total >= _DOCX_RATIO_CHECK_THRESHOLD_BYTES
                            and (actual_total / compressed_size) > max_compression_ratio
                        ):
                            raise AppError(
                                "DOCX archive compression ratio exceeds safe limits.",
                                code="docx_zip_bomb",
                                status_code=status.HTTP_400_BAD_REQUEST,
                            )
                        if is_xml_member:
                            probe = (xml_tail + block).lower()
                            if any(marker in probe for marker in _XML_DANGEROUS_MARKERS) or any(
                                marker in probe for marker in _XML_UTF16_DANGEROUS_MARKERS
                            ):
                                raise AppError(
                                    "DOCX XML contains disallowed DTD or entity declarations.",
                                    code="malformed_document",
                                    status_code=status.HTTP_400_BAD_REQUEST,
                                )
                            xml_tail = probe[-_XML_MARKER_OVERLAP_BYTES:]
    except AppError:
        raise
    except (zipfile.BadZipFile, zipfile.LargeZipFile, EOFError, ValueError, RuntimeError) as exc:
        raise AppError(
            "File content is not a valid DOCX archive.",
            code="malformed_document",
            status_code=status.HTTP_400_BAD_REQUEST,
        ) from exc


def validate_text_stream_handle(handle: BinaryIO) -> None:
    """Validate TXT/MD file handle as strict UTF-8 without NUL bytes in bounded RAM."""
    handle.seek(0)
    decoder = codecs.getincrementaldecoder("utf-8")(errors="strict")
    try:
        while True:
            chunk = handle.read(_ZIP_STREAM_CHUNK_BYTES)
            if not chunk:
                break
            if b"\x00" in chunk:
                raise AppError(
                    "Text document contains invalid NUL bytes.",
                    code="invalid_text_encoding",
                    status_code=status.HTTP_400_BAD_REQUEST,
                )
            decoder.decode(chunk, final=False)
        decoder.decode(b"", final=True)
    except UnicodeDecodeError as exc:
        raise AppError(
            "Text document must be valid UTF-8.",
            code="invalid_text_encoding",
            status_code=status.HTTP_400_BAD_REQUEST,
        ) from exc


def validate_text_bytes(data: bytes) -> None:
    """Validate TXT/MD payload as strict UTF-8 without NUL bytes."""
    if b"\x00" in data:
        raise AppError(
            "Text document contains invalid NUL bytes.",
            code="invalid_text_encoding",
            status_code=status.HTTP_400_BAD_REQUEST,
        )
    try:
        data.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise AppError(
            "Text document must be valid UTF-8.",
            code="invalid_text_encoding",
            status_code=status.HTTP_400_BAD_REQUEST,
        ) from exc


def validate_file_signature(
    file_extension: str,
    data: bytes,
    *,
    max_docx_uncompressed_bytes: int,
    max_docx_entries: int = _DOCX_MAX_ENTRIES,
) -> None:
    """Verify actual bytes match the declared supported format."""
    if file_extension == "pdf":
        if not data.startswith(b"%PDF-"):
            raise AppError(
                "File content does not match a valid PDF signature.",
                code="invalid_file_signature",
                status_code=status.HTTP_400_BAD_REQUEST,
            )
    elif file_extension == "docx":
        validate_docx_archive(
            data,
            max_uncompressed_bytes=max_docx_uncompressed_bytes,
            max_entries=max_docx_entries,
        )
    elif file_extension in ("txt", "md"):
        validate_text_bytes(data)
    else:
        raise AppError(
            "Unsupported file type. Allowed formats: PDF, DOCX, TXT, and MD.",
            code="unsupported_file_type",
            status_code=status.HTTP_400_BAD_REQUEST,
        )


def validate_upload_stream(
    *,
    filename: str | None,
    content_type: str | None,
    chunks: Iterable[bytes],
    max_upload_bytes: int,
    max_docx_uncompressed_bytes: int,
    max_docx_entries: int = _DOCX_MAX_ENTRIES,
) -> ValidatedDocument:
    """Stream, hash, and validate an uploaded document before persistence."""
    display_name = sanitize_display_filename(filename)
    file_extension = extract_and_validate_extension(display_name)
    mime_type = normalize_and_validate_mime_type(file_extension, content_type)
    data, content_hash, size_bytes = read_and_hash_stream(chunks, max_bytes=max_upload_bytes)
    validate_file_signature(
        file_extension,
        data,
        max_docx_uncompressed_bytes=max_docx_uncompressed_bytes,
        max_docx_entries=max_docx_entries,
    )
    return ValidatedDocument(
        original_filename=display_name,
        file_extension=file_extension,
        mime_type=mime_type,
        size_bytes=size_bytes,
        content_hash=content_hash,
        content=data,
    )


def validate_and_store_upload(
    storage: LocalDocumentStorage,
    *,
    organization_id: uuid.UUID,
    document_id: uuid.UUID,
    filename: str | None,
    content_type: str | None,
    chunks: Iterable[bytes],
    max_upload_bytes: int,
    max_docx_uncompressed_bytes: int,
    max_docx_entries: int = _DOCX_MAX_ENTRIES,
) -> ValidatedStoredDocument:
    """Stream an upload to disk safely, validate it, and delete immediately on failure."""
    display_name = sanitize_display_filename(filename)
    file_extension = extract_and_validate_extension(display_name)
    mime_type = normalize_and_validate_mime_type(file_extension, content_type)

    stored = storage.save_stream(
        organization_id=organization_id,
        document_id=document_id,
        file_extension=file_extension,
        chunks=chunks,
        max_bytes=max_upload_bytes,
    )
    try:
        # Validate directly via O_NOFOLLOW file descriptor in bounded RAM (no full-file
        # buffer copy and no 50 MiB DOCX decompression inside the API request thread).
        # Full ZIP decompression + XML DTD/ENTITY scanning run inside the isolated worker.
        path = storage.path_for_key(stored.storage_key, organization_id=organization_id)
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        with os.fdopen(fd, "rb") as handle:
            if file_extension == "pdf":
                if not handle.read(5).startswith(b"%PDF-"):
                    raise AppError(
                        "File content does not match a valid PDF signature.",
                        code="invalid_file_signature",
                        status_code=status.HTTP_400_BAD_REQUEST,
                    )
            elif file_extension == "docx":
                _validate_docx_header_handle(
                    handle,
                    max_uncompressed_bytes=max_docx_uncompressed_bytes,
                    max_entries=max_docx_entries,
                )
            elif file_extension in ("txt", "md"):
                validate_text_stream_handle(handle)
            else:
                raise AppError(
                    "Unsupported file type. Allowed formats: PDF, DOCX, TXT, and MD.",
                    code="unsupported_file_type",
                    status_code=status.HTTP_400_BAD_REQUEST,
                )
    except Exception:
        storage.delete(stored.storage_key, organization_id=organization_id)
        raise

    return ValidatedStoredDocument(
        original_filename=display_name,
        file_extension=file_extension,
        mime_type=mime_type,
        stored_file=stored,
    )
