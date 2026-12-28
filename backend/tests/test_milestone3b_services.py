"""Comprehensive Phase 3B tests: storage, validation, extraction, and chunking."""

import hashlib
import io
import os
import stat
import uuid
import zipfile
from pathlib import Path

import docx
import pytest

from app.core.errors import AppError
from app.services.chunking import chunk_extracted_document
from app.services.document_validation import (
    sanitize_display_filename,
    validate_and_store_upload,
    validate_docx_archive,
    validate_upload_stream,
)
from app.services.extraction import (
    DocumentExtractionError,
    ExtractedDocument,
    ExtractedSegment,
    extract_document_text,
    normalize_text,
)
from app.services.storage import LocalDocumentStorage, build_storage_key


def _pdf_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _make_pdf(pages: list[str | None]) -> bytes:
    """Build a minimal valid PDF 1.4 in memory (`None` creates a blank/image-only page)."""
    objects: list[bytes] = []

    def add_obj(body: bytes) -> int:
        objects.append(body)
        return len(objects)

    catalog_id = add_obj(b"")  # placeholder
    pages_id = add_obj(b"")  # placeholder
    font_id = add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    page_ids: list[int] = []
    for page_text in pages:
        if page_text is None or not page_text:
            content = b""
        else:
            escaped = _pdf_escape(page_text).encode("latin-1")
            content = b"BT /F1 12 Tf 72 720 Td (" + escaped + b") Tj ET"
        stream_obj = (
            f"<< /Length {len(content)} >>\nstream\n".encode("ascii") + content + b"\nendstream"
        )
        content_id = add_obj(stream_obj)
        page_id = add_obj(
            f"<< /Type /Page /Parent {pages_id} 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 {font_id} 0 R >> >> "
            f"/Contents {content_id} 0 R >>".encode("ascii")
        )
        page_ids.append(page_id)

    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects[catalog_id - 1] = f"<< /Type /Catalog /Pages {pages_id} 0 R >>".encode("ascii")
    objects[pages_id - 1] = f"<< /Type /Pages /Kids [ {kids} ] /Count {len(page_ids)} >>".encode(
        "ascii"
    )

    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for idx, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out.extend(f"{idx} 0 obj\n".encode("ascii"))
        out.extend(body)
        out.extend(b"\nendobj\n")

    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    out.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    out.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root {catalog_id} 0 R >>\n"
        f"startxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    return bytes(out)


def _make_docx(sections: list[tuple[str | None, list[str]]], table_rows=None) -> bytes:
    document = docx.Document()
    for heading, paragraphs in sections:
        if heading:
            document.add_heading(heading, level=1)
        for para in paragraphs:
            document.add_paragraph(para)
    if table_rows:
        tbl = document.add_table(rows=len(table_rows), cols=len(table_rows[0]))
        for r_idx, row in enumerate(table_rows):
            for c_idx, val in enumerate(row):
                tbl.cell(r_idx, c_idx).text = val
    buf = io.BytesIO()
    document.save(buf)
    return buf.getvalue()


def _make_zip(entries: dict[str, bytes], *, compress: bool = True) -> bytes:
    buf = io.BytesIO()
    method = zipfile.ZIP_DEFLATED if compress else zipfile.ZIP_STORED
    with zipfile.ZipFile(buf, "w", compression=method) as archive:
        for name, content in entries.items():
            archive.writestr(name, content)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# 1. Secure file storage tests
# ---------------------------------------------------------------------------


def test_storage_saves_reads_deletes_with_strict_permissions(tmp_path: Path) -> None:
    storage = LocalDocumentStorage(tmp_path / "uploads")
    org_id = uuid.uuid4()
    doc_id = uuid.uuid4()
    payload = b"Hello secure storage!\n"

    stored = storage.save_stream(
        organization_id=org_id,
        document_id=doc_id,
        file_extension="txt",
        chunks=[b"Hello ", b"secure ", b"storage!\n"],
        max_bytes=1024,
    )
    assert stored.storage_key == f"{org_id}/{doc_id}.txt"
    assert stored.size_bytes == len(payload)
    assert stored.content_hash == hashlib.sha256(payload).hexdigest()

    disk_path = storage.path_for_key(stored.storage_key, organization_id=org_id)
    assert disk_path.is_file()
    if os.name == "posix":
        assert stat.S_IMODE(storage.root_dir.stat().st_mode) == 0o700
        assert stat.S_IMODE(disk_path.parent.stat().st_mode) == 0o700
        assert stat.S_IMODE(disk_path.stat().st_mode) == 0o600

    assert storage.read_bytes(stored.storage_key, organization_id=org_id) == payload

    # Cross-tenant key access rejected at storage layer.
    with pytest.raises(AppError) as cross:
        storage.read_bytes(stored.storage_key, organization_id=uuid.uuid4())
    assert cross.value.code == "storage_access_denied"

    assert storage.delete(stored.storage_key, organization_id=org_id) is True
    assert storage.delete(stored.storage_key, organization_id=org_id) is False

    with pytest.raises(AppError) as missing:
        storage.read_bytes(stored.storage_key, organization_id=org_id)
    assert missing.value.code == "document_file_missing"


def test_storage_blocks_path_traversal_and_symlinks(tmp_path: Path) -> None:
    storage = LocalDocumentStorage(tmp_path / "uploads")
    org_id = uuid.uuid4()
    doc_id = uuid.uuid4()
    outside = tmp_path / "secret.txt"
    outside.write_bytes(b"top secret")

    for bad_key in (
        "../secret.txt",
        f"{org_id}/../../secret.txt",
        "/etc/passwd",
        f"{org_id}\\{doc_id}.txt",
        f"{org_id}/{doc_id}.exe",
        f"{org_id}/user-filename.pdf",
        f"{org_id}/{doc_id}.txt\x00.pdf",
    ):
        with pytest.raises(AppError) as exc:
            storage.path_for_key(bad_key)
        assert exc.value.code == "storage_access_denied"

    # Symlinked org directory rejected.
    storage.root_dir.mkdir(parents=True, mode=0o700)
    symlink_org = storage.root_dir / str(org_id)
    symlink_org.symlink_to(tmp_path)
    key = build_storage_key(org_id, doc_id, "txt")
    with pytest.raises(AppError) as sym_dir_exc:
        storage.read_bytes(key, organization_id=org_id)
    assert sym_dir_exc.value.code == "storage_access_denied"

    # Symlinked target file rejected.
    org2 = uuid.uuid4()
    doc2 = uuid.uuid4()
    org2_dir = storage.root_dir / str(org2)
    org2_dir.mkdir(mode=0o700)
    sym_file = org2_dir / f"{doc2}.txt"
    sym_file.symlink_to(outside)
    key2 = build_storage_key(org2, doc2, "txt")
    with pytest.raises(AppError) as sym_file_exc:
        storage.read_bytes(key2, organization_id=org2)
    assert sym_file_exc.value.code == "storage_access_denied"
    with pytest.raises(AppError) as sym_del_exc:
        storage.delete(key2, organization_id=org2)
    assert sym_del_exc.value.code == "storage_access_denied"
    assert outside.exists()


def test_storage_cleans_up_temp_files_on_failure(tmp_path: Path) -> None:
    storage = LocalDocumentStorage(tmp_path / "uploads")
    org_id = uuid.uuid4()
    doc_id = uuid.uuid4()

    def failing_chunks():
        yield b"partial data"
        raise RuntimeError("stream interrupted")

    with pytest.raises(RuntimeError, match="stream interrupted"):
        storage.save_stream(
            organization_id=org_id,
            document_id=doc_id,
            file_extension="txt",
            chunks=failing_chunks(),
            max_bytes=1024,
        )

    org_dir = storage.root_dir / str(org_id)
    assert list(org_dir.iterdir()) == []

    # Exceeding max_bytes aborts and leaves zero temp/final files behind.
    with pytest.raises(AppError) as too_big:
        storage.save_stream(
            organization_id=org_id,
            document_id=doc_id,
            file_extension="txt",
            chunks=[b"a" * 50, b"b" * 60],
            max_bytes=100,
        )
    assert too_big.value.code == "file_too_large"
    assert list(org_dir.iterdir()) == []


# ---------------------------------------------------------------------------
# 2. Upload validation tests
# ---------------------------------------------------------------------------


def test_sanitize_display_filename() -> None:
    assert sanitize_display_filename("../../evil\\dir/report.pdf") == "report.pdf"
    assert sanitize_display_filename("bad\x00name\n.txt") == "badname.txt"
    assert sanitize_display_filename("..") == "document"
    assert sanitize_display_filename("") == "document"
    long_name = "a" * 300 + ".docx"
    sanitized = sanitize_display_filename(long_name)
    assert len(sanitized) == 255
    assert sanitized.endswith(".docx")


def test_validation_accepts_all_four_supported_formats(tmp_path: Path) -> None:
    pdf_bytes = _make_pdf(["Hello PDF world"])
    docx_bytes = _make_docx([("Intro", ["Hello DOCX world"])])
    txt_bytes = b"Hello plain text world"
    md_bytes = b"# Title\n\nHello **Markdown** world"

    cases = [
        ("doc.pdf", "application/pdf", pdf_bytes, "pdf"),
        (
            "doc.docx",
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            docx_bytes,
            "docx",
        ),
        ("doc.txt", "text/plain; charset=utf-8", txt_bytes, "txt"),
        ("doc.md", "text/markdown", md_bytes, "md"),
    ]
    storage = LocalDocumentStorage(tmp_path / "uploads")
    org_id = uuid.uuid4()

    for filename, mime, data, expected_ext in cases:
        validated = validate_upload_stream(
            filename=filename,
            content_type=mime,
            chunks=[data[:10], data[10:]],
            max_upload_bytes=1024 * 1024,
            max_docx_uncompressed_bytes=5 * 1024 * 1024,
        )
        assert validated.file_extension == expected_ext
        assert validated.content_hash == hashlib.sha256(data).hexdigest()

        stored = validate_and_store_upload(
            storage,
            organization_id=org_id,
            document_id=uuid.uuid4(),
            filename=filename,
            content_type=mime,
            chunks=[data],
            max_upload_bytes=1024 * 1024,
            max_docx_uncompressed_bytes=5 * 1024 * 1024,
        )
        assert stored.file_extension == expected_ext
        assert storage.read_bytes(stored.stored_file.storage_key, organization_id=org_id) == data


def test_validation_rejects_bad_extensions_mimes_signatures_and_encoding(tmp_path: Path) -> None:
    # Unsupported extension.
    with pytest.raises(AppError) as ext_exc:
        validate_upload_stream(
            filename="script.exe",
            content_type="application/octet-stream",
            chunks=[b"MZ"],
            max_upload_bytes=1024,
            max_docx_uncompressed_bytes=1024,
        )
    assert ext_exc.value.code == "unsupported_file_type"

    # MIME mismatch.
    with pytest.raises(AppError) as mime_exc:
        validate_upload_stream(
            filename="report.pdf",
            content_type="text/html",
            chunks=[_make_pdf(["Hi"])],
            max_upload_bytes=100_000,
            max_docx_uncompressed_bytes=100_000,
        )
    assert mime_exc.value.code == "mime_type_mismatch"

    # Invalid PDF signature (and confirms validate_and_store_upload removes stored file!).
    storage = LocalDocumentStorage(tmp_path / "uploads")
    org_id = uuid.uuid4()
    with pytest.raises(AppError) as sig_exc:
        validate_and_store_upload(
            storage,
            organization_id=org_id,
            document_id=uuid.uuid4(),
            filename="fake.pdf",
            content_type="application/pdf",
            chunks=[b"not actually a pdf"],
            max_upload_bytes=10_000,
            max_docx_uncompressed_bytes=10_000,
        )
    assert sig_exc.value.code == "invalid_file_signature"
    assert list((storage.root_dir / str(org_id)).iterdir()) == []

    # Invalid UTF-8 and NUL byte rejection.
    with pytest.raises(AppError) as utf8_exc:
        validate_upload_stream(
            filename="bad.txt",
            content_type="text/plain",
            chunks=[b"\xff\xfe\xfd"],
            max_upload_bytes=1024,
            max_docx_uncompressed_bytes=1024,
        )
    assert utf8_exc.value.code == "invalid_text_encoding"

    with pytest.raises(AppError) as nul_exc:
        validate_upload_stream(
            filename="nul.md",
            content_type="text/markdown",
            chunks=[b"hello\x00world"],
            max_upload_bytes=1024,
            max_docx_uncompressed_bytes=1024,
        )
    assert nul_exc.value.code == "invalid_text_encoding"

    # Streaming upload limit aborts before buffering entire input.
    read_count = 0

    def huge_stream():
        nonlocal read_count
        for _ in range(100):
            read_count += 1
            yield b"x" * 1024

    with pytest.raises(AppError) as ov_exc:
        validate_upload_stream(
            filename="big.txt",
            content_type="text/plain",
            chunks=huge_stream(),
            max_upload_bytes=4096,
            max_docx_uncompressed_bytes=10_000,
        )
    assert ov_exc.value.code == "file_too_large"
    assert read_count <= 6


def test_docx_zip_bomb_and_malformed_archive_protections() -> None:
    # Missing required OOXML entries.
    missing_xml = _make_zip({"hello.txt": b"not a docx"})
    with pytest.raises(AppError) as miss_exc:
        validate_docx_archive(missing_xml, max_uncompressed_bytes=10_000)
    assert miss_exc.value.code == "invalid_file_signature"

    # Path traversal entry inside ZIP.
    evil_zip = _make_zip(
        {
            "[Content_Types].xml": b"<Types/>",
            "word/document.xml": b"<doc/>",
            "../escape.txt": b"boom",
        }
    )
    with pytest.raises(AppError) as trav_exc:
        validate_docx_archive(evil_zip, max_uncompressed_bytes=10_000)
    assert trav_exc.value.code == "malformed_document"

    # Too many entries.
    many_entries = {
        "[Content_Types].xml": b"<Types/>",
        "word/document.xml": b"<doc/>",
        **{f"extra/{i}.txt": b"x" for i in range(15)},
    }
    with pytest.raises(AppError) as count_exc:
        validate_docx_archive(
            _make_zip(many_entries),
            max_uncompressed_bytes=100_000,
            max_entries=10,
        )
    assert count_exc.value.code == "docx_too_many_entries"

    # High-compression bomb exceeding uncompressed byte cap.
    bomb_zip = _make_zip(
        {
            "[Content_Types].xml": b"<Types/>",
            "word/document.xml": b"A" * (2 * 1024 * 1024),
        },
        compress=True,
    )
    assert len(bomb_zip) < 20_000
    with pytest.raises(AppError) as bomb_exc:
        validate_docx_archive(bomb_zip, max_uncompressed_bytes=512 * 1024)
    assert bomb_exc.value.code == "docx_zip_bomb"


# ---------------------------------------------------------------------------
# 3. Text extraction tests
# ---------------------------------------------------------------------------


def test_extraction_all_formats_and_metadata() -> None:
    pdf = _make_pdf(["Page one text.", "Page two text."])
    extracted_pdf = extract_document_text(pdf, "pdf")
    assert extracted_pdf.page_count == 2
    assert [(s.page_number, s.text) for s in extracted_pdf.segments] == [
        (1, "Page one text."),
        (2, "Page two text."),
    ]

    dbytes = _make_docx(
        [
            ("Overview", ["First paragraph."]),
            ("Details", ["Second paragraph."]),
        ],
        table_rows=[["Key", "Value"], ["Tier", "Enterprise"]],
    )
    extracted_docx = extract_document_text(dbytes, "docx")
    assert extracted_docx.segments[0].section_title == "Overview"
    assert "First paragraph." in extracted_docx.segments[0].text
    assert extracted_docx.segments[1].section_title == "Details"
    assert "Tier | Enterprise" in extracted_docx.segments[1].text

    md = (
        b"# Intro\r\nWelcome\x07!\r\n\r\n"
        b"```bash\n# Not a heading\necho hi\n```\n\n"
        b"## Security\nTenant isolation is mandatory.\n"
    )
    extracted_md = extract_document_text(md, "md")
    assert [s.section_title for s in extracted_md.segments] == ["Intro", "Security"]
    assert "\x07" not in extracted_md.segments[0].text
    assert "# Not a heading" in extracted_md.segments[0].text

    extracted_txt = extract_document_text(b"Line 1\r\n\r\n\r\nLine 2\x0c", "txt")
    assert extracted_txt.segments[0].text == "Line 1\n\nLine 2"


def test_extraction_limits_empty_pdf_and_corrupt_files() -> None:
    # Empty / image-only PDF -> no_extractable_text.
    blank_pdf = _make_pdf([None, "   "])
    with pytest.raises(DocumentExtractionError) as empty_exc:
        extract_document_text(blank_pdf, "pdf")
    assert empty_exc.value.code == "no_extractable_text"

    # Page limit exceeded.
    three_page = _make_pdf(["p1", "p2", "p3"])
    with pytest.raises(DocumentExtractionError) as page_exc:
        extract_document_text(three_page, "pdf", max_pdf_pages=2)
    assert page_exc.value.code == "pdf_page_limit_exceeded"

    # Character limit exceeded.
    with pytest.raises(DocumentExtractionError) as char_exc:
        extract_document_text(b"A" * 200, "txt", max_extracted_chars=100)
    assert char_exc.value.code == "extracted_text_too_large"

    # Corrupt PDF handled safely.
    with pytest.raises(DocumentExtractionError) as corrupt_pdf:
        extract_document_text(b"%PDF-1.4\nnot valid xref", "pdf")
    assert corrupt_pdf.value.code == "corrupt_document"

    # Corrupt DOCX XML handled safely.
    bad_docx = _make_zip(
        {
            "[Content_Types].xml": b"<Types/>",
            "word/document.xml": b"<broken-xml",
        }
    )
    with pytest.raises(DocumentExtractionError) as corrupt_docx:
        extract_document_text(bad_docx, "docx")
    assert corrupt_docx.value.code == "corrupt_document"

    # Control-char normalization keeps meaningful newlines.
    assert normalize_text("a\r\nb\x00\x08c\n\n\n\nd\t ") == "a\nbc\n\nd"


# ---------------------------------------------------------------------------
# 4. Deterministic chunking tests
# ---------------------------------------------------------------------------


def test_chunking_boundaries_overlap_metadata_and_determinism() -> None:
    doc = ExtractedDocument(
        segments=[
            ExtractedSegment(
                text=(
                    "Paragraph one introduces Nexus AI security controls. "
                    "It explains server-side tenant isolation clearly.\n\n"
                    "Paragraph two covers pgvector indexing and local Ollama embeddings. "
                    "Every chunk keeps exact page metadata."
                ),
                page_number=1,
                section_title="Architecture",
            ),
            ExtractedSegment(
                text="Second page short note.",
                page_number=2,
                section_title="Summary",
            ),
        ],
        total_chars=250,
        page_count=2,
    )

    chunks_1 = chunk_extracted_document(doc, chunk_size=120, chunk_overlap=25, max_chunks=20)
    chunks_2 = chunk_extracted_document(doc, chunk_size=120, chunk_overlap=25, max_chunks=20)

    assert chunks_1 == chunks_2  # strictly deterministic
    assert [c.chunk_index for c in chunks_1] == list(range(len(chunks_1)))
    assert all(0 < c.char_count <= 120 and c.char_count == len(c.content) for c in chunks_1)

    # Last chunk belongs solely to page 2 / Summary (never smeared across segments).
    assert chunks_1[-1].page_number == 2
    assert chunks_1[-1].section_title == "Summary"
    assert chunks_1[-1].content == "Second page short note."
    assert all(c.page_number == 1 and c.section_title == "Architecture" for c in chunks_1[:-1])


def test_chunking_handles_long_unbroken_tokens_and_max_chunk_limit() -> None:
    doc = ExtractedDocument(
        segments=[ExtractedSegment(text="A" * 550)],
        total_chars=550,
    )
    chunks = chunk_extracted_document(doc, chunk_size=100, chunk_overlap=20, max_chunks=20)
    assert len(chunks) >= 6
    assert all(0 < c.char_count <= 100 for c in chunks)

    with pytest.raises(DocumentExtractionError) as limit_exc:
        chunk_extracted_document(doc, chunk_size=100, chunk_overlap=20, max_chunks=3)
    assert limit_exc.value.code == "chunk_limit_exceeded"

    with pytest.raises(ValueError):
        chunk_extracted_document(doc, chunk_size=100, chunk_overlap=100, max_chunks=10)
