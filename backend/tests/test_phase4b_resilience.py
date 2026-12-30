"""Milestone 4 Phase 4B tests: XML bomb defense, isolated parser, lease heartbeats, ops CLI."""

import json
import os
import tarfile
import time
import uuid
import zipfile
import zlib
from datetime import UTC, datetime, timedelta
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest
from sqlalchemy import select

from app.backup import (
    BACKUP_FORMAT_VERSION,
    BackupError,
    _archive_uploads,
    _inspect_uploads_archive,
    _sha256_file,
    _validate_db_ident,
    _validate_docker_container,
    restore_backup,
    verify_backup,
)
from app.core.config import Settings
from app.core.errors import AppError
from app.db.base import Base
from app.models.entities import (
    EMBEDDING_DIMENSION,
    Document,
    IngestionJob,
    Organization,
    OrganizationMembership,
    User,
)
from app.ops import cleanup_terminal_ingestion_jobs, reconcile_storage
from app.ops import main as ops_main
from app.services.document_validation import validate_and_store_upload, validate_docx_archive
from app.services.extraction import (
    DocumentExtractionError,
    extract_document_text_isolated,
    extract_pdf,
)
from app.services.ingestion import process_next_job, renew_job_lease
from app.services.ollama import OllamaService
from app.services.storage import LocalDocumentStorage


def _zip_bytes(entries: dict[str, bytes]) -> bytes:
    buf = BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
    return buf.getvalue()


def test_docx_blocks_xml_entity_expansion_and_dtd_across_chunk_boundary() -> None:
    billion_laughs = (
        b'<?xml version="1.0"?>'
        b'<!DOCTYPE lolz [<!ENTITY lol "lol"><!ENTITY lol2 "&lol;&lol;">]>'
        b"<lolz>&lol2;</lolz>"
    )
    evil_docx = _zip_bytes(
        {
            "[Content_Types].xml": b"<Types/>",
            "word/document.xml": billion_laughs,
        }
    )
    with pytest.raises(AppError) as exc:
        validate_docx_archive(evil_docx, max_uncompressed_bytes=1024 * 1024)
    assert exc.value.code == "malformed_document"

    # Place <!ENTITY split right across the 64 KiB streaming read boundary in a .rels entry.
    prefix = b" " * (65_536 - 4)
    split_rels = prefix + b"<!ENTITY x 'y'>"
    split_docx = _zip_bytes(
        {
            "[Content_Types].xml": b"<Types/>",
            "word/document.xml": b"<doc/>",
            "word/_rels/document.xml.rels": split_rels,
        }
    )
    with pytest.raises(AppError) as split_exc:
        validate_docx_archive(split_docx, max_uncompressed_bytes=1024 * 1024)
    assert split_exc.value.code == "malformed_document"

    # UTF-16LE encoded <!ENTITY declaration is also blocked.
    utf16_xml = '<?xml version="1.0" encoding="UTF-16"?><!ENTITY a "b"><doc/>'.encode("utf-16-le")
    utf16_docx = _zip_bytes(
        {
            "[Content_Types].xml": b"<Types/>",
            "word/document.xml": utf16_xml,
        }
    )
    with pytest.raises(AppError) as u16_exc:
        validate_docx_archive(utf16_docx, max_uncompressed_bytes=1024 * 1024)
    assert u16_exc.value.code == "malformed_document"


def test_upload_validation_handles_streaming_utf8_and_docx_without_full_ram_read(
    tmp_path: Path,
) -> None:
    storage = LocalDocumentStorage(tmp_path / "uploads")
    org_id = uuid.uuid4()

    # Valid multi-chunk UTF-8 emoji split across chunk boundaries passes streaming validator.
    emoji_bytes = ("Hello 🌍 world\n" * 5000).encode("utf-8")
    chunks = [emoji_bytes[i : i + 101] for i in range(0, len(emoji_bytes), 101)]
    stored = validate_and_store_upload(
        storage,
        organization_id=org_id,
        document_id=uuid.uuid4(),
        filename="unicode.txt",
        content_type="text/plain",
        chunks=chunks,
        max_upload_bytes=1024 * 1024,
        max_docx_uncompressed_bytes=2 * 1024 * 1024,
    )
    assert stored.stored_file.size_bytes == len(emoji_bytes)

    # Confirm upload-time validation never calls storage.read_bytes().
    with patch.object(
        storage,
        "read_bytes",
        side_effect=AssertionError("read_bytes must not be called during upload validation"),
    ):
        stored2 = validate_and_store_upload(
            storage,
            organization_id=org_id,
            document_id=uuid.uuid4(),
            filename="fast.txt",
            content_type="text/plain",
            chunks=[b"fast streaming check"],
            max_upload_bytes=1024 * 1024,
            max_docx_uncompressed_bytes=2 * 1024 * 1024,
        )
    assert stored2.file_extension == "txt"

    # Deleting both files prunes the now-empty organization directory cleanly.
    org_dir = storage.root_dir / str(org_id)
    assert org_dir.exists()
    assert storage.delete(stored.stored_file.storage_key, organization_id=org_id) is True
    assert storage.delete(stored2.stored_file.storage_key, organization_id=org_id) is True
    assert not org_dir.exists()


def test_isolated_subprocess_extraction_success_error_and_timeout(tmp_path: Path) -> None:
    md_file = tmp_path / "doc.md"
    md_file.write_text("# Heading\n\nSafe subprocess extraction.", encoding="utf-8")
    extracted = extract_document_text_isolated(
        md_file,
        "md",
        max_upload_bytes=1024 * 1024,
        timeout_seconds=15.0,
    )
    assert extracted.segments[0].section_title == "Heading"
    assert "Safe subprocess extraction." in extracted.segments[0].text

    evil_docx = tmp_path / "evil.docx"
    evil_docx.write_bytes(
        _zip_bytes(
            {
                "[Content_Types].xml": b"<Types/>",
                "word/document.xml": b'<!DOCTYPE a [<!ENTITY b "c">]><doc/>',
            }
        )
    )
    with pytest.raises(DocumentExtractionError) as exc:
        extract_document_text_isolated(
            evil_docx,
            "docx",
            max_upload_bytes=1024 * 1024,
            timeout_seconds=15.0,
        )
    assert exc.value.code == "malformed_document"

    # Verify wall-clock timeout terminates an unresponsive worker child cleanly.
    def _hang_worker(*_args) -> None:
        time.sleep(10)

    with (
        patch("app.services.extraction._isolated_extraction_worker", side_effect=_hang_worker),
        patch("app.services.extraction.multiprocessing.get_context") as mock_ctx,
    ):

        class _AliveProc:
            def __init__(self, target, args, daemon):
                self.exitcode = None
                self._alive = False

            def start(self):
                self._alive = True

            def join(self, timeout=None):
                pass

            def is_alive(self):
                return self._alive

            def terminate(self):
                self._alive = False

            def kill(self):
                self._alive = False

        mock_ctx.return_value.Process = _AliveProc
        with pytest.raises(DocumentExtractionError) as timeout_exc:
            extract_document_text_isolated(
                md_file,
                "md",
                max_upload_bytes=1024 * 1024,
                timeout_seconds=0.5,
            )
        assert timeout_exc.value.code == "extraction_timeout"


def test_worker_lease_heartbeat_renews_and_aborts_on_lease_loss(client) -> None:
    session_factory = client.app.state.session_factory
    storage: LocalDocumentStorage = client.app.state.document_storage
    settings: Settings = client.app.state.settings.model_copy(
        update={"worker_lease_seconds": 120, "chunk_size_chars": 100, "chunk_overlap_chars": 0}
    )

    with session_factory() as db:
        org = Organization(name="HB Org", slug="hb-org")
        user = User(email="hb@ex.com", password_hash="x", name="HB")
        db.add_all([org, user])
        db.flush()
        db.add(
            OrganizationMembership(
                user_id=user.id, organization_id=org.id, role="admin", status="active"
            )
        )
        doc_id = uuid.uuid4()
        # Generate > 16 chunks (2+ embedding batches of 16).
        body = "\n\n".join(f"Paragraph {i} contains enough content for a chunk." for i in range(40))
        stored = storage.save_bytes(
            organization_id=org.id,
            document_id=doc_id,
            file_extension="txt",
            data=body.encode("utf-8"),
        )
        db.add(
            Document(
                id=doc_id,
                organization_id=org.id,
                uploaded_by_user_id=user.id,
                original_filename="hb.txt",
                file_extension="txt",
                mime_type="text/plain",
                size_bytes=stored.size_bytes,
                content_hash=stored.content_hash,
                storage_key=stored.storage_key,
                status="pending",
            )
        )
        job = IngestionJob(
            organization_id=org.id,
            document_id=doc_id,
            job_type="ingest",
            status="queued",
            attempt_count=0,
            max_attempts=3,
        )
        db.add(job)
        db.commit()
        job_id = job.id

    batches_seen = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal batches_seen
        batches_seen += 1
        body_json = json.loads(request.content.decode("utf-8"))
        # On batch 1, simulate lease loss (another worker took over).
        if batches_seen == 1:
            with session_factory() as db:
                j = db.get(IngestionJob, job_id)
                assert j is not None
                j.locked_by = "other-worker"
                db.commit()
        vectors = [[0.1] * EMBEDDING_DIMENSION for _ in body_json["input"]]
        return httpx.Response(200, json={"embeddings": vectors})

    ollama = OllamaService(
        base_url="http://127.0.0.1:11434",
        sync_transport=httpx.MockTransport(handler),
    )
    outcome = process_next_job(
        session_factory,
        storage=storage,
        ollama_service=ollama,
        settings=settings,
        worker_id="w-hb",
        run_stale_recovery=False,
        heartbeat_interval_seconds=0.0,
    )
    assert outcome == "lease_lost"
    # Aborted immediately after batch 1 instead of wasting remaining batches!
    assert batches_seen == 1

    # Also verify renew_job_lease extends expiry when still owned by the worker.
    with session_factory() as db:
        j = db.get(IngestionJob, job_id)
        assert j is not None
        j.locked_by = "w-hb"
        old_exp = datetime.now(UTC) + timedelta(seconds=5)
        j.lease_expires_at = old_exp
        db.commit()

        from app.services.ingestion import ClaimedJob

        claimed = ClaimedJob(
            job_id=j.id,
            organization_id=j.organization_id,
            document_id=j.document_id,
            storage_key=stored.storage_key,
            file_extension="txt",
            attempt_count=1,
            max_attempts=3,
        )
        assert renew_job_lease(db, claimed=claimed, worker_id="w-hb", lease_seconds=120) is True
        db.refresh(j)
        new_exp = (
            j.lease_expires_at.replace(tzinfo=UTC)
            if j.lease_expires_at and j.lease_expires_at.tzinfo is None
            else j.lease_expires_at
        )
        assert new_exp is not None and new_exp > old_exp + timedelta(seconds=60)


def test_ops_reconcile_storage_and_cleanup_terminal_jobs(tmp_path: Path) -> None:
    settings = Settings(
        environment="test",
        database_url=f"sqlite:///{tmp_path / 'ops.db'}",
        jwt_secret_key="ops-test-secret-not-for-production-0123456789abcdef",
        document_storage_dir=str(tmp_path / "uploads"),
    )
    from app.db.session import create_db_engine, create_session_factory

    engine = create_db_engine(settings)
    assert engine is not None
    Base.metadata.create_all(bind=engine)
    session_factory = create_session_factory(engine)
    assert session_factory is not None
    storage = LocalDocumentStorage(settings.document_storage_dir)

    try:
        with session_factory() as db:
            org = Organization(name="Ops Org", slug="ops-org")
            user = User(email="ops@ex.com", password_hash="x", name="Ops")
            db.add_all([org, user])
            db.flush()

            # 1. Valid file + DB row.
            valid_id = uuid.uuid4()
            valid_stored = storage.save_bytes(
                organization_id=org.id,
                document_id=valid_id,
                file_extension="txt",
                data=b"valid",
            )
            db.add(
                Document(
                    id=valid_id,
                    organization_id=org.id,
                    uploaded_by_user_id=user.id,
                    original_filename="valid.txt",
                    file_extension="txt",
                    mime_type="text/plain",
                    size_bytes=valid_stored.size_bytes,
                    content_hash=valid_stored.content_hash,
                    storage_key=valid_stored.storage_key,
                    status="ready",
                )
            )
            # 2. DB row whose file is missing on disk.
            missing_id = uuid.uuid4()
            db.add(
                Document(
                    id=missing_id,
                    organization_id=org.id,
                    uploaded_by_user_id=user.id,
                    original_filename="missing.txt",
                    file_extension="txt",
                    mime_type="text/plain",
                    size_bytes=5,
                    content_hash="b" * 64,
                    storage_key=f"{org.id}/{missing_id}.txt",
                    status="ready",
                )
            )
            # 3. Old orphan file (no DB row) + fresh orphan file (within grace period).
            old_orphan = storage.save_bytes(
                organization_id=org.id,
                document_id=uuid.uuid4(),
                file_extension="txt",
                data=b"old orphan",
            )
            old_orphan_path = storage.path_for_key(old_orphan.storage_key)
            old_ts = time.time() - 7200
            os.utime(old_orphan_path, (old_ts, old_ts))

            fresh_orphan = storage.save_bytes(
                organization_id=org.id,
                document_id=uuid.uuid4(),
                file_extension="txt",
                data=b"fresh in-flight",
            )
            # 4. Stale temp file.
            tmp_file = storage.root_dir / str(org.id) / ".stale.1234.tmp"
            tmp_file.write_bytes(b"partial")
            os.utime(tmp_file, (old_ts, old_ts))

            # Jobs: 1 old failed (non-latest), 1 newer succeeded (latest -> must keep!).
            now = datetime.now(UTC)
            old_job = IngestionJob(
                organization_id=org.id,
                document_id=valid_id,
                job_type="ingest",
                status="failed",
                attempt_count=3,
                max_attempts=3,
                created_at=now - timedelta(days=45),
                finished_at=now - timedelta(days=45),
            )
            latest_job = IngestionJob(
                organization_id=org.id,
                document_id=valid_id,
                job_type="ingest",
                status="succeeded",
                attempt_count=1,
                max_attempts=3,
                created_at=now - timedelta(days=40),
                finished_at=now - timedelta(days=40),
            )
            db.add_all([old_job, latest_job])
            db.commit()

            # Dry-run finds everything and deletes NOTHING.
            dry = reconcile_storage(db, storage, grace_seconds=3600, apply=False)
            assert dry.dry_run is True
            assert dry.orphan_files_found == 1
            assert dry.orphan_files_deleted == 0
            assert dry.stale_temp_files_found == 1
            assert dry.stale_temp_files_deleted == 0
            assert dry.missing_files_found == 1
            assert old_orphan_path.exists()
            assert tmp_file.exists()

            # Apply deletes ONLY expired orphan and stale temp; keeps valid and fresh files.
            applied = reconcile_storage(db, storage, grace_seconds=3600, apply=True)
            assert applied.orphan_files_deleted == 1
            assert applied.stale_temp_files_deleted == 1
            assert not old_orphan_path.exists()
            assert not tmp_file.exists()
            assert storage.path_for_key(valid_stored.storage_key).exists()
            assert storage.path_for_key(fresh_orphan.storage_key).exists()

            # Cleanup deletes old non-latest terminal job, keeps latest job intact.
            pruned = cleanup_terminal_ingestion_jobs(db, retention_days=30, now=now)
            assert pruned == 1
            remaining_ids = set(db.scalars(select(IngestionJob.id)).all())
            assert remaining_ids == {latest_job.id}

        # Smoke test CLI subcommands end-to-end.
        assert ops_main(["reconcile-storage", "--grace-seconds", "3600"], settings=settings) == 0
        assert ops_main(["cleanup-tokens", "--retention-days", "30"], settings=settings) == 0
        assert ops_main(["cleanup-jobs", "--retention-days", "30"], settings=settings) == 0
    finally:
        engine.dispose()


def _make_flate_bomb_pdf(uncompressed_bytes: int) -> bytes:
    """Build a minimal 1-page PDF whose FlateDecode stream inflates to `uncompressed_bytes`."""
    payload = b" " * uncompressed_bytes
    compressed = zlib.compress(payload, level=9)
    objs = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        (
            b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Contents 4 0 R >>\nendobj\n"
        ),
        (
            f"4 0 obj\n<< /Filter /FlateDecode /Length {len(compressed)} >>\nstream\n".encode()
            + compressed
            + b"\nendstream\nendobj\n"
        ),
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objs:
        offsets.append(len(out))
        out.extend(obj)
    xref_pos = len(out)
    out.extend(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode())
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode())
    out.extend(
        f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode()
    )
    return bytes(out)


def test_pdf_decompression_limit_and_real_subprocess_memory_limit(tmp_path: Path) -> None:
    bomb_pdf = _make_flate_bomb_pdf(256 * 1024)
    assert len(bomb_pdf) < 4096

    with pytest.raises(DocumentExtractionError) as exc:
        extract_pdf(bomb_pdf, max_pdf_stream_bytes=64 * 1024)
    assert exc.value.code == "pdf_decompression_limit"

    # Real subprocess execution hits tightened PDF stream limit inside child process.
    bomb_path = tmp_path / "bomb.pdf"
    bomb_path.write_bytes(bomb_pdf)
    with pytest.raises(DocumentExtractionError) as iso_exc:
        extract_document_text_isolated(
            bomb_path,
            "pdf",
            max_upload_bytes=1024 * 1024,
            timeout_seconds=15.0,
            max_pdf_stream_bytes=64 * 1024,
        )
    assert iso_exc.value.code == "pdf_decompression_limit"

    # Real RLIMIT_AS enforcement inside spawned subprocess fails safely with sanitized error.
    big_txt = tmp_path / "mem.txt"
    big_txt.write_bytes(b"Hello safe world. " * 2000)
    with pytest.raises(DocumentExtractionError) as mem_exc:
        extract_document_text_isolated(
            big_txt,
            "txt",
            max_upload_bytes=1024 * 1024,
            timeout_seconds=15.0,
            max_memory_bytes=20
            * 1024
            * 1024,  # strictly below Python 3.13 + pypdf/lxml ~46 MiB VMS
        )
    assert mem_exc.value.code in ("extraction_memory_limit", "extraction_resource_limit")


def test_reconcile_storage_deleted_orgs_symlinks_and_active_protection(tmp_path: Path) -> None:
    settings = Settings(
        environment="test",
        database_url=f"sqlite:///{tmp_path / 'rec_org.db'}",
        jwt_secret_key="rec-org-secret-not-for-production-0123456789abcdef",
        document_storage_dir=str(tmp_path / "uploads"),
    )
    from app.db.session import create_db_engine, create_session_factory

    engine = create_db_engine(settings)
    assert engine is not None
    Base.metadata.create_all(bind=engine)
    session_factory = create_session_factory(engine)
    assert session_factory is not None
    storage = LocalDocumentStorage(settings.document_storage_dir)
    old_ts = time.time() - 7200

    try:
        with session_factory() as db:
            active_org = Organization(name="Active Org", slug="active-org")
            user = User(email="act@ex.com", password_hash="x", name="Act")
            db.add_all([active_org, user])
            db.flush()

            valid_id = uuid.uuid4()
            valid_stored = storage.save_bytes(
                organization_id=active_org.id,
                document_id=valid_id,
                file_extension="txt",
                data=b"keep me",
            )
            os.utime(storage.path_for_key(valid_stored.storage_key), (old_ts, old_ts))
            db.add(
                Document(
                    id=valid_id,
                    organization_id=active_org.id,
                    uploaded_by_user_id=user.id,
                    original_filename="keep.txt",
                    file_extension="txt",
                    mime_type="text/plain",
                    size_bytes=valid_stored.size_bytes,
                    content_hash=valid_stored.content_hash,
                    storage_key=valid_stored.storage_key,
                    status="ready",
                )
            )
            db.commit()

            # Simulate a deleted organization leaving behind an old file and an empty old dir.
            deleted_org_id = uuid.uuid4()
            del_stored = storage.save_bytes(
                organization_id=deleted_org_id,
                document_id=uuid.uuid4(),
                file_extension="txt",
                data=b"deleted tenant leftover",
            )
            del_file_path = storage.path_for_key(del_stored.storage_key)
            del_org_dir = storage.root_dir / str(deleted_org_id)
            os.utime(del_file_path, (old_ts, old_ts))
            os.utime(del_org_dir, (old_ts, old_ts))

            empty_deleted_org_dir = storage.root_dir / str(uuid.uuid4())
            empty_deleted_org_dir.mkdir(mode=0o700)
            os.utime(empty_deleted_org_dir, (old_ts, old_ts))

            # Add a suspicious symlink (must be reported and NOT deleted).
            sym_path = storage.root_dir / "suspicious-link"
            outside = tmp_path / "outside.txt"
            outside.write_text("do not touch", encoding="utf-8")
            os.symlink(outside, sym_path)

            # Dry run reports counts without deleting anything.
            dry = reconcile_storage(db, storage, grace_seconds=0, apply=False)
            assert dry.orphan_files_found == 1
            assert dry.deleted_org_files_found == 1
            assert dry.deleted_org_dirs_found == 1
            assert dry.deleted_org_dirs_deleted == 0
            assert dry.suspicious_entries_found == 1
            assert del_file_path.exists()
            assert empty_deleted_org_dir.exists()
            assert sym_path.is_symlink()

            # Apply deletes ONLY deleted-org orphan file and empty deleted-org dir.
            applied = reconcile_storage(db, storage, grace_seconds=0, apply=True)
            assert applied.orphan_files_deleted == 1
            assert applied.deleted_org_dirs_deleted == 1
            assert not del_file_path.exists()
            assert not del_org_dir.exists()
            assert not empty_deleted_org_dir.exists()
            # Active org valid file and external symlink target are untouched!
            assert storage.path_for_key(valid_stored.storage_key).exists()
            assert sym_path.is_symlink() and outside.exists()
    finally:
        engine.dispose()


def test_backup_verification_tamper_detection_and_restore_guards(tmp_path: Path) -> None:
    storage_dir = tmp_path / "uploads"
    storage = LocalDocumentStorage(storage_dir)
    org_id = uuid.uuid4()
    doc_id = uuid.uuid4()
    storage.save_bytes(
        organization_id=org_id,
        document_id=doc_id,
        file_extension="md",
        data=b"# Backup test",
    )

    backup_dir = tmp_path / "nexus-backup-20261230T000000Z"
    backup_dir.mkdir(mode=0o700)
    dump_path = backup_dir / "database.dump"
    dump_path.write_bytes(b"PGDMP-stub-for-offline-check")
    uploads_path = backup_dir / "uploads.tar.gz"
    file_count, total_bytes, skipped = _archive_uploads(storage, uploads_path)
    assert (file_count, total_bytes, skipped) == (1, 13, 0)

    dump_sha, dump_size = _sha256_file(dump_path)
    up_sha, up_size = _sha256_file(uploads_path)
    manifest = {
        "format_version": BACKUP_FORMAT_VERSION,
        "backup_id": backup_dir.name,
        "created_at": datetime.now(UTC).isoformat(),
        "app_version": "0.2.0",
        "alembic_revision": "0005_phase4a_integrity",
        "db_organization_count": 1,
        "db_document_count": 1,
        "db_dump": {"filename": "database.dump", "size_bytes": dump_size, "sha256": dump_sha},
        "uploads_archive": {
            "filename": "uploads.tar.gz",
            "size_bytes": up_size,
            "sha256": up_sha,
            "file_count": file_count,
            "total_bytes": total_bytes,
            "skipped_temp_files": skipped,
        },
        "consistency_status": "consistent",
    }
    (backup_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    # Offline verification succeeds cleanly.
    report = verify_backup(backup_dir=backup_dir, skip_pg_toc=True)
    assert report.valid is True
    assert report.uploads_file_count == 1

    # Restore without --confirm-restore is rejected immediately.
    with pytest.raises(BackupError, match="confirm-restore"):
        restore_backup(
            backup_dir=backup_dir,
            storage_dir=tmp_path / "target",
            confirm_restore=False,
        )

    # Tampering database.dump fails SHA-256 verification.
    dump_path.write_bytes(b"TAMPERED")
    with pytest.raises(BackupError, match="SHA-256"):
        verify_backup(backup_dir=backup_dir, skip_pg_toc=True)

    # Unsafe traversal entry in uploads.tar.gz is rejected.
    evil_tar = tmp_path / "evil.tar.gz"
    with tarfile.open(evil_tar, "w:gz") as tar:
        info = tarfile.TarInfo(name="../escape.txt")
        data = b"evil"
        info.size = len(data)
        tar.addfile(info, BytesIO(data))
    with pytest.raises(BackupError, match="unsafe"):
        _inspect_uploads_archive(evil_tar)

    # Invalid container/db identifiers rejected.
    with pytest.raises(BackupError):
        _validate_docker_container("bad;rm -rf /")
    with pytest.raises(BackupError):
        _validate_db_ident("nexus; DROP TABLE users", "user")
