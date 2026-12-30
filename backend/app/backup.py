"""Safe paired PostgreSQL + uploaded-documents backup, verification, and restore CLI.

Usage:
  python -m app.backup create  --output-dir ../backups [--docker-container nexus-postgres]
  python -m app.backup verify  --backup-dir ../backups/nexus-backup-... [--docker-container ...]
  python -m app.backup restore --backup-dir ../backups/nexus-backup-... --confirm-restore ...

Security and safety invariants:
- Backup directories are created with mode 0700 and files with mode 0600.
- Credentials are never passed on command-line arguments, logged, or saved in manifests.
- Backups are staged atomically; failed backups are cleaned up without partial output.
- Restore ALWAYS verifies SHA-256 checksums, tar entry containment, and pg_restore TOC first.
- Restore refuses to touch a non-empty database or non-empty upload directory unless explicit
  override flags (`--allow-non-empty-db`, `--allow-non-empty-storage`) AND `--confirm-restore`
  are supplied.
"""

import argparse
import contextlib
import hashlib
import io
import json
import logging
import os
import re
import shutil
import subprocess
import tarfile
import uuid
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

from sqlalchemy import create_engine, text
from sqlalchemy.exc import SQLAlchemyError

from app.core.config import Settings, get_settings
from app.core.logging import configure_logging
from app.services.storage import _STORAGE_KEY_RE, LocalDocumentStorage, _fsync_dir_quietly

logger = logging.getLogger(__name__)
BACKUP_FORMAT_VERSION = 1
_LABEL_RE = re.compile(r"^[A-Za-z0-9_-]{1,32}$")
_DOCKER_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
_SAFE_DB_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_$-]{0,62}$")
_HASH_CHUNK_BYTES = 64 * 1024
_DB_DUMP_FILENAME = "database.dump"
_UPLOADS_ARCHIVE_FILENAME = "uploads.tar.gz"
_MANIFEST_FILENAME = "manifest.json"


class BackupError(RuntimeError):
    """Sanitized operational error raised by backup, verify, or restore commands."""


@dataclass(frozen=True, slots=True)
class PgConnectionParams:
    host: str
    port: str
    user: str
    password: str | None
    database: str


def _parse_pg_url(database_url: str) -> PgConnectionParams:
    normalized = database_url.replace("postgresql+psycopg://", "postgresql://", 1)
    parsed = urlsplit(normalized)
    if parsed.scheme not in ("postgresql", "postgres"):
        raise BackupError("Backup requires a PostgreSQL database URL.")
    db_name = unquote(parsed.path.lstrip("/"))
    if not parsed.hostname or not parsed.username or not db_name:
        raise BackupError("PostgreSQL URL must include hostname, username, and database name.")
    return PgConnectionParams(
        host=parsed.hostname,
        port=str(parsed.port or 5432),
        user=unquote(parsed.username),
        password=unquote(parsed.password) if parsed.password is not None else None,
        database=db_name,
    )


def _validate_docker_container(container: str) -> str:
    if not _DOCKER_NAME_RE.fullmatch(container):
        raise BackupError("Invalid Docker container name.")
    return container


def _validate_db_ident(value: str, label: str) -> str:
    if not _SAFE_DB_IDENT_RE.fullmatch(value):
        raise BackupError(f"Invalid PostgreSQL {label}.")
    return value


def _sha256_file(path: Path) -> tuple[str, int]:
    hasher = hashlib.sha256()
    size = 0
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(_HASH_CHUNK_BYTES)
            if not chunk:
                break
            size += len(chunk)
            hasher.update(chunk)
    return hasher.hexdigest(), size


def _chmod_quietly(path: Path, mode: int) -> None:
    with contextlib.suppress(OSError, NotImplementedError):
        os.chmod(path, mode)


def _pg_env(params: PgConnectionParams) -> dict[str, str]:
    env = dict(os.environ)
    env["PGHOST"] = params.host
    env["PGPORT"] = params.port
    env["PGUSER"] = params.user
    env["PGDATABASE"] = params.database
    if params.password is not None:
        env["PGPASSWORD"] = params.password
    return env


def _docker_pg_shell_cmd(
    tool: str,
    extra_args: str,
    *,
    db_user: str | None = None,
    db_name: str | None = None,
) -> list[str]:
    user_expr = _validate_db_ident(db_user, "user") if db_user else "${POSTGRES_USER:-postgres}"
    db_expr = _validate_db_ident(db_name, "database") if db_name else "${POSTGRES_DB:-postgres}"
    script = f'exec {tool} {extra_args} -U "{user_expr}" -d "{db_expr}"'
    return ["sh", "-c", script]


def _run_pg_dump(
    output_file: Path,
    *,
    database_url: str | None,
    docker_container: str | None,
    db_user: str | None = None,
    db_name: str | None = None,
) -> None:
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(output_file, flags, 0o600)
    try:
        with os.fdopen(fd, "wb") as out:
            if docker_container:
                container = _validate_docker_container(docker_container)
                cmd = [
                    "docker",
                    "exec",
                    container,
                    *_docker_pg_shell_cmd(
                        "pg_dump",
                        "--format=custom --no-owner --no-acl",
                        db_user=db_user,
                        db_name=db_name,
                    ),
                ]
                proc = subprocess.run(cmd, stdout=out, stderr=subprocess.PIPE, check=False)
            else:
                if not database_url:
                    raise BackupError("Specify --database-url or --docker-container for pg_dump.")
                params = _parse_pg_url(database_url)
                cmd = ["pg_dump", "--format=custom", "--no-owner", "--no-acl"]
                proc = subprocess.run(
                    cmd,
                    env=_pg_env(params),
                    stdout=out,
                    stderr=subprocess.PIPE,
                    check=False,
                )
            out.flush()
            os.fsync(out.fileno())
    except FileNotFoundError as exc:
        raise BackupError("Required PostgreSQL/Docker backup binary was not found.") from exc

    if proc.returncode != 0:
        raise BackupError("pg_dump failed while creating database backup.")
    _chmod_quietly(output_file, 0o600)


def _run_pg_restore_list(
    dump_file: Path,
    *,
    docker_container: str | None,
) -> int:
    try:
        with open(dump_file, "rb") as src:
            if docker_container:
                container = _validate_docker_container(docker_container)
                cmd = ["docker", "exec", "-i", container, "pg_restore", "--list"]
            else:
                cmd = ["pg_restore", "--list"]
            proc = subprocess.run(cmd, stdin=src, capture_output=True, check=False)
    except FileNotFoundError as exc:
        raise BackupError(
            "pg_restore (or docker) is required to verify database dump integrity."
        ) from exc

    if proc.returncode != 0:
        raise BackupError("Database dump failed pg_restore --list integrity verification.")

    lines = [
        line.strip()
        for line in proc.stdout.decode("utf-8", errors="replace").splitlines()
        if line.strip() and not line.lstrip().startswith(";")
    ]
    return len(lines)


def _run_pg_restore(
    dump_file: Path,
    *,
    database_url: str | None,
    docker_container: str | None,
    db_user: str | None = None,
    db_name: str | None = None,
    clean: bool = False,
) -> None:
    clean_flags = "--clean --if-exists " if clean else ""
    base_args = f"{clean_flags}--no-owner --no-acl --single-transaction --exit-on-error"
    try:
        with open(dump_file, "rb") as src:
            if docker_container:
                container = _validate_docker_container(docker_container)
                cmd = [
                    "docker",
                    "exec",
                    "-i",
                    container,
                    *_docker_pg_shell_cmd(
                        "pg_restore",
                        base_args,
                        db_user=db_user,
                        db_name=db_name,
                    ),
                ]
                proc = subprocess.run(cmd, stdin=src, capture_output=True, check=False)
            else:
                if not database_url:
                    raise BackupError(
                        "Specify --database-url or --docker-container for pg_restore."
                    )
                params = _parse_pg_url(database_url)
                cmd = ["pg_restore", *base_args.split()]
                proc = subprocess.run(
                    cmd,
                    env=_pg_env(params),
                    stdin=src,
                    capture_output=True,
                    check=False,
                )
    except FileNotFoundError as exc:
        raise BackupError("Required pg_restore (or docker) binary was not found.") from exc

    if proc.returncode != 0:
        raise BackupError("pg_restore failed; transaction was rolled back.")


def _query_db_stats(
    *,
    database_url: str | None,
    docker_container: str | None,
    db_user: str | None = None,
    db_name: str | None = None,
) -> dict[str, Any]:
    """Read table count, alembic revision, org count, and document count safely."""
    stats: dict[str, Any] = {
        "public_table_count": 0,
        "alembic_revision": None,
        "document_count": None,
        "organization_count": None,
    }
    if database_url:
        engine = create_engine(database_url)
        try:
            with engine.connect() as conn:
                tables = set(
                    conn.execute(
                        text("SELECT tablename FROM pg_tables WHERE schemaname = 'public'")
                    )
                    .scalars()
                    .all()
                )
                stats["public_table_count"] = len(tables)
                if "alembic_version" in tables:
                    stats["alembic_revision"] = conn.execute(
                        text("SELECT version_num FROM alembic_version LIMIT 1")
                    ).scalar()
                if "documents" in tables:
                    stats["document_count"] = int(
                        conn.execute(text("SELECT COUNT(*) FROM documents")).scalar() or 0
                    )
                if "organizations" in tables:
                    stats["organization_count"] = int(
                        conn.execute(text("SELECT COUNT(*) FROM organizations")).scalar() or 0
                    )
        except SQLAlchemyError as exc:
            raise BackupError("Unable to inspect PostgreSQL database state.") from exc
        finally:
            engine.dispose()
        return stats

    if docker_container:
        container = _validate_docker_container(docker_container)
        cmd = [
            "docker",
            "exec",
            "-i",
            container,
            *_docker_pg_shell_cmd(
                "psql",
                "-At -v ON_ERROR_STOP=1",
                db_user=db_user,
                db_name=db_name,
            ),
        ]
        tables_proc = subprocess.run(
            cmd,
            input=b"SELECT tablename FROM pg_tables WHERE schemaname = 'public';\n",
            capture_output=True,
            check=False,
        )
        if tables_proc.returncode != 0:
            raise BackupError("Unable to inspect PostgreSQL state inside Docker container.")
        tables = {
            ln.strip() for ln in tables_proc.stdout.decode("utf-8").splitlines() if ln.strip()
        }
        stats["public_table_count"] = len(tables)

        queries: list[str] = []
        if "alembic_version" in tables:
            queries.append(
                "SELECT 'rev:' || COALESCE((SELECT version_num FROM alembic_version LIMIT 1), '');"
            )
        if "documents" in tables:
            queries.append("SELECT 'doc:' || count(*)::text FROM documents;")
        if "organizations" in tables:
            queries.append("SELECT 'org:' || count(*)::text FROM organizations;")

        if queries:
            detail_proc = subprocess.run(
                cmd,
                input=("\n".join(queries) + "\n").encode("utf-8"),
                capture_output=True,
                check=False,
            )
            if detail_proc.returncode != 0:
                raise BackupError("Unable to inspect PostgreSQL table counts in container.")
            for line in detail_proc.stdout.decode("utf-8").splitlines():
                stripped = line.strip()
                if stripped.startswith("rev:"):
                    stats["alembic_revision"] = stripped[4:] or None
                elif stripped.startswith("doc:"):
                    stats["document_count"] = int(stripped[4:])
                elif stripped.startswith("org:"):
                    stats["organization_count"] = int(stripped[4:])
        return stats

    raise BackupError("Specify --database-url or --docker-container.")


def _validate_archive_member_name(name: str) -> str:
    if (
        not name
        or "\x00" in name
        or "\\" in name
        or name.startswith("/")
        or ".." in name.split("/")
        or not _STORAGE_KEY_RE.fullmatch(name)
    ):
        raise BackupError("Uploads backup archive contains an unsafe or unexpected member path.")
    return name


def _archive_uploads(storage: LocalDocumentStorage, archive_path: Path) -> tuple[int, int, int]:
    """Archive canonical uploaded documents (excluding `.tmp` and symlinks)."""
    file_count = 0
    total_bytes = 0
    skipped_temp_files = sum(1 for _ in storage.iter_temp_files())

    fd = os.open(
        archive_path,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0),
        0o600,
    )
    with os.fdopen(fd, "wb") as raw_out:
        with tarfile.open(fileobj=raw_out, mode="w:gz") as tar:
            for storage_key, _mtime in storage.iter_stored_keys():
                data = storage.read_bytes(storage_key)
                info = tarfile.TarInfo(name=storage_key)
                info.size = len(data)
                info.mode = 0o600
                tar.addfile(info, io.BytesIO(data))
                file_count += 1
                total_bytes += len(data)
        raw_out.flush()
        os.fsync(raw_out.fileno())
    _chmod_quietly(archive_path, 0o600)
    return file_count, total_bytes, skipped_temp_files


def _inspect_uploads_archive(archive_path: Path) -> tuple[int, int]:
    """Verify uploads archive contains strictly canonical regular document files."""
    file_count = 0
    total_bytes = 0
    seen: set[str] = set()
    try:
        with tarfile.open(archive_path, mode="r:gz") as tar:
            for member in tar.getmembers():
                if not member.isreg():
                    raise BackupError("Uploads backup archive contains a non-regular entry.")
                name = _validate_archive_member_name(member.name)
                if name in seen:
                    raise BackupError("Uploads backup archive contains duplicate entries.")
                if member.size < 0:
                    raise BackupError("Uploads backup archive contains invalid entry size.")
                seen.add(name)
                file_count += 1
                total_bytes += member.size
    except BackupError:
        raise
    except (tarfile.TarError, OSError, EOFError) as exc:
        raise BackupError("Uploads backup archive is corrupted or unreadable.") from exc
    return file_count, total_bytes


def _storage_has_entries(root_dir: Path) -> bool:
    if not root_dir.exists():
        return False
    return any(root_dir.iterdir())


@dataclass(frozen=True, slots=True)
class BackupVerificationReport:
    valid: bool
    backup_id: str
    alembic_revision: str | None
    db_document_count: int | None
    db_toc_entries: int | None
    uploads_file_count: int
    uploads_total_bytes: int
    consistency_status: str


def create_backup(
    *,
    output_dir: Path,
    storage_dir: Path,
    app_version: str = "0.2.0",
    database_url: str | None = None,
    docker_container: str | None = None,
    db_user: str | None = None,
    db_name: str | None = None,
    label: str | None = None,
) -> dict[str, Any]:
    """Create a timestamped, checksummed, atomically staged DB + uploads backup bundle."""
    if label is not None and not _LABEL_RE.fullmatch(label):
        raise BackupError("Backup label must match [A-Za-z0-9_-]{1,32}.")

    resolved_out = output_dir.expanduser().resolve()
    resolved_out.mkdir(parents=True, exist_ok=True, mode=0o700)
    _chmod_quietly(resolved_out, 0o700)

    now = datetime.now(UTC)
    stamp = now.strftime("%Y%m%dT%H%M%SZ")
    backup_id = f"nexus-backup-{stamp}-{label}" if label else f"nexus-backup-{stamp}"
    final_dir = resolved_out / backup_id
    if final_dir.exists():
        raise BackupError(f"Backup directory already exists: {backup_id}")

    staging_dir = resolved_out / f".staging-{backup_id}-{os.getpid()}"
    staging_dir.mkdir(parents=False, exist_ok=False, mode=0o700)

    try:
        dump_path = staging_dir / _DB_DUMP_FILENAME
        uploads_path = staging_dir / _UPLOADS_ARCHIVE_FILENAME
        manifest_path = staging_dir / _MANIFEST_FILENAME

        # Dump DB BEFORE archiving uploads: uploads write+fsync files before DB commit,
        # so dumping DB first prevents referencing newly committed files missing from tar.
        _run_pg_dump(
            dump_path,
            database_url=database_url,
            docker_container=docker_container,
            db_user=db_user,
            db_name=db_name,
        )
        toc_entries = _run_pg_restore_list(dump_path, docker_container=docker_container)
        db_stats = _query_db_stats(
            database_url=database_url,
            docker_container=docker_container,
            db_user=db_user,
            db_name=db_name,
        )

        storage = LocalDocumentStorage(storage_dir)
        file_count, total_upload_bytes, skipped_temps = _archive_uploads(storage, uploads_path)

        dump_sha, dump_size = _sha256_file(dump_path)
        uploads_sha, uploads_size = _sha256_file(uploads_path)

        doc_count = db_stats["document_count"]
        consistency_status = "consistent"
        if doc_count is not None and doc_count > file_count:
            consistency_status = "warning_missing_files_detected"

        manifest: dict[str, Any] = {
            "format_version": BACKUP_FORMAT_VERSION,
            "backup_id": backup_id,
            "created_at": now.isoformat(),
            "app_version": app_version,
            "alembic_revision": db_stats["alembic_revision"],
            "db_organization_count": db_stats["organization_count"],
            "db_document_count": doc_count,
            "db_dump": {
                "filename": _DB_DUMP_FILENAME,
                "size_bytes": dump_size,
                "sha256": dump_sha,
                "toc_entry_count": toc_entries,
            },
            "uploads_archive": {
                "filename": _UPLOADS_ARCHIVE_FILENAME,
                "size_bytes": uploads_size,
                "sha256": uploads_sha,
                "file_count": file_count,
                "total_bytes": total_upload_bytes,
                "skipped_temp_files": skipped_temps,
            },
            "consistency_status": consistency_status,
            "consistency_note": (
                "Database was dumped before archiving uploads. Pause API and worker writes "
                "for strict point-in-time consistency."
            ),
        }

        m_fd = os.open(
            manifest_path,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0),
            0o600,
        )
        with os.fdopen(m_fd, "w", encoding="utf-8") as handle:
            json.dump(manifest, handle, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        _chmod_quietly(manifest_path, 0o600)
        _fsync_dir_quietly(staging_dir)

        os.replace(staging_dir, final_dir)
        _chmod_quietly(final_dir, 0o700)
        _fsync_dir_quietly(resolved_out)
    except Exception:
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise

    logger.info(
        "Created Nexus AI paired backup",
        extra={
            "backup_id": backup_id,
            "consistency_status": consistency_status,
            "db_document_count": manifest["db_document_count"],
            "uploads_file_count": file_count,
        },
    )
    return {**manifest, "backup_dir_name": final_dir.name}


def verify_backup(
    *,
    backup_dir: Path,
    docker_container: str | None = None,
    skip_pg_toc: bool = False,
) -> BackupVerificationReport:
    """Validate manifest schema, SHA-256 digests, archive safety, and DB dump TOC."""
    resolved = backup_dir.expanduser().resolve()
    if not resolved.exists() or not resolved.is_dir() or resolved.is_symlink():
        raise BackupError("Backup directory does not exist or is invalid.")

    manifest_path = resolved / _MANIFEST_FILENAME
    if not manifest_path.is_file() or manifest_path.is_symlink():
        raise BackupError("Backup manifest.json is missing or invalid.")

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise BackupError("Backup manifest.json could not be parsed.") from exc

    if not isinstance(manifest, dict) or manifest.get("format_version") != BACKUP_FORMAT_VERSION:
        raise BackupError("Unsupported or invalid backup manifest format version.")

    db_meta = manifest.get("db_dump")
    up_meta = manifest.get("uploads_archive")
    if not isinstance(db_meta, dict) or not isinstance(up_meta, dict):
        raise BackupError("Backup manifest is missing required archive metadata.")

    if db_meta.get("filename") != _DB_DUMP_FILENAME:
        raise BackupError("Unexpected database dump filename in manifest.")
    if up_meta.get("filename") != _UPLOADS_ARCHIVE_FILENAME:
        raise BackupError("Unexpected uploads archive filename in manifest.")

    dump_path = resolved / _DB_DUMP_FILENAME
    uploads_path = resolved / _UPLOADS_ARCHIVE_FILENAME
    for path in (dump_path, uploads_path):
        if not path.is_file() or path.is_symlink():
            raise BackupError(f"Backup artifact missing or invalid: {path.name}")

    dump_sha, dump_size = _sha256_file(dump_path)
    if dump_size != db_meta.get("size_bytes") or dump_sha != db_meta.get("sha256"):
        raise BackupError("Database dump failed SHA-256/size integrity check.")

    uploads_sha, uploads_size = _sha256_file(uploads_path)
    if uploads_size != up_meta.get("size_bytes") or uploads_sha != up_meta.get("sha256"):
        raise BackupError("Uploads archive failed SHA-256/size integrity check.")

    file_count, total_bytes = _inspect_uploads_archive(uploads_path)
    if file_count != up_meta.get("file_count") or total_bytes != up_meta.get("total_bytes"):
        raise BackupError("Uploads archive contents do not match manifest counts.")

    toc_entries: int | None = None
    if not skip_pg_toc:
        toc_entries = _run_pg_restore_list(dump_path, docker_container=docker_container)
        expected_toc = db_meta.get("toc_entry_count")
        if expected_toc is not None and toc_entries != expected_toc:
            raise BackupError("Database dump TOC entry count does not match manifest.")

    return BackupVerificationReport(
        valid=True,
        backup_id=str(manifest.get("backup_id", resolved.name)),
        alembic_revision=manifest.get("alembic_revision"),
        db_document_count=manifest.get("db_document_count"),
        db_toc_entries=toc_entries,
        uploads_file_count=file_count,
        uploads_total_bytes=total_bytes,
        consistency_status=str(manifest.get("consistency_status", "unknown")),
    )


def restore_backup(
    *,
    backup_dir: Path,
    storage_dir: Path,
    database_url: str | None = None,
    docker_container: str | None = None,
    db_user: str | None = None,
    db_name: str | None = None,
    confirm_restore: bool = False,
    allow_non_empty_db: bool = False,
    allow_non_empty_storage: bool = False,
) -> dict[str, Any]:
    """Safely restore a verified backup bundle into PostgreSQL and document storage."""
    if not confirm_restore:
        raise BackupError("Restore aborted: explicit --confirm-restore flag is required.")

    report = verify_backup(backup_dir=backup_dir, docker_container=docker_container)
    resolved_backup = backup_dir.expanduser().resolve()
    resolved_storage = storage_dir.expanduser().resolve()

    pre_stats = _query_db_stats(
        database_url=database_url,
        docker_container=docker_container,
        db_user=db_user,
        db_name=db_name,
    )
    if pre_stats["public_table_count"] > 0 and not allow_non_empty_db:
        raise BackupError(
            "Target database is not empty. Refusing to overwrite without --allow-non-empty-db."
        )
    if _storage_has_entries(resolved_storage) and not allow_non_empty_storage:
        raise BackupError(
            "Target storage directory is not empty. Refusing to overwrite without "
            "--allow-non-empty-storage."
        )

    # Stage uploads extraction into a fresh directory before touching target storage.
    resolved_storage.parent.mkdir(parents=True, exist_ok=True)
    stage_storage = resolved_storage.parent / f".restore-stage-{os.getpid()}"
    backup_prev_storage = resolved_storage.parent / f".restore-prev-{os.getpid()}"
    if stage_storage.exists() or backup_prev_storage.exists():
        raise BackupError("Stale restore staging directory exists; inspect before retrying.")
    stage_storage.mkdir(parents=False, exist_ok=False, mode=0o700)

    extracted_count = 0
    swapped = False
    try:
        staged_store = LocalDocumentStorage(stage_storage)
        with tarfile.open(resolved_backup / _UPLOADS_ARCHIVE_FILENAME, mode="r:gz") as tar:
            for member in tar.getmembers():
                if not member.isreg():
                    raise BackupError("Uploads archive contains a non-regular entry.")
                key = _validate_archive_member_name(member.name)
                extracted = tar.extractfile(member)
                if extracted is None:
                    raise BackupError("Unable to read member from uploads archive.")
                org_str, doc_part = key.split("/", 1)
                doc_id_str, ext = doc_part.rsplit(".", 1)
                with contextlib.closing(extracted):
                    staged_store.save_stream(
                        organization_id=uuid.UUID(org_str),
                        document_id=uuid.UUID(doc_id_str),
                        file_extension=ext,
                        chunks=iter(lambda stream=extracted: stream.read(_HASH_CHUNK_BYTES), b""),
                        max_bytes=max(1, member.size),
                    )
                extracted_count += 1

        _run_pg_restore(
            resolved_backup / _DB_DUMP_FILENAME,
            database_url=database_url,
            docker_container=docker_container,
            db_user=db_user,
            db_name=db_name,
            clean=allow_non_empty_db and pre_stats["public_table_count"] > 0,
        )

        # Swap staged uploads into place only after PostgreSQL restore succeeds.
        if resolved_storage.exists():
            os.replace(resolved_storage, backup_prev_storage)
        os.replace(stage_storage, resolved_storage)
        swapped = True
        _fsync_dir_quietly(resolved_storage.parent)
        if backup_prev_storage.exists():
            shutil.rmtree(backup_prev_storage, ignore_errors=True)
    except Exception:
        if not swapped and backup_prev_storage.exists() and not resolved_storage.exists():
            with contextlib.suppress(OSError):
                os.replace(backup_prev_storage, resolved_storage)
        shutil.rmtree(stage_storage, ignore_errors=True)
        raise

    post_stats = _query_db_stats(
        database_url=database_url,
        docker_container=docker_container,
        db_user=db_user,
        db_name=db_name,
    )
    return {
        "restored": True,
        "backup_id": report.backup_id,
        "alembic_revision": post_stats["alembic_revision"],
        "db_document_count": post_stats["document_count"],
        "uploads_file_count": extracted_count,
        "counts_match": (
            post_stats["document_count"] == extracted_count
            if post_stats["document_count"] is not None
            else True
        ),
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Nexus AI paired backup and restore CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    create_p = sub.add_parser("create", help="Create a paired DB + uploads backup bundle")
    create_p.add_argument("--output-dir", type=Path, default=Path("../backups"))
    create_p.add_argument("--storage-dir", type=Path, default=None)
    create_p.add_argument("--database-url", type=str, default=None)
    create_p.add_argument("--docker-container", type=str, default=None)
    create_p.add_argument("--db-user", type=str, default=None)
    create_p.add_argument("--db-name", type=str, default=None)
    create_p.add_argument("--label", type=str, default=None)

    verify_p = sub.add_parser("verify", help="Verify backup checksums, archive safety, and TOC")
    verify_p.add_argument("--backup-dir", type=Path, required=True)
    verify_p.add_argument("--docker-container", type=str, default=None)
    verify_p.add_argument("--skip-pg-toc", action="store_true")

    restore_p = sub.add_parser("restore", help="Safely restore a verified backup bundle")
    restore_p.add_argument("--backup-dir", type=Path, required=True)
    restore_p.add_argument("--storage-dir", type=Path, default=None)
    restore_p.add_argument("--database-url", type=str, default=None)
    restore_p.add_argument("--docker-container", type=str, default=None)
    restore_p.add_argument("--db-user", type=str, default=None)
    restore_p.add_argument("--db-name", type=str, default=None)
    restore_p.add_argument("--confirm-restore", action="store_true")
    restore_p.add_argument("--allow-non-empty-db", action="store_true")
    restore_p.add_argument("--allow-non-empty-storage", action="store_true")
    return parser


def main(argv: list[str] | None = None, *, settings: Settings | None = None) -> int:
    args = _build_parser().parse_args(argv)
    app_settings = settings or get_settings()
    configure_logging(level=app_settings.log_level, log_format=app_settings.log_format)

    try:
        if args.command == "create":
            db_url = (
                None if args.docker_container else (args.database_url or app_settings.database_url)
            )
            storage_dir = args.storage_dir or Path(app_settings.document_storage_dir)
            result = create_backup(
                output_dir=args.output_dir,
                storage_dir=storage_dir,
                app_version=app_settings.app_version,
                database_url=db_url,
                docker_container=args.docker_container,
                db_user=args.db_user,
                db_name=args.db_name,
                label=args.label,
            )
            print(json.dumps(result))
        elif args.command == "verify":
            report = verify_backup(
                backup_dir=args.backup_dir,
                docker_container=args.docker_container,
                skip_pg_toc=args.skip_pg_toc,
            )
            print(json.dumps(asdict(report)))
        elif args.command == "restore":
            db_url = (
                None if args.docker_container else (args.database_url or app_settings.database_url)
            )
            storage_dir = args.storage_dir or Path(app_settings.document_storage_dir)
            result = restore_backup(
                backup_dir=args.backup_dir,
                storage_dir=storage_dir,
                database_url=db_url,
                docker_container=args.docker_container,
                db_user=args.db_user,
                db_name=args.db_name,
                confirm_restore=args.confirm_restore,
                allow_non_empty_db=args.allow_non_empty_db,
                allow_non_empty_storage=args.allow_non_empty_storage,
            )
            print(json.dumps(result))
    except BackupError as exc:
        logger.error("Backup command failed: %s", exc)
        print(json.dumps({"error": str(exc)}))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
