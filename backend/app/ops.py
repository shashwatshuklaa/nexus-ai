"""Zero-cost maintenance CLI (`python -m app.ops`).

Subcommands:
- reconcile-storage: report (and optionally delete with --apply) orphan files and stale `.tmp`
  files in document storage while flagging DB rows missing their file on disk.
- cleanup-tokens: prune a bounded batch of expired-family or old revoked refresh tokens.
- cleanup-jobs: prune a bounded batch of old terminal ingestion jobs (keeping each document's
  latest job row intact so document detail views remain complete).
- reindex: inspect or enqueue safe generation-based `reindex` jobs for ready/failed documents
  (dry-run default) without removing ready documents from search during reindexing.
- cleanup-generations: report (and optionally delete with --apply) orphaned non-active chunk
  generations that are not targeted by any active queued/running job.
"""

import argparse
import contextlib
import json
import logging
import time
import uuid
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta

from sqlalchemy import and_, delete, func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.core.logging import configure_logging
from app.db.session import create_db_engine, create_session_factory
from app.models.entities import Document, DocumentChunk, IngestionJob, Organization
from app.services.auth import cleanup_expired_refresh_tokens
from app.services.storage import LocalDocumentStorage

logger = logging.getLogger(__name__)
_TERMINAL_JOB_STATUSES = ("succeeded", "failed", "cancelled")


@dataclass(frozen=True, slots=True)
class StorageReconciliationReport:
    """Summary returned by `reconcile_storage` (never exposes absolute host paths)."""

    dry_run: bool
    grace_seconds: int
    orphan_files_found: int
    orphan_files_deleted: int
    deleted_org_files_found: int
    deleted_org_dirs_found: int
    deleted_org_dirs_deleted: int
    stale_temp_files_found: int
    stale_temp_files_deleted: int
    missing_files_found: int
    suspicious_entries_found: int


def reconcile_storage(
    db: Session,
    storage: LocalDocumentStorage,
    *,
    grace_seconds: int = 3600,
    apply: bool = False,
    now_epoch: float | None = None,
) -> StorageReconciliationReport:
    """Compare local storage keys with `documents` and `organizations` safely (dry-run default)."""
    safe_grace = max(0, grace_seconds)
    current_epoch = time.time() if now_epoch is None else now_epoch
    cutoff_epoch = current_epoch - safe_grace

    db_keys = set(db.scalars(select(Document.storage_key)).all())
    active_org_ids = {str(org_id) for org_id in db.scalars(select(Organization.id)).all()}
    disk_keys_seen: set[str] = set()
    orphan_keys: list[str] = []
    deleted_org_files_found = 0
    stale_temps = []

    for storage_key, mtime in storage.iter_stored_keys():
        disk_keys_seen.add(storage_key)
        if storage_key not in db_keys and mtime <= cutoff_epoch:
            orphan_keys.append(storage_key)
            org_prefix = storage_key.split("/", 1)[0]
            if org_prefix not in active_org_ids:
                deleted_org_files_found += 1

    for temp_path, mtime in storage.iter_temp_files():
        if mtime <= cutoff_epoch:
            stale_temps.append(temp_path)

    missing_keys = sorted(db_keys - disk_keys_seen)
    suspicious_entries = storage.count_suspicious_entries()

    orphans_deleted = 0
    temps_deleted = 0
    if apply:
        for key in orphan_keys:
            # Double-check DB absence and fresh mtime right before deleting so an upload
            # that committed or touched its file during the scan is never removed.
            exists = db.scalar(select(Document.id).where(Document.storage_key == key))
            if exists is not None:
                continue
            try:
                path = storage.path_for_key(key)
                st = path.stat(follow_symlinks=False)
                if st.st_mtime > cutoff_epoch:
                    continue
            except OSError:
                continue
            with contextlib.suppress(Exception):
                if storage.delete(key):
                    orphans_deleted += 1

        for temp_path in stale_temps:
            try:
                if temp_path.is_symlink():
                    continue
                st = temp_path.stat(follow_symlinks=False)
                if st.st_mtime > cutoff_epoch:
                    continue
                temp_path.unlink(missing_ok=True)
                temps_deleted += 1
            except OSError:
                logger.warning("Failed to remove stale temp upload file")

    # Inspect empty directories belonging to deleted organizations (after orphan removal).
    deleted_org_dirs: list = []
    for org_dir, org_dir_name, mtime in storage.iter_org_dirs():
        if org_dir_name in active_org_ids:
            continue
        if mtime > cutoff_epoch:
            continue
        try:
            if not any(org_dir.iterdir()):
                deleted_org_dirs.append(org_dir)
        except OSError:
            continue

    deleted_org_dirs_deleted = 0
    if apply:
        for org_dir in deleted_org_dirs:
            if org_dir.name in active_org_ids or org_dir.is_symlink():
                continue
            with contextlib.suppress(OSError):
                org_dir.rmdir()
                deleted_org_dirs_deleted += 1

    report = StorageReconciliationReport(
        dry_run=not apply,
        grace_seconds=safe_grace,
        orphan_files_found=len(orphan_keys),
        orphan_files_deleted=orphans_deleted,
        deleted_org_files_found=deleted_org_files_found,
        deleted_org_dirs_found=len(deleted_org_dirs),
        deleted_org_dirs_deleted=deleted_org_dirs_deleted,
        stale_temp_files_found=len(stale_temps),
        stale_temp_files_deleted=temps_deleted,
        missing_files_found=len(missing_keys),
        suspicious_entries_found=suspicious_entries,
    )
    logger.info("Storage reconciliation completed", extra=asdict(report))
    return report


def cleanup_terminal_ingestion_jobs(
    db: Session,
    *,
    retention_days: int = 30,
    batch_size: int = 500,
    now: datetime | None = None,
) -> int:
    """Delete old terminal ingestion jobs while keeping the newest job per document."""
    safe_retention = max(1, retention_days)
    safe_batch = max(1, min(batch_size, 5_000))
    current = now or datetime.now(UTC)
    cutoff = current - timedelta(days=safe_retention)

    latest_per_doc = (
        select(
            IngestionJob.id.label("job_id"),
            func.row_number()
            .over(
                partition_by=IngestionJob.document_id,
                order_by=(IngestionJob.created_at.desc(), IngestionJob.id.desc()),
            )
            .label("rn"),
        )
    ).subquery()

    candidate_ids = (
        select(IngestionJob.id)
        .join(latest_per_doc, latest_per_doc.c.job_id == IngestionJob.id)
        .where(
            latest_per_doc.c.rn > 1,
            IngestionJob.status.in_(_TERMINAL_JOB_STATUSES),
            IngestionJob.finished_at.is_not(None),
            IngestionJob.finished_at <= cutoff,
        )
        .limit(safe_batch)
    )
    result = db.execute(delete(IngestionJob).where(IngestionJob.id.in_(candidate_ids)))
    db.commit()
    return int(result.rowcount or 0)


@dataclass(frozen=True, slots=True)
class ReindexReport:
    """Summary returned by `enqueue_reindex_jobs`."""

    dry_run: bool
    candidates_found: int
    jobs_enqueued: int
    skipped_active_job: int
    only_stale_model: bool
    target_embedding_model: str


def enqueue_reindex_jobs(
    db: Session,
    *,
    settings: Settings,
    organization_id: uuid.UUID | None = None,
    document_id: uuid.UUID | None = None,
    only_stale_model: bool = False,
    batch_size: int = 200,
    apply: bool = False,
    now: datetime | None = None,
) -> ReindexReport:
    """Queue `reindex` jobs in strict Document -> IngestionJob lock order (dry-run default)."""
    safe_batch = max(1, min(batch_size, 5_000))
    current = now or datetime.now(UTC)

    stmt = (
        select(Document.id, Document.organization_id)
        .where(Document.status.in_(("ready", "failed")))
        .order_by(Document.created_at.asc(), Document.id.asc())
        .limit(safe_batch)
    )
    if organization_id is not None:
        stmt = stmt.where(Document.organization_id == organization_id)
    if document_id is not None:
        stmt = stmt.where(Document.id == document_id)
    if only_stale_model:
        stmt = stmt.where(
            Document.embedding_model.is_(None)
            | (Document.embedding_model != settings.ollama_embed_model)
        )

    candidates = db.execute(stmt).all()
    jobs_enqueued = 0
    skipped_active = 0

    for doc_id, org_id in candidates:
        if not apply:
            active_id = db.scalar(
                select(IngestionJob.id).where(
                    IngestionJob.document_id == doc_id,
                    IngestionJob.organization_id == org_id,
                    IngestionJob.status.in_(("queued", "running")),
                )
            )
            if active_id is not None:
                skipped_active += 1
            continue

        # Strict global lock order: Document -> IngestionJob.
        doc = db.scalar(
            select(Document)
            .where(Document.id == doc_id, Document.organization_id == org_id)
            .with_for_update(skip_locked=True)
        )
        if doc is None or doc.status not in ("ready", "failed"):
            db.rollback()
            skipped_active += 1
            continue

        active_id = db.scalar(
            select(IngestionJob.id).where(
                IngestionJob.document_id == doc_id,
                IngestionJob.organization_id == org_id,
                IngestionJob.status.in_(("queued", "running")),
            )
        )
        if active_id is not None:
            db.rollback()
            skipped_active += 1
            continue

        # Preserve live `ready` documents in search while the new generation is built!
        if doc.status == "ready":
            max_chunk_gen = int(
                db.scalar(
                    select(func.max(DocumentChunk.generation)).where(
                        DocumentChunk.organization_id == org_id,
                        DocumentChunk.document_id == doc_id,
                    )
                )
                or 0
            )
            target_gen = max(doc.active_generation, max_chunk_gen) + 1
        else:
            target_gen = doc.active_generation
            doc.status = "pending"
            doc.error_code = None
            doc.error_message = None
            doc.updated_at = current

        db.add(
            IngestionJob(
                organization_id=org_id,
                document_id=doc_id,
                job_type="reindex",
                target_generation=target_gen,
                status="queued",
                attempt_count=0,
                max_attempts=settings.worker_max_attempts,
                next_run_at=current,
                created_at=current,
                updated_at=current,
            )
        )
        try:
            db.commit()
            jobs_enqueued += 1
        except IntegrityError:
            db.rollback()
            skipped_active += 1

    report = ReindexReport(
        dry_run=not apply,
        candidates_found=len(candidates),
        jobs_enqueued=jobs_enqueued,
        skipped_active_job=skipped_active,
        only_stale_model=only_stale_model,
        target_embedding_model=settings.ollama_embed_model,
    )
    logger.info("Reindex operation completed", extra=asdict(report))
    return report


@dataclass(frozen=True, slots=True)
class GenerationCleanupReport:
    """Summary returned by `cleanup_obsolete_chunk_generations`."""

    dry_run: bool
    obsolete_chunks_found: int
    obsolete_chunks_deleted: int
    skipped_active_target_chunks: int


def cleanup_obsolete_chunk_generations(
    db: Session,
    *,
    batch_size: int = 500,
    apply: bool = False,
) -> GenerationCleanupReport:
    """Prune orphaned non-active chunk generations not referenced by active jobs."""
    safe_batch = max(1, min(batch_size, 5_000))
    rows = db.execute(
        select(
            DocumentChunk.organization_id,
            DocumentChunk.document_id,
            DocumentChunk.generation,
            func.count(DocumentChunk.id).label("cnt"),
        )
        .join(
            Document,
            and_(
                DocumentChunk.document_id == Document.id,
                DocumentChunk.organization_id == Document.organization_id,
            ),
        )
        .where(DocumentChunk.generation != Document.active_generation)
        .group_by(
            DocumentChunk.organization_id,
            DocumentChunk.document_id,
            DocumentChunk.generation,
        )
        .order_by(DocumentChunk.document_id.asc(), DocumentChunk.generation.asc())
        .limit(safe_batch)
    ).all()

    obsolete_found = 0
    obsolete_deleted = 0
    skipped_active = 0

    for org_id, doc_id, gen, cnt in rows:
        count_int = int(cnt)
        active_targeting = db.scalar(
            select(IngestionJob.id).where(
                IngestionJob.organization_id == org_id,
                IngestionJob.document_id == doc_id,
                IngestionJob.target_generation == gen,
                IngestionJob.status.in_(("queued", "running")),
            )
        )
        if active_targeting is not None:
            skipped_active += count_int
            continue

        if not apply:
            obsolete_found += count_int
            continue

        # Strict global lock order: Document -> IngestionJob -> DocumentChunk.
        doc = db.scalar(
            select(Document)
            .where(Document.id == doc_id, Document.organization_id == org_id)
            .with_for_update(skip_locked=True)
        )
        if doc is None or gen == doc.active_generation:
            db.rollback()
            continue

        active_targeting_locked = db.scalar(
            select(IngestionJob.id).where(
                IngestionJob.organization_id == org_id,
                IngestionJob.document_id == doc_id,
                IngestionJob.target_generation == gen,
                IngestionJob.status.in_(("queued", "running")),
            )
        )
        if active_targeting_locked is not None:
            db.rollback()
            skipped_active += count_int
            continue

        res = db.execute(
            delete(DocumentChunk).where(
                DocumentChunk.organization_id == org_id,
                DocumentChunk.document_id == doc_id,
                DocumentChunk.generation == gen,
            )
        )
        db.commit()
        obsolete_found += int(res.rowcount or 0)
        obsolete_deleted += int(res.rowcount or 0)

    report = GenerationCleanupReport(
        dry_run=not apply,
        obsolete_chunks_found=obsolete_found,
        obsolete_chunks_deleted=obsolete_deleted,
        skipped_active_target_chunks=skipped_active,
    )
    logger.info("Chunk generation cleanup completed", extra=asdict(report))
    return report


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Nexus AI maintenance operations CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    rec = sub.add_parser("reconcile-storage", help="Report or delete orphaned upload files")
    rec.add_argument("--grace-seconds", type=int, default=3600)
    rec.add_argument("--apply", action="store_true", help="Delete orphan and stale temp files")

    tok = sub.add_parser("cleanup-tokens", help="Prune expired-family/old revoked refresh tokens")
    tok.add_argument("--retention-days", type=int, default=30)
    tok.add_argument("--batch-size", type=int, default=500)

    jobs = sub.add_parser("cleanup-jobs", help="Prune old non-latest terminal ingestion jobs")
    jobs.add_argument("--retention-days", type=int, default=30)
    jobs.add_argument("--batch-size", type=int, default=500)

    reidx = sub.add_parser("reindex", help="Report or enqueue reindex jobs for documents")
    reidx.add_argument("--organization-id", type=uuid.UUID, default=None)
    reidx.add_argument("--document-id", type=uuid.UUID, default=None)
    reidx.add_argument("--only-stale-model", action="store_true")
    reidx.add_argument("--batch-size", type=int, default=200)
    reidx.add_argument("--apply", action="store_true", help="Enqueue queued reindex jobs")

    gen = sub.add_parser(
        "cleanup-generations",
        help="Report or delete orphaned non-active document chunk generations",
    )
    gen.add_argument("--batch-size", type=int, default=500)
    gen.add_argument("--apply", action="store_true", help="Delete orphaned non-active chunks")
    return parser


def main(argv: list[str] | None = None, *, settings: Settings | None = None) -> int:
    args = _build_parser().parse_args(argv)
    app_settings = settings or get_settings()
    configure_logging(level=app_settings.log_level, log_format=app_settings.log_format)

    engine = create_db_engine(app_settings)
    session_factory = create_session_factory(engine)
    if engine is None or session_factory is None:
        raise RuntimeError("NEXUS_DATABASE_URL must be configured before running ops commands.")

    try:
        with session_factory() as db:
            if args.command == "reconcile-storage":
                storage = LocalDocumentStorage(app_settings.document_storage_dir)
                report = reconcile_storage(
                    db,
                    storage,
                    grace_seconds=args.grace_seconds,
                    apply=args.apply,
                )
                print(json.dumps(asdict(report)))
            elif args.command == "cleanup-tokens":
                deleted = cleanup_expired_refresh_tokens(
                    db,
                    retention_days=args.retention_days,
                    batch_size=args.batch_size,
                )
                print(json.dumps({"command": "cleanup-tokens", "deleted": deleted}))
            elif args.command == "cleanup-jobs":
                deleted = cleanup_terminal_ingestion_jobs(
                    db,
                    retention_days=args.retention_days,
                    batch_size=args.batch_size,
                )
                print(json.dumps({"command": "cleanup-jobs", "deleted": deleted}))
            elif args.command == "reindex":
                report = enqueue_reindex_jobs(
                    db,
                    settings=app_settings,
                    organization_id=args.organization_id,
                    document_id=args.document_id,
                    only_stale_model=args.only_stale_model,
                    batch_size=args.batch_size,
                    apply=args.apply,
                )
                print(json.dumps(asdict(report)))
            elif args.command == "cleanup-generations":
                report = cleanup_obsolete_chunk_generations(
                    db,
                    batch_size=args.batch_size,
                    apply=args.apply,
                )
                print(json.dumps(asdict(report)))
    finally:
        engine.dispose()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
