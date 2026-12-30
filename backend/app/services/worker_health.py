"""Persisted worker heartbeat recording and tenant-safe operational health queries.

Security & privacy invariants:
- Never stores or exposes document contents, filenames, prompts, emails, tokens, or secrets.
- API responses expose opaque hashed `worker_ref` values instead of raw hostnames/PIDs.
- Queue counts returned to organization admins are strictly scoped to `organization_id`.
"""

from __future__ import annotations

import hashlib
import logging
import uuid
from datetime import UTC, datetime

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session

from app.models.entities import Document, IngestionJob, WorkerHeartbeat
from app.schemas.health import (
    AdminOpsHealthResponse,
    OrgQueueHealthSummary,
    WorkerEntrySummary,
    WorkerHealthSummary,
)

logger = logging.getLogger(__name__)
_ACTIVE_WORKER_STATUSES = frozenset({"starting", "idle", "busy", "stopping"})


def _utcnow() -> datetime:
    return datetime.now(UTC)


def _ensure_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def build_worker_ref(worker_id: str) -> str:
    """Derive a stable opaque identifier that does not expose internal hostnames or PIDs."""
    return "wrk-" + hashlib.sha256(worker_id.encode("utf-8", errors="replace")).hexdigest()[:12]


def record_worker_heartbeat(
    db: Session,
    *,
    worker_id: str,
    status: str,
    started_at: datetime,
    version: str,
    jobs_processed: int = 0,
    jobs_succeeded: int = 0,
    jobs_failed: int = 0,
    jobs_retrying: int = 0,
    last_job_outcome: str | None = None,
    current_job_id: uuid.UUID | None = None,
    now: datetime | None = None,
) -> WorkerHeartbeat:
    """Insert or update a worker heartbeat row safely on both PostgreSQL and SQLite."""
    current = _ensure_utc(now) if now is not None else _utcnow()
    started_utc = _ensure_utc(started_at)
    safe_worker_id = worker_id[:128]
    safe_outcome = last_job_outcome[:64] if last_job_outcome is not None else None
    safe_version = version[:64]

    row = db.get(WorkerHeartbeat, safe_worker_id)
    if row is None:
        candidate = WorkerHeartbeat(
            worker_id=safe_worker_id,
            status=status,
            started_at=started_utc,
            last_heartbeat_at=current,
            current_job_id=current_job_id,
            jobs_processed=max(0, jobs_processed),
            jobs_succeeded=max(0, jobs_succeeded),
            jobs_failed=max(0, jobs_failed),
            jobs_retrying=max(0, jobs_retrying),
            last_job_outcome=safe_outcome,
            version=safe_version,
            updated_at=current,
        )
        try:
            with db.begin_nested():
                db.add(candidate)
                db.flush()
            db.commit()
            db.refresh(candidate)
            return candidate
        except IntegrityError:
            row = db.get(WorkerHeartbeat, safe_worker_id)
            if row is None:
                db.rollback()
                raise

    row.status = status
    row.started_at = started_utc
    row.last_heartbeat_at = current
    row.current_job_id = current_job_id
    row.jobs_processed = max(0, jobs_processed)
    row.jobs_succeeded = max(0, jobs_succeeded)
    row.jobs_failed = max(0, jobs_failed)
    row.jobs_retrying = max(0, jobs_retrying)
    row.last_job_outcome = safe_outcome
    row.version = safe_version
    row.updated_at = current
    db.commit()
    db.refresh(row)
    return row


def summarize_workers(
    db: Session,
    *,
    stale_after_seconds: int,
    now: datetime | None = None,
) -> WorkerHealthSummary:
    """Summarize active, healthy, stale, and stopped workers without leaking hostnames."""
    current = _ensure_utc(now) if now is not None else _utcnow()
    rows = list(
        db.scalars(select(WorkerHeartbeat).order_by(WorkerHeartbeat.last_heartbeat_at.desc())).all()
    )

    healthy_count = 0
    stale_count = 0
    stopped_count = 0
    entries: list[WorkerEntrySummary] = []

    for row in rows:
        last_seen = _ensure_utc(row.last_heartbeat_at)
        started = _ensure_utc(row.started_at)
        age_seconds = max(0.0, round((current - last_seen).total_seconds(), 2))
        uptime_seconds = max(0.0, round((last_seen - started).total_seconds(), 2))
        is_active = row.status in _ACTIVE_WORKER_STATUSES
        is_stale = is_active and age_seconds > stale_after_seconds

        if not is_active:
            stopped_count += 1
        elif is_stale:
            stale_count += 1
        else:
            healthy_count += 1

        if is_active:
            entries.append(
                WorkerEntrySummary(
                    worker_ref=build_worker_ref(row.worker_id),
                    status=row.status,  # type: ignore[arg-type]
                    is_stale=is_stale,
                    last_heartbeat_at=last_seen,
                    age_seconds=age_seconds,
                    uptime_seconds=uptime_seconds,
                    version=row.version,
                )
            )

    if healthy_count == 0 and stale_count == 0:
        overall = "missing"
    elif healthy_count >= 1 and stale_count == 0:
        overall = "healthy"
    else:
        overall = "degraded"

    return WorkerHealthSummary(
        status=overall,  # type: ignore[arg-type]
        healthy_workers=healthy_count,
        stale_workers=stale_count,
        stopped_workers=stopped_count,
        stale_after_seconds=stale_after_seconds,
        workers=entries,
    )


def get_org_queue_health(
    db: Session,
    *,
    organization_id: uuid.UUID,
    now: datetime | None = None,
) -> OrgQueueHealthSummary:
    """Return aggregate document and ingestion-job counts scoped strictly to one org."""
    current = _ensure_utc(now) if now is not None else _utcnow()

    doc_rows = db.execute(
        select(Document.status, func.count(Document.id))
        .where(Document.organization_id == organization_id)
        .group_by(Document.status)
    ).all()
    docs_by_status = {str(st): int(cnt) for st, cnt in doc_rows}

    job_rows = db.execute(
        select(IngestionJob.status, func.count(IngestionJob.id))
        .where(IngestionJob.organization_id == organization_id)
        .group_by(IngestionJob.status)
    ).all()
    jobs_by_status = {str(st): int(cnt) for st, cnt in job_rows}

    stale_running = int(
        db.scalar(
            select(func.count(IngestionJob.id)).where(
                IngestionJob.organization_id == organization_id,
                IngestionJob.status == "running",
                IngestionJob.lease_expires_at.is_not(None),
                IngestionJob.lease_expires_at <= current,
            )
        )
        or 0
    )

    return OrgQueueHealthSummary(
        pending_documents=docs_by_status.get("pending", 0),
        processing_documents=docs_by_status.get("processing", 0),
        ready_documents=docs_by_status.get("ready", 0),
        failed_documents=docs_by_status.get("failed", 0),
        queued_jobs=jobs_by_status.get("queued", 0),
        running_jobs=jobs_by_status.get("running", 0),
        failed_jobs=jobs_by_status.get("failed", 0),
        succeeded_jobs=jobs_by_status.get("succeeded", 0),
        stale_running_jobs=stale_running,
    )


def get_admin_ops_health(
    db: Session,
    *,
    organization_id: uuid.UUID,
    stale_after_seconds: int,
    now: datetime | None = None,
) -> AdminOpsHealthResponse:
    """Build sanitized admin-only worker liveness and tenant-scoped queue health."""
    current = _ensure_utc(now) if now is not None else _utcnow()
    return AdminOpsHealthResponse(
        organization_id=str(organization_id),
        timestamp=current,
        workers=summarize_workers(db, stale_after_seconds=stale_after_seconds, now=current),
        queue=get_org_queue_health(db, organization_id=organization_id, now=current),
    )


def try_record_worker_heartbeat(
    session_factory,
    **kwargs,
) -> None:
    """Best-effort heartbeat write that logs warnings without crashing the worker loop."""
    try:
        with session_factory() as db:
            record_worker_heartbeat(db, **kwargs)
    except SQLAlchemyError:
        logger.warning(
            "Failed to persist worker heartbeat",
            extra={"worker_id": kwargs.get("worker_id")},
        )
