"""Standalone PostgreSQL-backed ingestion worker (`python -m app.worker`)."""

import logging
import os
import signal
import socket
import threading
import time
import uuid
from datetime import UTC, datetime
from types import FrameType

from app.core.config import Settings, get_settings
from app.core.logging import configure_logging, reset_log_context, set_log_context
from app.db.session import create_db_engine, create_session_factory
from app.services.ingestion import process_next_job
from app.services.ollama import OllamaService
from app.services.storage import LocalDocumentStorage
from app.services.worker_health import try_record_worker_heartbeat

logger = logging.getLogger(__name__)


def build_worker_id() -> str:
    return f"{socket.gethostname()}-{os.getpid()}-{uuid.uuid4().hex[:8]}"


def run_worker(
    settings: Settings | None = None,
    *,
    stop_event: threading.Event | None = None,
) -> None:
    """Run the single-worker polling loop until SIGINT/SIGTERM or `stop_event` is set."""
    app_settings = settings or get_settings()
    configure_logging(level=app_settings.log_level, log_format=app_settings.log_format)

    engine = create_db_engine(app_settings)
    session_factory = create_session_factory(engine)
    if engine is None or session_factory is None:
        raise RuntimeError("NEXUS_DATABASE_URL must be configured before starting the worker.")

    storage = LocalDocumentStorage(app_settings.document_storage_dir)
    ollama_service = OllamaService(
        base_url=app_settings.ollama_base_url,
        timeout_seconds=app_settings.ollama_rag_timeout_seconds,
    )
    worker_id = build_worker_id()
    log_tokens = set_log_context(worker_id=worker_id)
    shutdown = stop_event or threading.Event()
    recovery_interval = min(30.0, max(5.0, app_settings.worker_lease_seconds / 4.0))
    heartbeat_log_interval = 60.0
    db_heartbeat_interval = app_settings.worker_heartbeat_interval_seconds
    job_lease_heartbeat_interval = min(
        db_heartbeat_interval,
        max(5.0, app_settings.worker_lease_seconds / 3.0),
    )
    started_at = time.monotonic()
    started_wall = datetime.now(UTC)
    last_recovery_at: float | None = None
    last_heartbeat_log_at = started_at
    last_db_heartbeat_at = 0.0
    stats: dict[str, int | str | None] = {
        "jobs_processed": 0,
        "jobs_succeeded": 0,
        "jobs_failed": 0,
        "jobs_retrying": 0,
        "last_job_outcome": None,
    }

    def _emit_db_heartbeat(status: str, current_job_id: uuid.UUID | None = None) -> None:
        nonlocal last_db_heartbeat_at
        try_record_worker_heartbeat(
            session_factory,
            worker_id=worker_id,
            status=status,
            started_at=started_wall,
            version=app_settings.app_version,
            jobs_processed=int(stats["jobs_processed"] or 0),
            jobs_succeeded=int(stats["jobs_succeeded"] or 0),
            jobs_failed=int(stats["jobs_failed"] or 0),
            jobs_retrying=int(stats["jobs_retrying"] or 0),
            last_job_outcome=(
                str(stats["last_job_outcome"]) if stats["last_job_outcome"] is not None else None
            ),
            current_job_id=current_job_id,
        )
        last_db_heartbeat_at = time.monotonic()

    def _on_job_heartbeat(job_id: uuid.UUID | None) -> None:
        _emit_db_heartbeat("busy", current_job_id=job_id)

    def _handle_signal(signum: int, _frame: FrameType | None) -> None:
        logger.info(
            "Received shutdown signal; finishing current job before exit",
            extra={"worker_id": worker_id, "signal": signum},
        )
        shutdown.set()

    if threading.current_thread() is threading.main_thread():
        signal.signal(signal.SIGINT, _handle_signal)
        signal.signal(signal.SIGTERM, _handle_signal)

    logger.info(
        "Starting Nexus AI ingestion worker",
        extra={
            "worker_id": worker_id,
            "poll_interval_seconds": app_settings.worker_poll_interval_seconds,
            "recovery_interval_seconds": recovery_interval,
            "lease_seconds": app_settings.worker_lease_seconds,
            "heartbeat_interval_seconds": db_heartbeat_interval,
            "max_attempts": app_settings.worker_max_attempts,
            "embed_model": app_settings.ollama_embed_model,
        },
    )
    _emit_db_heartbeat("starting")

    try:
        while not shutdown.is_set():
            now_mono = time.monotonic()
            should_recover = (
                last_recovery_at is None or (now_mono - last_recovery_at) >= recovery_interval
            )
            try:
                outcome = process_next_job(
                    session_factory,
                    storage=storage,
                    ollama_service=ollama_service,
                    settings=app_settings,
                    worker_id=worker_id,
                    run_stale_recovery=should_recover,
                    heartbeat_interval_seconds=job_lease_heartbeat_interval,
                    on_heartbeat=_on_job_heartbeat,
                )
                if should_recover:
                    last_recovery_at = time.monotonic()
                if outcome is not None:
                    stats["jobs_processed"] = int(stats["jobs_processed"] or 0) + 1
                    stats["last_job_outcome"] = outcome
                    if outcome == "succeeded":
                        stats["jobs_succeeded"] = int(stats["jobs_succeeded"] or 0) + 1
                    elif outcome == "failed":
                        stats["jobs_failed"] = int(stats["jobs_failed"] or 0) + 1
                    elif outcome == "retrying":
                        stats["jobs_retrying"] = int(stats["jobs_retrying"] or 0) + 1
                    _emit_db_heartbeat("idle")
            except Exception:
                logger.exception(
                    "Unhandled error in ingestion worker poll cycle",
                    extra={"worker_id": worker_id},
                )
                outcome = None

            now_after = time.monotonic()
            if (now_after - last_db_heartbeat_at) >= db_heartbeat_interval:
                _emit_db_heartbeat("stopping" if shutdown.is_set() else "idle")
            if (now_after - last_heartbeat_log_at) >= heartbeat_log_interval:
                logger.info(
                    "Ingestion worker heartbeat",
                    extra={
                        "worker_id": worker_id,
                        "uptime_seconds": round(now_after - started_at, 1),
                        **stats,
                    },
                )
                last_heartbeat_log_at = now_after

            if outcome is None:
                shutdown.wait(app_settings.worker_poll_interval_seconds)
    finally:
        _emit_db_heartbeat("stopped")
        engine.dispose()
        logger.info(
            "Stopped Nexus AI ingestion worker",
            extra={
                "worker_id": worker_id,
                "uptime_seconds": round(time.monotonic() - started_at, 1),
                **stats,
            },
        )
        reset_log_context(log_tokens)


if __name__ == "__main__":
    run_worker()
