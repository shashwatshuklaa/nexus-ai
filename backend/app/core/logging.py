"""Structured logging configuration with request/worker correlation context."""

import contextvars
import json
import logging
import sys
from datetime import UTC, datetime
from typing import Any, Literal

_request_id_var: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "nexus_request_id", default=None
)
_worker_id_var: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "nexus_worker_id", default=None
)

_RESERVED_RECORD_ATTRS = frozenset(
    {
        "args",
        "asctime",
        "created",
        "exc_info",
        "exc_text",
        "filename",
        "funcName",
        "levelname",
        "levelno",
        "lineno",
        "module",
        "msecs",
        "message",
        "msg",
        "name",
        "pathname",
        "process",
        "processName",
        "relativeCreated",
        "stack_info",
        "thread",
        "threadName",
        "taskName",
    }
)


def set_log_context(
    *,
    request_id: str | None = None,
    worker_id: str | None = None,
) -> tuple[contextvars.Token[str | None] | None, contextvars.Token[str | None] | None]:
    """Bind request/worker correlation identifiers to the current execution context."""
    req_tok = _request_id_var.set(request_id) if request_id is not None else None
    wrk_tok = _worker_id_var.set(worker_id) if worker_id is not None else None
    return req_tok, wrk_tok


def reset_log_context(
    tokens: tuple[contextvars.Token[str | None] | None, contextvars.Token[str | None] | None],
) -> None:
    """Restore previous correlation context tokens."""
    req_tok, wrk_tok = tokens
    if req_tok is not None:
        _request_id_var.reset(req_tok)
    if wrk_tok is not None:
        _worker_id_var.reset(wrk_tok)


class ContextInjectionFilter(logging.Filter):
    """Attach active request_id / worker_id correlation fields if not already set."""

    def filter(self, record: logging.LogRecord) -> bool:
        if not hasattr(record, "request_id"):
            req_id = _request_id_var.get()
            if req_id is not None:
                record.request_id = req_id
        if not hasattr(record, "worker_id"):
            wrk_id = _worker_id_var.get()
            if wrk_id is not None:
                record.worker_id = wrk_id
        return True


class _CorrelationTextFormatter(logging.Formatter):
    """Text log formatter that appends correlation IDs when present."""

    def format(self, record: logging.LogRecord) -> str:
        base = super().format(record)
        extras: list[str] = []
        req_id = getattr(record, "request_id", None)
        wrk_id = getattr(record, "worker_id", None)
        if req_id:
            extras.append(f"req={req_id}")
        if wrk_id:
            extras.append(f"worker={wrk_id}")
        if extras:
            return f"{base} [{' '.join(extras)}]"
        return base


class JsonFormatter(logging.Formatter):
    """Formats log records as single-line structured JSON."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for key, value in record.__dict__.items():
            if key not in _RESERVED_RECORD_ATTRS and not key.startswith("_"):
                payload[key] = value
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_logging(level: str = "INFO", log_format: Literal["text", "json"] = "text") -> None:
    """Configure root logging cleanly without duplicating handlers."""
    root = logging.getLogger()
    root.setLevel(level.upper())

    handler = logging.StreamHandler(sys.stdout)
    handler.addFilter(ContextInjectionFilter())
    if log_format == "json":
        handler.setFormatter(JsonFormatter())
    else:
        handler.setFormatter(
            _CorrelationTextFormatter(
                fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
                datefmt="%Y-%m-%dT%H:%M:%S%z",
            )
        )

    root.handlers.clear()
    root.addHandler(handler)
