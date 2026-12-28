"""CSRF protections for cookie-authenticated state-changing auth endpoints."""

import hmac
from collections.abc import Iterable
from urllib.parse import urlsplit

from fastapi import Request, status

from app.core.config import Settings
from app.core.errors import AppError


def _normalize_origin(raw: str, *, allow_path: bool = False) -> str | None:
    """Return lowercase `scheme://netloc` for a valid HTTP(S) origin or URL, else None."""
    cleaned = raw.strip()
    if not cleaned or cleaned.lower() == "null" or cleaned == "*":
        return None
    try:
        parsed = urlsplit(cleaned)
    except ValueError:
        return None

    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https"):
        return None
    if not parsed.netloc or parsed.username is not None or parsed.password is not None:
        return None
    if not allow_path and (parsed.path not in ("", "/") or parsed.query or parsed.fragment):
        return None

    # Validate hostname presence and default-port normalization safety.
    if not parsed.hostname:
        return None
    try:
        port = parsed.port
    except ValueError:
        return None

    host = parsed.hostname.lower()
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    is_default_port = (scheme == "http" and port == 80) or (scheme == "https" and port == 443)
    netloc = f"{host}:{port}" if port is not None and not is_default_port else host
    return f"{scheme}://{netloc}"


def get_trusted_origins(origins: Iterable[str]) -> frozenset[str]:
    """Normalize explicitly configured CORS origins (never permits wildcards)."""
    trusted: set[str] = set()
    for entry in origins:
        normalized = _normalize_origin(entry, allow_path=False)
        if normalized is not None:
            trusted.add(normalized)
    return frozenset(trusted)


def verify_csrf_request(request: Request, settings: Settings) -> None:
    """Enforce custom CSRF header + strict Origin (or Referer fallback) validation.

    Protects cookie-authenticated state-changing endpoints (`/auth/refresh`, `/auth/logout`)
    against cross-site and same-site subdomain CSRF without weakening CORS.
    """
    expected_value = settings.csrf_header_value
    provided_value = request.headers.get(settings.csrf_header_name)
    if not provided_value or not hmac.compare_digest(provided_value.strip(), expected_value):
        raise AppError(
            "CSRF verification failed.",
            code="csrf_header_invalid",
            status_code=status.HTTP_403_FORBIDDEN,
        )

    trusted_origins = get_trusted_origins(settings.cors_origins)
    if not trusted_origins:
        raise AppError(
            "CSRF origin validation failed.",
            code="csrf_origin_denied",
            status_code=status.HTTP_403_FORBIDDEN,
        )

    raw_origin = request.headers.get("Origin")
    if raw_origin is not None:
        # Never fall back to Referer when an Origin header is explicitly present.
        normalized_origin = _normalize_origin(raw_origin, allow_path=False)
        if normalized_origin is None or normalized_origin not in trusted_origins:
            raise AppError(
                "CSRF origin validation failed.",
                code="csrf_origin_denied",
                status_code=status.HTTP_403_FORBIDDEN,
            )
        return

    raw_referer = request.headers.get("Referer")
    if raw_referer is not None:
        normalized_referer = _normalize_origin(raw_referer, allow_path=True)
        if normalized_referer is None or normalized_referer not in trusted_origins:
            raise AppError(
                "CSRF origin validation failed.",
                code="csrf_origin_denied",
                status_code=status.HTTP_403_FORBIDDEN,
            )
        return

    raise AppError(
        "CSRF origin validation failed.",
        code="csrf_origin_missing",
        status_code=status.HTTP_403_FORBIDDEN,
    )
