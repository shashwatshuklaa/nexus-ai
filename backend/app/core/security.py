"""Cryptographic helpers for passwords, JWT access tokens, and opaque refresh tokens."""

import contextlib
import hashlib
import secrets
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError
from fastapi import status

from app.core.config import Settings
from app.core.errors import AppError

_password_hasher = PasswordHasher()
# Precomputed dummy Argon2 hash used to equalize timing when a login email does not exist.
_DUMMY_PASSWORD_HASH = _password_hasher.hash(secrets.token_urlsafe(32))

MIN_JWT_SECRET_LENGTH = 32


def hash_password(plain_password: str) -> str:
    """Hash a plaintext password using Argon2id."""
    return _password_hasher.hash(plain_password)


def verify_password(plain_password: str, password_hash: str) -> bool:
    """Verify a plaintext password against a stored Argon2id hash."""
    try:
        return _password_hasher.verify(password_hash, plain_password)
    except (VerifyMismatchError, VerificationError, InvalidHashError):
        return False


def verify_dummy_password(plain_password: str) -> None:
    """Burn comparable Argon2 verification time when user lookup misses."""
    with contextlib.suppress(VerifyMismatchError, VerificationError, InvalidHashError):
        _password_hasher.verify(_DUMMY_PASSWORD_HASH, plain_password)


def password_needs_rehash(password_hash: str) -> bool:
    """Return True if stored Argon2 parameters should be upgraded."""
    try:
        return _password_hasher.check_needs_rehash(password_hash)
    except InvalidHashError:
        return False


def generate_refresh_token() -> str:
    """Generate a high-entropy opaque refresh token (384 bits)."""
    return secrets.token_urlsafe(48)


def hash_refresh_token(raw_token: str) -> str:
    """Return the SHA-256 hex digest of an opaque refresh token."""
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def generate_invitation_token() -> str:
    """Generate a high-entropy single-use organization invitation token (384 bits)."""
    return secrets.token_urlsafe(48)


def hash_invitation_token(raw_token: str) -> str:
    """Return the SHA-256 hex digest of an opaque invitation token."""
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def _require_jwt_secret(settings: Settings) -> str:
    secret = settings.jwt_secret_key
    if not secret or len(secret) < MIN_JWT_SECRET_LENGTH:
        raise AppError(
            "Authentication signing secret is not configured properly.",
            code="auth_not_configured",
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        )
    return secret


def create_access_token(
    *,
    user_id: uuid.UUID,
    settings: Settings,
    active_organization_id: uuid.UUID | None = None,
    expires_delta: timedelta | None = None,
) -> tuple[str, int]:
    """Sign a short-lived JWT access token and return (token, expires_in_seconds)."""
    secret = _require_jwt_secret(settings)
    lifetime = expires_delta or timedelta(minutes=settings.access_token_expire_minutes)
    now = datetime.now(UTC)
    exp = now + lifetime

    payload: dict[str, Any] = {
        "sub": str(user_id),
        "type": "access",
        "iss": settings.jwt_issuer,
        "aud": settings.jwt_audience,
        "jti": uuid.uuid4().hex,
        "iat": int(now.timestamp()),
        "exp": int(exp.timestamp()),
    }
    if active_organization_id is not None:
        # Informational hint only; authorization ALWAYS checks DB membership.
        payload["org_id"] = str(active_organization_id)

    token = jwt.encode(payload, secret, algorithm=settings.jwt_algorithm)
    return token, max(1, int(lifetime.total_seconds()))


def decode_access_token(token: str, settings: Settings) -> dict[str, Any]:
    """Validate JWT signature, issuer, audience, expiry, required claims, and token type.

    NOTE: Access tokens are stateless short-lived JWTs (default 15m) with no Redis/DB
    `jti` denylist; logout immediately revokes the refresh-token family, while an
    already-issued access token remains valid until expiry (unless the user is disabled).
    """
    secret = _require_jwt_secret(settings)
    try:
        payload = jwt.decode(
            token,
            secret,
            algorithms=[settings.jwt_algorithm],
            issuer=settings.jwt_issuer,
            audience=settings.jwt_audience,
            options={"require": ["sub", "exp", "iat", "iss", "aud", "type", "jti"]},
        )
    except jwt.ExpiredSignatureError as exc:
        raise AppError(
            "Access token has expired.",
            code="access_token_expired",
            status_code=status.HTTP_401_UNAUTHORIZED,
        ) from exc
    except jwt.InvalidTokenError as exc:
        raise AppError(
            "Invalid access token.",
            code="invalid_access_token",
            status_code=status.HTTP_401_UNAUTHORIZED,
        ) from exc

    if payload.get("type") != "access":
        raise AppError(
            "Invalid access token type.",
            code="invalid_access_token",
            status_code=status.HTTP_401_UNAUTHORIZED,
        )

    try:
        uuid.UUID(str(payload["sub"]))
    except (ValueError, KeyError) as exc:
        raise AppError(
            "Invalid access token subject.",
            code="invalid_access_token",
            status_code=status.HTTP_401_UNAUTHORIZED,
        ) from exc

    return payload
