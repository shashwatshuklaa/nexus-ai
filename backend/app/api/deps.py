"""FastAPI dependencies for authentication, tenant scoping, and RBAC enforcement."""

import uuid
from collections.abc import Callable

from fastapi import Depends, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.csrf import verify_csrf_request
from app.core.errors import AppError
from app.core.permissions import Permission, role_has_permission
from app.core.rate_limit import InMemoryRateLimiter, enforce_rate_limit
from app.core.security import decode_access_token
from app.db.session import get_db
from app.models.entities import OrganizationMembership, User

_bearer_scheme = HTTPBearer(auto_error=False)


def get_app_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_auth_rate_limiter(request: Request) -> InMemoryRateLimiter:
    return request.app.state.auth_rate_limiter


def check_auth_rate_limit(bucket: str) -> Callable[..., None]:
    """Return a dependency enforcing in-memory IP rate limits on a bucket."""

    def _dependency(
        request: Request,
        settings: Settings = Depends(get_app_settings),
        limiter: InMemoryRateLimiter = Depends(get_auth_rate_limiter),
    ) -> None:
        enforce_rate_limit(request, bucket=bucket, settings=settings, limiter=limiter)

    return _dependency


def require_csrf(
    request: Request,
    settings: Settings = Depends(get_app_settings),
) -> None:
    """Enforce custom CSRF header and strict Origin/Referer validation."""
    verify_csrf_request(request, settings)


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
    settings: Settings = Depends(get_app_settings),
    db: Session = Depends(get_db),
) -> User:
    """Validate Bearer JWT and return the active database User."""
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise AppError(
            "Authentication credentials were not provided.",
            code="not_authenticated",
            status_code=status.HTTP_401_UNAUTHORIZED,
        )

    payload = decode_access_token(credentials.credentials, settings)
    user_id = uuid.UUID(str(payload["sub"]))
    user = db.get(User, user_id)
    if user is None or user.status != "active":
        raise AppError(
            "Authentication credentials are no longer valid.",
            code="invalid_access_token",
            status_code=status.HTTP_401_UNAUTHORIZED,
        )
    return user


def check_user_rate_limit(
    bucket: str,
    *,
    max_requests_multiplier: int = 1,
) -> Callable[..., None]:
    """Return a dependency enforcing in-memory per-user and per-IP rate limits."""
    safe_multiplier = max(1, max_requests_multiplier)

    def _dependency(
        request: Request,
        current_user: User = Depends(get_current_user),
        settings: Settings = Depends(get_app_settings),
        limiter: InMemoryRateLimiter = Depends(get_auth_rate_limiter),
    ) -> None:
        effective_max = (
            settings.auth_rate_limit_max_requests * safe_multiplier if safe_multiplier > 1 else None
        )
        enforce_rate_limit(
            request,
            bucket=f"{bucket}:ip",
            settings=settings,
            limiter=limiter,
            max_requests=effective_max,
        )
        enforce_rate_limit(
            request,
            bucket=f"{bucket}:user",
            settings=settings,
            limiter=limiter,
            subject=str(current_user.id),
            max_requests=effective_max,
        )

    return _dependency


def require_org_membership(
    organization_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> OrganizationMembership:
    """Verify the current user holds an active membership in `organization_id`."""
    stmt = select(OrganizationMembership).where(
        OrganizationMembership.user_id == current_user.id,
        OrganizationMembership.organization_id == organization_id,
        OrganizationMembership.status == "active",
    )
    membership = db.scalar(stmt)
    if membership is None:
        raise AppError(
            "Access to this organization is denied.",
            code="organization_access_denied",
            status_code=status.HTTP_403_FORBIDDEN,
        )
    return membership


def require_org_permission(
    permission: Permission,
) -> Callable[..., OrganizationMembership]:
    """Return a dependency enforcing both active org membership and RBAC permission."""

    def _dependency(
        membership: OrganizationMembership = Depends(require_org_membership),
    ) -> OrganizationMembership:
        if not role_has_permission(membership.role, permission):
            raise AppError(
                "You do not have permission to perform this action.",
                code="insufficient_permissions",
                status_code=status.HTTP_403_FORBIDDEN,
            )
        return membership

    return _dependency
