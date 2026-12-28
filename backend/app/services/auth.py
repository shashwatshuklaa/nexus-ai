"""Authentication, session, and refresh-token rotation business logic."""

import logging
import uuid
from datetime import UTC, datetime, timedelta

from fastapi import status
from sqlalchemy import delete, or_, select, update
from sqlalchemy.exc import DBAPIError, IntegrityError, OperationalError
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.errors import AppError
from app.core.permissions import get_permissions_for_role
from app.core.security import (
    create_access_token,
    generate_refresh_token,
    hash_password,
    hash_refresh_token,
    password_needs_rehash,
    verify_dummy_password,
    verify_password,
)
from app.models.entities import Organization, OrganizationMembership, RefreshToken, User
from app.schemas.auth import (
    AuthSessionResponse,
    LoginRequest,
    OrganizationMembershipSummary,
    RegisterRequest,
    UserSummary,
)
from app.services.organizations import insert_organization_with_slug_retry

logger = logging.getLogger(__name__)
_NON_REPLAY_EXPIRY_REASONS = frozenset({"expired", "family_expired"})


def _utcnow() -> datetime:
    return datetime.now(UTC)


def _ensure_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def to_user_summary(user: User) -> UserSummary:
    return UserSummary(
        id=user.id,
        email=user.email,
        name=user.name,
        status=user.status,
        active_organization_id=user.active_organization_id,
        created_at=_ensure_utc(user.created_at),
        updated_at=_ensure_utc(user.updated_at),
    )


def get_user_memberships(
    db: Session,
    user_id: uuid.UUID,
) -> list[OrganizationMembershipSummary]:
    """Return all active organization memberships for a user with permissions."""
    stmt = (
        select(OrganizationMembership, Organization)
        .join(Organization, Organization.id == OrganizationMembership.organization_id)
        .where(
            OrganizationMembership.user_id == user_id,
            OrganizationMembership.status == "active",
        )
        .order_by(Organization.name.asc())
    )
    rows = db.execute(stmt).all()
    summaries: list[OrganizationMembershipSummary] = []
    for membership, org in rows:
        perms = sorted(p.value for p in get_permissions_for_role(membership.role))
        summaries.append(
            OrganizationMembershipSummary(
                membership_id=membership.id,
                organization_id=org.id,
                name=org.name,
                slug=org.slug,
                role=membership.role,  # type: ignore[arg-type]
                status=membership.status,
                permissions=perms,
                created_at=_ensure_utc(membership.created_at),
            )
        )
    return summaries


def _issue_refresh_token(
    db: Session,
    *,
    user_id: uuid.UUID,
    settings: Settings,
    now: datetime,
    family_id: uuid.UUID | None = None,
    family_expires_at: datetime | None = None,
) -> tuple[RefreshToken, str]:
    """Issue a hashed opaque token whose expiry never exceeds the family's absolute cap."""
    raw_token = generate_refresh_token()
    resolved_family_expires_at = (
        _ensure_utc(family_expires_at)
        if family_expires_at is not None
        else now + timedelta(days=settings.refresh_token_family_max_days)
    )
    candidate_expiry = now + timedelta(days=settings.refresh_token_expire_days)
    effective_expiry = min(candidate_expiry, resolved_family_expires_at)

    token_record = RefreshToken(
        user_id=user_id,
        family_id=family_id or uuid.uuid4(),
        token_hash=hash_refresh_token(raw_token),
        created_at=now,
        expires_at=effective_expiry,
        family_expires_at=resolved_family_expires_at,
    )
    db.add(token_record)
    db.flush()
    return token_record, raw_token


def _revoke_token_family(
    db: Session,
    *,
    family_id: uuid.UUID,
    reason: str,
    now: datetime,
) -> None:
    db.execute(
        update(RefreshToken)
        .where(RefreshToken.family_id == family_id, RefreshToken.revoked_at.is_(None))
        .values(revoked_at=now, revoked_reason=reason)
    )


def _resolve_active_org_id(
    user: User,
    memberships: list[OrganizationMembershipSummary],
) -> uuid.UUID | None:
    member_org_ids = {m.organization_id for m in memberships}
    if user.active_organization_id and user.active_organization_id in member_org_ids:
        return user.active_organization_id
    return memberships[0].organization_id if memberships else None


def _generic_registration_error() -> AppError:
    return AppError(
        "Unable to complete registration with the provided details.",
        code="registration_failed",
        status_code=status.HTTP_400_BAD_REQUEST,
    )


def register_user(
    db: Session,
    payload: RegisterRequest,
    settings: Settings,
) -> tuple[AuthSessionResponse, str]:
    """Register a user, optionally creating an initial organization as admin.

    Always computes Argon2id before failing on duplicate email and returns a generic
    error message rather than explicitly stating that the email is already registered.
    NOTE: Without an email-verification channel, successful registration still returns
    a session (HTTP 201), so full response-code indistinguishability requires email
    verification in a future milestone.
    """
    password_hash = hash_password(payload.password)
    existing = db.scalar(select(User.id).where(User.email == payload.email))
    if existing is not None:
        raise _generic_registration_error()

    user = User(
        email=payload.email,
        password_hash=password_hash,
        name=payload.name,
        status="active",
    )
    db.add(user)

    try:
        db.flush()
    except IntegrityError as exc:
        db.rollback()
        raise _generic_registration_error() from exc

    if payload.organization_name:
        org = insert_organization_with_slug_retry(
            db,
            name=payload.organization_name,
            requested_slug=None,
        )
        membership = OrganizationMembership(
            user_id=user.id,
            organization_id=org.id,
            role="admin",
            status="active",
        )
        db.add(membership)
        user.active_organization_id = org.id
        db.flush()

    now = _utcnow()
    _, raw_refresh_token = _issue_refresh_token(db, user_id=user.id, settings=settings, now=now)
    memberships = get_user_memberships(db, user.id)
    access_token, expires_in = create_access_token(
        user_id=user.id,
        settings=settings,
        active_organization_id=_resolve_active_org_id(user, memberships),
    )

    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise _generic_registration_error() from exc

    db.refresh(user)
    logger.info("Registered new user account", extra={"user_id": str(user.id)})
    return (
        AuthSessionResponse(
            access_token=access_token,
            expires_in=expires_in,
            user=to_user_summary(user),
            organizations=memberships,
        ),
        raw_refresh_token,
    )


def login_user(
    db: Session,
    payload: LoginRequest,
    settings: Settings,
) -> tuple[AuthSessionResponse, str]:
    """Authenticate credentials without revealing account existence or disabled state."""
    user = db.scalar(select(User).where(User.email == payload.email))
    if user is None:
        verify_dummy_password(payload.password)
        raise AppError(
            "Invalid email or password.",
            code="invalid_credentials",
            status_code=status.HTTP_401_UNAUTHORIZED,
        )

    password_valid = verify_password(payload.password, user.password_hash)
    if not password_valid or user.status != "active":
        logger.info(
            "Failed login attempt",
            extra={
                "user_id": str(user.id),
                "reason": "invalid_password" if not password_valid else "account_disabled",
            },
        )
        raise AppError(
            "Invalid email or password.",
            code="invalid_credentials",
            status_code=status.HTTP_401_UNAUTHORIZED,
        )

    if password_needs_rehash(user.password_hash):
        user.password_hash = hash_password(payload.password)

    memberships = get_user_memberships(db, user.id)
    effective_org_id = _resolve_active_org_id(user, memberships)
    if user.active_organization_id != effective_org_id:
        user.active_organization_id = effective_org_id

    now = _utcnow()
    _, raw_refresh_token = _issue_refresh_token(db, user_id=user.id, settings=settings, now=now)
    access_token, expires_in = create_access_token(
        user_id=user.id,
        settings=settings,
        active_organization_id=effective_org_id,
    )
    db.commit()
    db.refresh(user)
    logger.info("User logged in", extra={"user_id": str(user.id)})

    return (
        AuthSessionResponse(
            access_token=access_token,
            expires_in=expires_in,
            user=to_user_summary(user),
            organizations=memberships,
        ),
        raw_refresh_token,
    )


def rotate_refresh_token(
    db: Session,
    raw_refresh_token: str | None,
    settings: Settings,
) -> tuple[AuthSessionResponse, str]:
    """Atomically rotate a refresh token while enforcing absolute family lifetime.

    Global lock order: User -> RefreshToken (prevents deadlocks and closes the
    concurrent refresh vs logout family-revocation race window).
    """
    if not raw_refresh_token:
        raise AppError(
            "Refresh token is missing.",
            code="missing_refresh_token",
            status_code=status.HTTP_401_UNAUTHORIZED,
        )

    now = _utcnow()
    token_hash = hash_refresh_token(raw_refresh_token)

    try:
        lookup = db.execute(
            select(RefreshToken.id, RefreshToken.user_id, RefreshToken.family_id).where(
                RefreshToken.token_hash == token_hash
            )
        ).first()
        if lookup is None:
            raise AppError(
                "Invalid refresh token.",
                code="invalid_refresh_token",
                status_code=status.HTTP_401_UNAUTHORIZED,
            )

        # Lock User first to serialize concurrent refresh/logout operations across the family.
        user = db.scalar(select(User).where(User.id == lookup.user_id).with_for_update())
        stored = db.scalar(
            select(RefreshToken).where(RefreshToken.id == lookup.id).with_for_update()
        )
        if stored is None:
            raise AppError(
                "Invalid refresh token.",
                code="invalid_refresh_token",
                status_code=status.HTTP_401_UNAUTHORIZED,
            )

        if stored.revoked_at is not None:
            # Naturally expired tokens/families are NOT replay attacks.
            if stored.revoked_reason in _NON_REPLAY_EXPIRY_REASONS:
                raise AppError(
                    "Refresh token has expired.",
                    code="refresh_token_expired",
                    status_code=status.HTTP_401_UNAUTHORIZED,
                )

            # Genuine replay/reuse of a rotated, logged-out, or revoked token: revoke family.
            _revoke_token_family(
                db,
                family_id=stored.family_id,
                reason="replay_detected",
                now=now,
            )
            db.commit()
            logger.warning(
                "Refresh token replay detected; revoked token family",
                extra={"user_id": str(stored.user_id), "family_id": str(stored.family_id)},
            )
            raise AppError(
                "Refresh token has already been used or revoked.",
                code="refresh_token_reused",
                status_code=status.HTTP_401_UNAUTHORIZED,
            )

        # Enforce absolute session family maximum lifetime before rotating.
        if _ensure_utc(stored.family_expires_at) <= now:
            _revoke_token_family(
                db,
                family_id=stored.family_id,
                reason="family_expired",
                now=now,
            )
            db.commit()
            raise AppError(
                "Refresh token has expired.",
                code="refresh_token_expired",
                status_code=status.HTTP_401_UNAUTHORIZED,
            )

        if _ensure_utc(stored.expires_at) <= now:
            db.execute(
                update(RefreshToken)
                .where(RefreshToken.id == stored.id, RefreshToken.revoked_at.is_(None))
                .values(revoked_at=now, revoked_reason="expired")
            )
            db.commit()
            raise AppError(
                "Refresh token has expired.",
                code="refresh_token_expired",
                status_code=status.HTTP_401_UNAUTHORIZED,
            )

        if user is None or user.status != "active":
            _revoke_token_family(
                db,
                family_id=stored.family_id,
                reason="account_inactive",
                now=now,
            )
            db.commit()
            raise AppError(
                "Account is unavailable.",
                code="account_inactive",
                status_code=status.HTTP_401_UNAUTHORIZED,
            )

        # Atomic conditional consume guarantees at most one winner even if FOR UPDATE is a no-op.
        consume = db.execute(
            update(RefreshToken)
            .where(RefreshToken.id == stored.id, RefreshToken.revoked_at.is_(None))
            .values(revoked_at=now, revoked_reason="rotated")
        )
        if consume.rowcount != 1:
            _revoke_token_family(
                db,
                family_id=stored.family_id,
                reason="replay_detected",
                now=now,
            )
            db.commit()
            logger.warning(
                "Refresh token replay detected; revoked token family",
                extra={"user_id": str(stored.user_id), "family_id": str(stored.family_id)},
            )
            raise AppError(
                "Refresh token has already been used or revoked.",
                code="refresh_token_reused",
                status_code=status.HTTP_401_UNAUTHORIZED,
            )

        new_record, new_raw_token = _issue_refresh_token(
            db,
            user_id=user.id,
            settings=settings,
            now=now,
            family_id=stored.family_id,
            family_expires_at=_ensure_utc(stored.family_expires_at),
        )
        db.execute(
            update(RefreshToken)
            .where(RefreshToken.id == stored.id)
            .values(replaced_by_id=new_record.id)
        )

        memberships = get_user_memberships(db, user.id)
        effective_org_id = _resolve_active_org_id(user, memberships)
        if user.active_organization_id != effective_org_id:
            user.active_organization_id = effective_org_id

        access_token, expires_in = create_access_token(
            user_id=user.id,
            settings=settings,
            active_organization_id=effective_org_id,
        )
        db.commit()
        db.refresh(user)
    except (OperationalError, IntegrityError, DBAPIError) as exc:
        db.rollback()
        logger.warning("Database concurrency conflict during refresh rotation")
        raise AppError(
            "Session could not be refreshed due to a concurrent request. Please retry.",
            code="session_conflict",
            status_code=status.HTTP_409_CONFLICT,
        ) from exc

    return (
        AuthSessionResponse(
            access_token=access_token,
            expires_in=expires_in,
            user=to_user_summary(user),
            organizations=memberships,
        ),
        new_raw_token,
    )


def logout_user(db: Session, raw_refresh_token: str | None) -> None:
    """Atomically revoke the refresh-token family associated with the cookie."""
    if not raw_refresh_token:
        return

    token_hash = hash_refresh_token(raw_refresh_token)
    try:
        lookup = db.execute(
            select(RefreshToken.user_id, RefreshToken.family_id).where(
                RefreshToken.token_hash == token_hash
            )
        ).first()
        if lookup is None:
            return

        # Lock User first using the same lock order as rotate_refresh_token.
        db.execute(select(User.id).where(User.id == lookup.user_id).with_for_update()).first()
        _revoke_token_family(
            db,
            family_id=lookup.family_id,
            reason="logout",
            now=_utcnow(),
        )
        db.commit()
        logger.info("User session revoked on logout", extra={"user_id": str(lookup.user_id)})
    except (OperationalError, IntegrityError, DBAPIError) as exc:
        db.rollback()
        logger.warning("Database concurrency conflict during logout")
        raise AppError(
            "Logout could not be completed due to a concurrent request. Please retry.",
            code="session_conflict",
            status_code=status.HTTP_409_CONFLICT,
        ) from exc


def cleanup_expired_refresh_tokens(
    db: Session,
    *,
    retention_days: int = 30,
    batch_size: int = 500,
) -> int:
    """Delete a bounded batch of expired-family or old revoked refresh tokens.

    A revoked token is NEVER deleted while its token family is still active
    (`family_expires_at > now`), ensuring replay detection works across the
    full lifetime of the session family even when `family_max_days > retention_days`.
    """
    safe_retention = max(1, retention_days)
    safe_batch = max(1, min(batch_size, 5_000))
    now = _utcnow()
    revoked_cutoff = now - timedelta(days=safe_retention)

    candidate_ids = (
        select(RefreshToken.id)
        .where(
            or_(
                RefreshToken.family_expires_at <= revoked_cutoff,
                (RefreshToken.revoked_at.is_not(None))
                & (RefreshToken.revoked_at <= revoked_cutoff)
                & (RefreshToken.family_expires_at <= now),
            )
        )
        .limit(safe_batch)
    )

    result = db.execute(delete(RefreshToken).where(RefreshToken.id.in_(candidate_ids)))
    db.commit()
    return int(result.rowcount or 0)
