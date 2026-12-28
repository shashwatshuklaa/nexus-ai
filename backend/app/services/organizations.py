"""Organization, membership, consent-based invitation, and tenant RBAC business logic."""

import hmac
import logging
import re
import uuid
from datetime import UTC, datetime, timedelta

from fastapi import status
from sqlalchemy import func, select, update
from sqlalchemy.exc import DBAPIError, IntegrityError, OperationalError
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.errors import AppError
from app.core.permissions import Permission, get_permissions_for_role, role_has_permission
from app.core.security import generate_invitation_token, hash_invitation_token
from app.models.entities import (
    Organization,
    OrganizationInvitation,
    OrganizationMembership,
    User,
)
from app.schemas.organization import (
    InvitationAcceptResponse,
    InvitationCreateRequest,
    InvitationCreateResponse,
    InvitationSummaryResponse,
    MemberCreateRequest,
    MemberUpdateRequest,
    OrganizationCreateRequest,
    OrganizationMemberResponse,
    OrganizationResponse,
    OrganizationSwitchResponse,
    OrganizationUpdateRequest,
    PendingUserInvitationResponse,
)

logger = logging.getLogger(__name__)
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_MAX_SLUG_ATTEMPTS = 10
ALLOWED_STATUS_TRANSITIONS: dict[str, frozenset[str]] = {
    "active": frozenset({"active", "suspended"}),
    "suspended": frozenset({"suspended", "active"}),
    "invited": frozenset(),
}


def _utcnow() -> datetime:
    return datetime.now(UTC)


def _ensure_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def slugify_name(name: str) -> str:
    """Convert an organization name into a URL-safe lowercase slug."""
    slug = _NON_ALNUM_RE.sub("-", name.lower()).strip("-")
    if len(slug) < 2:
        return "organization"
    return slug[:80].rstrip("-")


def generate_unique_slug(db: Session, name: str, *, requested_slug: str | None = None) -> str:
    """Generate a unique slug; fail with 409 if an explicit slug is already taken."""
    if requested_slug:
        exists = db.scalar(select(Organization.id).where(Organization.slug == requested_slug))
        if exists is not None:
            raise AppError(
                "An organization with this slug already exists.",
                code="organization_slug_taken",
                status_code=status.HTTP_409_CONFLICT,
            )
        return requested_slug

    base = slugify_name(name)
    candidate = base
    suffix = 2
    while db.scalar(select(Organization.id).where(Organization.slug == candidate)) is not None:
        candidate = f"{base[:72]}-{suffix}"
        suffix += 1
    return candidate


def _to_org_response(org: Organization, role: str) -> OrganizationResponse:
    return OrganizationResponse(
        id=org.id,
        name=org.name,
        slug=org.slug,
        role=role,  # type: ignore[arg-type]
        permissions=sorted(p.value for p in get_permissions_for_role(role)),
        created_at=_ensure_utc(org.created_at),
        updated_at=_ensure_utc(org.updated_at),
    )


def _lock_organization(db: Session, organization_id: uuid.UUID) -> Organization | None:
    """Acquire an exclusive row lock on the parent Organization (global lock order #1)."""
    stmt = select(Organization).where(Organization.id == organization_id).with_for_update()
    return db.scalar(stmt)


def _count_active_admins(db: Session, organization_id: uuid.UUID) -> int:
    """Count memberships that are active admins AND belong to active User accounts."""
    stmt = (
        select(func.count(OrganizationMembership.id))
        .join(User, User.id == OrganizationMembership.user_id)
        .where(
            OrganizationMembership.organization_id == organization_id,
            OrganizationMembership.role == "admin",
            OrganizationMembership.status == "active",
            User.status == "active",
        )
    )
    return int(db.scalar(stmt) or 0)


def _effective_invitation_status(invitation: OrganizationInvitation, now: datetime) -> str:
    if invitation.status == "pending" and _ensure_utc(invitation.expires_at) <= now:
        return "expired"
    return invitation.status


def _to_invitation_summary(
    invitation: OrganizationInvitation,
    now: datetime,
) -> InvitationSummaryResponse:
    return InvitationSummaryResponse(
        id=invitation.id,
        organization_id=invitation.organization_id,
        email=invitation.email,
        role=invitation.role,  # type: ignore[arg-type]
        status=_effective_invitation_status(invitation, now),  # type: ignore[arg-type]
        expires_at=_ensure_utc(invitation.expires_at),
        accepted_at=(
            _ensure_utc(invitation.accepted_at) if invitation.accepted_at is not None else None
        ),
        revoked_at=(
            _ensure_utc(invitation.revoked_at) if invitation.revoked_at is not None else None
        ),
        created_at=_ensure_utc(invitation.created_at),
    )


def insert_organization_with_slug_retry(
    db: Session,
    *,
    name: str,
    requested_slug: str | None = None,
) -> Organization:
    """Insert an Organization using a savepoint retry loop on auto-slug collisions."""
    if requested_slug:
        slug = generate_unique_slug(db, name, requested_slug=requested_slug)
        org = Organization(name=name, slug=slug)
        try:
            with db.begin_nested():
                db.add(org)
                db.flush()
            return org
        except IntegrityError as exc:
            raise AppError(
                "An organization with this slug already exists.",
                code="organization_slug_taken",
                status_code=status.HTTP_409_CONFLICT,
            ) from exc

    base = slugify_name(name)
    suffix = 1
    for _ in range(_MAX_SLUG_ATTEMPTS):
        candidate = base if suffix == 1 else f"{base[:72]}-{suffix}"
        if db.scalar(select(Organization.id).where(Organization.slug == candidate)) is not None:
            suffix += 1
            continue
        org = Organization(name=name, slug=candidate)
        try:
            with db.begin_nested():
                db.add(org)
                db.flush()
            return org
        except IntegrityError:
            # Concurrent transaction claimed this auto-generated slug; retry deterministically.
            suffix += 1

    raise AppError(
        "Organization could not be created due to repeated slug conflicts. Please retry.",
        code="organization_slug_taken",
        status_code=status.HTTP_409_CONFLICT,
    )


def create_organization(
    db: Session,
    *,
    creator: User,
    payload: OrganizationCreateRequest,
) -> OrganizationResponse:
    """Create a new organization and assign the creator as active admin."""
    org = insert_organization_with_slug_retry(
        db,
        name=payload.name,
        requested_slug=payload.slug,
    )

    membership = OrganizationMembership(
        user_id=creator.id,
        organization_id=org.id,
        role="admin",
        status="active",
    )
    db.add(membership)
    creator.active_organization_id = org.id

    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise AppError(
            "Organization could not be created due to a conflicting slug.",
            code="organization_slug_taken",
            status_code=status.HTTP_409_CONFLICT,
        ) from exc

    db.refresh(org)
    return _to_org_response(org, membership.role)


def list_user_organizations(db: Session, *, user_id: uuid.UUID) -> list[OrganizationResponse]:
    """List only organizations where the user holds an active membership."""
    stmt = (
        select(Organization, OrganizationMembership.role)
        .join(OrganizationMembership, OrganizationMembership.organization_id == Organization.id)
        .where(
            OrganizationMembership.user_id == user_id,
            OrganizationMembership.status == "active",
        )
        .order_by(Organization.name.asc())
    )
    rows = db.execute(stmt).all()
    return [_to_org_response(org, role) for org, role in rows]


def get_organization_for_member(
    db: Session,
    *,
    organization_id: uuid.UUID,
    membership: OrganizationMembership,
) -> OrganizationResponse:
    """Return organization details scoped to the verified membership."""
    org = db.get(Organization, organization_id)
    if org is None or membership.organization_id != organization_id:
        raise AppError(
            "Access to this organization is denied.",
            code="organization_access_denied",
            status_code=status.HTTP_403_FORBIDDEN,
        )
    return _to_org_response(org, membership.role)


def update_organization(
    db: Session,
    *,
    organization_id: uuid.UUID,
    membership: OrganizationMembership,
    payload: OrganizationUpdateRequest,
) -> OrganizationResponse:
    """Update organization metadata (requires admin permission checked by caller)."""
    org = db.get(Organization, organization_id)
    if org is None or membership.organization_id != organization_id:
        raise AppError(
            "Access to this organization is denied.",
            code="organization_access_denied",
            status_code=status.HTTP_403_FORBIDDEN,
        )
    org.name = payload.name
    db.commit()
    db.refresh(org)
    return _to_org_response(org, membership.role)


def switch_active_organization(
    db: Session,
    *,
    user: User,
    organization_id: uuid.UUID,
) -> OrganizationSwitchResponse:
    """Switch active organization after verifying active membership under org lock."""
    org = _lock_organization(db, organization_id)
    if org is None:
        raise AppError(
            "Access to this organization is denied.",
            code="organization_access_denied",
            status_code=status.HTTP_403_FORBIDDEN,
        )

    stmt = select(OrganizationMembership).where(
        OrganizationMembership.user_id == user.id,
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
    user.active_organization_id = org.id
    db.commit()
    return OrganizationSwitchResponse(
        active_organization_id=org.id,
        organization=_to_org_response(org, membership.role),
    )


def list_organization_members(
    db: Session,
    *,
    organization_id: uuid.UUID,
    include_suspended: bool = False,
) -> list[OrganizationMemberResponse]:
    """List consented memberships scoped to `organization_id`.

    Pending `invited` rows are always excluded. `suspended` rows are shown only to
    callers holding `members:manage` (e.g., organization administrators).
    """
    allowed_statuses = ("active", "suspended") if include_suspended else ("active",)
    stmt = (
        select(OrganizationMembership, User)
        .join(User, User.id == OrganizationMembership.user_id)
        .where(
            OrganizationMembership.organization_id == organization_id,
            OrganizationMembership.status.in_(allowed_statuses),
        )
        .order_by(OrganizationMembership.created_at.asc())
    )
    rows = db.execute(stmt).all()
    return [
        OrganizationMemberResponse(
            membership_id=membership.id,
            user_id=user.id,
            email=user.email,
            name=user.name,
            role=membership.role,  # type: ignore[arg-type]
            status=membership.status,
            created_at=_ensure_utc(membership.created_at),
        )
        for membership, user in rows
    ]


def create_organization_invitation(
    db: Session,
    *,
    organization_id: uuid.UUID,
    inviter: User,
    payload: InvitationCreateRequest | MemberCreateRequest,
    settings: Settings,
) -> InvitationCreateResponse:
    """Create a single-use hashed invitation without revealing account existence.

    Existing active users receive a pending `invited` membership row; they gain
    ZERO organization access until they explicitly accept using the raw token.
    """
    now = _utcnow()
    email = payload.email.strip().lower()

    try:
        org = _lock_organization(db, organization_id)
        if org is None:
            raise AppError(
                "Access to this organization is denied.",
                code="organization_access_denied",
                status_code=status.HTTP_403_FORBIDDEN,
            )

        target_user = db.scalar(select(User).where(User.email == email))
        existing_membership: OrganizationMembership | None = None
        if target_user is not None:
            existing_membership = db.scalar(
                select(OrganizationMembership).where(
                    OrganizationMembership.organization_id == organization_id,
                    OrganizationMembership.user_id == target_user.id,
                )
            )
            if existing_membership is not None and existing_membership.status in (
                "active",
                "suspended",
            ):
                raise AppError(
                    "User is already a member of this organization.",
                    code="membership_already_exists",
                    status_code=status.HTTP_409_CONFLICT,
                )

        pending_invites = list(
            db.scalars(
                select(OrganizationInvitation).where(
                    OrganizationInvitation.organization_id == organization_id,
                    OrganizationInvitation.email == email,
                    OrganizationInvitation.status == "pending",
                )
            ).all()
        )
        has_active_pending = False
        for invite in pending_invites:
            if _ensure_utc(invite.expires_at) <= now:
                invite.status = "expired"
            else:
                has_active_pending = True

        if has_active_pending:
            db.commit()
            raise AppError(
                "A pending invitation already exists for this email address.",
                code="invitation_already_pending",
                status_code=status.HTTP_409_CONFLICT,
            )

        membership_id: uuid.UUID | None = None
        if target_user is not None and target_user.status == "active":
            if existing_membership is None:
                invited_membership = OrganizationMembership(
                    user_id=target_user.id,
                    organization_id=organization_id,
                    role=payload.role,
                    status="invited",
                )
                db.add(invited_membership)
                db.flush()
                membership_id = invited_membership.id
            else:
                existing_membership.role = payload.role
                existing_membership.status = "invited"
                membership_id = existing_membership.id

        raw_token = generate_invitation_token()
        expires_at = now + timedelta(days=settings.invitation_expire_days)
        invitation = OrganizationInvitation(
            organization_id=organization_id,
            membership_id=membership_id,
            email=email,
            role=payload.role,
            token_hash=hash_invitation_token(raw_token),
            status="pending",
            invited_by_user_id=inviter.id,
            expires_at=expires_at,
            created_at=now,
        )
        db.add(invitation)
        db.commit()
        db.refresh(invitation)
    except (OperationalError, IntegrityError, DBAPIError) as exc:
        db.rollback()
        logger.warning("Database conflict while creating organization invitation")
        raise AppError(
            "Invitation could not be created due to a concurrent request. Please retry.",
            code="invitation_conflict",
            status_code=status.HTTP_409_CONFLICT,
        ) from exc

    logger.info(
        "Organization invitation created",
        extra={
            "organization_id": str(organization_id),
            "invitation_id": str(invitation.id),
            "inviter_id": str(inviter.id),
        },
    )

    expose_token = settings.environment in ("development", "test")
    return InvitationCreateResponse(
        id=invitation.id,
        organization_id=invitation.organization_id,
        email=invitation.email,
        role=invitation.role,  # type: ignore[arg-type]
        status=invitation.status,  # type: ignore[arg-type]
        expires_at=_ensure_utc(invitation.expires_at),
        created_at=_ensure_utc(invitation.created_at),
        invitation_token=raw_token if expose_token else None,
    )


def list_organization_invitations(
    db: Session,
    *,
    organization_id: uuid.UUID,
) -> list[InvitationSummaryResponse]:
    """List invitations for an organization without exposing token hashes or user existence."""
    now = _utcnow()
    stmt = (
        select(OrganizationInvitation)
        .where(OrganizationInvitation.organization_id == organization_id)
        .order_by(OrganizationInvitation.created_at.desc())
    )
    invitations = list(db.scalars(stmt).all())
    return [_to_invitation_summary(inv, now) for inv in invitations]


def revoke_organization_invitation(
    db: Session,
    *,
    organization_id: uuid.UUID,
    invitation_id: uuid.UUID,
) -> None:
    """Revoke a pending invitation and remove its unaccepted invited membership row if any."""
    now = _utcnow()
    try:
        org = _lock_organization(db, organization_id)
        if org is None:
            raise AppError(
                "Access to this organization is denied.",
                code="organization_access_denied",
                status_code=status.HTTP_403_FORBIDDEN,
            )

        invitation = db.scalar(
            select(OrganizationInvitation)
            .where(
                OrganizationInvitation.id == invitation_id,
                OrganizationInvitation.organization_id == organization_id,
            )
            .with_for_update()
        )
        if invitation is None:
            raise AppError(
                "Invitation not found in this organization.",
                code="invitation_not_found",
                status_code=status.HTTP_404_NOT_FOUND,
            )
        if invitation.status != "pending":
            raise AppError(
                "Only pending invitations can be revoked.",
                code="invitation_not_pending",
                status_code=status.HTTP_409_CONFLICT,
            )

        invitation.status = "revoked"
        invitation.revoked_at = now
        if invitation.membership_id is not None:
            membership = db.get(OrganizationMembership, invitation.membership_id)
            if membership is not None and membership.status == "invited":
                db.delete(membership)
        db.commit()
    except (OperationalError, IntegrityError, DBAPIError) as exc:
        db.rollback()
        logger.warning("Database conflict while revoking organization invitation")
        raise AppError(
            "Invitation could not be revoked due to a concurrent request. Please retry.",
            code="invitation_conflict",
            status_code=status.HTTP_409_CONFLICT,
        ) from exc

    logger.info(
        "Organization invitation revoked",
        extra={"organization_id": str(organization_id), "invitation_id": str(invitation_id)},
    )


def list_user_pending_invitations(
    db: Session,
    *,
    user: User,
) -> list[PendingUserInvitationResponse]:
    """List pending unexpired invitations addressed to the authenticated user's email."""
    now = _utcnow()
    normalized_email = user.email.strip().lower()
    stmt = (
        select(OrganizationInvitation, Organization)
        .join(Organization, Organization.id == OrganizationInvitation.organization_id)
        .where(
            OrganizationInvitation.email == normalized_email,
            OrganizationInvitation.status == "pending",
            OrganizationInvitation.expires_at > now,
        )
        .order_by(OrganizationInvitation.created_at.desc())
    )
    rows = db.execute(stmt).all()
    return [
        PendingUserInvitationResponse(
            id=inv.id,
            organization_id=org.id,
            organization_name=org.name,
            organization_slug=org.slug,
            role=inv.role,  # type: ignore[arg-type]
            expires_at=_ensure_utc(inv.expires_at),
            created_at=_ensure_utc(inv.created_at),
        )
        for inv, org in rows
    ]


def accept_organization_invitation(
    db: Session,
    *,
    user: User,
    raw_token: str,
    expected_organization_id: uuid.UUID | None = None,
) -> InvitationAcceptResponse:
    """Atomically accept a single-use invitation after verifying user email consent.

    Global lock order: Organization -> OrganizationMembership -> User -> OrganizationInvitation.
    """
    now = _utcnow()
    token_hash = hash_invitation_token(raw_token.strip())

    try:
        lookup = db.execute(
            select(OrganizationInvitation.id, OrganizationInvitation.organization_id).where(
                OrganizationInvitation.token_hash == token_hash
            )
        ).first()
        if lookup is None:
            raise AppError(
                "Invitation token is invalid or no longer available.",
                code="invalid_invitation",
                status_code=status.HTTP_400_BAD_REQUEST,
            )

        if (
            expected_organization_id is not None
            and lookup.organization_id != expected_organization_id
        ):
            raise AppError(
                "Invitation token is invalid or no longer available.",
                code="invalid_invitation",
                status_code=status.HTTP_400_BAD_REQUEST,
            )

        org = _lock_organization(db, lookup.organization_id)
        if org is None:
            raise AppError(
                "Invitation token is invalid or no longer available.",
                code="invalid_invitation",
                status_code=status.HTTP_400_BAD_REQUEST,
            )

        existing_membership = db.scalar(
            select(OrganizationMembership)
            .where(
                OrganizationMembership.organization_id == org.id,
                OrganizationMembership.user_id == user.id,
            )
            .with_for_update()
        )
        locked_user = db.scalar(select(User).where(User.id == user.id).with_for_update())
        invitation = db.scalar(
            select(OrganizationInvitation)
            .where(OrganizationInvitation.id == lookup.id)
            .with_for_update()
        )
        if invitation is None:
            raise AppError(
                "Invitation token is invalid or no longer available.",
                code="invalid_invitation",
                status_code=status.HTTP_400_BAD_REQUEST,
            )

        if invitation.status == "expired":
            raise AppError(
                "Invitation has expired.",
                code="invitation_expired",
                status_code=status.HTTP_410_GONE,
            )
        if invitation.status != "pending":
            raise AppError(
                "Invitation token is invalid or no longer available.",
                code="invalid_invitation",
                status_code=status.HTTP_400_BAD_REQUEST,
            )

        if _ensure_utc(invitation.expires_at) <= now:
            db.execute(
                update(OrganizationInvitation)
                .where(
                    OrganizationInvitation.id == invitation.id,
                    OrganizationInvitation.status == "pending",
                )
                .values(status="expired")
            )
            db.commit()
            raise AppError(
                "Invitation has expired.",
                code="invitation_expired",
                status_code=status.HTTP_410_GONE,
            )

        if locked_user is None or locked_user.status != "active":
            raise AppError(
                "Authentication credentials are no longer valid.",
                code="account_inactive",
                status_code=status.HTTP_401_UNAUTHORIZED,
            )

        if not hmac.compare_digest(
            locked_user.email.strip().lower(),
            invitation.email.strip().lower(),
        ):
            raise AppError(
                "This invitation belongs to a different email address.",
                code="invitation_email_mismatch",
                status_code=status.HTTP_403_FORBIDDEN,
            )

        # Atomic conditional consume ensures single-use acceptance even without FOR UPDATE.
        consume = db.execute(
            update(OrganizationInvitation)
            .where(
                OrganizationInvitation.id == invitation.id,
                OrganizationInvitation.status == "pending",
            )
            .values(
                status="accepted",
                accepted_at=now,
                accepted_by_user_id=locked_user.id,
            )
        )
        if consume.rowcount != 1:
            db.rollback()
            raise AppError(
                "Invitation token is invalid or no longer available.",
                code="invalid_invitation",
                status_code=status.HTTP_400_BAD_REQUEST,
            )

        if existing_membership is not None:
            if existing_membership.status == "suspended":
                db.rollback()
                raise AppError(
                    "Your membership in this organization is suspended.",
                    code="membership_suspended",
                    status_code=status.HTTP_403_FORBIDDEN,
                )
            if existing_membership.status == "active":
                db.rollback()
                raise AppError(
                    "You are already a member of this organization.",
                    code="membership_already_exists",
                    status_code=status.HTTP_409_CONFLICT,
                )
            existing_membership.status = "active"
            existing_membership.role = invitation.role
            membership = existing_membership
        else:
            membership = OrganizationMembership(
                user_id=locked_user.id,
                organization_id=org.id,
                role=invitation.role,
                status="active",
            )
            db.add(membership)
            db.flush()

        db.execute(
            update(OrganizationInvitation)
            .where(OrganizationInvitation.id == invitation.id)
            .values(membership_id=membership.id)
        )

        if locked_user.active_organization_id is None:
            locked_user.active_organization_id = org.id

        db.commit()
    except (OperationalError, IntegrityError, DBAPIError) as exc:
        db.rollback()
        logger.warning("Database conflict while accepting organization invitation")
        raise AppError(
            "Invitation could not be accepted due to a concurrent request. Please retry.",
            code="invitation_conflict",
            status_code=status.HTTP_409_CONFLICT,
        ) from exc

    logger.info(
        "Organization invitation accepted",
        extra={
            "organization_id": str(org.id),
            "invitation_id": str(invitation.id),
            "user_id": str(locked_user.id),
        },
    )
    return InvitationAcceptResponse(
        invitation_id=invitation.id,
        membership_id=membership.id,
        organization=_to_org_response(org, membership.role),
    )


def update_organization_member(
    db: Session,
    *,
    organization_id: uuid.UUID,
    membership_id: uuid.UUID,
    payload: MemberUpdateRequest,
    actor_membership: OrganizationMembership,
) -> OrganizationMemberResponse:
    """Update member role/status with separated RBAC permissions and strict transitions.

    - `roles:assign` is required when `role` is provided.
    - `members:manage` is required when `status` is provided.
    - Locks the parent Organization row first so concurrent admin changes serialize safely.
    """
    if payload.role is not None and not role_has_permission(
        actor_membership.role, Permission.ROLES_ASSIGN
    ):
        raise AppError(
            "You do not have permission to assign roles.",
            code="insufficient_permissions",
            status_code=status.HTTP_403_FORBIDDEN,
        )
    if payload.status is not None and not role_has_permission(
        actor_membership.role, Permission.MEMBERS_MANAGE
    ):
        raise AppError(
            "You do not have permission to manage membership status.",
            code="insufficient_permissions",
            status_code=status.HTTP_403_FORBIDDEN,
        )
    if payload.role is None and payload.status is None:
        if not (
            role_has_permission(actor_membership.role, Permission.ROLES_ASSIGN)
            or role_has_permission(actor_membership.role, Permission.MEMBERS_MANAGE)
        ):
            raise AppError(
                "You do not have permission to perform this action.",
                code="insufficient_permissions",
                status_code=status.HTTP_403_FORBIDDEN,
            )
        raise AppError(
            "At least one of 'role' or 'status' must be provided.",
            code="empty_update",
            status_code=status.HTTP_400_BAD_REQUEST,
        )

    try:
        org = _lock_organization(db, organization_id)
        if org is None:
            raise AppError(
                "Membership not found in this organization.",
                code="membership_not_found",
                status_code=status.HTTP_404_NOT_FOUND,
            )

        stmt = (
            select(OrganizationMembership, User)
            .join(User, User.id == OrganizationMembership.user_id)
            .where(
                OrganizationMembership.id == membership_id,
                OrganizationMembership.organization_id == organization_id,
            )
            .with_for_update(of=OrganizationMembership)
        )
        row = db.execute(stmt).first()
        if row is None:
            raise AppError(
                "Membership not found in this organization.",
                code="membership_not_found",
                status_code=status.HTTP_404_NOT_FOUND,
            )
        target_membership, target_user = row

        new_role = payload.role if payload.role is not None else target_membership.role
        new_status = payload.status if payload.status is not None else target_membership.status

        losing_active_admin = (
            target_membership.role == "admin"
            and target_membership.status == "active"
            and target_user.status == "active"
            and (new_role != "admin" or new_status != "active")
        )
        if losing_active_admin and _count_active_admins(db, organization_id) <= 1:
            raise AppError(
                "Cannot demote or suspend the last active admin of the organization.",
                code="last_admin_required",
                status_code=status.HTTP_409_CONFLICT,
            )

        # Prevent bypassing user consent by activating or altering role of an unaccepted invite.
        if target_membership.status == "invited" and (
            new_status != "invited" or new_role != target_membership.role
        ):
            raise AppError(
                "Invited members must accept their invitation before joining or changing roles.",
                code="invitation_pending",
                status_code=status.HTTP_409_CONFLICT,
            )

        allowed_targets = ALLOWED_STATUS_TRANSITIONS.get(target_membership.status, frozenset())
        if new_status != target_membership.status and new_status not in allowed_targets:
            raise AppError(
                "Invalid membership status transition.",
                code="invalid_status_transition",
                status_code=status.HTTP_400_BAD_REQUEST,
            )

        target_membership.role = new_role
        target_membership.status = new_status
        if new_status != "active" and target_user.active_organization_id == organization_id:
            target_user.active_organization_id = None

        db.commit()
        db.refresh(target_membership)
    except (OperationalError, IntegrityError, DBAPIError) as exc:
        db.rollback()
        logger.warning("Database conflict while updating organization member")
        raise AppError(
            "Membership could not be updated due to a concurrent request. Please retry.",
            code="membership_conflict",
            status_code=status.HTTP_409_CONFLICT,
        ) from exc

    return OrganizationMemberResponse(
        membership_id=target_membership.id,
        user_id=target_user.id,
        email=target_user.email,
        name=target_user.name,
        role=target_membership.role,  # type: ignore[arg-type]
        status=target_membership.status,
        created_at=_ensure_utc(target_membership.created_at),
    )


def remove_organization_member(
    db: Session,
    *,
    organization_id: uuid.UUID,
    membership_id: uuid.UUID,
) -> None:
    """Remove a member while protecting the last active usable admin under org lock."""
    now = _utcnow()
    try:
        org = _lock_organization(db, organization_id)
        if org is None:
            raise AppError(
                "Membership not found in this organization.",
                code="membership_not_found",
                status_code=status.HTTP_404_NOT_FOUND,
            )

        stmt = (
            select(OrganizationMembership, User)
            .join(User, User.id == OrganizationMembership.user_id)
            .where(
                OrganizationMembership.id == membership_id,
                OrganizationMembership.organization_id == organization_id,
            )
            .with_for_update(of=OrganizationMembership)
        )
        row = db.execute(stmt).first()
        if row is None:
            raise AppError(
                "Membership not found in this organization.",
                code="membership_not_found",
                status_code=status.HTTP_404_NOT_FOUND,
            )
        target_membership, target_user = row

        if (
            target_membership.role == "admin"
            and target_membership.status == "active"
            and target_user.status == "active"
            and _count_active_admins(db, organization_id) <= 1
        ):
            raise AppError(
                "Cannot remove the last active admin of the organization.",
                code="last_admin_required",
                status_code=status.HTTP_409_CONFLICT,
            )

        if target_membership.status == "invited":
            db.execute(
                update(OrganizationInvitation)
                .where(
                    OrganizationInvitation.organization_id == organization_id,
                    OrganizationInvitation.membership_id == target_membership.id,
                    OrganizationInvitation.status == "pending",
                )
                .values(status="revoked", revoked_at=now)
            )

        if target_user.active_organization_id == organization_id:
            target_user.active_organization_id = None

        db.delete(target_membership)
        db.commit()
    except (OperationalError, IntegrityError, DBAPIError) as exc:
        db.rollback()
        logger.warning("Database conflict while removing organization member")
        raise AppError(
            "Membership could not be removed due to a concurrent request. Please retry.",
            code="membership_conflict",
            status_code=status.HTTP_409_CONFLICT,
        ) from exc
