"""Organization-scoped endpoints with server-side RBAC and consent-based invitations."""

import uuid

from fastapi import APIRouter, Depends, status
from sqlalchemy.orm import Session

from app.api.deps import (
    check_user_rate_limit,
    get_app_settings,
    get_current_user,
    require_org_membership,
    require_org_permission,
)
from app.core.config import Settings
from app.core.permissions import Permission, role_has_permission
from app.db.session import get_db
from app.models.entities import OrganizationMembership, User
from app.schemas.organization import (
    InvitationAcceptRequest,
    InvitationAcceptResponse,
    InvitationCreateRequest,
    InvitationCreateResponse,
    InvitationSummaryResponse,
    MemberCreateRequest,
    MemberUpdateRequest,
    MessageResponse,
    OrganizationCreateRequest,
    OrganizationMemberResponse,
    OrganizationResponse,
    OrganizationSwitchRequest,
    OrganizationSwitchResponse,
    OrganizationUpdateRequest,
    PendingUserInvitationResponse,
)
from app.services.organizations import (
    accept_organization_invitation,
    create_organization,
    create_organization_invitation,
    get_organization_for_member,
    list_organization_invitations,
    list_organization_members,
    list_user_organizations,
    list_user_pending_invitations,
    remove_organization_member,
    revoke_organization_invitation,
    switch_active_organization,
    update_organization,
    update_organization_member,
)

router = APIRouter(prefix="/organizations", tags=["organizations"])


@router.post(
    "",
    response_model=OrganizationResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a new organization (creator becomes admin)",
    dependencies=[Depends(check_user_rate_limit("org_create"))],
)
def create_org(
    payload: OrganizationCreateRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> OrganizationResponse:
    return create_organization(db, creator=current_user, payload=payload)


@router.get(
    "",
    response_model=list[OrganizationResponse],
    summary="List organizations the current user belongs to",
)
def list_orgs(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[OrganizationResponse]:
    return list_user_organizations(db, user_id=current_user.id)


@router.post(
    "/switch",
    response_model=OrganizationSwitchResponse,
    summary="Switch the current user's active organization",
    dependencies=[Depends(check_user_rate_limit("org_switch"))],
)
def switch_org(
    payload: OrganizationSwitchRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> OrganizationSwitchResponse:
    return switch_active_organization(
        db,
        user=current_user,
        organization_id=payload.organization_id,
    )


@router.get(
    "/invitations/mine",
    response_model=list[PendingUserInvitationResponse],
    summary="List pending invitations addressed to the current user",
)
def list_my_invitations(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[PendingUserInvitationResponse]:
    return list_user_pending_invitations(db, user=current_user)


@router.post(
    "/invitations/accept",
    response_model=InvitationAcceptResponse,
    summary="Accept a single-use organization invitation token",
    dependencies=[Depends(check_user_rate_limit("invite_accept"))],
)
def accept_invitation(
    payload: InvitationAcceptRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> InvitationAcceptResponse:
    return accept_organization_invitation(db, user=current_user, raw_token=payload.token)


@router.get(
    "/{organization_id}",
    response_model=OrganizationResponse,
    summary="Get organization details (member required)",
)
def get_org(
    organization_id: uuid.UUID,
    membership: OrganizationMembership = Depends(require_org_permission(Permission.ORG_READ)),
    db: Session = Depends(get_db),
) -> OrganizationResponse:
    return get_organization_for_member(
        db,
        organization_id=organization_id,
        membership=membership,
    )


@router.patch(
    "/{organization_id}",
    response_model=OrganizationResponse,
    summary="Update organization metadata (admin required)",
    dependencies=[Depends(check_user_rate_limit("org_update"))],
)
def update_org(
    organization_id: uuid.UUID,
    payload: OrganizationUpdateRequest,
    membership: OrganizationMembership = Depends(require_org_permission(Permission.ORG_UPDATE)),
    db: Session = Depends(get_db),
) -> OrganizationResponse:
    return update_organization(
        db,
        organization_id=organization_id,
        membership=membership,
        payload=payload,
    )


@router.get(
    "/{organization_id}/members",
    response_model=list[OrganizationMemberResponse],
    summary="List organization members (suspended visible to admins only)",
)
def list_members(
    organization_id: uuid.UUID,
    membership: OrganizationMembership = Depends(require_org_permission(Permission.MEMBERS_READ)),
    db: Session = Depends(get_db),
) -> list[OrganizationMemberResponse]:
    include_suspended = role_has_permission(membership.role, Permission.MEMBERS_MANAGE)
    return list_organization_members(
        db,
        organization_id=organization_id,
        include_suspended=include_suspended,
    )


@router.post(
    "/{organization_id}/members",
    response_model=InvitationCreateResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Invite a user by email to join an organization (admin required)",
    dependencies=[Depends(check_user_rate_limit("invite_create"))],
)
def add_member(
    organization_id: uuid.UUID,
    payload: MemberCreateRequest,
    current_user: User = Depends(get_current_user),
    _membership: OrganizationMembership = Depends(
        require_org_permission(Permission.MEMBERS_MANAGE)
    ),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_app_settings),
) -> InvitationCreateResponse:
    # Delegate to the consent-based invitation flow so no user is forced active or enumerated.
    return create_organization_invitation(
        db,
        organization_id=organization_id,
        inviter=current_user,
        payload=payload,
        settings=settings,
    )


@router.post(
    "/{organization_id}/invitations",
    response_model=InvitationCreateResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a single-use organization invitation (admin required)",
    dependencies=[Depends(check_user_rate_limit("invite_create"))],
)
def create_invitation(
    organization_id: uuid.UUID,
    payload: InvitationCreateRequest,
    current_user: User = Depends(get_current_user),
    _membership: OrganizationMembership = Depends(
        require_org_permission(Permission.MEMBERS_MANAGE)
    ),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_app_settings),
) -> InvitationCreateResponse:
    return create_organization_invitation(
        db,
        organization_id=organization_id,
        inviter=current_user,
        payload=payload,
        settings=settings,
    )


@router.get(
    "/{organization_id}/invitations",
    response_model=list[InvitationSummaryResponse],
    summary="List organization invitations (admin required)",
)
def list_invitations(
    organization_id: uuid.UUID,
    _membership: OrganizationMembership = Depends(
        require_org_permission(Permission.MEMBERS_MANAGE)
    ),
    db: Session = Depends(get_db),
) -> list[InvitationSummaryResponse]:
    return list_organization_invitations(db, organization_id=organization_id)


@router.delete(
    "/{organization_id}/invitations/{invitation_id}",
    response_model=MessageResponse,
    summary="Revoke a pending organization invitation (admin required)",
    dependencies=[Depends(check_user_rate_limit("invite_revoke"))],
)
def revoke_invitation(
    organization_id: uuid.UUID,
    invitation_id: uuid.UUID,
    _membership: OrganizationMembership = Depends(
        require_org_permission(Permission.MEMBERS_MANAGE)
    ),
    db: Session = Depends(get_db),
) -> MessageResponse:
    revoke_organization_invitation(
        db,
        organization_id=organization_id,
        invitation_id=invitation_id,
    )
    return MessageResponse(message="Invitation revoked.")


@router.post(
    "/{organization_id}/invitations/accept",
    response_model=InvitationAcceptResponse,
    summary="Accept a single-use invitation scoped to a specific organization",
    dependencies=[Depends(check_user_rate_limit("invite_accept"))],
)
def accept_org_invitation(
    organization_id: uuid.UUID,
    payload: InvitationAcceptRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> InvitationAcceptResponse:
    return accept_organization_invitation(
        db,
        user=current_user,
        raw_token=payload.token,
        expected_organization_id=organization_id,
    )


@router.patch(
    "/{organization_id}/members/{membership_id}",
    response_model=OrganizationMemberResponse,
    summary="Update member role (roles:assign) or status (members:manage)",
    dependencies=[Depends(check_user_rate_limit("member_manage"))],
)
def update_member(
    organization_id: uuid.UUID,
    membership_id: uuid.UUID,
    payload: MemberUpdateRequest,
    actor_membership: OrganizationMembership = Depends(require_org_membership),
    db: Session = Depends(get_db),
) -> OrganizationMemberResponse:
    return update_organization_member(
        db,
        organization_id=organization_id,
        membership_id=membership_id,
        payload=payload,
        actor_membership=actor_membership,
    )


@router.delete(
    "/{organization_id}/members/{membership_id}",
    response_model=MessageResponse,
    summary="Remove a member from an organization (admin required)",
    dependencies=[Depends(check_user_rate_limit("member_manage"))],
)
def remove_member(
    organization_id: uuid.UUID,
    membership_id: uuid.UUID,
    _membership: OrganizationMembership = Depends(
        require_org_permission(Permission.MEMBERS_REMOVE)
    ),
    db: Session = Depends(get_db),
) -> MessageResponse:
    remove_organization_member(
        db,
        organization_id=organization_id,
        membership_id=membership_id,
    )
    return MessageResponse(message="Member removed from organization.")
