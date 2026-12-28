"""Organization and membership management schemas."""

import re
import uuid
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, EmailStr, Field, field_validator

_SLUG_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")


class OrganizationCreateRequest(BaseModel):
    """Request payload for creating an organization."""

    name: str = Field(min_length=2, max_length=200)
    slug: str | None = Field(default=None, min_length=2, max_length=100)

    @field_validator("name")
    @classmethod
    def clean_name(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 2:
            raise ValueError("Organization name must be at least 2 characters.")
        return cleaned

    @field_validator("slug")
    @classmethod
    def validate_slug(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip().lower()
        if not cleaned:
            return None
        if not _SLUG_RE.match(cleaned):
            raise ValueError(
                "Slug must contain lowercase letters, numbers, and single hyphens only."
            )
        return cleaned


class OrganizationUpdateRequest(BaseModel):
    """Request payload for updating an organization's metadata."""

    name: str = Field(min_length=2, max_length=200)

    @field_validator("name")
    @classmethod
    def clean_name(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 2:
            raise ValueError("Organization name must be at least 2 characters.")
        return cleaned


class OrganizationSwitchRequest(BaseModel):
    """Request payload for switching the authenticated user's active organization."""

    organization_id: uuid.UUID


class OrganizationResponse(BaseModel):
    """Organization details scoped to an authorized member."""

    id: uuid.UUID
    name: str
    slug: str
    role: Literal["admin", "member", "viewer"]
    permissions: list[str]
    created_at: datetime
    updated_at: datetime


class OrganizationSwitchResponse(BaseModel):
    """Confirmation of an active organization change."""

    active_organization_id: uuid.UUID
    organization: OrganizationResponse


class MemberCreateRequest(BaseModel):
    """Request payload for adding an existing user to an organization."""

    email: EmailStr
    role: Literal["admin", "member", "viewer"] = "member"

    @field_validator("email")
    @classmethod
    def normalize_email(cls, value: EmailStr) -> str:
        return str(value).strip().lower()


class MemberUpdateRequest(BaseModel):
    """Request payload for updating a membership role or status."""

    role: Literal["admin", "member", "viewer"] | None = None
    status: Literal["active", "invited", "suspended"] | None = None


class OrganizationMemberResponse(BaseModel):
    """Membership entry inside an organization's member directory."""

    membership_id: uuid.UUID
    user_id: uuid.UUID
    email: str
    name: str
    role: Literal["admin", "member", "viewer"]
    status: str
    created_at: datetime


class InvitationCreateRequest(BaseModel):
    """Request payload for inviting a user by email to an organization."""

    email: EmailStr
    role: Literal["admin", "member", "viewer"] = "member"

    @field_validator("email")
    @classmethod
    def normalize_email(cls, value: EmailStr) -> str:
        return str(value).strip().lower()


class InvitationCreateResponse(BaseModel):
    """Response returned after creating an invitation (never reveals account existence)."""

    id: uuid.UUID
    organization_id: uuid.UUID
    email: str
    role: Literal["admin", "member", "viewer"]
    status: Literal["pending", "accepted", "revoked", "expired"]
    expires_at: datetime
    created_at: datetime
    # Populated ONLY in development/test environments; always null in staging/production.
    invitation_token: str | None = None


class InvitationSummaryResponse(BaseModel):
    """Admin-facing summary of an organization invitation (never includes token/hash)."""

    id: uuid.UUID
    organization_id: uuid.UUID
    email: str
    role: Literal["admin", "member", "viewer"]
    status: Literal["pending", "accepted", "revoked", "expired"]
    expires_at: datetime
    accepted_at: datetime | None = None
    revoked_at: datetime | None = None
    created_at: datetime


class PendingUserInvitationResponse(BaseModel):
    """Pending invitation visible to the authenticated intended recipient (no token)."""

    id: uuid.UUID
    organization_id: uuid.UUID
    organization_name: str
    organization_slug: str
    role: Literal["admin", "member", "viewer"]
    expires_at: datetime
    created_at: datetime


class InvitationAcceptRequest(BaseModel):
    """Request payload for explicitly accepting an organization invitation."""

    token: str = Field(min_length=16, max_length=256)

    @field_validator("token")
    @classmethod
    def strip_token(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Invitation token cannot be blank.")
        return cleaned


class InvitationAcceptResponse(BaseModel):
    """Confirmation returned after the intended user accepts an invitation."""

    invitation_id: uuid.UUID
    membership_id: uuid.UUID
    organization: OrganizationResponse


class MessageResponse(BaseModel):
    """Simple confirmation envelope."""

    message: str
