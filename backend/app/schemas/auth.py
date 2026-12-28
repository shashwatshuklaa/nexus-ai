"""Authentication and user profile schemas."""

import uuid
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, EmailStr, Field, field_validator


class RegisterRequest(BaseModel):
    """Request payload for creating a new user account."""

    email: EmailStr
    password: str = Field(min_length=8, max_length=128)
    name: str = Field(min_length=1, max_length=200)
    organization_name: str | None = Field(default=None, min_length=2, max_length=200)

    @field_validator("email")
    @classmethod
    def normalize_email(cls, value: EmailStr) -> str:
        return str(value).strip().lower()

    @field_validator("password")
    @classmethod
    def reject_whitespace_only_password(cls, value: str) -> str:
        # Never silently trim passwords; reject whitespace-only inputs.
        if not value.strip():
            raise ValueError("Password cannot be blank or whitespace only.")
        return value

    @field_validator("name")
    @classmethod
    def strip_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Name cannot be blank.")
        return cleaned

    @field_validator("organization_name")
    @classmethod
    def strip_org_name(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None


class LoginRequest(BaseModel):
    """Request payload for email/password login."""

    email: EmailStr
    password: str = Field(min_length=1, max_length=128)

    @field_validator("email")
    @classmethod
    def normalize_email(cls, value: EmailStr) -> str:
        return str(value).strip().lower()

    @field_validator("password")
    @classmethod
    def reject_whitespace_only_password(cls, value: str) -> str:
        # Never silently trim passwords; reject whitespace-only inputs.
        if not value.strip():
            raise ValueError("Password cannot be blank or whitespace only.")
        return value


class UserSummary(BaseModel):
    """Public user profile returned by auth endpoints (never includes password hash)."""

    id: uuid.UUID
    email: str
    name: str
    status: str
    active_organization_id: uuid.UUID | None = None
    created_at: datetime
    updated_at: datetime


class OrganizationMembershipSummary(BaseModel):
    """Organization summary enriched with the authenticated user's role & permissions."""

    membership_id: uuid.UUID
    organization_id: uuid.UUID
    name: str
    slug: str
    role: Literal["admin", "member", "viewer"]
    status: str
    permissions: list[str]
    created_at: datetime


class AuthSessionResponse(BaseModel):
    """Response returned on register, login, and refresh (refresh token travels via cookie)."""

    access_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_in: int
    user: UserSummary
    organizations: list[OrganizationMembershipSummary] = Field(default_factory=list)


class CurrentUserResponse(BaseModel):
    """Response returned by GET /api/v1/auth/me."""

    user: UserSummary
    organizations: list[OrganizationMembershipSummary] = Field(default_factory=list)


class LogoutResponse(BaseModel):
    """Response returned by POST /api/v1/auth/logout."""

    logged_out: bool = True
