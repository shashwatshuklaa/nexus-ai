"""Tests for multi-tenancy, consent-based invitations, RBAC, and DB constraints."""

import uuid
from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from app.core.config import Settings
from app.core.security import hash_invitation_token
from app.db.base import Base
from app.main import create_app
from app.models.entities import (
    Organization,
    OrganizationInvitation,
    OrganizationMembership,
    User,
)


def _register_user(
    client: TestClient,
    email: str,
    name: str,
    organization_name: str | None = None,
) -> dict:
    payload: dict[str, str] = {
        "email": email,
        "password": "StrongPassword!123",
        "name": name,
    }
    if organization_name:
        payload["organization_name"] = organization_name
    resp = client.post("/api/v1/auth/register", json=payload)
    assert resp.status_code == 201, resp.text
    return resp.json()


def _auth_header(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def _invite_and_accept(
    client: TestClient,
    *,
    org_id: str,
    admin_headers: dict[str, str],
    email: str,
    role: str,
    invitee_headers: dict[str, str],
) -> dict:
    invite = client.post(
        f"/api/v1/organizations/{org_id}/invitations",
        json={"email": email, "role": role},
        headers=admin_headers,
    )
    assert invite.status_code == 201, invite.text
    raw_token = invite.json()["invitation_token"]
    assert raw_token

    # Before acceptance, invitee MUST have zero access to the organization.
    assert client.get(f"/api/v1/organizations/{org_id}", headers=invitee_headers).status_code == 403

    accept = client.post(
        f"/api/v1/organizations/{org_id}/invitations/accept",
        json={"token": raw_token},
        headers=invitee_headers,
    )
    assert accept.status_code == 200, accept.text
    return accept.json()


def test_organization_creation_listing_and_switching(client: TestClient) -> None:
    alice = _register_user(client, "alice@nexus.example.com", "Alice", "Alpha Corp")
    token = alice["access_token"]
    alpha_id = alice["organizations"][0]["organization_id"]

    beta_resp = client.post(
        "/api/v1/organizations",
        json={"name": "Beta Corp", "slug": "beta-corp"},
        headers=_auth_header(token),
    )
    assert beta_resp.status_code == 201
    beta_id = beta_resp.json()["id"]
    assert beta_resp.json()["role"] == "admin"

    listed = client.get("/api/v1/organizations", headers=_auth_header(token))
    assert listed.status_code == 200
    assert {org["id"] for org in listed.json()} == {alpha_id, beta_id}

    switch = client.post(
        "/api/v1/organizations/switch",
        json={"organization_id": alpha_id},
        headers=_auth_header(token),
    )
    assert switch.status_code == 200
    assert switch.json()["active_organization_id"] == alpha_id

    me = client.get("/api/v1/auth/me", headers=_auth_header(token))
    assert me.json()["user"]["active_organization_id"] == alpha_id


def test_cross_tenant_isolation_blocks_unauthorized_access(client: TestClient) -> None:
    alice = _register_user(client, "alice@tenant-a.example.com", "Alice A", "Tenant A")
    bob = _register_user(client, "bob@tenant-b.example.com", "Bob B", "Tenant B")

    org_a_id = alice["organizations"][0]["organization_id"]
    org_a_membership_id = alice["organizations"][0]["membership_id"]
    bob_headers = _auth_header(bob["access_token"])

    # Bob's org list must NOT include Tenant A.
    bob_orgs = client.get("/api/v1/organizations", headers=bob_headers)
    assert bob_orgs.status_code == 200
    assert all(org["id"] != org_a_id for org in bob_orgs.json())

    # Cross-tenant reads, switches, updates, member invites, and deletions MUST fail with 403.
    assert client.get(f"/api/v1/organizations/{org_a_id}", headers=bob_headers).status_code == 403
    assert (
        client.get(f"/api/v1/organizations/{org_a_id}/members", headers=bob_headers).status_code
        == 403
    )
    assert (
        client.get(f"/api/v1/organizations/{org_a_id}/invitations", headers=bob_headers).status_code
        == 403
    )
    assert (
        client.post(
            "/api/v1/organizations/switch",
            json={"organization_id": org_a_id},
            headers=bob_headers,
        ).status_code
        == 403
    )
    assert (
        client.patch(
            f"/api/v1/organizations/{org_a_id}",
            json={"name": "Hijacked Name"},
            headers=bob_headers,
        ).status_code
        == 403
    )
    assert (
        client.post(
            f"/api/v1/organizations/{org_a_id}/members",
            json={"email": "bob@tenant-b.example.com", "role": "admin"},
            headers=bob_headers,
        ).status_code
        == 403
    )
    assert (
        client.post(
            f"/api/v1/organizations/{org_a_id}/invitations",
            json={"email": "bob@tenant-b.example.com", "role": "admin"},
            headers=bob_headers,
        ).status_code
        == 403
    )
    assert (
        client.delete(
            f"/api/v1/organizations/{org_a_id}/members/{org_a_membership_id}",
            headers=bob_headers,
        ).status_code
        == 403
    )


def test_invitation_lifecycle_prevents_enumeration_replay_and_consent_bypass(
    client: TestClient,
) -> None:
    admin = _register_user(client, "admin@inv.example.com", "Admin", "Invite Org")
    other = _register_user(client, "other@inv.example.com", "Other Org Admin", "Other Org")
    invitee = _register_user(client, "target@inv.example.com", "Target User")
    admin_headers = _auth_header(admin["access_token"])
    other_headers = _auth_header(other["access_token"])
    invitee_headers = _auth_header(invitee["access_token"])
    org_id = admin["organizations"][0]["organization_id"]
    other_org_id = other["organizations"][0]["organization_id"]

    # Inviting existing vs unknown email MUST return the same response shape (no enumeration).
    inv_existing = client.post(
        f"/api/v1/organizations/{org_id}/invitations",
        json={"email": "TARGET@inv.example.com", "role": "member"},
        headers=admin_headers,
    )
    inv_missing = client.post(
        f"/api/v1/organizations/{org_id}/members",  # legacy route delegates to invite flow
        json={"email": "nonexistent@inv.example.com", "role": "viewer"},
        headers=admin_headers,
    )
    assert inv_existing.status_code == 201
    assert inv_missing.status_code == 201
    assert set(inv_existing.json().keys()) == set(inv_missing.json().keys())
    for forbidden_key in ("user_id", "name", "membership_id", "account_exists"):
        assert forbidden_key not in inv_existing.json()
        assert forbidden_key not in inv_missing.json()

    raw_token = inv_existing.json()["invitation_token"]
    assert raw_token is not None

    # Token must be stored ONLY as SHA-256 hash; membership must remain `invited`.
    session_factory = client.app.state.session_factory
    with session_factory() as db:
        inv_row = db.scalar(
            select(OrganizationInvitation).where(
                OrganizationInvitation.email == "target@inv.example.com"
            )
        )
        assert inv_row is not None
        assert inv_row.token_hash != raw_token
        assert inv_row.token_hash == hash_invitation_token(raw_token)
        assert inv_row.status == "pending"
        assert inv_row.membership_id is not None
        invited_membership_id = str(inv_row.membership_id)
        membership = db.get(OrganizationMembership, inv_row.membership_id)
        assert membership is not None
        assert membership.status == "invited"

    # Member directory MUST hide pending `invited` memberships (zero enumeration).
    members_before = client.get(f"/api/v1/organizations/{org_id}/members", headers=admin_headers)
    assert members_before.status_code == 200
    assert all(m["email"] != "target@inv.example.com" for m in members_before.json())

    # Admin invitation list must NOT expose token_hash or raw token.
    inv_list = client.get(f"/api/v1/organizations/{org_id}/invitations", headers=admin_headers)
    assert inv_list.status_code == 200
    assert len(inv_list.json()) == 2
    for row in inv_list.json():
        assert "token_hash" not in row
        assert "invitation_token" not in row
        assert "user_id" not in row

    # Admin CANNOT bypass user consent via PATCH invited -> active or role change.
    bypass_activate = client.patch(
        f"/api/v1/organizations/{org_id}/members/{invited_membership_id}",
        json={"status": "active"},
        headers=admin_headers,
    )
    assert bypass_activate.status_code == 409
    assert bypass_activate.json()["error"]["code"] == "invitation_pending"

    bypass_role = client.patch(
        f"/api/v1/organizations/{org_id}/members/{invited_membership_id}",
        json={"role": "admin"},
        headers=admin_headers,
    )
    assert bypass_role.status_code == 409
    assert bypass_role.json()["error"]["code"] == "invitation_pending"

    # Invitee has ZERO org access before acceptance.
    assert client.get(f"/api/v1/organizations/{org_id}", headers=invitee_headers).status_code == 403
    assert (
        client.post(
            "/api/v1/organizations/switch",
            json={"organization_id": org_id},
            headers=invitee_headers,
        ).status_code
        == 403
    )

    # Invitee sees pending invite via /invitations/mine without exposing token.
    mine = client.get("/api/v1/organizations/invitations/mine", headers=invitee_headers)
    assert mine.status_code == 200
    assert len(mine.json()) == 1
    assert mine.json()[0]["organization_id"] == org_id
    assert "token" not in mine.json()[0]
    assert "token_hash" not in mine.json()[0]

    # Wrong authenticated user cannot accept.
    wrong_user = client.post(
        "/api/v1/organizations/invitations/accept",
        json={"token": raw_token},
        headers=other_headers,
    )
    assert wrong_user.status_code == 403
    assert wrong_user.json()["error"]["code"] == "invitation_email_mismatch"

    # Cross-organization acceptance endpoint rejects token belonging to a different org.
    cross_org = client.post(
        f"/api/v1/organizations/{other_org_id}/invitations/accept",
        json={"token": raw_token},
        headers=invitee_headers,
    )
    assert cross_org.status_code == 400
    assert cross_org.json()["error"]["code"] == "invalid_invitation"

    # Valid acceptance succeeds and grants org access.
    accepted = client.post(
        f"/api/v1/organizations/{org_id}/invitations/accept",
        json={"token": raw_token},
        headers=invitee_headers,
    )
    assert accepted.status_code == 200
    assert accepted.json()["organization"]["role"] == "member"
    assert client.get(f"/api/v1/organizations/{org_id}", headers=invitee_headers).status_code == 200

    # Replaying accepted token MUST fail.
    replay = client.post(
        "/api/v1/organizations/invitations/accept",
        json={"token": raw_token},
        headers=invitee_headers,
    )
    assert replay.status_code == 400
    assert replay.json()["error"]["code"] == "invalid_invitation"

    # Invitee who registers AFTER invitation creation can accept cleanly.
    missing_token = inv_missing.json()["invitation_token"]
    late_user = _register_user(client, "nonexistent@inv.example.com", "Late User")
    late_accept = client.post(
        "/api/v1/organizations/invitations/accept",
        json={"token": missing_token},
        headers=_auth_header(late_user["access_token"]),
    )
    assert late_accept.status_code == 200
    assert late_accept.json()["organization"]["role"] == "viewer"


def test_invitation_expiration_and_revocation(client: TestClient) -> None:
    admin = _register_user(client, "admin@expinv.example.com", "Admin", "Exp Org")
    user = _register_user(client, "u@expinv.example.com", "User")
    admin_headers = _auth_header(admin["access_token"])
    user_headers = _auth_header(user["access_token"])
    org_id = admin["organizations"][0]["organization_id"]

    # Revocation removes pending invite and linked invited membership.
    inv = client.post(
        f"/api/v1/organizations/{org_id}/invitations",
        json={"email": "u@expinv.example.com", "role": "member"},
        headers=admin_headers,
    )
    assert inv.status_code == 201
    inv_id = inv.json()["id"]
    raw_token = inv.json()["invitation_token"]

    revoked = client.delete(
        f"/api/v1/organizations/{org_id}/invitations/{inv_id}",
        headers=admin_headers,
    )
    assert revoked.status_code == 200

    after_revoke = client.post(
        "/api/v1/organizations/invitations/accept",
        json={"token": raw_token},
        headers=user_headers,
    )
    assert after_revoke.status_code == 400
    assert after_revoke.json()["error"]["code"] == "invalid_invitation"

    session_factory = client.app.state.session_factory
    with session_factory() as db:
        leftover = db.scalar(
            select(OrganizationMembership).where(
                OrganizationMembership.organization_id == uuid.UUID(org_id),
                OrganizationMembership.status == "invited",
            )
        )
        assert leftover is None

    # Re-invite then expire.
    inv2 = client.post(
        f"/api/v1/organizations/{org_id}/invitations",
        json={"email": "u@expinv.example.com", "role": "viewer"},
        headers=admin_headers,
    )
    assert inv2.status_code == 201
    exp_token = inv2.json()["invitation_token"]

    with session_factory() as db:
        row = db.scalar(
            select(OrganizationInvitation).where(
                OrganizationInvitation.token_hash == hash_invitation_token(exp_token)
            )
        )
        assert row is not None
        row.created_at = datetime.now(UTC) - timedelta(days=10)
        row.expires_at = datetime.now(UTC) - timedelta(days=1)
        db.commit()

    expired = client.post(
        "/api/v1/organizations/invitations/accept",
        json={"token": exp_token},
        headers=user_headers,
    )
    assert expired.status_code == 410
    assert expired.json()["error"]["code"] == "invitation_expired"


def test_invitation_token_hidden_in_production_and_rate_limited(test_settings: Settings) -> None:
    import secrets

    prod_settings = test_settings.model_copy(
        update={
            "environment": "production",
            "jwt_secret_key": secrets.token_urlsafe(48),
            "cookie_secure": True,
            "cors_origins": ["https://app.example.com"],
            "auth_rate_limit_enabled": True,
            "auth_rate_limit_max_requests": 2,
            "auth_rate_limit_window_seconds": 60,
        }
    )
    app = create_app(settings=prod_settings)
    Base.metadata.create_all(bind=app.state.db_engine)
    try:
        with TestClient(app) as client:
            admin = _register_user(client, "admin@prod.example.com", "Prod Admin", "Prod Org")
            admin_headers = _auth_header(admin["access_token"])
            org_id = admin["organizations"][0]["organization_id"]

            r1 = client.post(
                f"/api/v1/organizations/{org_id}/invitations",
                json={"email": "a@prod.example.com", "role": "member"},
                headers=admin_headers,
            )
            assert r1.status_code == 201
            assert r1.json()["invitation_token"] is None

            r2 = client.post(
                f"/api/v1/organizations/{org_id}/invitations",
                json={"email": "b@prod.example.com", "role": "member"},
                headers=admin_headers,
            )
            assert r2.status_code == 201

            r3 = client.post(
                f"/api/v1/organizations/{org_id}/invitations",
                json={"email": "c@prod.example.com", "role": "member"},
                headers=admin_headers,
            )
            assert r3.status_code == 429
            assert r3.json()["error"]["code"] == "rate_limit_exceeded"
    finally:
        Base.metadata.drop_all(bind=app.state.db_engine)


def test_rbac_prevents_role_escalation_and_protects_last_admin(client: TestClient) -> None:
    admin = _register_user(client, "admin@rbac.example.com", "Admin", "RBAC Org")
    member = _register_user(client, "member@rbac.example.com", "Member")
    viewer = _register_user(client, "viewer@rbac.example.com", "Viewer")
    member_headers = _auth_header(member["access_token"])
    viewer_headers = _auth_header(viewer["access_token"])
    admin_headers = _auth_header(admin["access_token"])
    org_id = admin["organizations"][0]["organization_id"]
    admin_membership_id = admin["organizations"][0]["membership_id"]

    # Admin invites member and viewer; both explicitly accept.
    accepted_member = _invite_and_accept(
        client,
        org_id=org_id,
        admin_headers=admin_headers,
        email="member@rbac.example.com",
        role="member",
        invitee_headers=member_headers,
    )
    member_membership_id = accepted_member["membership_id"]

    _invite_and_accept(
        client,
        org_id=org_id,
        admin_headers=admin_headers,
        email="viewer@rbac.example.com",
        role="viewer",
        invitee_headers=viewer_headers,
    )

    # Viewer and Member can read org & member list.
    assert client.get(f"/api/v1/organizations/{org_id}", headers=viewer_headers).status_code == 200
    assert (
        client.get(f"/api/v1/organizations/{org_id}/members", headers=viewer_headers).status_code
        == 200
    )

    # Member & Viewer CANNOT escalate roles, invite users, rename org, or remove members.
    for non_admin_headers in (member_headers, viewer_headers):
        assert (
            client.patch(
                f"/api/v1/organizations/{org_id}/members/{member_membership_id}",
                json={"role": "admin"},
                headers=non_admin_headers,
            ).status_code
            == 403
        )
        assert (
            client.post(
                f"/api/v1/organizations/{org_id}/invitations",
                json={"email": "x@rbac.example.com", "role": "admin"},
                headers=non_admin_headers,
            ).status_code
            == 403
        )
        assert (
            client.patch(
                f"/api/v1/organizations/{org_id}",
                json={"name": "Unauthorized Rename"},
                headers=non_admin_headers,
            ).status_code
            == 403
        )
        assert (
            client.delete(
                f"/api/v1/organizations/{org_id}/members/{admin_membership_id}",
                headers=non_admin_headers,
            ).status_code
            == 403
        )

    # Last active admin cannot demote, suspend, set invited, or remove themselves.
    for patch_body in ({"role": "member"}, {"status": "suspended"}, {"status": "invited"}):
        blocked = client.patch(
            f"/api/v1/organizations/{org_id}/members/{admin_membership_id}",
            json=patch_body,
            headers=admin_headers,
        )
        assert blocked.status_code == 409
        assert blocked.json()["error"]["code"] == "last_admin_required"

    remove_last = client.delete(
        f"/api/v1/organizations/{org_id}/members/{admin_membership_id}",
        headers=admin_headers,
    )
    assert remove_last.status_code == 409
    assert remove_last.json()["error"]["code"] == "last_admin_required"

    # Admin can promote member to admin, then update org name cleanly.
    promote = client.patch(
        f"/api/v1/organizations/{org_id}/members/{member_membership_id}",
        json={"role": "admin"},
        headers=admin_headers,
    )
    assert promote.status_code == 200
    assert promote.json()["role"] == "admin"

    rename = client.patch(
        f"/api/v1/organizations/{org_id}",
        json={"name": "RBAC Org Renamed"},
        headers=member_headers,
    )
    assert rename.status_code == 200
    assert rename.json()["name"] == "RBAC Org Renamed"


def test_disabled_admin_does_not_count_toward_last_admin_protection(client: TestClient) -> None:
    admin_a = _register_user(client, "admin-a@dis.example.com", "Admin A", "Disabled Admin Org")
    admin_b = _register_user(client, "admin-b@dis.example.com", "Admin B")
    headers_a = _auth_header(admin_a["access_token"])
    org_id = admin_a["organizations"][0]["organization_id"]
    membership_a_id = admin_a["organizations"][0]["membership_id"]

    accepted_b = _invite_and_accept(
        client,
        org_id=org_id,
        admin_headers=headers_a,
        email="admin-b@dis.example.com",
        role="admin",
        invitee_headers=_auth_header(admin_b["access_token"]),
    )
    membership_b_id = accepted_b["membership_id"]

    # Disable Admin B's user account while leaving B's membership status="active".
    session_factory = client.app.state.session_factory
    with session_factory() as db:
        user_b = db.scalar(select(User).where(User.email == "admin-b@dis.example.com"))
        assert user_b is not None
        user_b.status = "disabled"
        db.commit()

    # Admin A MUST NOT be allowed to demote, suspend, set invited, or remove themselves.
    for body in ({"role": "member"}, {"status": "suspended"}, {"status": "invited"}):
        blocked = client.patch(
            f"/api/v1/organizations/{org_id}/members/{membership_a_id}",
            json=body,
            headers=headers_a,
        )
        assert blocked.status_code == 409
        assert blocked.json()["error"]["code"] == "last_admin_required"

    blocked_rm = client.delete(
        f"/api/v1/organizations/{org_id}/members/{membership_a_id}",
        headers=headers_a,
    )
    assert blocked_rm.status_code == 409
    assert blocked_rm.json()["error"]["code"] == "last_admin_required"

    # Admin A CAN remove the disabled Admin B cleanly.
    ok_rm_b = client.delete(
        f"/api/v1/organizations/{org_id}/members/{membership_b_id}",
        headers=headers_a,
    )
    assert ok_rm_b.status_code == 200


def test_database_constraints_enforce_uniqueness_and_valid_roles(client: TestClient) -> None:
    session_factory = client.app.state.session_factory
    with session_factory() as db:
        user = User(email="c@example.com", password_hash="$argon2id$hash", name="Constraint User")
        org = Organization(name="Constraint Org", slug="constraint-org")
        db.add_all([user, org])
        db.flush()

        m1 = OrganizationMembership(
            user_id=user.id,
            organization_id=org.id,
            role="viewer",
            status="active",
        )
        db.add(m1)
        db.commit()

        # Duplicate (user_id, organization_id) must fail.
        db.add(
            OrganizationMembership(
                user_id=user.id,
                organization_id=org.id,
                role="admin",
                status="active",
            )
        )
        with pytest.raises(IntegrityError):
            db.commit()
        db.rollback()

        # Invalid role check constraint must fail.
        org2 = Organization(name="Org 2", slug="org-2")
        db.add(org2)
        db.flush()
        db.add(
            OrganizationMembership(
                user_id=user.id,
                organization_id=org2.id,
                role="superadmin",
                status="active",
            )
        )
        with pytest.raises(IntegrityError):
            db.commit()
        db.rollback()
