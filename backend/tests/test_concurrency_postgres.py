"""Real PostgreSQL concurrency tests using separate DB connections and transactions.

These tests run only when NEXUS_TEST_DATABASE_URL points to a PostgreSQL instance.
"""

import os
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor

import pytest
from sqlalchemy import func, select

from app.core.config import Settings
from app.core.errors import AppError
from app.core.security import hash_password, hash_refresh_token
from app.db.base import Base
from app.db.session import create_db_engine, create_session_factory
from app.models.entities import (
    Organization,
    OrganizationMembership,
    RefreshToken,
    User,
)
from app.schemas.auth import RegisterRequest
from app.schemas.organization import (
    InvitationCreateRequest,
    MemberUpdateRequest,
    OrganizationCreateRequest,
)
from app.services.auth import logout_user, register_user, rotate_refresh_token
from app.services.organizations import (
    accept_organization_invitation,
    create_organization,
    create_organization_invitation,
    remove_organization_member,
    update_organization_member,
)

PG_URL = os.environ.get("NEXUS_TEST_DATABASE_URL", "")
IS_POSTGRES = PG_URL.startswith("postgresql")

pytestmark = pytest.mark.skipif(
    not IS_POSTGRES,
    reason="Real concurrency tests require NEXUS_TEST_DATABASE_URL set to PostgreSQL.",
)


@pytest.fixture()
def pg_env():
    settings = Settings(
        environment="test",
        database_url=PG_URL,
        jwt_secret_key="pg-concurrency-test-secret-not-for-production-0123456789",
        cookie_secure=False,
        db_pool_size=10,
        db_max_overflow=10,
    )
    engine = create_db_engine(settings)
    assert engine is not None
    assert engine.dialect.name == "postgresql"
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    session_factory = create_session_factory(engine)
    assert session_factory is not None
    try:
        yield settings, session_factory
    finally:
        Base.metadata.drop_all(bind=engine)
        engine.dispose()


def _seed_two_active_admins(session_factory) -> tuple[uuid.UUID, uuid.UUID, uuid.UUID]:
    with session_factory() as db:
        org = Organization(name="Race Org", slug=f"race-org-{uuid.uuid4().hex[:8]}")
        u1 = User(email=f"a1-{uuid.uuid4().hex[:6]}@ex.com", password_hash="x", name="Admin 1")
        u2 = User(email=f"a2-{uuid.uuid4().hex[:6]}@ex.com", password_hash="x", name="Admin 2")
        db.add_all([org, u1, u2])
        db.flush()
        m1 = OrganizationMembership(
            user_id=u1.id, organization_id=org.id, role="admin", status="active"
        )
        m2 = OrganizationMembership(
            user_id=u2.id, organization_id=org.id, role="admin", status="active"
        )
        db.add_all([m1, m2])
        db.commit()
        return org.id, m1.id, m2.id


@pytest.mark.parametrize(
    "payload",
    [
        MemberUpdateRequest(role="member"),
        MemberUpdateRequest(status="suspended"),
    ],
)
def test_concurrent_last_admin_update_allows_only_one(pg_env, payload: MemberUpdateRequest) -> None:
    _settings, session_factory = pg_env
    org_id, m1_id, m2_id = _seed_two_active_admins(session_factory)
    barrier = threading.Barrier(2)

    def worker(membership_id: uuid.UUID) -> str:
        with session_factory() as db:
            actor = db.get(OrganizationMembership, membership_id)
            assert actor is not None
            barrier.wait(timeout=5)
            try:
                update_organization_member(
                    db,
                    organization_id=org_id,
                    membership_id=membership_id,
                    payload=payload,
                    actor_membership=actor,
                )
                return "ok"
            except AppError as exc:
                return f"{exc.status_code}:{exc.code}"

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(worker, [m1_id, m2_id]))

    assert results.count("ok") == 1, results
    assert results.count("409:last_admin_required") == 1, results

    with session_factory() as db:
        remaining = db.scalar(
            select(func.count(OrganizationMembership.id))
            .join(User, User.id == OrganizationMembership.user_id)
            .where(
                OrganizationMembership.organization_id == org_id,
                OrganizationMembership.role == "admin",
                OrganizationMembership.status == "active",
                User.status == "active",
            )
        )
        assert remaining == 1


def test_concurrent_last_admin_removal_allows_only_one(pg_env) -> None:
    _settings, session_factory = pg_env
    org_id, m1_id, m2_id = _seed_two_active_admins(session_factory)
    barrier = threading.Barrier(2)

    def worker(membership_id: uuid.UUID) -> str:
        with session_factory() as db:
            barrier.wait(timeout=5)
            try:
                remove_organization_member(db, organization_id=org_id, membership_id=membership_id)
                return "ok"
            except AppError as exc:
                return f"{exc.status_code}:{exc.code}"

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(worker, [m1_id, m2_id]))

    assert results.count("ok") == 1, results
    assert results.count("409:last_admin_required") == 1, results

    with session_factory() as db:
        remaining = db.scalar(
            select(func.count(OrganizationMembership.id))
            .join(User, User.id == OrganizationMembership.user_id)
            .where(
                OrganizationMembership.organization_id == org_id,
                OrganizationMembership.role == "admin",
                OrganizationMembership.status == "active",
                User.status == "active",
            )
        )
        assert remaining == 1


def test_concurrent_refresh_rotation_never_mints_multiple_descendants(pg_env) -> None:
    settings, session_factory = pg_env
    with session_factory() as db:
        _session, raw_token = register_user(
            db,
            RegisterRequest(
                email="race-rot@ex.com",
                password="StrongPassword!123",
                name="Race User",
            ),
            settings,
        )
        original = db.scalar(
            select(RefreshToken).where(RefreshToken.token_hash == hash_refresh_token(raw_token))
        )
        assert original is not None
        family_id = original.family_id

    barrier = threading.Barrier(2)

    def worker(_: int) -> str:
        with session_factory() as db:
            barrier.wait(timeout=5)
            try:
                rotate_refresh_token(db, raw_token, settings)
                return "ok"
            except AppError as exc:
                return f"{exc.status_code}:{exc.code}"

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(worker, [1, 2]))

    assert results.count("ok") == 1, results
    assert results.count("401:refresh_token_reused") == 1, results

    with session_factory() as db:
        tokens = list(
            db.scalars(select(RefreshToken).where(RefreshToken.family_id == family_id)).all()
        )
        # Exactly one descendant token created (never two), and replay revoked it.
        assert len(tokens) == 2
        active = [t for t in tokens if t.revoked_at is None]
        assert len(active) == 0


def test_concurrent_logout_and_refresh_leaves_zero_active_tokens(pg_env) -> None:
    settings, session_factory = pg_env
    with session_factory() as db:
        _session, token_1 = register_user(
            db,
            RegisterRequest(
                email="race-logout@ex.com",
                password="StrongPassword!123",
                name="Logout Race",
            ),
            settings,
        )
        # Rotate once so logout can target token_1 while refresh targets token_2 (same family).
        _session2, token_2 = rotate_refresh_token(db, token_1, settings)
        row = db.scalar(
            select(RefreshToken).where(RefreshToken.token_hash == hash_refresh_token(token_2))
        )
        assert row is not None
        family_id = row.family_id

    barrier = threading.Barrier(2)

    def do_logout() -> str:
        with session_factory() as db:
            barrier.wait(timeout=5)
            logout_user(db, token_1)
            return "logout_done"

    def do_refresh() -> str:
        with session_factory() as db:
            barrier.wait(timeout=5)
            try:
                rotate_refresh_token(db, token_2, settings)
                return "refresh_ok"
            except AppError as exc:
                return f"{exc.status_code}:{exc.code}"

    with ThreadPoolExecutor(max_workers=2) as pool:
        f_logout = pool.submit(do_logout)
        f_refresh = pool.submit(do_refresh)
        results = [f_logout.result(), f_refresh.result()]

    assert "logout_done" in results
    with session_factory() as db:
        active_count = db.scalar(
            select(func.count(RefreshToken.id)).where(
                RefreshToken.family_id == family_id,
                RefreshToken.revoked_at.is_(None),
            )
        )
        assert active_count == 0


def test_concurrent_invitation_acceptance_allows_only_one(pg_env) -> None:
    settings, session_factory = pg_env
    with session_factory() as db:
        admin = User(
            email="inv-admin@ex.com",
            password_hash=hash_password("StrongPass!123"),
            name="Admin",
        )
        invitee = User(
            email="inv-target@ex.com",
            password_hash=hash_password("StrongPass!123"),
            name="Target",
        )
        org = Organization(name="Invite Race Org", slug=f"inv-race-{uuid.uuid4().hex[:8]}")
        db.add_all([admin, invitee, org])
        db.flush()
        db.add(
            OrganizationMembership(
                user_id=admin.id, organization_id=org.id, role="admin", status="active"
            )
        )
        db.commit()

        created = create_organization_invitation(
            db,
            organization_id=org.id,
            inviter=admin,
            payload=InvitationCreateRequest(email="inv-target@ex.com", role="member"),
            settings=settings,
        )
        assert created.invitation_token is not None
        raw_token = created.invitation_token
        org_id = org.id
        invitee_id = invitee.id

    barrier = threading.Barrier(2)

    def worker(_: int) -> str:
        with session_factory() as db:
            user = db.get(User, invitee_id)
            assert user is not None
            barrier.wait(timeout=5)
            try:
                accept_organization_invitation(
                    db,
                    user=user,
                    raw_token=raw_token,
                    expected_organization_id=org_id,
                )
                return "ok"
            except AppError as exc:
                return f"{exc.status_code}:{exc.code}"

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(worker, [1, 2]))

    assert results.count("ok") == 1, results
    assert results.count("400:invalid_invitation") == 1, results

    with session_factory() as db:
        active_memberships = db.scalar(
            select(func.count(OrganizationMembership.id)).where(
                OrganizationMembership.organization_id == org_id,
                OrganizationMembership.user_id == invitee_id,
                OrganizationMembership.status == "active",
            )
        )
        assert active_memberships == 1


def test_concurrent_auto_slug_organization_creation_retries_safely(pg_env) -> None:
    _settings, session_factory = pg_env
    with session_factory() as db:
        creator_ids: list[uuid.UUID] = []
        for idx in range(3):
            u = User(
                email=f"slug-{idx}-{uuid.uuid4().hex[:6]}@ex.com",
                password_hash="x",
                name=f"Creator {idx}",
            )
            db.add(u)
            db.flush()
            creator_ids.append(u.id)
        db.commit()

    barrier = threading.Barrier(3)

    def worker(uid: uuid.UUID) -> str:
        with session_factory() as db:
            user = db.get(User, uid)
            assert user is not None
            barrier.wait(timeout=5)
            created = create_organization(
                db,
                creator=user,
                payload=OrganizationCreateRequest(name="Shared Name Corp"),
            )
            return created.slug

    with ThreadPoolExecutor(max_workers=3) as pool:
        slugs = list(pool.map(worker, creator_ids))

    assert len(set(slugs)) == 3
    assert all(s.startswith("shared-name-corp") for s in slugs)


def test_concurrent_register_with_same_org_name_retries_slug(pg_env) -> None:
    settings, session_factory = pg_env
    barrier = threading.Barrier(2)

    def worker(idx: int) -> str:
        with session_factory() as db:
            barrier.wait(timeout=5)
            session_data, _raw = register_user(
                db,
                RegisterRequest(
                    email=f"reg-slug-{idx}@ex.com",
                    password="StrongPassword!123",
                    name=f"Reg {idx}",
                    organization_name="Parallel Team",
                ),
                settings,
            )
            return session_data.organizations[0].slug

    with ThreadPoolExecutor(max_workers=2) as pool:
        slugs = list(pool.map(worker, [1, 2]))

    assert len(set(slugs)) == 2
    assert all(s.startswith("parallel-team") for s in slugs)
