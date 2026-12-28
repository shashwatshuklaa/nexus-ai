"""Phase 2 security hardening tests (M-5, M-6, M-8, M-9, M-10, L-1, L-4..L-12)."""

import secrets
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import httpx
import jwt
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from app.api.v1.health import get_ollama_service
from app.core.config import Settings
from app.core.errors import AppError
from app.core.permissions import OrganizationRole
from app.core.rate_limit import InMemoryRateLimiter, get_client_identifier
from app.core.security import create_access_token, hash_refresh_token
from app.db.base import Base
from app.main import create_app
from app.models.entities import OrganizationMembership, RefreshToken, User
from app.schemas.organization import MemberUpdateRequest
from app.services.auth import cleanup_expired_refresh_tokens
from app.services.ollama import OllamaService
from app.services.organizations import update_organization_member

CSRF_HEADERS = {
    "Origin": "http://localhost:5173",
    "X-Nexus-CSRF": "1",
}


def _strong_secret() -> str:
    return secrets.token_urlsafe(48)


def _mock_request(peer_ip: str, headers: dict[str, str] | None = None):
    return SimpleNamespace(
        client=SimpleNamespace(host=peer_ip),
        headers=headers or {},
    )


def _register(client: TestClient, email: str, name: str, org: str | None = None) -> dict:
    payload: dict[str, str] = {
        "email": email,
        "password": "StrongPassword!123",
        "name": name,
    }
    if org:
        payload["organization_name"] = org
    resp = client.post("/api/v1/auth/register", json=payload)
    assert resp.status_code == 201, resp.text
    return resp.json()


# ---------------------------------------------------------------------------
# M-5: Rate limiter bounds, expiry, thread safety, HMAC email, proxy trust
# ---------------------------------------------------------------------------


def test_rate_limiter_bounds_memory_and_fails_closed() -> None:
    limiter = InMemoryRateLimiter(max_requests=2, window_seconds=60, max_keys=3)
    assert limiter.check("ip:1")[0] is True
    assert limiter.check("ip:1")[0] is True
    assert limiter.check("ip:1")[0] is False  # blocked
    assert limiter.check("ip:2")[0] is True
    assert limiter.check("ip:3")[0] is True
    assert limiter.tracked_key_count == 3

    # Flooding new keys MUST NOT exceed max_keys or evict blocked ip:1.
    allowed, retry = limiter.check("ip:4")
    assert allowed is False
    assert retry >= 1
    assert limiter.tracked_key_count == 3
    assert limiter.check("ip:1")[0] is False


def test_rate_limiter_evicts_expired_entries_and_rolls_over() -> None:
    limiter = InMemoryRateLimiter(max_requests=1, window_seconds=1, max_keys=2)
    assert limiter.check("k1")[0] is True
    assert limiter.check("k2")[0] is True
    assert limiter.check("k3")[0] is False
    time.sleep(1.05)
    # Expired head entries are cleared cleanly and k3 is admitted.
    assert limiter.check("k3")[0] is True
    assert limiter.tracked_key_count <= 2


def test_rate_limiter_thread_safety_and_hashed_identifiers() -> None:
    limiter = InMemoryRateLimiter(
        max_requests=5,
        window_seconds=60,
        max_keys=100,
        hash_secret=_strong_secret(),
    )
    hashed = limiter.hash_identifier("  User@Example.COM ")
    assert hashed == limiter.hash_identifier("user@example.com")
    assert "user@example.com" not in hashed

    barrier = threading.Barrier(10)

    def hit(_: int) -> bool:
        barrier.wait(timeout=5)
        allowed, _ = limiter.check("shared-key")
        return allowed

    with ThreadPoolExecutor(max_workers=10) as pool:
        results = list(pool.map(hit, range(10)))

    assert results.count(True) == 5
    assert results.count(False) == 5


def test_rate_limiter_proxy_header_spoofing_protection() -> None:
    req_spoof = _mock_request("203.0.113.10", {"X-Forwarded-For": "198.51.100.7"})
    no_proxy_settings = Settings(environment="test", trusted_proxies=[])
    assert get_client_identifier(req_spoof, no_proxy_settings) == "203.0.113.10"

    # When peer IS a trusted proxy, walk right-to-left skipping trusted hops only.
    proxy_settings = Settings(environment="test", trusted_proxies=["10.0.0.0/8"])
    req_proxied = _mock_request(
        "10.0.0.5",
        {"X-Forwarded-For": "1.2.3.4, 198.51.100.42, 10.0.0.2"},
    )
    assert get_client_identifier(req_proxied, proxy_settings) == "198.51.100.42"

    # Malformed or oversized X-Forwarded-For falls back safely to direct peer IP.
    req_bad = _mock_request("10.0.0.5", {"X-Forwarded-For": "not-an-ip, 10.0.0.2"})
    assert get_client_identifier(req_bad, proxy_settings) == "10.0.0.5"
    req_huge = _mock_request("10.0.0.5", {"X-Forwarded-For": "198.51.100.1," * 100})
    assert get_client_identifier(req_huge, proxy_settings) == "10.0.0.5"


def test_login_per_account_throttling_isolates_shared_proxy_users(test_settings: Settings) -> None:
    settings = test_settings.model_copy(
        update={
            "auth_rate_limit_enabled": True,
            "auth_rate_limit_max_requests": 20,
            "auth_login_account_max_requests": 2,
            "auth_rate_limit_window_seconds": 60,
        }
    )
    app = create_app(settings=settings)
    Base.metadata.create_all(bind=app.state.db_engine)
    try:
        with TestClient(app) as client:
            for _ in range(2):
                r = client.post(
                    "/api/v1/auth/login",
                    json={"email": "victim@example.com", "password": "wrong"},
                )
                assert r.status_code == 401
            blocked = client.post(
                "/api/v1/auth/login",
                json={"email": "VICTIM@example.com", "password": "wrong"},
            )
            assert blocked.status_code == 429
            assert blocked.headers.get("Retry-After") is not None

            # Raw email must never appear in rate limiter keys.
            raw_keys = list(app.state.auth_rate_limiter._buckets.keys())
            assert all("victim@example.com" not in k.lower() for k in raw_keys)

            # Another user behind the same proxy IP is NOT locked out.
            other = client.post(
                "/api/v1/auth/login",
                json={"email": "other@example.com", "password": "wrong"},
            )
            assert other.status_code == 401
    finally:
        Base.metadata.drop_all(bind=app.state.db_engine)


# ---------------------------------------------------------------------------
# M-6 & L-10: Absolute family lifetime + DB check constraints + cleanup
# ---------------------------------------------------------------------------


def test_refresh_token_family_absolute_lifetime_enforced(test_settings: Settings) -> None:
    settings = test_settings.model_copy(
        update={
            "refresh_token_expire_days": 7,
            "refresh_token_family_max_days": 14,
        }
    )
    app = create_app(settings=settings)
    Base.metadata.create_all(bind=app.state.db_engine)
    try:
        with TestClient(app) as client:
            _register(client, "fam@example.com", "Family User")
            c1 = client.cookies.get("nexus_refresh_token")
            assert c1 is not None

            with app.state.session_factory() as db:
                t1 = db.scalar(
                    select(RefreshToken).where(RefreshToken.token_hash == hash_refresh_token(c1))
                )
                assert t1 is not None
                original_family_exp = t1.family_expires_at
                family_id = t1.family_id

            # Rotate twice and confirm family_expires_at never extends.
            assert client.post("/api/v1/auth/refresh", headers=CSRF_HEADERS).status_code == 200
            assert client.post("/api/v1/auth/refresh", headers=CSRF_HEADERS).status_code == 200
            c3 = client.cookies.get("nexus_refresh_token")
            assert c3 is not None

            with app.state.session_factory() as db:
                t3 = db.scalar(
                    select(RefreshToken).where(RefreshToken.token_hash == hash_refresh_token(c3))
                )
                assert t3 is not None
                assert t3.family_expires_at == original_family_exp
                # Force family boundary into the past while honoring check constraints.
                t3.created_at = datetime.now(UTC) - timedelta(days=20)
                t3.expires_at = datetime.now(UTC) - timedelta(seconds=5)
                t3.family_expires_at = datetime.now(UTC) - timedelta(seconds=5)
                db.commit()

            expired = client.post("/api/v1/auth/refresh", headers=CSRF_HEADERS)
            assert expired.status_code == 401
            assert expired.json()["error"]["code"] == "refresh_token_expired"
            assert "max-age=0" in (expired.headers.get("set-cookie") or "").lower()

            with app.state.session_factory() as db:
                rows = list(
                    db.scalars(select(RefreshToken).where(RefreshToken.family_id == family_id))
                )
                assert all(r.revoked_at is not None for r in rows)
                assert any(r.revoked_reason == "family_expired" for r in rows)
    finally:
        Base.metadata.drop_all(bind=app.state.db_engine)


def test_db_hygiene_constraints_and_bounded_cleanup(client: TestClient) -> None:
    session_factory = client.app.state.session_factory
    with session_factory() as db:
        # Uppercase email rejected by CHECK constraint.
        db.add(User(email="Bad@Example.com", password_hash="x", name="Bad Case"))
        with pytest.raises(IntegrityError):
            db.commit()
        db.rollback()

        user = User(email="clean@example.com", password_hash="x", name="Clean User")
        db.add(user)
        db.commit()
        db.refresh(user)

        now = datetime.now(UTC)
        # family_expires_at < expires_at rejected by CHECK constraint.
        db.add(
            RefreshToken(
                user_id=user.id,
                family_id=uuid.uuid4(),
                token_hash="a" * 64,
                created_at=now,
                expires_at=now + timedelta(days=7),
                family_expires_at=now + timedelta(days=1),
            )
        )
        with pytest.raises(IntegrityError):
            db.commit()
        db.rollback()
        user_id = user.id

        # Seed 2 old revoked rows, 1 active row.
        for i in range(2):
            db.add(
                RefreshToken(
                    user_id=user_id,
                    family_id=uuid.uuid4(),
                    token_hash=f"{i}" * 64,
                    created_at=now - timedelta(days=90),
                    expires_at=now - timedelta(days=80),
                    family_expires_at=now - timedelta(days=60),
                    revoked_at=now - timedelta(days=60),
                    revoked_reason="logout",
                )
            )
        active = RefreshToken(
            user_id=user_id,
            family_id=uuid.uuid4(),
            token_hash="f" * 64,
            created_at=now,
            expires_at=now + timedelta(days=7),
            family_expires_at=now + timedelta(days=30),
        )
        db.add(active)
        db.commit()

        deleted = cleanup_expired_refresh_tokens(db, retention_days=30, batch_size=1)
        assert deleted == 1
        deleted_rest = cleanup_expired_refresh_tokens(db, retention_days=30, batch_size=10)
        assert deleted_rest == 1
        assert (
            db.scalar(select(RefreshToken).where(RefreshToken.token_hash == "f" * 64)) is not None
        )


def test_cleanup_preserves_revoked_tokens_while_family_is_active(client: TestClient) -> None:
    """Audit regression: revoked token must survive cleanup until family_expires_at <= now."""
    from app.core.security import generate_refresh_token
    from app.services.auth import rotate_refresh_token

    session_factory = client.app.state.session_factory
    settings = client.app.state.settings
    now = datetime.now(UTC)

    with session_factory() as db:
        user = User(email="keep-replay@example.com", password_hash="x", name="Replay User")
        db.add(user)
        db.commit()
        db.refresh(user)

        active_family_id = uuid.uuid4()
        expired_family_id = uuid.uuid4()
        old_raw = generate_refresh_token()
        sibling_raw = generate_refresh_token()

        # Revoked 40 days ago, BUT family stays active for 20 more days (90d family cap scenario).
        old_revoked_active_family = RefreshToken(
            user_id=user.id,
            family_id=active_family_id,
            token_hash=hash_refresh_token(old_raw),
            created_at=now - timedelta(days=50),
            expires_at=now - timedelta(days=43),
            family_expires_at=now + timedelta(days=20),
            revoked_at=now - timedelta(days=40),
            revoked_reason="rotated",
        )
        # Current active descendant in the same family.
        active_sibling = RefreshToken(
            user_id=user.id,
            family_id=active_family_id,
            token_hash=hash_refresh_token(sibling_raw),
            created_at=now - timedelta(days=1),
            expires_at=now + timedelta(days=6),
            family_expires_at=now + timedelta(days=20),
        )
        # Revoked 40 days ago AND family already expired 1 day ago -> eligible for deletion.
        old_revoked_expired_family = RefreshToken(
            user_id=user.id,
            family_id=expired_family_id,
            token_hash="e" * 64,
            created_at=now - timedelta(days=50),
            expires_at=now - timedelta(days=43),
            family_expires_at=now - timedelta(days=1),
            revoked_at=now - timedelta(days=40),
            revoked_reason="rotated",
        )
        db.add_all([old_revoked_active_family, active_sibling, old_revoked_expired_family])
        db.commit()

        deleted = cleanup_expired_refresh_tokens(db, retention_days=30, batch_size=100)
        assert deleted == 1
        assert db.scalar(select(RefreshToken).where(RefreshToken.token_hash == "e" * 64)) is None
        assert (
            db.scalar(
                select(RefreshToken).where(RefreshToken.token_hash == hash_refresh_token(old_raw))
            )
            is not None
        )

        # Replaying old_raw MUST still detect replay and revoke the active sibling token.
        with pytest.raises(AppError) as replay_exc:
            rotate_refresh_token(db, old_raw, settings)
        assert replay_exc.value.status_code == 401
        assert replay_exc.value.code == "refresh_token_reused"

        refreshed_sibling = db.scalar(
            select(RefreshToken).where(RefreshToken.token_hash == hash_refresh_token(sibling_raw))
        )
        assert refreshed_sibling is not None
        assert refreshed_sibling.revoked_at is not None
        assert refreshed_sibling.revoked_reason == "replay_detected"


# ---------------------------------------------------------------------------
# M-8: Production configuration validation
# ---------------------------------------------------------------------------


def test_production_config_validation_rejects_unsafe_settings() -> None:
    valid_prod = {
        "environment": "production",
        "debug": False,
        "auth_rate_limit_enabled": True,
        "jwt_secret_key": _strong_secret(),
        "database_url": "postgresql+psycopg://u:p@db.internal:5432/nexus",
        "cookie_secure": True,
        "cors_origins": ["https://app.nexus.example"],
    }
    assert Settings(**valid_prod).environment == "production"

    bad_cases = [
        {"debug": True},
        {"auth_rate_limit_enabled": False},
        {"jwt_secret_key": "replace-with-at-least-32-character-random-secret"},
        {"jwt_secret_key": "a" * 40},
        {"jwt_secret_key": "short"},
        {"database_url": None},
        {"cookie_secure": False},
        {"cors_origins": ["*"]},
        {"cors_origins": ["http://app.nexus.example"]},
        {"cors_origins": ["https://localhost:5173"]},
        {"cors_origins": ["https://127.0.0.1:5173"]},
        {"cors_origins": []},
        {"cors_origins": ["https://app.nexus.example/path"]},
        {"trusted_proxies": ["not-a-cidr"]},
        {"refresh_token_expire_days": 10, "refresh_token_family_max_days": 5},
    ]
    for override in bad_cases:
        secret = override.get("jwt_secret_key")
        with pytest.raises(ValidationError) as exc_info:
            Settings(**{**valid_prod, **override})
        if isinstance(secret, str) and len(secret) > 6:
            assert secret not in str(exc_info.value)

    # SameSite=None without Secure rejected in ALL environments.
    with pytest.raises(ValidationError):
        Settings(environment="development", cookie_samesite="none", cookie_secure=False)


# ---------------------------------------------------------------------------
# M-9: Rate limits on logout, org create, and health/ollama
# ---------------------------------------------------------------------------


def test_missing_endpoint_rate_limits_enforced(test_settings: Settings) -> None:
    tight = test_settings.model_copy(
        update={
            "auth_rate_limit_enabled": True,
            "auth_rate_limit_max_requests": 1,
            "auth_rate_limit_window_seconds": 60,
        }
    )
    app = create_app(settings=tight)
    app.dependency_overrides[get_ollama_service] = lambda: OllamaService(
        base_url="http://127.0.0.1:11434",
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, json={"models": []})),
    )
    Base.metadata.create_all(bind=app.state.db_engine)
    try:
        with TestClient(app) as client:
            # Ollama health rate limit.
            assert client.get("/api/v1/health/ollama").status_code == 200
            ollama_429 = client.get("/api/v1/health/ollama")
            assert ollama_429.status_code == 429
            assert ollama_429.headers.get("Retry-After") is not None

            # Logout rate limit.
            assert client.post("/api/v1/auth/logout", headers=CSRF_HEADERS).status_code == 200
            assert client.post("/api/v1/auth/logout", headers=CSRF_HEADERS).status_code == 429

            # Org creation rate limit.
            reg = _register(client, "orglim@example.com", "Org Limit")
            headers = {"Authorization": f"Bearer {reg['access_token']}"}
            assert (
                client.post(
                    "/api/v1/organizations", json={"name": "Org One"}, headers=headers
                ).status_code
                == 201
            )
            org_429 = client.post(
                "/api/v1/organizations", json={"name": "Org Two"}, headers=headers
            )
            assert org_429.status_code == 429
            assert org_429.headers.get("Retry-After") is not None
    finally:
        Base.metadata.drop_all(bind=app.state.db_engine)


# ---------------------------------------------------------------------------
# M-10: Disabled login indistinguishability
# ---------------------------------------------------------------------------


def test_disabled_account_login_indistinguishable_from_invalid_credentials(
    client: TestClient,
) -> None:
    _register(client, "dis@example.com", "Disabled User")
    with client.app.state.session_factory() as db:
        u = db.scalar(select(User).where(User.email == "dis@example.com"))
        assert u is not None
        u.status = "disabled"
        db.commit()

    unknown = client.post(
        "/api/v1/auth/login",
        json={"email": "missing@example.com", "password": "StrongPassword!123"},
    )
    wrong_pw = client.post(
        "/api/v1/auth/login",
        json={"email": "dis@example.com", "password": "WrongPassword!999"},
    )
    disabled_right_pw = client.post(
        "/api/v1/auth/login",
        json={"email": "dis@example.com", "password": "StrongPassword!123"},
    )

    for resp in (unknown, wrong_pw, disabled_right_pw):
        assert resp.status_code == 401
        assert resp.json()["error"]["code"] == "invalid_credentials"
        assert resp.json()["error"]["message"] == "Invalid email or password."


# ---------------------------------------------------------------------------
# L-1, L-4, L-9: Security headers, HSTS, prod docs/diagnostics, Request ID
# ---------------------------------------------------------------------------


def test_security_headers_no_hsts_in_dev_and_request_id_validation(client: TestClient) -> None:
    resp = client.get("/api/v1/health", headers={"X-Request-ID": "valid_req-1.2"})
    assert resp.status_code == 200
    assert resp.headers.get("X-Request-ID") == "valid_req-1.2"
    assert resp.headers.get("X-Content-Type-Options") == "nosniff"
    assert resp.headers.get("X-Frame-Options") == "DENY"
    assert resp.headers.get("Referrer-Policy") == "strict-origin-when-cross-origin"
    assert "default-src 'none'" in (resp.headers.get("Content-Security-Policy") or "")
    assert resp.headers.get("Cache-Control") == "no-store"
    assert resp.headers.get("Strict-Transport-Security") is None

    for bad_id in ("bad id with spaces", "a" * 65, "evil;drop", "id/path"):
        r = client.get("/api/v1/health", headers={"X-Request-ID": bad_id})
        returned = r.headers.get("X-Request-ID")
        assert returned is not None
        assert returned != bad_id
        assert len(returned) == 32


def test_production_hides_docs_and_diagnostics_and_emits_hsts_on_https(
    test_settings: Settings,
) -> None:
    prod_settings = test_settings.model_copy(
        update={
            "environment": "production",
            "jwt_secret_key": _strong_secret(),
            "cookie_secure": True,
            "cors_origins": ["https://app.nexus.example"],
            "trusted_proxies": ["10.0.0.0/8"],
        }
    )
    app = create_app(settings=prod_settings)
    with TestClient(app) as client:
        for path in (
            "/docs",
            "/redoc",
            "/openapi.json",
            "/api/v1/health/db",
            "/api/v1/health/ollama",
        ):
            assert client.get(path).status_code == 404

        health = client.get("/api/v1/health")
        assert health.status_code == 200
        body = health.json()
        assert body["status"] == "ok"
        assert "python_version" not in body
        assert "uptime_seconds" not in body
        assert "environment" not in body

        # Without HTTPS, HSTS must not be emitted.
        assert health.headers.get("Strict-Transport-Security") is None

        # Over HTTPS testserver base_url, HSTS must be emitted.
        with TestClient(app, base_url="https://api.nexus.example") as https_client:
            h_resp = https_client.get("/api/v1/health")
            assert (
                h_resp.headers.get("Strict-Transport-Security")
                == "max-age=31536000; includeSubDomains"
            )


# ---------------------------------------------------------------------------
# L-7: Password validation (whitespace-only, boundary length, no trimming)
# ---------------------------------------------------------------------------


def test_password_validation_whitespace_boundaries_and_no_trimming(client: TestClient) -> None:
    for bad_pw in ("        ", "\t\n   \t  ", "short7!", "x" * 129):
        r = client.post(
            "/api/v1/auth/register",
            json={"email": "pw@example.com", "password": bad_pw, "name": "PW User"},
        )
        assert r.status_code == 422, f"Expected 422 for password length={len(bad_pw)}"

    # Password with intentional leading/trailing spaces must NOT be trimmed.
    spaced_pw = "  ValidPass1  "
    reg = client.post(
        "/api/v1/auth/register",
        json={"email": "space@example.com", "password": spaced_pw, "name": "Space User"},
    )
    assert reg.status_code == 201
    stripped_login = client.post(
        "/api/v1/auth/login",
        json={"email": "space@example.com", "password": spaced_pw.strip()},
    )
    assert stripped_login.status_code == 401
    exact_login = client.post(
        "/api/v1/auth/login",
        json={"email": "space@example.com", "password": spaced_pw},
    )
    assert exact_login.status_code == 200

    # Login rejects whitespace-only passwords with 422.
    ws_login = client.post(
        "/api/v1/auth/login",
        json={"email": "space@example.com", "password": "   "},
    )
    assert ws_login.status_code == 422


# ---------------------------------------------------------------------------
# L-8: JWT audience and claim validation
# ---------------------------------------------------------------------------


def test_jwt_audience_and_negative_claims_rejected(
    client: TestClient,
    test_settings: Settings,
) -> None:
    reg = _register(client, "aud@example.com", "Aud User")
    uid = reg["user"]["id"]
    now = int(datetime.now(UTC).timestamp())
    base = {
        "sub": uid,
        "type": "access",
        "iss": test_settings.jwt_issuer,
        "aud": test_settings.jwt_audience,
        "jti": uuid.uuid4().hex,
        "iat": now,
        "exp": now + 300,
    }

    bad_tokens = [
        jwt.encode(
            {k: v for k, v in base.items() if k != "aud"},
            test_settings.jwt_secret_key,
            algorithm="HS256",
        ),
        jwt.encode(
            {**base, "aud": "wrong-audience"}, test_settings.jwt_secret_key, algorithm="HS256"
        ),
        jwt.encode(
            {**base, "iss": "wrong-issuer"}, test_settings.jwt_secret_key, algorithm="HS256"
        ),
        jwt.encode({**base, "type": "refresh"}, test_settings.jwt_secret_key, algorithm="HS256"),
        jwt.encode({**base, "sub": "not-a-uuid"}, test_settings.jwt_secret_key, algorithm="HS256"),
        jwt.encode(
            {k: v for k, v in base.items() if k != "jti"},
            test_settings.jwt_secret_key,
            algorithm="HS256",
        ),
        jwt.encode(base, key="", algorithm="none"),
    ]
    for token in bad_tokens:
        r = client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {token}"})
        assert r.status_code == 401
        assert r.json()["error"]["code"] == "invalid_access_token"

    valid, _ = create_access_token(user_id=uuid.UUID(uid), settings=test_settings)
    assert (
        client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {valid}"}).status_code
        == 200
    )


# ---------------------------------------------------------------------------
# L-6 & L-11: Separated permissions, status transitions, suspended visibility
# ---------------------------------------------------------------------------


def test_status_transitions_separated_permissions_and_suspended_visibility(
    client: TestClient,
) -> None:
    admin = _register(client, "adm@p2.example.com", "Admin", "P2 Org")
    member = _register(client, "mem@p2.example.com", "Member")
    viewer = _register(client, "vw@p2.example.com", "Viewer")
    org_id = admin["organizations"][0]["organization_id"]
    admin_headers = {"Authorization": f"Bearer {admin['access_token']}"}
    member_headers = {"Authorization": f"Bearer {member['access_token']}"}
    viewer_headers = {"Authorization": f"Bearer {viewer['access_token']}"}

    def invite_accept(email: str, role: str, hdrs: dict[str, str]) -> str:
        inv = client.post(
            f"/api/v1/organizations/{org_id}/invitations",
            json={"email": email, "role": role},
            headers=admin_headers,
        )
        assert inv.status_code == 201
        acc = client.post(
            f"/api/v1/organizations/{org_id}/invitations/accept",
            json={"token": inv.json()["invitation_token"]},
            headers=hdrs,
        )
        assert acc.status_code == 200
        return acc.json()["membership_id"]

    member_mid = invite_accept("mem@p2.example.com", "member", member_headers)
    invite_accept("vw@p2.example.com", "viewer", viewer_headers)

    # Unauthorized empty PATCH returns 403 (not 400).
    assert (
        client.patch(
            f"/api/v1/organizations/{org_id}/members/{member_mid}",
            json={},
            headers=viewer_headers,
        ).status_code
        == 403
    )

    # active -> invited forbidden for non-last-admin.
    bad_transition = client.patch(
        f"/api/v1/organizations/{org_id}/members/{member_mid}",
        json={"status": "invited"},
        headers=admin_headers,
    )
    assert bad_transition.status_code == 400
    assert bad_transition.json()["error"]["code"] == "invalid_status_transition"

    # Suspend member -> hidden from viewer, visible to admin.
    sus = client.patch(
        f"/api/v1/organizations/{org_id}/members/{member_mid}",
        json={"status": "suspended"},
        headers=admin_headers,
    )
    assert sus.status_code == 200
    assert sus.json()["status"] == "suspended"

    viewer_list = client.get(f"/api/v1/organizations/{org_id}/members", headers=viewer_headers)
    assert viewer_list.status_code == 200
    assert all(m["email"] != "mem@p2.example.com" for m in viewer_list.json())

    admin_list = client.get(f"/api/v1/organizations/{org_id}/members", headers=admin_headers)
    assert admin_list.status_code == 200
    assert any(
        m["email"] == "mem@p2.example.com" and m["status"] == "suspended" for m in admin_list.json()
    )

    # suspended -> invited also forbidden.
    bad_sus_inv = client.patch(
        f"/api/v1/organizations/{org_id}/members/{member_mid}",
        json={"status": "invited"},
        headers=admin_headers,
    )
    assert bad_sus_inv.status_code == 400
    assert bad_sus_inv.json()["error"]["code"] == "invalid_status_transition"

    # suspended -> active allowed.
    react = client.patch(
        f"/api/v1/organizations/{org_id}/members/{member_mid}",
        json={"status": "active"},
        headers=admin_headers,
    )
    assert react.status_code == 200
    assert react.json()["status"] == "active"

    # Verify service-layer separation directly: viewer cannot update role OR status.
    with client.app.state.session_factory() as db:
        viewer_membership = db.scalar(
            select(OrganizationMembership)
            .join(User, User.id == OrganizationMembership.user_id)
            .where(User.email == "vw@p2.example.com")
        )
        assert viewer_membership is not None
        assert viewer_membership.role == OrganizationRole.VIEWER
        with pytest.raises(AppError) as exc_role:
            update_organization_member(
                db,
                organization_id=uuid.UUID(org_id),
                membership_id=uuid.UUID(member_mid),
                payload=MemberUpdateRequest(role="admin"),
                actor_membership=viewer_membership,
            )
        assert exc_role.value.code == "insufficient_permissions"
        with pytest.raises(AppError) as exc_status:
            update_organization_member(
                db,
                organization_id=uuid.UUID(org_id),
                membership_id=uuid.UUID(member_mid),
                payload=MemberUpdateRequest(status="suspended"),
                actor_membership=viewer_membership,
            )
        assert exc_status.value.code == "insufficient_permissions"


def test_separated_roles_assign_vs_members_manage_enforcement(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.core.permissions import Permission
    from app.services import organizations as org_service

    admin = _register(client, "sep-adm@p2.example.com", "Admin", "Sep Org")
    member = _register(client, "sep-mem@p2.example.com", "Member")
    org_id = admin["organizations"][0]["organization_id"]
    admin_headers = {"Authorization": f"Bearer {admin['access_token']}"}
    inv = client.post(
        f"/api/v1/organizations/{org_id}/invitations",
        json={"email": "sep-mem@p2.example.com", "role": "member"},
        headers=admin_headers,
    )
    acc = client.post(
        f"/api/v1/organizations/{org_id}/invitations/accept",
        json={"token": inv.json()["invitation_token"]},
        headers={"Authorization": f"Bearer {member['access_token']}"},
    )
    member_mid = uuid.UUID(acc.json()["membership_id"])

    with client.app.state.session_factory() as db:
        actor = db.scalar(
            select(OrganizationMembership)
            .join(User, User.id == OrganizationMembership.user_id)
            .where(User.email == "sep-adm@p2.example.com")
        )
        assert actor is not None

        # Actor has MEMBERS_MANAGE only (NOT ROLES_ASSIGN): status succeeds, role denied.
        monkeypatch.setattr(
            org_service,
            "role_has_permission",
            lambda _role, perm: perm == Permission.MEMBERS_MANAGE,
        )
        with pytest.raises(AppError) as role_denied:
            update_organization_member(
                db,
                organization_id=uuid.UUID(org_id),
                membership_id=member_mid,
                payload=MemberUpdateRequest(role="admin"),
                actor_membership=actor,
            )
        assert role_denied.value.status_code == 403
        suspended = update_organization_member(
            db,
            organization_id=uuid.UUID(org_id),
            membership_id=member_mid,
            payload=MemberUpdateRequest(status="suspended"),
            actor_membership=actor,
        )
        assert suspended.status == "suspended"

        # Actor has ROLES_ASSIGN only (NOT MEMBERS_MANAGE): role succeeds, status denied.
        monkeypatch.setattr(
            org_service,
            "role_has_permission",
            lambda _role, perm: perm == Permission.ROLES_ASSIGN,
        )
        with pytest.raises(AppError) as status_denied:
            update_organization_member(
                db,
                organization_id=uuid.UUID(org_id),
                membership_id=member_mid,
                payload=MemberUpdateRequest(status="active"),
                actor_membership=actor,
            )
        assert status_denied.value.status_code == 403
        promoted = update_organization_member(
            db,
            organization_id=uuid.UUID(org_id),
            membership_id=member_mid,
            payload=MemberUpdateRequest(role="viewer"),
            actor_membership=actor,
        )
        assert promoted.role == "viewer"
