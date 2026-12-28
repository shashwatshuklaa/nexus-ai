"""Tests for auth, Argon2, JWT, atomic rotation, cookie clearing, replay, and CSRF."""

import uuid
from datetime import UTC, datetime, timedelta

import jwt
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.security import create_access_token, hash_refresh_token, verify_password
from app.db.base import Base
from app.main import create_app
from app.models.entities import RefreshToken, User

CSRF_HEADERS = {
    "Origin": "http://localhost:5173",
    "X-Nexus-CSRF": "1",
}


def _assert_cookie_cleared(
    set_cookie_header: str | None, name: str = "nexus_refresh_token"
) -> None:
    assert set_cookie_header is not None, "Expected Set-Cookie deletion header"
    lowered = set_cookie_header.lower()
    assert f"{name.lower()}=" in lowered
    assert "max-age=0" in lowered
    assert "httponly" in lowered
    assert "path=/api/v1/auth" in lowered
    assert "samesite=lax" in lowered


def _register(
    client: TestClient,
    *,
    email: str = "alice@example.com",
    password: str = "StrongPass!123",
    name: str = "Alice Example",
    organization_name: str | None = "Alice Org",
) -> dict:
    payload: dict[str, str] = {"email": email, "password": password, "name": name}
    if organization_name is not None:
        payload["organization_name"] = organization_name
    resp = client.post("/api/v1/auth/register", json=payload)
    assert resp.status_code == 201, resp.text
    return resp.json()


def test_register_hashes_password_and_normalizes_email(client: TestClient) -> None:
    session_data = _register(client, email="  Alice@Example.COM  ")
    assert session_data["user"]["email"] == "alice@example.com"
    assert session_data["token_type"] == "bearer"
    assert "password_hash" not in session_data["user"]
    assert len(session_data["organizations"]) == 1
    assert session_data["organizations"][0]["role"] == "admin"

    # Refresh cookie must be set HttpOnly and never exposed in JSON body.
    assert "refresh_token" not in session_data
    set_cookie = client.cookies.get("nexus_refresh_token")
    assert set_cookie is not None

    session_factory = client.app.state.session_factory
    with session_factory() as db:
        user = db.scalar(select(User).where(User.email == "alice@example.com"))
        assert user is not None
        assert user.password_hash.startswith("$argon2")
        assert user.password_hash != "StrongPass!123"
        assert verify_password("StrongPass!123", user.password_hash) is True

        stored_token = db.scalar(select(RefreshToken).where(RefreshToken.user_id == user.id))
        assert stored_token is not None
        assert stored_token.token_hash != set_cookie
        assert stored_token.token_hash == hash_refresh_token(set_cookie)


def test_duplicate_email_registration_rejected(client: TestClient) -> None:
    _register(client, email="dup@example.com")
    duplicate = client.post(
        "/api/v1/auth/register",
        json={"email": "DUP@example.com", "password": "AnotherPass!123", "name": "Dup User"},
    )
    assert duplicate.status_code == 400
    assert duplicate.json()["error"]["code"] == "registration_failed"
    assert "already exists" not in duplicate.text.lower()


def test_login_success_and_generic_failure(client: TestClient) -> None:
    _register(client, email="bob@example.com", password="CorrectHorse!1")

    wrong_email = client.post(
        "/api/v1/auth/login",
        json={"email": "nobody@example.com", "password": "CorrectHorse!1"},
    )
    wrong_pass = client.post(
        "/api/v1/auth/login",
        json={"email": "bob@example.com", "password": "WrongPassword!9"},
    )

    assert wrong_email.status_code == 401
    assert wrong_pass.status_code == 401
    assert wrong_email.json()["error"]["code"] == wrong_pass.json()["error"]["code"]
    assert wrong_email.json()["error"]["message"] == wrong_pass.json()["error"]["message"]

    ok = client.post(
        "/api/v1/auth/login",
        json={"email": "BOB@example.com", "password": "CorrectHorse!1"},
    )
    assert ok.status_code == 200
    assert ok.json()["user"]["email"] == "bob@example.com"


def test_me_requires_valid_non_expired_jwt(
    client: TestClient,
    test_settings: Settings,
) -> None:
    no_auth = client.get("/api/v1/auth/me")
    assert no_auth.status_code == 401
    assert no_auth.json()["error"]["code"] == "not_authenticated"

    bad_jwt = client.get("/api/v1/auth/me", headers={"Authorization": "Bearer not-a-jwt"})
    assert bad_jwt.status_code == 401
    assert bad_jwt.json()["error"]["code"] == "invalid_access_token"

    session_data = _register(client, email="jwt@example.com")
    user_id = session_data["user"]["id"]

    # Wrong signing secret rejected.
    forged = jwt.encode(
        {
            "sub": user_id,
            "type": "access",
            "iss": test_settings.jwt_issuer,
            "aud": test_settings.jwt_audience,
            "jti": "fake-jti",
            "iat": int(datetime.now(UTC).timestamp()),
            "exp": int((datetime.now(UTC) + timedelta(minutes=5)).timestamp()),
        },
        "wrong-secret-key-with-sufficient-length-0123456789",
        algorithm="HS256",
    )
    forged_resp = client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {forged}"})
    assert forged_resp.status_code == 401
    assert forged_resp.json()["error"]["code"] == "invalid_access_token"

    # Expired token rejected.
    expired, _ = create_access_token(
        user_id=uuid.UUID(user_id),
        settings=test_settings,
        expires_delta=timedelta(seconds=-10),
    )
    expired_resp = client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {expired}"})
    assert expired_resp.status_code == 401
    assert expired_resp.json()["error"]["code"] == "access_token_expired"

    # Valid token accepted.
    valid_resp = client.get(
        "/api/v1/auth/me",
        headers={"Authorization": f"Bearer {session_data['access_token']}"},
    )
    assert valid_resp.status_code == 200
    assert valid_resp.json()["user"]["email"] == "jwt@example.com"


def test_refresh_token_rotation_and_replay_detection(client: TestClient) -> None:
    _register(client, email="rot@example.com")
    token_1 = client.cookies.get("nexus_refresh_token")
    assert token_1 is not None

    # First rotation succeeds and returns a new cookie value.
    rot_1 = client.post("/api/v1/auth/refresh", headers=CSRF_HEADERS)
    assert rot_1.status_code == 200
    token_2 = client.cookies.get("nexus_refresh_token")
    assert token_2 is not None
    assert token_2 != token_1

    # Replaying the old (already rotated) token MUST fail, clear cookie, AND revoke token_2!
    client.cookies.set("nexus_refresh_token", token_1, path="/api/v1/auth")
    replay = client.post("/api/v1/auth/refresh", headers=CSRF_HEADERS)
    assert replay.status_code == 401
    assert replay.json()["error"]["code"] == "refresh_token_reused"
    _assert_cookie_cleared(replay.headers.get("set-cookie"))

    # Now even the newest descendant token_2 must be rejected and clear the cookie.
    client.cookies.set("nexus_refresh_token", token_2, path="/api/v1/auth")
    after_replay = client.post("/api/v1/auth/refresh", headers=CSRF_HEADERS)
    assert after_replay.status_code == 401
    assert after_replay.json()["error"]["code"] == "refresh_token_reused"
    _assert_cookie_cleared(after_replay.headers.get("set-cookie"))


def test_refresh_clears_cookie_on_all_401_cases_and_handles_expired_without_false_replay(
    client: TestClient,
) -> None:
    # 1. Missing refresh token.
    missing = client.post("/api/v1/auth/refresh", headers=CSRF_HEADERS)
    assert missing.status_code == 401
    assert missing.json()["error"]["code"] == "missing_refresh_token"
    _assert_cookie_cleared(missing.headers.get("set-cookie"))

    # 2. Invalid/unknown refresh token.
    client.cookies.set("nexus_refresh_token", "invalid-token-value", path="/api/v1/auth")
    invalid = client.post("/api/v1/auth/refresh", headers=CSRF_HEADERS)
    assert invalid.status_code == 401
    assert invalid.json()["error"]["code"] == "invalid_refresh_token"
    _assert_cookie_cleared(invalid.headers.get("set-cookie"))
    client.cookies.clear()

    # 3. Expired refresh token re-presented twice must stay `refresh_token_expired` (no replay!).
    _register(client, email="exp@example.com")
    exp_cookie = client.cookies.get("nexus_refresh_token")
    assert exp_cookie is not None

    session_factory = client.app.state.session_factory
    with session_factory() as db:
        token = db.scalar(
            select(RefreshToken).where(RefreshToken.token_hash == hash_refresh_token(exp_cookie))
        )
        assert token is not None
        token.created_at = datetime.now(UTC) - timedelta(seconds=60)
        token.expires_at = datetime.now(UTC) - timedelta(seconds=10)
        db.commit()

    exp_1 = client.post("/api/v1/auth/refresh", headers=CSRF_HEADERS)
    assert exp_1.status_code == 401
    assert exp_1.json()["error"]["code"] == "refresh_token_expired"
    _assert_cookie_cleared(exp_1.headers.get("set-cookie"))

    # Re-presenting the same expired token must NOT trigger refresh_token_reused.
    client.cookies.clear()
    client.cookies.set("nexus_refresh_token", exp_cookie, path="/api/v1/auth")
    exp_2 = client.post("/api/v1/auth/refresh", headers=CSRF_HEADERS)
    assert exp_2.status_code == 401
    assert exp_2.json()["error"]["code"] == "refresh_token_expired"
    _assert_cookie_cleared(exp_2.headers.get("set-cookie"))

    with session_factory() as db:
        token = db.scalar(
            select(RefreshToken).where(RefreshToken.token_hash == hash_refresh_token(exp_cookie))
        )
        assert token is not None
        assert token.revoked_reason == "expired"

    # 4. Disabled user attempting refresh clears cookie and revokes family.
    client.cookies.clear()
    _register(client, email="disabled@example.com")
    dis_cookie = client.cookies.get("nexus_refresh_token")
    assert dis_cookie is not None
    with session_factory() as db:
        user = db.scalar(select(User).where(User.email == "disabled@example.com"))
        assert user is not None
        user.status = "disabled"
        db.commit()

    dis_resp = client.post("/api/v1/auth/refresh", headers=CSRF_HEADERS)
    assert dis_resp.status_code == 401
    assert dis_resp.json()["error"]["code"] == "account_inactive"
    _assert_cookie_cleared(dis_resp.headers.get("set-cookie"))


def test_logout_revokes_refresh_token_and_clears_cookie(client: TestClient) -> None:
    _register(client, email="logout@example.com")
    old_cookie = client.cookies.get("nexus_refresh_token")
    assert old_cookie is not None

    logout_resp = client.post("/api/v1/auth/logout", headers=CSRF_HEADERS)
    assert logout_resp.status_code == 200
    assert logout_resp.json()["logged_out"] is True
    _assert_cookie_cleared(logout_resp.headers.get("set-cookie"))

    # Attempting to reuse the pre-logout token must fail and clear cookie.
    client.cookies.set("nexus_refresh_token", old_cookie, path="/api/v1/auth")
    reuse = client.post("/api/v1/auth/refresh", headers=CSRF_HEADERS)
    assert reuse.status_code == 401
    assert reuse.json()["error"]["code"] == "refresh_token_reused"
    _assert_cookie_cleared(reuse.headers.get("set-cookie"))

    session_factory = client.app.state.session_factory
    db: Session
    with session_factory() as db:
        record = db.scalar(
            select(RefreshToken).where(RefreshToken.token_hash == hash_refresh_token(old_cookie))
        )
        assert record is not None
        assert record.revoked_at is not None
        assert record.revoked_reason == "logout"


def test_csrf_protects_refresh_and_logout(client: TestClient) -> None:
    _register(client, email="csrf@example.com")
    cookie = client.cookies.get("nexus_refresh_token")
    assert cookie is not None

    for endpoint in ("/api/v1/auth/refresh", "/api/v1/auth/logout"):
        # Missing CSRF header.
        r1 = client.post(endpoint, headers={"Origin": "http://localhost:5173"})
        assert r1.status_code == 403
        assert r1.json()["error"]["code"] == "csrf_header_invalid"
        assert r1.headers.get("set-cookie") is None

        # Wrong CSRF header value.
        r2 = client.post(
            endpoint,
            headers={"Origin": "http://localhost:5173", "X-Nexus-CSRF": "0"},
        )
        assert r2.status_code == 403
        assert r2.json()["error"]["code"] == "csrf_header_invalid"
        assert r2.headers.get("set-cookie") is None

        # Missing Origin and Referer.
        r3 = client.post(endpoint, headers={"X-Nexus-CSRF": "1"})
        assert r3.status_code == 403
        assert r3.json()["error"]["code"] == "csrf_origin_missing"
        assert r3.headers.get("set-cookie") is None

        # Untrusted/spoofed Origins.
        for bad_origin in (
            "null",
            "https://evil.example.com",
            "http://localhost:5173.evil.com",
            "http://evil.localhost:5173",
            "http://localhost:5173/extra-path",
            "http://user:pass@localhost:5173",
        ):
            rb = client.post(
                endpoint,
                headers={"Origin": bad_origin, "X-Nexus-CSRF": "1"},
            )
            assert rb.status_code == 403, f"Expected 403 for Origin={bad_origin!r}"
            assert rb.json()["error"]["code"] == "csrf_origin_denied"
            assert rb.headers.get("set-cookie") is None

        # Untrusted Origin MUST NOT fall back to a trusted Referer.
        r_no_fallback = client.post(
            endpoint,
            headers={
                "Origin": "https://evil.example.com",
                "Referer": "http://localhost:5173/dashboard",
                "X-Nexus-CSRF": "1",
            },
        )
        assert r_no_fallback.status_code == 403
        assert r_no_fallback.json()["error"]["code"] == "csrf_origin_denied"

        # Invalid Referer when Origin is absent.
        r_bad_ref = client.post(
            endpoint,
            headers={"Referer": "https://evil.example.com/page", "X-Nexus-CSRF": "1"},
        )
        assert r_bad_ref.status_code == 403
        assert r_bad_ref.json()["error"]["code"] == "csrf_origin_denied"

    # Safe Referer fallback (Origin absent, trusted Referer + valid CSRF header) succeeds.
    ok_ref = client.post(
        "/api/v1/auth/refresh",
        headers={"Referer": "http://127.0.0.1:5173/dashboard", "X-Nexus-CSRF": "1"},
    )
    assert ok_ref.status_code == 200

    # Valid Origin + valid CSRF header succeeds on logout.
    ok_logout = client.post("/api/v1/auth/logout", headers=CSRF_HEADERS)
    assert ok_logout.status_code == 200
    _assert_cookie_cleared(ok_logout.headers.get("set-cookie"))


def test_auth_rate_limiting_returns_429(test_settings: Settings) -> None:
    tight = test_settings.model_copy(
        update={
            "auth_rate_limit_enabled": True,
            "auth_rate_limit_max_requests": 2,
            "auth_rate_limit_window_seconds": 60,
        }
    )
    app = create_app(settings=tight)
    Base.metadata.create_all(bind=app.state.db_engine)
    try:
        with TestClient(app) as client:
            for _ in range(2):
                r = client.post(
                    "/api/v1/auth/login",
                    json={"email": "x@example.com", "password": "wrong"},
                )
                assert r.status_code == 401

            blocked = client.post(
                "/api/v1/auth/login",
                json={"email": "x@example.com", "password": "wrong"},
            )
            assert blocked.status_code == 429
            assert blocked.json()["error"]["code"] == "rate_limit_exceeded"
            assert blocked.headers.get("Retry-After") is not None
    finally:
        Base.metadata.drop_all(bind=app.state.db_engine)
