# Nexus AI — Architecture & Security Notes

This document summarizes the **Milestone 2** architecture for **Nexus AI**, including **Security Remediation Phases 1 & 2** and post-audit integration cleanup.

## System Overview

```text
Browser (React + Vite :5173)
  │  Access token kept in JS memory only (Authorization: Bearer <jwt>)
  │  Refresh token in HttpOnly, SameSite=Lax cookie (/api/v1/auth)
  │  Non-sensitive localStorage hint (nexus_has_session="1", no tokens/PII)
  │  Multi-tab sync: Web Locks (nexus_auth_refresh) + BroadcastChannel (nexus_auth_sync)
  │  CSRF header (X-Nexus-CSRF: 1) sent on /auth/refresh and /auth/logout
  ▼
Vite Dev Proxy (/api → http://127.0.0.1:8000)
  ▼
FastAPI Backend (:8000)
  ├── Middleware: Validated X-Request-ID + Security Headers + API CSP + no-store + HSTS (prod HTTPS)
  ├── CORS: Explicit allowlist (credentials=true, X-Nexus-CSRF allowed; no wildcards in staging/prod)
  ├── CSRF Guard: X-Nexus-CSRF header + strict Origin / safe Referer allowlist
  ├── Error Handlers: Uniform JSON envelope (+ Retry-After on 429; Set-Cookie clear on 401 refresh)
  ├── Rate Limiter: Bounded LRU single-process sliding window (HMAC-hashed login email + IP + proxy trust)
  ├── Security: Argon2id + PyJWT HS256 (iss/aud) + SHA-256 refresh & invitation token digests
  ├── DB Layer: SQLAlchemy 2.x pooled engine (statement/lock timeouts) + Alembic (0001–0003)
  │     └── PostgreSQL 16 (Docker Compose, persistent volume, 127.0.0.1:5432)
  └── OllamaService (HTTPX, read-only GET /api/tags, sanitized errors; dev/test only)
```

## Entity Relationships & Migrations (`0001`–`0003`)

- `0001_initial_auth_tenancy`: `organizations`, `users`, `organization_memberships`, `refresh_tokens`.
- `0002_organization_invitations`: `organization_invitations` (single-use hashed consent flow).
- `0003_security_hardening_phase2`: `refresh_tokens.family_expires_at`, lowercase email and expiry `CHECK` constraints, and removal of 4 redundant single-column indexes covered by composite index prefixes.

```mermaid
erDiagram
    ORGANIZATION ||--o{ ORGANIZATION_MEMBERSHIP : has
    ORGANIZATION ||--o{ ORGANIZATION_INVITATION : issues
    USER ||--o{ ORGANIZATION_MEMBERSHIP : belongs_to
    USER ||--o{ REFRESH_TOKEN : owns
    ORGANIZATION o|--o{ USER : active_organization
    ORGANIZATION_MEMBERSHIP o|--o{ ORGANIZATION_INVITATION : pending_link
    REFRESH_TOKEN o|--o| REFRESH_TOKEN : replaced_by

    USER {
        uuid id PK
        string email UK "CHECK email = lower(email)"
        string password_hash
        string name
        string status "active | disabled"
        uuid active_organization_id FK
        timestamptz created_at
        timestamptz updated_at
    }
    ORGANIZATION {
        uuid id PK
        string name
        string slug UK
        timestamptz created_at
        timestamptz updated_at
    }
    ORGANIZATION_MEMBERSHIP {
        uuid id PK
        uuid user_id FK
        uuid organization_id FK
        string role "admin | member | viewer"
        string status "active | invited | suspended"
        timestamptz created_at
    }
    ORGANIZATION_INVITATION {
        uuid id PK
        uuid organization_id FK
        uuid membership_id FK
        string email "CHECK email = lower(email)"
        string role "admin | member | viewer"
        string token_hash UK "SHA-256 of 384-bit token"
        string status "pending | accepted | revoked | expired"
        uuid invited_by_user_id FK
        uuid accepted_by_user_id FK
        timestamptz expires_at "CHECK expires_at > created_at"
        timestamptz accepted_at
        timestamptz revoked_at
        timestamptz created_at
    }
    REFRESH_TOKEN {
        uuid id PK
        uuid user_id FK
        uuid family_id
        string token_hash UK "SHA-256 of 384-bit token"
        timestamptz expires_at "CHECK expires_at > created_at"
        timestamptz family_expires_at "CHECK family_expires_at >= expires_at"
        timestamptz revoked_at
        string revoked_reason
        uuid replaced_by_id FK
        timestamptz created_at
    }
```

## Global Lock Order

To prevent deadlocks and close read-committed snapshot races, multi-table transactions follow a strict subset of:

```text
Organization → OrganizationMembership → User → RefreshToken / OrganizationInvitation
```

## Authentication, Rotation, CSRF & Multi-Tab Lifecycle

1. **Register / Login:**
   - Passwords are hashed with **Argon2id** (`argon2-cffi`), never silently trimmed, and whitespace-only passwords are rejected.
   - Unknown emails, wrong passwords, and disabled accounts all perform Argon2 verification and return the identical `401 invalid_credentials` response.
   - Duplicate registration still executes Argon2id and returns a generic `400 registration_failed` (without email-verification delivery, new registrations still return `201`).
   - Short-lived JWT access tokens (`15m` default) include and validate `iss`, `aud` (`nexus-ai-api`), `sub` (UUID), `jti`, `iat`, `exp`, and `type == "access"`.
   - Opaque refresh tokens (`384` bits via `secrets.token_urlsafe(48)`) are stored solely as SHA-256 digests and sent via `HttpOnly`, `SameSite=Lax`, path-scoped (`/api/v1/auth`) cookies.
2. **Atomic Refresh Rotation & Absolute Family Lifetime:**
   - `POST /api/v1/auth/refresh` requires CSRF validation (`X-Nexus-CSRF: 1` + exact `Origin` or safe `Referer` fallback against `NEXUS_CORS_ORIGINS`).
   - Locks `User` → `RefreshToken` and consumes the token via a conditional atomic `UPDATE ... WHERE id = :id AND revoked_at IS NULL` checking `rowcount == 1`.
   - Preserves the original `family_expires_at` (`NEXUS_REFRESH_TOKEN_FAMILY_MAX_DAYS`, default `30d`) across every rotation; descendants never extend past the family boundary.
   - On any `401` refresh failure, the endpoint returns the standard JSON error envelope **with** the matching `Set-Cookie` deletion header (`Max-Age=0`), without affecting `403`/`429`/`409` responses.
   - Naturally expired tokens/families (`revoked_reason` in `expired`, `family_expired`) return `401 refresh_token_expired` without firing false replay alerts.
3. **Replay Detection & Bounded Cleanup:**
   - Re-presenting a previously rotated/revoked token revokes every unrevoked token in that `family_id` (`revoked_reason="replay_detected"`).
   - `cleanup_expired_refresh_tokens()` deletes bounded batches only when `family_expires_at <= now - retention_days`, or when `revoked_at <= now - retention_days AND family_expires_at <= now`. Revoked tokens are **never** purged while their family remains active.
4. **Logout:**
   - Requires CSRF validation and rate limiting, locks `User`, and atomically revokes the token family (`revoked_reason="logout"`).
   - On the frontend, `AuthContext.logout()` clears local state, removes the session hint, and broadcasts `{ type: "logout" }` **only after** server confirmation; failed server logouts preserve visible error feedback and never broadcast misleading cross-tab logouts.
5. **Multi-Tab Coordination & Anonymous Restore:**
   - `authTabSync.ts` uses Web Locks (`nexus_auth_refresh`) to serialize refreshes across tabs and `BroadcastChannel` (`nexus_auth_sync`) for zero-token `login`, `account_switch`, and `logout` events.
   - `refreshSession()` tracks `authEpoch` (cancelling queued refreshes invalidated while awaiting the lock) and verifies `data.user.id === expectedUserId` (clearing memory tokens on account mismatch so requests are never retried as another user).
   - First-time visitors without `localStorage["nexus_has_session"] = "1"` skip calling `POST /auth/refresh`. `403`/`429`/network failures during restoration keep the hint intact and display an explicit notice.

## Consent-Based Organization Invitations

1. Admins (`members:manage`) invite by email via `POST /api/v1/organizations/{id}/invitations` (legacy `POST .../members` delegates here). Both IP and per-user rate limits apply.
2. Response shape is identical whether or not an account exists for that email (zero account enumeration); `user_id`/`name`/`membership_id` are never returned.
3. Existing active users receive an `OrganizationMembership(status="invited")` row with **zero org access** until accepted; `GET /members` hides `invited` rows from everyone.
4. Invitation tokens are 384-bit CSPRNG values stored only as SHA-256 hashes. Raw tokens are returned once in `development`/`test` only and are always `null` in `staging`/`production` (never logged).
5. Acceptance (`POST /organizations/invitations/accept` or `/{id}/invitations/accept`) verifies authentication, token hash, optional org scope, expiry (`410`), and constant-time normalized email match (`403`), atomically consuming the token (`UPDATE ... WHERE status='pending'`).
6. Admins cannot bypass consent by patching an `invited` membership to `active` or changing its role (`409 invitation_pending`).

## Multi-Tenancy, RBAC Matrix & Security Boundaries

All organization endpoints verify active membership directly against `organization_memberships` in PostgreSQL. Client-supplied `organization_id` values and JWT `org_id` hints are never trusted on their own.

| Permission | `viewer` | `member` | `admin` |
|---|:---:|:---:|:---:|
| `org:read` | ✓ | ✓ | ✓ |
| `members:read` | ✓ | ✓ | ✓ |
| `knowledge:read` | ✓ | ✓ | ✓ |
| `knowledge:write` | — | ✓ | ✓ |
| `org:update` | — | — | ✓ |
| `members:manage` | — | — | ✓ |
| `members:remove` | — | — | ✓ |
| `roles:assign` | — | — | ✓ |

- `PATCH /organizations/{id}/members/{mid}` enforces `roles:assign` for `role` changes and `members:manage` for `status` changes separately.
- Allowed status transitions: `active <-> suspended` only (`invited` immutable via `PATCH`; `active/suspended -> invited` rejected with `400`).
- `GET /organizations/{id}/members` hides `suspended` members from `member`/`viewer` callers; admins (`members:manage`) see a `Suspended` badge and a **Reactivate** action.
- Last-admin protection locks the parent `Organization` row and counts only memberships where `role='admin' AND status='active' AND users.status='active'`.
- Auto-generated organization slug collisions retry safely via bounded `SAVEPOINT` loops (`MAX_SLUG_ATTEMPTS = 10`).

## Production Security Headers, Diagnostics & Rate Limiting

- **Headers:** API emits `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: strict-origin-when-cross-origin`, `Permissions-Policy`, strict API CSP (`default-src 'none'; frame-ancestors 'none'; base-uri 'none'`), `Cache-Control: no-store` on `/api/v1/*`, and `Strict-Transport-Security` only in `staging`/`production` over HTTPS (respecting `NEXUS_TRUSTED_PROXIES`). Production static web servers serving `frontend/dist/` must emit HTTP framing headers (`frame-ancestors 'none'` / `X-Frame-Options: DENY`), `X-Content-Type-Options: nosniff`, `Referrer-Policy`, and `Strict-Transport-Security`.
- **Diagnostics:** `/docs`, `/redoc`, `/openapi.json`, `/api/v1/health/db`, and `/api/v1/health/ollama` return `404` in `staging`/`production`. `GET /api/v1/health` returns minimal metadata (`status`, `app_name`, `version`, `timestamp`); the frontend dashboard disables DB/Ollama probes when `environment` is absent or non-dev/test. Ollama responses omit internal URLs and raw exception messages.
- **Rate Limiter:** Single-process bounded `OrderedDict` LRU (`NEXUS_AUTH_RATE_LIMIT_MAX_KEYS`) with O(1) amortized head eviction, fail-closed saturation, HMAC-SHA256 keyed email hashing, layered login throttling (`login_pair` + `login_acct` before `login_ip`), and explicit right-to-left `NEXUS_TRUSTED_PROXIES` parsing.

## Deferred to Later Milestones

- Document upload, parsing, and chunking pipelines
- Embeddings, vector storage (ChromaDB / pgvector), and RAG orchestration
- Chat UI and streaming LLM generation
- Shared distributed rate limiting (e.g., Redis) for multi-worker deployments
- Email verification & invitation email delivery integration
- Scheduled refresh-token cleanup job invoking `cleanup_expired_refresh_tokens()`
- Short-lived access-token denylist / `token_version` for immediate pre-expiry logout revocation
