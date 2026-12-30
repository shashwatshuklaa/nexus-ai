# Nexus AI — Enterprise AI Knowledge Assistant

**Nexus AI** is a local-first, enterprise-grade AI knowledge assistant built around Retrieval-Augmented Generation (RAG).

This repository currently implements **Milestone 2** (including Security Remediation Phases 1 & 2): PostgreSQL persistence via Docker Compose & Alembic (`0001`–`0003`), Argon2id authentication with short-lived JWT access tokens (`aud`/`iss` verified), atomic refresh-token rotation with absolute family lifetime and replay detection, CSRF protection, bounded in-memory rate limiting, multi-tenant organizations with consent-based invitations, separated server-side RBAC, and integrated React authentication/workspace views with multi-tab synchronization.

> **Out of scope in Milestone 2:** document upload/ingestion, embeddings, vector storage, chat UI, and RAG orchestration.

---

## Architecture Overview

```text
Nexus/
├── docker-compose.yml             # Local PostgreSQL 16 (loopback + persistent volume)
├── backend/
│   ├── alembic.ini
│   ├── alembic/
│   │   ├── env.py                 # Reads NEXUS_DATABASE_URL dynamically
│   │   └── versions/
│   │       ├── 0001_initial_auth_tenancy.py
│   │       ├── 0002_organization_invitations.py
│   │       └── 0003_security_hardening_phase2.py
│   ├── app/
│   │   ├── api/
│   │   │   ├── deps.py            # JWT auth, CSRF, rate limit, tenant & RBAC deps
│   │   │   └── v1/
│   │   │       ├── auth.py        # register, login, refresh, logout, me
│   │   │       ├── health.py      # /health (minimal in prod); /db & /ollama (dev/test)
│   │   │       ├── organizations.py # org CRUD, switch, invitations, members & roles
│   │   │       └── router.py
│   │   ├── core/
│   │   │   ├── config.py          # pydantic-settings (+ strict staging/prod guards)
│   │   │   ├── csrf.py            # X-Nexus-CSRF + Origin/Referer allowlist check
│   │   │   ├── errors.py          # Structured JSON errors (+ Retry-After)
│   │   │   ├── logging.py         # Text / JSON structured logging
│   │   │   ├── permissions.py     # Roles & RBAC permission matrix
│   │   │   ├── rate_limit.py      # Bounded LRU in-memory rate limiter (single-process)
│   │   │   └── security.py        # Argon2id, PyJWT (iss/aud), SHA-256 token digests
│   │   ├── db/
│   │   │   ├── base.py            # DeclarativeBase + naming conventions
│   │   │   └── session.py         # Pooled engine (+ timeouts), session dep, DB probe
│   │   ├── models/
│   │   │   └── entities.py        # Organization, User, Membership, RefreshToken, Invitation
│   │   ├── schemas/               # Pydantic v2 contracts
│   │   ├── services/              # Auth, Organization/Invitation/RBAC, Ollama logic
│   │   └── main.py                # Security headers, CSP, conditional HSTS, request ID
│   ├── tests/                     # App, auth, RBAC, Postgres concurrency, Phase 2 security
│   └── pyproject.toml
├── frontend/
│   ├── src/
│   │   ├── api/                   # Typed client w/ in-memory JWT, CSRF, Web Locks & tests
│   │   ├── components/            # AuthPage, OrganizationWorkspace, ServiceCard, StatusBadge
│   │   ├── context/AuthContext.tsx # Multi-tab sync, session hint, safe logout handling
│   │   ├── state/                 # authHelpers.ts, authTabSync.ts + unit tests
│   │   └── App.tsx
│   ├── vite.config.ts             # Dev proxy + build-time strict CSP injection
│   └── package.json
├── docs/
│   └── architecture.md            # ER diagram, auth/invitation/CSRF lifecycles, RBAC matrix
├── .env.example
└── .gitignore
```

See [docs/architecture.md](docs/architecture.md) for the entity-relationship diagram, refresh-token rotation and replay invariants, invitation lifecycle, CSRF rules, multi-tab coordination, and RBAC permission matrix.

---

## Prerequisites

- **Python** `>=3.11,<3.14` (project venv at `backend/.venv`, managed by `uv`)
- **[uv](https://docs.astral.sh/uv/)** `>=0.5`
- **Node.js** `>=22` and **npm** `>=10`
- **Docker** + **Docker Compose** plugin (for local PostgreSQL 16)
- *(Optional)* **Ollama** running locally on `http://127.0.0.1:11434`

No Redis, GPU, PyTorch, or paid API keys are required.

---

## Environment Configuration

Copy `.env.example` to `.env` and replace the placeholder database password and JWT secret:

```bash
cp .env.example .env
# Generate a strong JWT secret:
python3 -c "import secrets; print(secrets.token_urlsafe(48))"
```

Key variables:
- **PostgreSQL / DB:** `POSTGRES_USER`, `POSTGRES_PASSWORD`, `POSTGRES_DB`, `POSTGRES_PORT`, `NEXUS_DATABASE_URL`, `NEXUS_DB_POOL_SIZE`, `NEXUS_DB_MAX_OVERFLOW`, `NEXUS_DB_POOL_TIMEOUT_SECONDS`, `NEXUS_DB_POOL_RECYCLE_SECONDS`, `NEXUS_DB_STATEMENT_TIMEOUT_MS` (`10000`), `NEXUS_DB_LOCK_TIMEOUT_MS` (`5000`).
- **JWT & Sessions:** `NEXUS_JWT_SECRET_KEY` (`>= 32` chars; placeholders/low-entropy rejected in `staging`/`production`), `NEXUS_JWT_ALGORITHM` (`HS256`), `NEXUS_JWT_ISSUER` (`nexus-ai`), `NEXUS_JWT_AUDIENCE` (`nexus-ai-api`), `NEXUS_ACCESS_TOKEN_EXPIRE_MINUTES` (`15`), `NEXUS_REFRESH_TOKEN_EXPIRE_DAYS` (`7`), `NEXUS_REFRESH_TOKEN_FAMILY_MAX_DAYS` (`30`, must be `>=` refresh expiry).
- **Cookies, CSRF & Invitations:** `NEXUS_COOKIE_NAME`, `NEXUS_COOKIE_SECURE` (`false` in local dev, **must be `true`** in `staging`/`production`), `NEXUS_COOKIE_SAMESITE` (`lax`; `none` requires `secure=true`), `NEXUS_COOKIE_DOMAIN`, `NEXUS_CSRF_HEADER_NAME` (`X-Nexus-CSRF`), `NEXUS_CSRF_HEADER_VALUE` (`1`), `NEXUS_INVITATION_EXPIRE_DAYS` (`7`).
- **CORS, Proxies & HSTS:** `NEXUS_CORS_ORIGINS` (must be explicit `https://` origins in `staging`/`production`; no loopback in `production`), `NEXUS_TRUSTED_PROXIES` (empty by default; forwarded headers are ignored unless the immediate peer IP matches), `NEXUS_ENABLE_HSTS` (`true`; emitted only in `staging`/`production` over HTTPS).
- **Rate Limiting (single-process in-memory):** `NEXUS_AUTH_RATE_LIMIT_ENABLED`, `NEXUS_AUTH_RATE_LIMIT_MAX_REQUESTS` (`20`), `NEXUS_AUTH_LOGIN_ACCOUNT_MAX_REQUESTS` (`10`), `NEXUS_AUTH_RATE_LIMIT_WINDOW_SECONDS` (`60`), `NEXUS_AUTH_RATE_LIMIT_MAX_KEYS` (`10000`).
- **Ollama:** `NEXUS_OLLAMA_BASE_URL`, `NEXUS_OLLAMA_TIMEOUT_SECONDS` (diagnostics enabled in `development`/`test` only).
- **Frontend:** `VITE_API_BASE_URL` (leave empty in dev to use Vite's `/api` proxy).

Never commit `.env` or real secrets.

---

## Security & Operational Notes

### CSRF Requirements for Manual Requests (`curl` / Scripts)
`POST /api/v1/auth/refresh` and `POST /api/v1/auth/logout` are cookie-authenticated state-changing endpoints protected by CSRF validation in **all** environments. Manual calls must include:
- Header `X-Nexus-CSRF: 1` (matching `NEXUS_CSRF_HEADER_NAME`/`NEXUS_CSRF_HEADER_VALUE`), **and**
- A trusted `Origin` header matching `NEXUS_CORS_ORIGINS` (e.g., `Origin: http://localhost:5173`), or a trusted `Referer` when `Origin` is absent.

```bash
curl -X POST http://127.0.0.1:8000/api/v1/auth/refresh \
  -H "Origin: http://localhost:5173" \
  -H "X-Nexus-CSRF: 1" \
  -b cookies.txt -c cookies.txt
```

### Consent-Based Organization Invitations
- Administrators invite users by email via `POST /api/v1/organizations/{id}/invitations` (legacy `POST .../members` delegates to the same flow).
- Existing users remain `invited` with **zero organization access** until they explicitly accept using the single-use hashed token (`POST /api/v1/organizations/invitations/accept` or `/{id}/invitations/accept`).
- Raw invitation tokens are returned **once** in `development`/`test` only (always `null` in `staging`/`production`, never logged). No paid email provider is required for local dev.

### Multi-Tab Authentication Synchronization
- The frontend stores access tokens **only in JS memory** and uses a non-sensitive `localStorage` flag (`nexus_has_session = "1"`, no tokens or PII) to avoid unnecessary `/auth/refresh` calls for first-time unauthenticated visitors.
- Simultaneous tab refreshes are serialized with the Web Locks API (`navigator.locks`), and `BroadcastChannel` propagates `login`, `account_switch`, and `logout` events across tabs without broadcasting tokens.
- A failed server logout never clears the local session silently or emits misleading cross-tab logout broadcasts.

### Production Documentation, Diagnostics & Static Headers
- In `staging`/`production`, `/docs`, `/redoc`, `/openapi.json`, `/api/v1/health/db`, and `/api/v1/health/ollama` are disabled (`404`), and `GET /api/v1/health` returns minimal liveness metadata (`status`, `app_name`, `version`, `timestamp`). The React dashboard detects this and displays a neutral **Disabled** state instead of calling disabled probes.
- The backend emits `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy`, `Permissions-Policy`, strict API CSP, `Cache-Control: no-store` on `/api/v1/*`, and conditional `Strict-Transport-Security`.
- The production frontend build (`frontend/dist/`) injects a build-time CSP `<meta>` tag. Your production static web server / reverse proxy serving `frontend/dist/` **must also** send HTTP response headers: `X-Frame-Options: DENY` (or CSP `frame-ancestors 'none'`), `X-Content-Type-Options: nosniff`, `Referrer-Policy: strict-origin-when-cross-origin`, and `Strict-Transport-Security` over HTTPS.

---

## Database Operations (Docker Compose + Alembic)

### Start / Stop PostgreSQL

```bash
docker compose up -d postgres
docker compose ps
docker compose down          # keeps persistent volume `nexus_postgres_data`
```

### Run Migrations (`0001` → `0002` → `0003`)

```bash
cd backend
.venv/bin/alembic upgrade head
.venv/bin/alembic current
.venv/bin/alembic check          # verify models match migrations
.venv/bin/alembic downgrade base # rollback (destructive to tables)
```

### Backup & Restore (Paired PostgreSQL + Uploaded Documents)

Use `python -m app.backup` to back up and restore PostgreSQL (`database.dump`) and `NEXUS_DOCUMENT_STORAGE_DIR` (`uploads.tar.gz`) together with a SHA-256 `manifest.json` (`0700` dir / `0600` files). Pause API and worker writes for strict point-in-time consistency.

```bash
cd backend

# Create paired backup (Docker Compose PostgreSQL container)
.venv/bin/python -m app.backup create \
  --docker-container nexus-postgres \
  --output-dir ../backups \
  --label pre-upgrade

# Verify manifest checksums, archive safety, and pg_restore TOC
.venv/bin/python -m app.backup verify \
  --backup-dir ../backups/nexus-backup-<timestamp>-pre-upgrade \
  --docker-container nexus-postgres

# Restore into an EMPTY database and EMPTY storage dir (requires --confirm-restore)
.venv/bin/python -m app.backup restore \
  --backup-dir ../backups/nexus-backup-<timestamp>-pre-upgrade \
  --docker-container nexus-postgres \
  --storage-dir ../data/uploads \
  --confirm-restore
```

If restoring into a non-empty database or upload directory, pass `--allow-non-empty-db` and/or `--allow-non-empty-storage` explicitly. If `pg_dump`/`pg_restore` are installed locally, omit `--docker-container` and supply `NEXUS_DATABASE_URL` (or `--database-url`).

### Maintenance Operations (`ops.py`)

```bash
cd backend
.venv/bin/python -m app.ops reconcile-storage --grace-seconds 3600         # dry-run
.venv/bin/python -m app.ops reconcile-storage --grace-seconds 3600 --apply # remove expired orphans & deleted-org dirs
.venv/bin/python -m app.ops cleanup-tokens --retention-days 30
.venv/bin/python -m app.ops cleanup-jobs --retention-days 30
```

---

## Running the Application

### Backend

```bash
cd backend
env -u VIRTUAL_ENV uv sync
.venv/bin/alembic upgrade head
.venv/bin/uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Interactive OpenAPI docs (development/test only): `http://127.0.0.1:8000/docs`

### Frontend

```bash
cd frontend
npm install
npm run dev
```

Open `http://127.0.0.1:5173`.

---

## Testing & Verification

### Backend (SQLite unit tests — default)

```bash
cd backend
.venv/bin/pytest -v
.venv/bin/ruff check .
.venv/bin/ruff format --check .
```

### Backend (PostgreSQL integration + concurrency tests)

```bash
cd backend
NEXUS_TEST_DATABASE_URL="postgresql+psycopg://nexus:<password>@127.0.0.1:5432/nexus_ai" .venv/bin/pytest -v
```

### Frontend

```bash
cd frontend
npm run typecheck
npm test
npm run build
```
