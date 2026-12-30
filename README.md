# Nexus AI — Enterprise AI Knowledge Assistant

**Nexus AI** is a local-first, multi-tenant enterprise AI knowledge assistant built around Retrieval-Augmented Generation (RAG) with PostgreSQL (`pgvector` + GIN full-text search) and local Ollama models — zero paid APIs, zero Redis, CPU-friendly.

This repository implements **Milestones 1–4** (through **Phase 4D**):

- **M1:** FastAPI + React/TypeScript/Vite/Tailwind foundation and local Ollama connectivity.
- **M2 + Security Remediation 1–2:** PostgreSQL 16 + Alembic, Argon2id auth, short-lived JWTs (`iss`/`aud`), atomic refresh rotation with absolute family lifetime and replay detection, CSRF protection, bounded LRU rate limiting, consent-based organization invitations, separated RBAC, and multi-tab auth synchronization.
- **M3 (3A–3E):** `pgvector/pgvector:pg16` schema, safe local UUID filesystem storage, streaming validation, isolated PDF/DOCX/TXT/MD extraction & chunking, PostgreSQL job queue worker (`SKIP LOCKED`), tenant-scoped vector retrieval + grounded citations, and React Knowledge Workspace / Ask Nexus UI.
- **M4 (4A–4D):** Ingestion concurrency hardening & composite tenant FKs (`0005`), subprocess parser resource limits, worker lease renewal & recovery, `reconcile-storage`, paired backups/restore (`app.backup`), RAG evaluation harness & hybrid FTS+RRF (`0006`) with `nomic-embed-text` task prefixes & `app.ops reindex`, structured correlation logging, lightweight metrics, readiness probe, visibility-aware polling, Playwright browser E2E tests, and updated documentation.

---

## Repository Layout

```text
Nexus/
├── docker-compose.yml              # Local pgvector/pgvector:pg16 (loopback + persistent volume)
├── backend/
│   ├── alembic.ini
│   ├── alembic/
│   │   ├── env.py                  # Dynamic DB URL + managed PG-only GIN index exclusions
│   │   └── versions/
│   │       ├── 0001_initial_auth_tenancy.py
│   │       ├── 0002_organization_invitations.py
│   │       ├── 0003_security_hardening_phase2.py
│   │       ├── 0004_documents_pgvector.py
│   │       ├── 0005_phase4a_integrity.py
│   │       └── 0006_rag_hybrid_fts.py
│   ├── app/
│   │   ├── api/v1/                 # auth, health, organizations, documents, rag
│   │   ├── core/                   # config, csrf, errors, logging, metrics, permissions, rate_limit, security
│   │   ├── db/                     # SQLAlchemy 2.x base & pooled session engine (+ timeouts)
│   │   ├── models/entities.py      # Organization, User, Membership, RefreshToken, Invitation, Document, DocumentChunk, IngestionJob
│   │   ├── schemas/                # Pydantic v2 request/response contracts
│   │   ├── services/               # auth, organizations, storage, document_validation, extraction, chunking, documents, ingestion, ollama, rag
│   │   ├── main.py                 # Security headers, correlation ContextVar, metrics, conditional HSTS
│   │   ├── worker.py               # Standalone ingestion worker with leases, heartbeat & graceful shutdown
│   │   ├── ops.py                  # reconcile-storage, cleanup-tokens, cleanup-jobs, reindex
│   │   └── backup.py               # Paired PostgreSQL + uploads backup, verify & restore CLI
│   ├── evals/                      # dataset.json (v1.1.0), metrics.py, run_eval.py, benchmark_scale.py, e2e_server.py
│   └── tests/                      # SQLite + PostgreSQL/pgvector unit, concurrency, security, RAG & observability tests
├── frontend/
│   ├── e2e/nexus.spec.ts           # Playwright browser E2E suite (system Chrome)
│   ├── playwright.config.ts
│   ├── src/
│   │   ├── api/                    # Typed client (in-memory JWT, CSRF, Web Locks, upload progress)
│   │   ├── components/             # AuthPage, OrganizationWorkspace, KnowledgeWorkspace, AskNexusPanel, DocumentDetailDialog
│   │   ├── context/AuthContext.tsx # Multi-tab sync, session hint, safe logout
│   │   └── state/                  # authHelpers, authTabSync, knowledgeHelpers + unit tests
│   └── vite.config.ts              # Dev proxy (/api -> 127.0.0.1:8000) + build-time CSP injection
├── docs/architecture.md            # Deep architecture, ER diagram, lock order, RAG & ops guide
└── .env.example
```

See [docs/architecture.md](docs/architecture.md) for full architecture, security invariants, lock ordering, RBAC matrix, RAG evaluation metrics, and operational design.

---

## Prerequisites

- **Python** `>=3.11,<3.14` (project venv at `backend/.venv`, managed by `uv`)
- **[uv](https://docs.astral.sh/uv/)** `>=0.5`
- **Node.js** `>=22` and **npm** `>=10`
- **Docker** + **Docker Compose** plugin (`pgvector/pgvector:pg16` image)
- **Ollama** running locally on `http://127.0.0.1:11434` with:
  - `nomic-embed-text` (768-dimension embeddings, default)
  - `qwen2.5:1.5b` (fast default local chat model)
  - *(Optional)* `qwen2.5-coder:3b` (higher grounding accuracy on local evals at ~2.6× CPU latency)
- *(For E2E)* Google Chrome (`/usr/bin/google-chrome`, or set `PLAYWRIGHT_CHROME_PATH`)

Pull models locally if not already installed:

```bash
ollama pull nomic-embed-text
ollama pull qwen2.5:1.5b
```

---

## Environment Configuration

Copy `.env.example` to `.env` and replace placeholder secrets before starting:

```bash
cp .env.example .env
python3 -c "import secrets; print(secrets.token_urlsafe(48))"
```

Key variable groups (complete exact list in [.env.example](.env.example)):

| Group | Variables |
|---|---|
| **PostgreSQL / Pool** | `POSTGRES_USER`, `POSTGRES_PASSWORD`, `POSTGRES_DB`, `POSTGRES_PORT`, `NEXUS_DATABASE_URL`, `NEXUS_DB_POOL_SIZE` (`5`), `NEXUS_DB_MAX_OVERFLOW` (`10`), `NEXUS_DB_POOL_TIMEOUT_SECONDS` (`10.0`), `NEXUS_DB_POOL_RECYCLE_SECONDS` (`1800`), `NEXUS_DB_STATEMENT_TIMEOUT_MS` (`10000`), `NEXUS_DB_LOCK_TIMEOUT_MS` (`5000`) |
| **App / Logging / Proxy** | `NEXUS_APP_NAME`, `NEXUS_APP_VERSION`, `NEXUS_ENVIRONMENT` (`development`), `NEXUS_DEBUG` (`false`), `NEXUS_LOG_LEVEL` (`INFO`), `NEXUS_LOG_FORMAT` (`text` \| `json`), `NEXUS_API_V1_PREFIX` (`/api/v1`), `NEXUS_CORS_ORIGINS`, `NEXUS_TRUSTED_PROXIES` (`[]`), `NEXUS_ENABLE_HSTS` (`true`) |
| **Auth / JWT / Cookies / CSRF** | `NEXUS_JWT_SECRET_KEY` (`>=32` chars; placeholders rejected in staging/prod), `NEXUS_JWT_ALGORITHM` (`HS256`), `NEXUS_JWT_ISSUER` (`nexus-ai`), `NEXUS_JWT_AUDIENCE` (`nexus-ai-api`), `NEXUS_ACCESS_TOKEN_EXPIRE_MINUTES` (`15`), `NEXUS_REFRESH_TOKEN_EXPIRE_DAYS` (`7`), `NEXUS_REFRESH_TOKEN_FAMILY_MAX_DAYS` (`30`), `NEXUS_COOKIE_NAME`, `NEXUS_COOKIE_SECURE`, `NEXUS_COOKIE_SAMESITE` (`lax`), `NEXUS_COOKIE_DOMAIN`, `NEXUS_CSRF_HEADER_NAME` (`X-Nexus-CSRF`), `NEXUS_CSRF_HEADER_VALUE` (`1`), `NEXUS_INVITATION_EXPIRE_DAYS` (`7`) |
| **Rate Limiting** | `NEXUS_AUTH_RATE_LIMIT_ENABLED`, `NEXUS_AUTH_RATE_LIMIT_MAX_REQUESTS` (`20`), `NEXUS_AUTH_LOGIN_ACCOUNT_MAX_REQUESTS` (`10`), `NEXUS_AUTH_RATE_LIMIT_WINDOW_SECONDS` (`60`), `NEXUS_AUTH_RATE_LIMIT_MAX_KEYS` (`10000`) |
| **Ollama** | `NEXUS_OLLAMA_BASE_URL` (`http://127.0.0.1:11434`), `NEXUS_OLLAMA_TIMEOUT_SECONDS` (`3.0`), `NEXUS_OLLAMA_EMBED_MODEL` (`nomic-embed-text`), `NEXUS_OLLAMA_CHAT_MODEL` (`qwen2.5:1.5b`), `NEXUS_OLLAMA_EMBED_DIMENSION` (`768`), `NEXUS_OLLAMA_RAG_TIMEOUT_SECONDS` (`60.0`) |
| **Uploads & Chunking** | `NEXUS_DOCUMENT_STORAGE_DIR` (`../data/uploads`), `NEXUS_DOCUMENT_MAX_UPLOAD_BYTES` (`10485760`), `NEXUS_DOCUMENT_MAX_PDF_PAGES` (`200`), `NEXUS_DOCUMENT_MAX_DOCX_UNCOMPRESSED_BYTES` (`52428800`), `NEXUS_DOCUMENT_MAX_EXTRACTED_CHARS` (`500000`), `NEXUS_CHUNK_SIZE_CHARS` (`1000`), `NEXUS_CHUNK_OVERLAP_CHARS` (`150`), `NEXUS_DOCUMENT_MAX_CHUNKS` (`2000`) |
| **Hybrid RAG & Prefixes** | `NEXUS_RAG_TOP_K_DEFAULT` (`3`), `NEXUS_RAG_TOP_K_MAX` (`10`), `NEXUS_RAG_MAX_CONTEXT_CHARS` (`8000`), `NEXUS_RAG_MIN_SIMILARITY` (`0.55`), `NEXUS_RAG_HYBRID_ENABLED` (`true`), `NEXUS_RAG_RRF_K` (`60`), `NEXUS_EMBED_PREFIX_DOCUMENT` (`"search_document: "`), `NEXUS_EMBED_PREFIX_QUERY` (`"search_query: "`) |
| **Worker** | `NEXUS_WORKER_POLL_INTERVAL_SECONDS` (`1.5`), `NEXUS_WORKER_LEASE_SECONDS` (`300`), `NEXUS_WORKER_MAX_ATTEMPTS` (`3`) |
| **Frontend** | `VITE_API_BASE_URL` (empty in dev to use Vite `/api` proxy) |

Never commit `.env` or real secrets.

---

## Running Locally

### 1. Start PostgreSQL (`pgvector/pgvector:pg16`) & Apply Migrations (`0001`–`0006`)

```bash
docker compose up -d postgres
cd backend
env -u VIRTUAL_ENV uv sync
.venv/bin/alembic upgrade head
.venv/bin/alembic check
```

### 2. Start Backend API

```bash
cd backend
.venv/bin/uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

### 3. Start Background Ingestion Worker

Uploaded documents remain `pending` until the standalone worker processes them:

```bash
cd backend
.venv/bin/python -m app.worker
```

Stop cleanly with `Ctrl+C` (`SIGINT`/`SIGTERM` finishes the current job before exit).

### 4. Start Frontend

```bash
cd frontend
npm install
npm run dev
```

Open `http://127.0.0.1:5173`. Dev OpenAPI docs: `http://127.0.0.1:8000/docs`.

---

## Health, Readiness & Observability

- `GET /api/v1/health` — liveness check (minimal in staging/production).
- `GET /api/v1/health/ready` — production-safe database readiness (`200` ready / `503` not_ready, no dialect/URLs/stack traces).
- `GET /api/v1/health/db` — dev/test DB probe (`404` in staging/production).
- `GET /api/v1/health/ollama` — dev/test rate-limited Ollama probe (`404` in staging/production).
- `GET /api/v1/health/metrics` — dev/test aggregate counters, bounded latency rings (`p50`/`p95`/`max`), and ingestion queue totals (`queued`, `running`, `failed`, `succeeded`, `stale_running_jobs`, `ready_documents`); never exposes PII, prompts, filenames, or document content (`404` in staging/production).
- Set `NEXUS_LOG_FORMAT=json` for single-line structured JSON logs with automatic `request_id` and `worker_id` correlation context.

### CSRF for Manual Auth Requests

`POST /api/v1/auth/refresh` and `POST /api/v1/auth/logout` require both `X-Nexus-CSRF: 1` and a trusted `Origin` (or safe `Referer` fallback) matching `NEXUS_CORS_ORIGINS`:

```bash
curl -X POST http://127.0.0.1:8000/api/v1/auth/refresh \
  -H "Origin: http://localhost:5173" \
  -H "X-Nexus-CSRF: 1" \
  -b cookies.txt -c cookies.txt
```

---

## RAG Evaluation, Scale Benchmark & Reindexing

### Offline RAG Evaluation (`backend/evals/`)

Uses a disposable `pgvector/pgvector:pg16` database and local Ollama (`nomic-embed-text` + chat model):

```bash
cd backend
.venv/bin/python -m evals.run_eval \
  --database-url "postgresql+psycopg://nexus:<pw>@127.0.0.1:<port>/<disposable_db>" \
  --mode app \
  --chat-model qwen2.5:1.5b \
  --top-k 3 \
  --min-similarity 0.55
```

Available ablation modes: `baseline`, `prefix`, `prefix_enriched`, `prefix_hybrid`, `hybrid`, `app`. Add `--skip-generation` for fast retrieval-only runs or `--output-json /path/to/out.json`.

### 10k-Chunk Scale Benchmark

```bash
cd backend
.venv/bin/python -m evals.benchmark_scale \
  --database-url "postgresql+psycopg://nexus:<pw>@127.0.0.1:<port>/<disposable_db>" \
  --total-chunks 10000
```

### Reindexing After Embedding Model / Prefix Changes

Existing embeddings created before Phase 4C (unprefixed) or with another `NEXUS_OLLAMA_EMBED_MODEL` must be reindexed while the worker is running:

```bash
cd backend
# Dry-run first
.venv/bin/python -m app.ops reindex
# Enqueue all ready/failed documents (or add --only-stale-model / --organization-id <uuid>)
.venv/bin/python -m app.ops reindex --apply
```

---

## Backup, Restore & Maintenance Operations

### Paired Backup & Restore (`app.backup`)

Creates a `0700` backup folder containing `database.dump`, `uploads.tar.gz`, and SHA-256 `manifest.json` (`0600` files). Pause API/worker writes for strict point-in-time consistency.

```bash
cd backend
.venv/bin/python -m app.backup create \
  --docker-container nexus-postgres \
  --output-dir ../backups \
  --label pre-upgrade

.venv/bin/python -m app.backup verify \
  --backup-dir ../backups/nexus-backup-<timestamp>-pre-upgrade \
  --docker-container nexus-postgres

.venv/bin/python -m app.backup restore \
  --backup-dir ../backups/nexus-backup-<timestamp>-pre-upgrade \
  --docker-container nexus-postgres \
  --storage-dir ../data/uploads \
  --confirm-restore
```

Pass `--allow-non-empty-db` / `--allow-non-empty-storage` explicitly if restoring into non-empty targets. Omit `--docker-container` and pass `NEXUS_DATABASE_URL` when native `pg_dump`/`pg_restore` are installed.

### Maintenance CLI (`app.ops`)

```bash
cd backend
.venv/bin/python -m app.ops reconcile-storage --grace-seconds 3600         # dry-run
.venv/bin/python -m app.ops reconcile-storage --grace-seconds 3600 --apply # clean orphans/stale temps/deleted org dirs
.venv/bin/python -m app.ops cleanup-tokens --retention-days 30             # keeps revoked tokens while family active
.venv/bin/python -m app.ops cleanup-jobs --retention-days 30               # preserves newest job per document
```

---

## Testing & Verification

### Backend (SQLite, PostgreSQL, Ruff, Alembic)

```bash
cd backend
.venv/bin/ruff check .
.venv/bin/ruff format --check .
.venv/bin/pytest -v
NEXUS_TEST_DATABASE_URL="postgresql+psycopg://nexus:<pw>@127.0.0.1:<port>/<test_db>" .venv/bin/pytest -v
.venv/bin/alembic check
```

### Frontend (Unit Tests, Typecheck, Build)

```bash
cd frontend
npm run typecheck
npm test
npm run build
```

### Browser E2E (Playwright + System Chrome)

Runs against a disposable `pgvector/pgvector:pg16` database, isolated temp uploads directory, stub Ollama HTTP server, real FastAPI API, real ingestion worker, and Vite dev server — never touches real user data:

```bash
# Terminal 1: disposable pgvector DB
docker run -d --name nexus-e2e-pg \
  -e POSTGRES_USER=nexus -e POSTGRES_PASSWORD=nexus_e2e_pw -e POSTGRES_DB=nexus_e2e \
  -p 127.0.0.1:55445:5432 pgvector/pgvector:pg16

# Terminal 2: disposable backend + worker + stub Ollama
cd backend
NEXUS_E2E_DATABASE_URL="postgresql+psycopg://nexus:nexus_e2e_pw@127.0.0.1:55445/nexus_e2e" \
  .venv/bin/python -m evals.e2e_server

# Terminal 3: frontend dev server
cd frontend && npm run dev

# Terminal 4: run Playwright suite (uses /usr/bin/google-chrome by default)
cd frontend && npm run test:e2e

# Clean up disposable DB
docker rm -f nexus-e2e-pg
```

---

## Known Limitations & Troubleshooting

- **Uploaded documents stay `Pending`:** ensure `python -m app.worker` is running against the same `NEXUS_DATABASE_URL` and `NEXUS_DOCUMENT_STORAGE_DIR` as the API.
- **No OCR:** scanned/image-only PDFs fail safely with `no_extractable_text` (not retried).
- **Prompt injection on small local models:** XML delimiters, fake citation neutralization, and system instructions reduce risk but do **not** eliminate indirect prompt injection on `qwen2.5:1.5b` (Phase 3D observed a `"PWNED [C1]"` compliance case). Treat retrieved text as untrusted.
- **Single-process rate limiter & metrics:** in-memory state is not shared across multiple API workers; use a reverse proxy or shared store if scaling horizontally.
- **Access-token revocation:** short-lived JWTs (`15m`) remain valid until expiry after logout (no Redis denylist).
- **Static frontend security headers:** production reverse proxies serving `frontend/dist/` must emit `X-Frame-Options: DENY` (or CSP `frame-ancestors 'none'`), `X-Content-Type-Options: nosniff`, `Referrer-Policy`, and `Strict-Transport-Security`.
- **Production raw invitation tokens:** returned once only in `development`/`test` (always `null` in `staging`/`production`, no paid email delivery configured).
