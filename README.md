# Nexus AI — Enterprise AI Knowledge Assistant

**Nexus AI** is a local-first, multi-tenant enterprise AI knowledge assistant built around Retrieval-Augmented Generation (RAG) with PostgreSQL (`pgvector` + GIN full-text search) and local Ollama models — zero paid APIs, zero Redis, CPU-friendly.

This repository implements **Milestones 1–4** and **Milestones 5A–5C** (Persistent Conversations, Multi-Turn Context & Workspace Navigation):

- **M1:** FastAPI + React/TypeScript/Vite/Tailwind foundation and local Ollama connectivity.
- **M2 + Security Remediation 1–2:** PostgreSQL 16 + Alembic, Argon2id auth, short-lived JWTs (`iss`/`aud`), atomic refresh rotation with absolute family lifetime and replay detection, CSRF protection, bounded LRU rate limiting, consent-based organization invitations, separated RBAC, and multi-tab auth synchronization.
- **M3 (3A–3E):** `pgvector/pgvector:pg16` schema, safe local UUID filesystem storage, streaming validation, isolated PDF/DOCX/TXT/MD extraction & chunking, PostgreSQL job queue worker (`SKIP LOCKED`), tenant-scoped vector retrieval + grounded citations, and React Knowledge Workspace / Ask Nexus UI.
- **M4 (4A–4D):** Ingestion concurrency hardening & composite tenant FKs (`0005`), subprocess parser resource limits, worker lease renewal & recovery, `reconcile-storage`, paired backups/restore (`app.backup`), RAG evaluation harness & hybrid FTS+RRF (`0006`) with `nomic-embed-text` task prefixes & `app.ops reindex`, structured correlation logging, lightweight metrics, readiness probe, visibility-aware polling, Playwright browser E2E tests, and updated documentation.
- **M5A:** Safe generation-based non-destructive reindexing (`0007`) + `cleanup-generations`, persisted worker heartbeats + admin-only `GET /api/v1/organizations/{id}/ops/health`, pgvector version guard for `hnsw.iterative_scan`, bounded Ollama concurrency limiters, extraction-phase background lease-renewal thread, streaming backup archiving + optional `gpg`/`age` encryption (`format_version = 2`) + safe `prune` retention, GitHub Actions CI (`.github/workflows/ci.yml`), production Dockerfiles + `docker-compose.prod.yml` + Caddy/Nginx proxy templates, `vite preview` production-build E2E, and version alignment (`0.2.0`).
- **M5B:** Paginated active-generation document chunk inspection & adjacent context APIs, FD-safe original-document downloads (`O_NOFOLLOW` + `fstat`, RFC 5987 `attachment`, `nosniff`, `noopen`), retrieval provenance & rank metadata (`dense`/`lexical`/`both`), optional anti-oracle `document_ids` scoping, hybrid-aware sufficiency gating for exact identifier/code matches, eval-vs-production FTS alignment (`section_title + content`), SSE streaming RAG (`POST .../rag/ask/stream`) with mandatory citation validation before `final`, streaming cancellation releasing Ollama concurrency slots, pure-React `SafeMarkdown` renderer, Document Detail Overview/Chunks tabs + Download Original, and Ask Nexus streaming UI with citation excerpts, document scope selector, and Stop/Cancel control.
- **M5C (current):** Private per-`(organization_id, user_id)` persistent conversations & messages (`0008_conversations_messages.py`) with composite `(conversation_id, organization_id, user_id)` FK, deterministic `sequence_number` ordering, `client_request_id` idempotency, atomic post-validation persistence for `/rag/ask` and `/rag/ask/stream` (zero saved partial drafts/errors/cancellations; honest `persistence_error` reporting), bounded & sanitized `<conversation_history>` multi-turn context, owner-only `helpful`/`not_helpful` assistant-message feedback, responsive `ConversationSidebar` workspace navigation (create, load, inline rename, delete confirm, org-switch reset), and deleted-source graceful handling.

---

## Repository Layout

```text
Nexus/
├── docker-compose.yml              # Local dev pgvector/pgvector:pg16 (loopback + persistent volume)
├── docker-compose.prod.yml         # Single-host production stack (postgres, migrate, backend, worker, frontend, caddy)
├── .github/workflows/ci.yml        # Free GitHub Actions CI (Ruff, SQLite, PG/pgvector, Alembic, TS, unit, preview E2E)
├── deploy/
│   ├── Caddyfile.example           # Reverse proxy with automatic free Let's Encrypt TLS & security headers
│   └── nginx.conf.example          # Alternative Nginx reverse proxy template (pair with Certbot)
├── backend/
│   ├── Dockerfile                  # Non-root production API/worker image (no models bundled)
│   ├── alembic.ini
│   ├── alembic/
│   │   ├── env.py                  # Dynamic DB URL + managed PG-only GIN index exclusions
│   │   └── versions/
│   │       ├── 0001_initial_auth_tenancy.py
│   │       ├── 0002_organization_invitations.py
│   │       ├── 0003_security_hardening_phase2.py
│   │       ├── 0004_documents_pgvector.py
│   │       ├── 0005_phase4a_integrity.py
│   │       ├── 0006_rag_hybrid_fts.py
│   │       └── 0007_m5a_reindex_gen_heartbeats.py
│   ├── app/
│   │   ├── api/v1/                 # auth, health (+ admin ops/health), organizations, documents, rag
│   │   ├── core/                   # concurrency, config, csrf, errors, logging, metrics, permissions, rate_limit, security
│   │   ├── db/                     # SQLAlchemy 2.x base & pooled session engine (+ timeouts)
│   │   ├── models/entities.py      # Organization, User, Membership, RefreshToken, Invitation, Document, DocumentChunk, IngestionJob, WorkerHeartbeat
│   │   ├── schemas/                # Pydantic v2 request/response contracts
│   │   ├── services/               # auth, organizations, storage, document_validation, extraction, chunking, documents, ingestion, worker_health, ollama, rag
│   │   ├── main.py                 # Security headers, correlation ContextVar, concurrency limiters, metrics, conditional HSTS
│   │   ├── worker.py               # Standalone ingestion worker with DB heartbeats, leases & graceful shutdown
│   │   ├── ops.py                  # reconcile-storage, cleanup-tokens, cleanup-jobs, cleanup-generations, reindex
│   │   └── backup.py               # Streaming paired backup/verify/restore (+ optional gpg/age encryption & prune)
│   ├── evals/                      # dataset.json (v1.1.0), metrics.py, run_eval.py, benchmark_scale.py, e2e_server.py
│   └── tests/                      # SQLite + PostgreSQL/pgvector unit, concurrency, security, RAG, observability & M5A tests
├── frontend/
│   ├── Dockerfile                  # Non-root nginx-unprivileged production SPA build image
│   ├── nginx.conf                  # Internal SPA server config (security headers + /healthz)
│   ├── e2e/nexus.spec.ts           # Playwright browser E2E suite (preview production build + CSP checks)
│   ├── playwright.config.ts
│   ├── tsconfig.test.json          # Typechecks src/**/*.test.ts under Node types
│   ├── src/
│   │   ├── api/                    # Typed client (in-memory JWT, CSRF, Web Locks, upload progress)
│   │   ├── components/             # AuthPage, OrganizationWorkspace, KnowledgeWorkspace, AskNexusPanel, DocumentDetailDialog
│   │   ├── context/AuthContext.tsx # Multi-tab sync, session hint, safe logout
│   │   └── state/                  # authHelpers, authTabSync, knowledgeHelpers + unit tests
│   └── vite.config.ts              # Dev & preview proxy (/api -> 127.0.0.1:8000) + build-time CSP injection
├── docs/architecture.md            # Deep architecture, ER/lock order, reindex, heartbeats, RAG & ops guide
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
| **Ollama** | `NEXUS_OLLAMA_BASE_URL` (`http://127.0.0.1:11434`), `NEXUS_OLLAMA_TIMEOUT_SECONDS` (`3.0`), `NEXUS_OLLAMA_EMBED_MODEL` (`nomic-embed-text`), `NEXUS_OLLAMA_CHAT_MODEL` (`qwen2.5:1.5b`), `NEXUS_OLLAMA_EMBED_DIMENSION` (`768`), `NEXUS_OLLAMA_RAG_TIMEOUT_SECONDS` (`60.0`), `NEXUS_OLLAMA_MAX_CONCURRENT_EMBED_REQUESTS` (`2`), `NEXUS_OLLAMA_MAX_CONCURRENT_CHAT_REQUESTS` (`2`), `NEXUS_OLLAMA_CONCURRENCY_ACQUIRE_TIMEOUT_SECONDS` (`5.0`) |
| **Uploads & Chunking** | `NEXUS_DOCUMENT_STORAGE_DIR` (`../data/uploads`), `NEXUS_DOCUMENT_MAX_UPLOAD_BYTES` (`10485760`), `NEXUS_DOCUMENT_MAX_PDF_PAGES` (`200`), `NEXUS_DOCUMENT_MAX_DOCX_UNCOMPRESSED_BYTES` (`52428800`), `NEXUS_DOCUMENT_MAX_EXTRACTED_CHARS` (`500000`), `NEXUS_CHUNK_SIZE_CHARS` (`1000`), `NEXUS_CHUNK_OVERLAP_CHARS` (`150`), `NEXUS_DOCUMENT_MAX_CHUNKS` (`2000`) |
| **Hybrid RAG & Prefixes** | `NEXUS_RAG_TOP_K_DEFAULT` (`3`), `NEXUS_RAG_TOP_K_MAX` (`10`), `NEXUS_RAG_MAX_CONTEXT_CHARS` (`8000`), `NEXUS_RAG_MIN_SIMILARITY` (`0.55`), `NEXUS_RAG_HYBRID_ENABLED` (`true`), `NEXUS_RAG_RRF_K` (`60`), `NEXUS_RAG_HYBRID_LEXICAL_MIN_SCORE` (`0.1`), `NEXUS_RAG_HYBRID_LEXICAL_MIN_SIMILARITY` (`0.35`), `NEXUS_RAG_HISTORY_MAX_MESSAGES` (`6`), `NEXUS_RAG_HISTORY_MAX_CHARS` (`2400`), `NEXUS_EMBED_PREFIX_DOCUMENT` (`"search_document: "`), `NEXUS_EMBED_PREFIX_QUERY` (`"search_query: "`) |
| **Worker** | `NEXUS_WORKER_POLL_INTERVAL_SECONDS` (`1.5`), `NEXUS_WORKER_LEASE_SECONDS` (`300`, min `30`), `NEXUS_WORKER_MAX_ATTEMPTS` (`3`), `NEXUS_WORKER_HEARTBEAT_INTERVAL_SECONDS` (`15.0`), `NEXUS_WORKER_STALE_AFTER_SECONDS` (`90`, `>= 2×` heartbeat interval) |
| **Backup Encryption & Retention** | `NEXUS_BACKUP_ENCRYPTION` (`none` \| `gpg` \| `age`), `NEXUS_BACKUP_GPG_RECIPIENT`, `NEXUS_BACKUP_AGE_RECIPIENT`, `NEXUS_BACKUP_RETENTION_KEEP_LAST` (`5`), `NEXUS_BACKUP_RETENTION_MAX_AGE_DAYS` (unset) |
| **Frontend** | `VITE_API_BASE_URL` (empty in dev to use Vite `/api` proxy) |

Never commit `.env` or real secrets.

---

## Running Locally

### 1. Start PostgreSQL (`pgvector/pgvector:pg16`) & Apply Migrations (`0001`–`0008`)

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
- `GET /api/v1/organizations/{organization_id}/ops/health` — **admin-only** (`org:update`) worker liveness (`healthy` | `degraded` | `missing`, opaque `worker_ref` hashes with no hostnames/PIDs) and strictly org-scoped document/job queue counts (returns `401` unauthenticated, `403` for non-members, `member`, and `viewer`).
- `GET /api/v1/health/db` — dev/test DB probe (`404` in staging/production).
- `GET /api/v1/health/ollama` — dev/test rate-limited Ollama probe (`404` in staging/production).
- `GET /api/v1/health/metrics` — dev/test aggregate counters, bounded latency rings (`p50`/`p95`/`max`), worker heartbeat summary, and ingestion queue totals; never exposes PII, prompts, filenames, or document content (`404` in staging/production).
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

## Document Inspection, Safe Downloads & Streaming RAG API (M5B)

All endpoints enforce organization membership and `Permission.KNOWLEDGE_READ` (`viewer`, `member`, `admin`).

- `GET /api/v1/organizations/{organization_id}/documents/{document_id}/chunks?limit=20&offset=0` (`limit` `1..50`) — paginated **active-generation** chunks (`chunk_index`, `page_number`, `section_title`, `content`, `char_count`, `embedding_model`). Returns `items=[]`, `total=0` for `pending`/`processing`/`failed` documents and never exposes staging reindex generations, embeddings, or `storage_key`.
- `GET /api/v1/organizations/{organization_id}/documents/{document_id}/chunks/{chunk_id}?context_window=1` (`context_window` `0..3`) — returns `target_chunk`, `before`, and `after` within the active generation (`404` for staging, foreign, or mismatched chunk IDs).
- `GET /api/v1/organizations/{organization_id}/documents/{document_id}/download` — streams the original uploaded file in 64 KiB chunks via `LocalDocumentStorage.open_read_handle()` (`os.open(..., O_RDONLY | O_NOFOLLOW)` + `os.fstat` regular-file check, no TOCTOU). Returns `Content-Type: application/octet-stream`, sanitized RFC 5987 `Content-Disposition: attachment; filename="..."; filename*=UTF-8''...`, `X-Content-Type-Options: nosniff`, `X-Download-Options: noopen`, and `Cache-Control: no-store`.
- `POST /api/v1/organizations/{organization_id}/rag/search` & `/rag/ask` — accept optional `document_ids` (`1..50` UUIDs; uniform `404 document_not_found` for missing, foreign, or non-ready IDs). Search results include `retrieval_source` (`dense` | `lexical` | `both`), `dense_rank`, `lexical_rank`, `fused_rank`, `rrf_score`, and `lexical_score`. Non-streaming `/rag/ask` remains backward compatible and now includes `verified: bool` plus optional citation `chunk_index`, `excerpt`, and `retrieval_source`.
- `POST /api/v1/organizations/{organization_id}/rag/ask/stream` — SSE streaming RAG endpoint (`text/event-stream; charset=utf-8`, `Cache-Control: no-cache, no-transform`, `X-Accel-Buffering: no`). Pre-stream auth, RBAC, rate limit, validation, retrieval, and hybrid sufficiency gating return standard JSON error envelopes (`401`/`403`/`404`/`422`/`503`). Events emitted:
  - `meta`: candidate `sources` (unverified retrieval metadata), `model`, `retrieved_count`, `request_id`.
  - `delta`: progressive unverified draft text chunks from local Ollama (`stream: true`).
  - `verifying`: emitted immediately before server-side citation validation runs.
  - `final`: authoritative post-validation result (`answer`, `citations`, `insufficient_evidence`, `verified`, `replaced`). Drafts containing missing or fake citations are replaced before `final` and marked `verified: false, replaced: true`.
  - `error`: sanitized mid-stream error (followed by `done` with `ok: false`; never emits `final`).
  - `cancelled`: emitted on client disconnect (sets `cancel_event`, stops producer thread, closes HTTP socket, releases Ollama concurrency slot).
  - `done`: terminal marker (`{"ok": true | false}`).

---

## Persistent Private Conversations, Multi-Turn Context & Feedback (M5C)

Conversations are **private per `(organization_id, user_id)`** — they are **not** organization-shared. Even organization `admin` members cannot view, rename, delete, query with, or submit feedback on another user's conversations (uniform `404 conversation_not_found`).

- `POST /api/v1/organizations/{organization_id}/conversations` — create a private conversation (`title` optional, defaults to `"New conversation"`).
- `GET /api/v1/organizations/{organization_id}/conversations?limit=20&offset=0` — list current user's conversations in the organization (`limit` `1..50`, ordered by `updated_at DESC, id DESC`).
- `GET /api/v1/organizations/{organization_id}/conversations/{conversation_id}?limit=50&offset=0` — retrieve conversation metadata and deterministically ordered paginated messages (`sequence_number ASC`, `limit` `1..100`).
- `PATCH /api/v1/organizations/{organization_id}/conversations/{conversation_id}` — rename owned conversation (`1..160` trimmed chars).
- `DELETE /api/v1/organizations/{organization_id}/conversations/{conversation_id}` — delete owned conversation and cascade all messages.
- `PUT /api/v1/organizations/{organization_id}/conversations/{conversation_id}/messages/{message_id}/feedback` — set, update, or clear owner-only feedback (`"helpful"`, `"not_helpful"`, or `null`) on **assistant** messages only (`422 invalid_feedback_target` on user messages).

No raw message-insert endpoint exists; messages are added **only** atomically inside `/rag/ask` and `/rag/ask/stream` after citation validation succeeds. Optional `conversation_id` and `client_request_id` support multi-turn continuation and idempotent retries for **both** first-turn creation (scoped uniquely per `(organization_id, user_id, creation_request_id)`) and follow-up turns (`UNIQUE(conversation_id, client_request_id, role)`). Cancelled streams and mid-stream errors persist nothing; DB persistence failures after generation return `persisted: false` with a sanitized `persistence_error`.

Bounded multi-turn context (`NEXUS_RAG_HISTORY_MAX_MESSAGES=6`, `NEXUS_RAG_HISTORY_MAX_CHARS=2400`) includes only verified, non-replaced `(user, assistant)` pairs (excluding unverified/replaced replies, their paired user prompt, and insufficient-evidence refusals) inside a separate XML-escaped, citation-neutralized `<conversation_history>` block that is never treated as authoritative source evidence.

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

### Safe Generation-Based Reindexing

Ready documents **stay `ready` and searchable** during reindexing. New chunks are staged under `generation = target_generation`, validated, atomically activated by flipping `documents.active_generation`, and obsolete generations are deleted in the same transaction. Failed or expired reindex attempts delete only the staged generation and preserve the active searchable chunks.

```bash
cd backend
# Dry-run first
.venv/bin/python -m app.ops reindex
# Enqueue all ready/failed documents (or add --only-stale-model / --organization-id <uuid>)
.venv/bin/python -m app.ops reindex --apply
# Reclaim any orphaned non-active chunk generations (dry-run default)
.venv/bin/python -m app.ops cleanup-generations --apply
```

---

## Backup, Restore & Maintenance Operations

### Paired Backup & Restore (`app.backup`)

Creates a `0700` backup folder containing checksummed database + uploads archives (`0600` files) and `manifest.json`. Uploads are streamed directly from `O_NOFOLLOW` file descriptors into `uploads.tar.gz` (bounded 16 KB buffer memory). Pause API/worker writes for strict point-in-time consistency.

- **Format compatibility:** unencrypted backups stay on `format_version = 1` (`database.dump`, `uploads.tar.gz`). Encrypted backups (`--encrypt gpg|age`) use `format_version = 2` (`database.dump.{gpg,age}`, `uploads.tar.gz.{gpg,age}`) with ciphertext SHA-256 checksums; plaintext staging artifacts are deleted immediately after encryption.
- **No keys in repo/logs:** for symmetric GPG encryption, pass `--gpg-passphrase-env NEXUS_BACKUP_PASSPHRASE` (read from env and piped via `--passphrase-fd 0`, never passed on argv or logged). For recipient encryption, pass `--gpg-recipient` or `--age-recipient` (requires local `age` binary).

```bash
cd backend
# Unencrypted v1 backup
.venv/bin/python -m app.backup create \
  --docker-container nexus-postgres \
  --output-dir ../backups \
  --label pre-upgrade

# Optional AES-256 symmetric GPG encrypted v2 backup
export NEXUS_BACKUP_PASSPHRASE="use-a-strong-passphrase-from-your-vault"
.venv/bin/python -m app.backup create \
  --docker-container nexus-postgres \
  --output-dir ../backups \
  --encrypt gpg \
  --gpg-passphrase-env NEXUS_BACKUP_PASSPHRASE

.venv/bin/python -m app.backup verify \
  --backup-dir ../backups/nexus-backup-<timestamp>-pre-upgrade \
  --docker-container nexus-postgres

# Restore (add --gpg-passphrase-env or --age-identity-file for v2 encrypted bundles)
.venv/bin/python -m app.backup restore \
  --backup-dir ../backups/nexus-backup-<timestamp>-pre-upgrade \
  --docker-container nexus-postgres \
  --storage-dir ../data/uploads \
  --confirm-restore

# Retention pruning (dry-run default; always preserves newest --keep-last >= 1 backups)
.venv/bin/python -m app.backup prune --backup-dir ../backups --keep-last 5 --max-age-days 30
.venv/bin/python -m app.backup prune --backup-dir ../backups --keep-last 5 --max-age-days 30 --apply
```

Pass `--allow-non-empty-db` / `--allow-non-empty-storage` explicitly if restoring into non-empty targets. Omit `--docker-container` and pass `NEXUS_DATABASE_URL` when native `pg_dump`/`pg_restore` are installed. No automated scheduler or paid backup service is configured.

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

# Terminal 3: build and preview production frontend (verifies build-time CSP)
cd frontend && npm run build && npm run preview -- --host 127.0.0.1 --port 4173 --strictPort

# Terminal 4: run Playwright suite against production preview build
cd frontend && E2E_BASE_URL=http://127.0.0.1:4173 E2E_EXPECT_PROD_CSP=1 npm run test:e2e

# Clean up disposable DB
docker rm -f nexus-e2e-pg
```

---

## Single-Host Production Deployment (Docker Compose, ₹0 Free TLS)

Local development continues using `docker-compose.yml` unchanged. For a single-host production deployment (`postgres`, one-shot `migrate`, non-root `backend`, non-root `worker`, unprivileged `frontend`, and `proxy`):

1. Create a strong `.env.prod` (never commit it) with `POSTGRES_USER`, `POSTGRES_PASSWORD`, `POSTGRES_DB`, `NEXUS_JWT_SECRET_KEY` (`>=32` random chars), `NEXUS_DOMAIN`, `NEXUS_CORS_ORIGINS` (e.g. `["https://nexus.example.com"]`), and optional `NEXUS_TRUSTED_PROXIES` / `NEXUS_OLLAMA_BASE_URL` (default `http://host.docker.internal:11434` — models are **not** bundled or auto-downloaded).
2. Point your domain's DNS `A`/`AAAA` record at the host. **Caddy** (`deploy/Caddyfile.example`) provisions and renews free Let's Encrypt TLS certificates automatically on ports `80`/`443` and emits security headers (`X-Frame-Options: DENY`, `X-Content-Type-Options: nosniff`, `Referrer-Policy`, `Permissions-Policy`, `Strict-Transport-Security`, and `Content-Security-Policy` with `frame-ancestors 'none'`). Alternatively, adapt `deploy/nginx.conf.example` with Certbot.
3. Validate and launch:

```bash
docker compose -f docker-compose.prod.yml --env-file .env.prod config --quiet
docker compose -f docker-compose.prod.yml --env-file .env.prod up -d --build
```

**Single-host resource expectations & limits:**
- Baseline (no GPU): 4+ CPU cores, 8 GB RAM minimum (16 GB comfortable with `qwen2.5-coder:3b` + PostgreSQL + worker subprocess extraction up to `512 MiB` `RLIMIT_AS`), SSD storage for PostgreSQL + uploads + backups.
- Rate limits (`InMemoryRateLimiter`) and `AppMetrics` are **single-process in-memory only**; run `backend` with `--workers 1` unless backed by a shared proxy/store.

---

## Implemented vs Deferred (Roadmap Status)

| Status | Capabilities |
|---|---|
| **Implemented (M1–M4, M5A–M5C)** | Multi-tenant Argon2/JWT/CSRF/RBAC auth, consent-based invitations, safe uploads & isolated parsing, pgvector HNSW (with version guard) + GIN FTS hybrid RRF, grounded citations & offline eval harness (aligned with production FTS), safe generation-based reindex (`0007`), persisted worker heartbeats + admin-only `ops/health`, bounded Ollama concurrency, extraction-phase lease renewal, streaming paired backups (+ optional `gpg`/`age` encryption & safe `prune`), GitHub Actions CI, single-host Docker Compose + Caddy/Nginx templates, `vite preview` production-build E2E, active-generation chunk inspection & adjacent context APIs, FD-safe original-document downloads, retrieval provenance & anti-oracle `document_ids` scoping, hybrid-aware sufficiency gating, SSE streaming RAG with pre-`final` citation validation & cancellation, `SafeMarkdown`, Ask Nexus streaming UI, private persistent conversations & messages (`0008`), atomic post-validation persistence with `client_request_id` idempotency, bounded sanitized `<conversation_history>` multi-turn context, owner-only assistant feedback, and responsive `ConversationSidebar` navigation. |
| **Deferred (M5D–M5E+)** | Immutable `audit_logs`, SMTP/Mailpit email verification & prod invite delivery, org rename/member suspend/confirm UI, tags/collections/bulk upload/filename search, modal focus traps, document versioning, OCR, PostgreSQL RLS, Redis multi-replica rate limits/metrics, explicit conversation sharing. |

---

## Known Limitations & Troubleshooting

- **Uploaded documents stay `Pending`:** ensure `python -m app.worker` is running against the same `NEXUS_DATABASE_URL` and `NEXUS_DOCUMENT_STORAGE_DIR` as the API. Check `GET /api/v1/organizations/{id}/ops/health` as an org admin.
- **No OCR:** scanned/image-only PDFs fail safely with `no_extractable_text` (not retried).
- **Prompt injection on small local models:** XML delimiters, fake citation neutralization, and system instructions reduce risk but do **not** eliminate indirect prompt injection on `qwen2.5:1.5b` (Phase 3D observed a `"PWNED [C1]"` compliance case). Treat retrieved text as untrusted.
- **Single-process rate limiter & metrics:** in-memory state is not shared across multiple API workers; keep `--workers 1` or enforce shared limits at the reverse proxy.
- **Access-token revocation:** short-lived JWTs (`15m`) remain valid until expiry after logout (no Redis denylist).
- **Production invitation delivery:** raw invitation tokens are returned once only in `development`/`test` (always `null` in `staging`/`production`, SMTP delivery deferred to M5D).
- **Static frontend security headers:** when serving `frontend/dist/` outside `deploy/Caddyfile.example` / `frontend/nginx.conf`, ensure your reverse proxy emits `X-Frame-Options: DENY` (or CSP `frame-ancestors 'none'`), `X-Content-Type-Options: nosniff`, `Referrer-Policy`, and `Strict-Transport-Security`.
