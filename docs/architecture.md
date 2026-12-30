# Nexus AI — Architecture & Security Notes

This document describes the complete **Milestones 1–4** architecture for **Nexus AI** (through Phase 4D).

## System Overview & Data Flow

```text
Browser (React 19 + TypeScript + Vite :5173)
  │  Access token in JS memory only (Authorization: Bearer <jwt>)
  │  Refresh token in HttpOnly, SameSite=Lax cookie (/api/v1/auth)
  │  Non-sensitive hint: localStorage["nexus_has_session"] = "1"
  │  Multi-tab sync: Web Locks (nexus_auth_refresh) + BroadcastChannel (nexus_auth_sync)
  │  CSRF header (X-Nexus-CSRF: 1) on /auth/refresh and /auth/logout
  │  Visibility-aware document polling (pauses on document.visibilityState === "hidden")
  ▼
Vite Dev Proxy (/api → http://127.0.0.1:8000) / Production Reverse Proxy
  ▼
FastAPI Backend (:8000)
  ├── Middleware: Validated X-Request-ID + ContextVar correlation + AppMetrics + Security Headers + HSTS
  ├── CORS & CSRF: Explicit allowlist, X-Nexus-CSRF + Origin/Referer validation
  ├── Rate Limiter: Bounded LRU single-process sliding window (HMAC-hashed email, trusted proxies)
  ├── Auth/RBAC: Argon2id + PyJWT HS256 (iss/aud) + SHA-256 refresh/invitation digests
  ├── Documents API: Streaming validation, SHA-256 dedupe, atomic UUID file writes (0700/0600, O_NOFOLLOW)
  ├── RAG API: Hybrid pgvector HNSW (iterative_scan) + GIN FTS (RRF) + Ollama /api/embed & /api/chat
  └── Health API: /health, /health/ready (prod-safe DB probe), /health/db|ollama|metrics (dev/test only)
        │
        ├── Local Filesystem Storage (NEXUS_DOCUMENT_STORAGE_DIR/<org_uuid>/<doc_uuid>.<ext>)
        ├── Standalone Worker (python -m app.worker)
        │     ├── SELECT ... FOR UPDATE SKIP LOCKED + lease renewal heartbeat
        │     ├── Subprocess-isolated PDF/DOCX extraction (CPU, wall-clock & RLIMIT_AS memory caps)
        │     ├── Deterministic paragraph-aware chunking
        │     └── Bounded batched Ollama /api/embed (nomic-embed-text + search_document: prefix)
        └── PostgreSQL 16 (pgvector/pgvector:pg16, Alembic 0001–0006)
```

## Database Schema & Migrations (`0001`–`0006`)

- `0001_initial_auth_tenancy`: `organizations`, `users`, `organization_memberships`, `refresh_tokens`.
- `0002_organization_invitations`: `organization_invitations` (single-use hashed consent flow).
- `0003_security_hardening_phase2`: `refresh_tokens.family_expires_at`, lowercase email / expiry `CHECK` constraints, redundant index cleanup.
- `0004_documents_pgvector`: `vector` extension, `documents`, `document_chunks` (`VECTOR(768)` + HNSW `vector_cosine_ops` index), `ingestion_jobs`.
- `0005_phase4a_integrity`: composite unique constraint `uq_documents_id_organization`, composite tenant FKs on `document_chunks` & `ingestion_jobs`, and partial unique index `uq_ingestion_jobs_one_active_per_document` (`status IN ('queued', 'running')`).
- `0006_rag_hybrid_fts`: PostgreSQL-only GIN expression indexes `ix_document_chunks_fts_simple` (with `translate(..., '-_/:.', '     ')` to prevent negative-integer lexemes for hyphenated codes) and `ix_document_chunks_fts_english`. Managed in migration + excluded in `alembic/env.py` `_include_object` so SQLite metadata remains portable.

### Global Lock Order

To prevent PostgreSQL deadlocks under concurrent requests and worker ticks, multi-table transactions acquire locks in strict order:

```text
Organization → OrganizationMembership → User → RefreshToken / OrganizationInvitation
Document → IngestionJob → DocumentChunk
```

## Authentication, Multi-Tenancy & RBAC

- **Passwords & JWT:** Argon2id hashing (no silent trimming; rejects whitespace-only passwords). Uniform `401 invalid_credentials` for unknown emails, wrong passwords, and disabled accounts. Access tokens (`15m`) verify `iss`, `aud`, `sub`, `jti`, `iat`, `exp`, and `type == "access"`.
- **Refresh Rotation & Replay:** Atomic `UPDATE ... WHERE id = :id AND revoked_at IS NULL` preserving `family_expires_at` (`30d` max). Re-use of a rotated token revokes the entire `family_id`. Expired tokens return `401 refresh_token_expired` without triggering replay alerts. Failed `401` refresh responses emit `Set-Cookie` deletion headers (`Max-Age=0`) alongside the JSON error envelope. `cleanup_expired_refresh_tokens()` never deletes revoked tokens while their family remains active.
- **Invitations & Last-Admin Safety:** Consent-based invitations stay `invited` (hidden from member listings, zero org access) until explicitly accepted via 384-bit hashed single-use token matching the normalized email. Last-admin checks lock the parent `Organization` row and count only active admins whose user account is active.
- **Multi-Tab Sync:** Web Locks (`nexus_auth_refresh`) serialize refresh requests across tabs; `BroadcastChannel` (`nexus_auth_sync`) shares zero-token `login`, `account_switch`, and `logout` events. Failed server logout preserves local state and emits no cross-tab logout event.

| Permission | `viewer` | `member` | `admin` |
|---|:---:|:---:|:---:|
| `org:read` / `members:read` / `knowledge:read` | ✓ | ✓ | ✓ |
| `knowledge:write` (upload, retry, delete) | — | ✓ | ✓ |
| `org:update` / `members:manage` / `members:remove` / `roles:assign` | — | — | ✓ |

## Document Ingestion Pipeline & Worker Resilience

1. **Upload API (`POST /api/v1/organizations/{id}/documents`):** streams up to `NEXUS_DOCUMENT_MAX_UPLOAD_BYTES` while computing SHA-256, checks extension + MIME + magic/ZIP/UTF-8 structure + DOCX uncompressed limits, checks per-org duplicate hash, writes atomically (`0700`/`0600`, `O_NOFOLLOW`, temp file + `os.replace`), creates `Document` + `IngestionJob` transactionally, and removes the file if DB commit fails. Returns `202 Accepted`.
2. **Worker (`python -m app.worker`):** single-worker poll loop claiming queued jobs via `Document → IngestionJob` lock order (`FOR UPDATE SKIP LOCKED` + conditional `UPDATE`). No DB locks are held during file reads, parsing, chunking, or Ollama calls.
3. **Isolated Parsing (`extraction.py`):** PDF (`pypdf.apply_configuration` + `get_contents().get_data()` stream limits), DOCX (`python-docx` after ZIP checks), TXT/MD (strict UTF-8, NUL rejected) execute inside a bounded subprocess with CPU, wall-clock, and Linux `RLIMIT_AS` memory caps. Image-only/blank PDFs fail permanently with `no_extractable_text`.
4. **Retries & Leases:** periodic stale-lease recovery re-queues expired `running` jobs (clearing partial chunks) up to `worker_max_attempts`; lease heartbeats extend active jobs during long embedding batches; transient Ollama failures retry with bounded exponential backoff. Deletion during processing is safely detected before chunk commit.
5. **Reindexing:** `python -m app.ops reindex [--only-stale-model] [--organization-id UUID] [--apply]` queues `job_type='reindex'` jobs safely respecting `uq_ingestion_jobs_one_active_per_document`.

## Hybrid RAG Retrieval, Grounding & Evaluation (Phase 4C)

- **Embeddings:** `nomic-embed-text` (768d) using asymmetric task prefixes `search_document: ` (ingestion, NOT stored in `DocumentChunk.content`) and `search_query: ` (query time).
- **Hybrid RRF Search (`rag.py`):**
  - Dense branch: single-column `ORDER BY embedding <=> :qvec ASC` inside `SET LOCAL hnsw.iterative_scan = relaxed_order` so PostgreSQL uses `ix_document_chunks_embedding_hnsw` directly (`0.29 ms` vs `11.66 ms` at 10k skewed chunks).
  - Lexical branch: OR-based parameterized `to_tsquery` (stopwords stripped, max 16 tokens) over `simple` (`translate('-_/:.', '     ')` + adjacent `<->` phrases) and `english` GIN indexes (`2.03 ms` at 10k chunks).
  - Both branches enforce `organization_id`, `Document.status = 'ready'`, and `embedding_model`. Fused via Reciprocal Rank Fusion (`rrf_k = 60`).
- **Gating & Citations:** Genuine cosine similarity (`1 - distance`) gates `/ask` via `NEXUS_RAG_MIN_SIMILARITY` (`0.55` default). Context uses `NEXUS_RAG_TOP_K_DEFAULT = 3`, XML-escaped `<reference_documents>` tags, sentence/word-aware entity-safe truncation, fake `[C99]` → `(C99)` neutralization, and strict allowlist validation rejecting missing, bracketed fake, or unbracketed contextual fake (`Source C99`, `Document C2`, `Chunk C5`) citations.
- **Measured `v1.1.0` Eval Results (`16` docs incl. hard distractors, `34` queries):**
  - Retrieval: `R@1` `0.792 → 0.917`, `R@3`/`R@5` `0.958 → 1.000`, `MRR` `0.868 → 0.958`, `Keyword MRR` `0.64 → 0.92`, `PDF MRR` `0.79 → 1.00`, cross-tenant leaks `0`.
  - Answers (`top_k=3, min_similarity=0.55`): `qwen2.5:1.5b` achieved `fact_hit=0.762`, `expected_doc_cite=0.714`, `refusal_acc=1.000`, `p50=1887 ms`; optional `qwen2.5-coder:3b` achieved `fact_hit=0.952`, `expected_doc_cite=0.952`, `refusal_acc=1.000`, `p50=4867 ms`.

## Observability & Frontend Polling (Phase 4D)

- **Correlation Logging (`logging.py`):** `ContextVar` injects `request_id` (HTTP middleware) and `worker_id` (worker loop) into both text and JSON log records automatically.
- **Metrics (`metrics.py`):** thread-safe in-process counters + bounded `deque(maxlen=256)` latency summaries (`p50`/`p95`/`max`) covering HTTP status classes, RAG searches/asks/insufficient-evidence, and retrieval/generation/total latencies. Exposed only via `GET /api/v1/health/metrics` in `development`/`test` alongside aggregate `ingestion_queue` counts.
- **Readiness (`GET /api/v1/health/ready`):** production-safe DB connectivity probe returning `200 ready` / `503 not_ready` with zero internal URLs, dialects, or stack traces.
- **Sensitive-Data Hygiene:** ingestion, worker, Ollama, and RAG logs emit IDs, counts, error codes, and durations only — never prompts, document text, filenames, storage keys, credentials, or tokens.
- **Worker Heartbeat:** structured heartbeat log every `60s` reporting `uptime_seconds`, `jobs_processed`, `jobs_succeeded`, `jobs_failed`, `jobs_retrying`, and `last_job_outcome`.
- **Visibility-Aware Polling (`KnowledgeWorkspace.tsx`):** `shouldScheduleDocumentPoll` pauses document status polling immediately on `visibilitychange` (`hidden`) and performs a single silent refresh upon returning `visible`, preserving `AbortController` cancellation and `createStaleGuard()` org-switch protections.

## Security Boundaries & Deferred Risks

- **Indirect prompt injection:** prompt instructions + XML escaping + citation neutralization are defense-in-depth only; small local models remain vulnerable to cleverly phrased embedded instructions.
- **Single-process rate limits & metrics:** not shared across multiple API workers without a reverse proxy / Redis.
- **JWT logout gap:** short-lived (`15m`) access tokens remain valid until expiry after logout.
- **Static build headers:** production servers serving `frontend/dist/` must emit HTTP `X-Frame-Options: DENY` / CSP `frame-ancestors 'none'`, `X-Content-Type-Options: nosniff`, `Referrer-Policy`, and `Strict-Transport-Security`.
- **Evaluation limits:** lexical numeric/code overlap proxy is not semantic entailment; no paid LLM-as-a-judge or neural cross-encoder reranker is used under the ₹0 constraint.
