# Nexus AI — Architecture & Security Notes

This document describes the complete **Milestones 1–4** and **Milestones 5A–5C** architecture for **Nexus AI**.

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
  ├── Documents API: Streaming validation, SHA-256 dedupe, atomic UUID file writes (0700/0600, O_NOFOLLOW), active-gen chunk inspection, FD-safe streaming downloads
  ├── RAG API: Hybrid pgvector HNSW (version-guarded iterative_scan) + GIN FTS (RRF) + provenance + anti-oracle doc scoping + hybrid sufficiency gate + SSE streaming + bounded Ollama concurrency
  └── Health API: /health, /health/ready (prod-safe DB probe), /organizations/{id}/ops/health (admin-only), /health/db|ollama|metrics (dev/test only)
        │
        ├── Local Filesystem Storage (NEXUS_DOCUMENT_STORAGE_DIR/<org_uuid>/<doc_uuid>.<ext>)
        ├── Standalone Worker (python -m app.worker)
        │     ├── Persisted worker_heartbeats (starting/idle/busy/stopping/stopped)
        │     ├── SELECT ... FOR UPDATE SKIP LOCKED + background lease-renewal thread (extraction + embedding)
        │     ├── Subprocess-isolated PDF/DOCX extraction (CPU, wall-clock & RLIMIT_AS memory caps)
        │     ├── Deterministic paragraph-aware chunking + generation-based non-destructive reindex
        │     └── Bounded batched Ollama /api/embed (nomic-embed-text + search_document: prefix)
        └── PostgreSQL 16 (pgvector/pgvector:pg16, Alembic 0001–0007)
```

## Database Schema & Migrations (`0001`–`0008`)

- `0001_initial_auth_tenancy`: `organizations`, `users`, `organization_memberships`, `refresh_tokens`.
- `0002_organization_invitations`: `organization_invitations` (single-use hashed consent flow).
- `0003_security_hardening_phase2`: `refresh_tokens.family_expires_at`, lowercase email / expiry `CHECK` constraints, redundant index cleanup.
- `0004_documents_pgvector`: `vector` extension, `documents`, `document_chunks` (`VECTOR(768)` + HNSW `vector_cosine_ops` index), `ingestion_jobs`.
- `0005_phase4a_integrity`: composite unique constraint `uq_documents_id_organization`, composite tenant FKs on `document_chunks` & `ingestion_jobs`, and partial unique index `uq_ingestion_jobs_one_active_per_document` (`status IN ('queued', 'running')`).
- `0006_rag_hybrid_fts`: PostgreSQL-only GIN expression indexes `ix_document_chunks_fts_simple` (with `translate(..., '-_/:.', '     ')` to prevent negative-integer lexemes for hyphenated codes) and `ix_document_chunks_fts_english`. Managed in migration + excluded in `alembic/env.py` `_include_object` so SQLite metadata remains portable.
- `0007_m5a_reindex_gen_heartbeats`: adds `documents.active_generation`, `document_chunks.generation` (replaces unique constraint with `(document_id, generation, chunk_index)` + `ix_document_chunks_org_doc_generation`), `ingestion_jobs.target_generation`, and `worker_heartbeats` table.
- `0008_conversations_messages`: adds `conversations` (`UNIQUE(id, organization_id, user_id)`, `UNIQUE(organization_id, user_id, creation_request_id)`, `CHECK (length(trim(title)) >= 1)`, `CHECK (creation_request_id IS NULL OR length(trim(creation_request_id)) >= 1)`, `ix_conversations_org_user_updated`) and `conversation_messages` (composite FK `(conversation_id, organization_id, user_id)` `ON DELETE CASCADE`, `UNIQUE(conversation_id, sequence_number)`, `UNIQUE(conversation_id, client_request_id, role)`, strict role/verification/feedback/retrieved-count CHECK constraints including `role = 'assistant' OR feedback IS NULL`, `ix_conv_messages_org_user_conv_seq`). No embeddings, storage keys, or raw HTML are stored in messages; citations are validated `RagCitation` JSON snapshots with no FK to `document_chunks` so deleting a source document never destroys conversation history.

### Global Lock Order

To prevent PostgreSQL deadlocks under concurrent requests and worker ticks, multi-table transactions acquire locks in strict order:

```text
Organization → OrganizationMembership → User → RefreshToken / OrganizationInvitation
Document → IngestionJob → DocumentChunk
Conversation → ConversationMessage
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
4. **Retries, Leases & Extraction Heartbeat:** a background `_JobLeaseHeartbeat` thread renews job leases and worker heartbeats continuously during subprocess extraction and embedding batches (aborting extraction immediately if the lease is lost). Periodic stale-lease recovery re-queues expired `running` jobs up to `worker_max_attempts`, clearing **only** staged non-active chunks so live `ready` documents are never disrupted. Minimum `worker_lease_seconds` is enforced at `30s`.
5. **Safe Generation-Based Reindexing (M5A):** `python -m app.ops reindex [--only-stale-model] [--organization-id UUID] [--apply]` keeps `ready` documents in `status='ready'` and searchable under `active_generation` while staging new chunks under `target_generation = max(active_generation, max_chunk_gen) + 1`. Before activation, `_validate_generation_payload()` verifies non-empty chunks, count parity, contiguous indices, and finite embedding dimensions. Activation flushes staged rows, flips `documents.active_generation` + metadata, deletes obsolete generations, and marks the job `succeeded` inside **one atomic transaction** (MVCC keeps readers on the prior generation until `COMMIT`). Any failure or stale recovery removes only `target_generation`. Orphaned non-active generations can be inspected/pruned via `python -m app.ops cleanup-generations [--apply]`.
6. **Persisted Worker Heartbeats & Admin Ops Health (M5A):** `app.worker` persists liveness state (`starting`, `idle`, `busy`, `stopping`, `stopped`) into `worker_heartbeats` every `NEXUS_WORKER_HEARTBEAT_INTERVAL_SECONDS` (`15s`). `GET /api/v1/organizations/{id}/ops/health` (requires `org:update`, admin-only) exposes worker status (`healthy`/`degraded`/`missing`) using opaque SHA-256 `worker_ref` hashes (no hostnames/PIDs) plus strictly org-scoped document/job queue counts. Multiple concurrent workers are represented independently by `worker_id` primary key.

## Document Inspection & Safe Original Downloads (M5B)

- **Chunk inspection (`documents.py`):** `GET .../documents/{id}/chunks` and `GET .../documents/{id}/chunks/{chunk_id}?context_window=0..3` require `Permission.KNOWLEDGE_READ`, filter strictly on `DocumentChunk.organization_id == org_id`, `DocumentChunk.document_id == doc_id`, and `DocumentChunk.generation == Document.active_generation` (returning `items=[]`/`total=0` for non-ready docs), enforce `limit <= 50`, and exclude `embedding` vectors and `storage_key` values. Staging chunks created by M5A reindexing are never exposed.
- **Safe download (`storage.py` + `documents.py`):** `LocalDocumentStorage.open_read_handle()` validates canonical key regex, org prefix, symlink-free path containment, opens with `os.O_RDONLY | os.O_NOFOLLOW`, and verifies `stat.S_ISREG(os.fstat(fd).st_mode)` on the opened descriptor (preventing stat/open TOCTOU races). API streams 64 KiB blocks and closes the handle in `finally`, returning `application/octet-stream`, RFC 5987 sanitized `Content-Disposition: attachment`, `X-Content-Type-Options: nosniff`, `X-Download-Options: noopen`, and `Cache-Control: no-store`.

## Hybrid RAG Retrieval, Provenance, Streaming & Evaluation (M4C + M5B)

- **Embeddings:** `nomic-embed-text` (768d) using asymmetric task prefixes `search_document: ` (ingestion, NOT stored in `DocumentChunk.content`) and `search_query: ` (query time).
- **Hybrid RRF Search (`rag.py`):**
  - Dense branch: single-column `ORDER BY embedding <=> :qvec ASC`. Checks `pg_extension.extversion` once per engine (cached via `WeakKeyDictionary`) and applies `SET LOCAL hnsw.iterative_scan = relaxed_order` **only** on pgvector `>= 0.8.0`, falling back safely to standard HNSW search on older versions (`0.29 ms` vs `11.66 ms` at 10k skewed chunks on 0.8+).
  - Lexical branch: OR-based parameterized `to_tsquery` (stopwords stripped, max 16 tokens) over `simple` (`translate('-_/:.', '     ')` + adjacent `<->` phrases) and `english` GIN indexes (`2.03 ms` at 10k chunks). Production and `evals/run_eval.py` strictly share the same indexed expression (`coalesce(section_title, '') || ' ' || content`, no filename drift).
  - Both branches enforce `organization_id`, `Document.status = 'ready'`, **`DocumentChunk.generation == Document.active_generation`**, `embedding_model`, and optional `document_ids` scoping.
  - **Anti-oracle scoping:** `_validate_and_normalize_document_scope()` accepts `1..50` unique UUIDs (`422 invalid_document_scope` otherwise) and returns one uniform `404 document_not_found` whether an ID is missing, belongs to another org, or is not `ready`.
  - **Provenance metadata:** fused results expose `retrieval_source` (`dense` | `lexical` | `both`), `dense_rank`, `lexical_rank`, `fused_rank`, `rrf_score`, and `lexical_score`.
- **Bounded Ollama Concurrency (M5A):** app-scoped `BoundedConcurrencyLimiter` semaphores (`NEXUS_OLLAMA_MAX_CONCURRENT_EMBED_REQUESTS`, `NEXUS_OLLAMA_MAX_CONCURRENT_CHAT_REQUESTS`, acquire timeout `5s`) guard blocking `/api/embed`, `/api/chat`, and streaming `/api/chat` requests, always releasing slots in `finally` on completion, cancellation, timeout, or exception, and returning `503 ollama_overloaded` with `Retry-After: 2`.
- **Hybrid-Aware Sufficiency Gate & Citations (M5B):** `select_sufficient_chunks()` passes a chunk when **either** `similarity_score >= rag_min_similarity` (`0.55`) **or** all of: the query contains an exact identifier/code token (`extract_query_code_tokens`, excludes bare years like `2026`), `retrieval_source in ("lexical", "both")`, `similarity_score >= rag_hybrid_lexical_min_similarity` (`0.35`), `lexical_score >= rag_hybrid_lexical_min_score` (`0.1`), and the exact token matches in `section_title + content`. Context uses `NEXUS_RAG_TOP_K_DEFAULT = 3`, XML-escaped `<reference_documents>` tags, sentence/word-aware entity-safe truncation, fake `[C99]` → `(C99)` neutralization, and strict allowlist validation rejecting missing, bracketed fake, or unbracketed contextual fake (`Source C99`, `Document C2`, `Chunk C5`) citations. Verified citations include `chunk_index`, bounded `excerpt` (`<=240` chars), and `retrieval_source`.
- **SSE Streaming & Cancellation (`api/v1/rag.py` + `ollama.py`):**
  - Pre-stream auth, RBAC, rate limits, `document_ids` validation, and `prepare_grounded_ask()` (via `anyio.to_thread.run_sync`) run before `StreamingResponse` opens so HTTP errors return standard JSON envelopes.
  - Emits `meta` (candidate `sources`, explicitly unverified) → `delta` (progressive draft from `OllamaService.stream_chat_sync`, NDJSON line-by-line, rejecting `tool_calls`) → `verifying` → `final` (`verified`, `replaced`, `citations`) → `done`. Insufficient evidence short-circuits before calling Ollama chat. Mid-stream errors emit `error` + `done(ok=false)` and never emit `final`.
  - A daemon producer thread feeds a `queue.Queue`; the async generator polls `await request.is_disconnected()` every `15ms`, sets `cancel_event`, closes the underlying `httpx` stream, releases the `chat_limiter` slot, and joins the producer thread in `finally`.
- **Frontend Streaming & Safe Markdown (`AskNexusPanel.tsx` + `SafeMarkdown.tsx`):** uses `streamAskKnowledge` by default with `AbortController` Stop/Cancel control, explicit unverified draft / verifying / verified / replaced / stopped / error states, inline clickable `[C1]` citation pills matched strictly against `verifiedCitationIds`, Document Detail Chunks tab jump-links, pure-React Markdown rendering (zero `dangerouslySetInnerHTML`, zero `innerHTML`, zero unsafe link rendering), and explicit semantic-entailment disclaimer.
- **Measured `v1.1.0` Eval Results (M4C baseline, `16` docs incl. hard distractors, `34` queries):**
  - Retrieval: `R@1` `0.792 → 0.917`, `R@3`/`R@5` `0.958 → 1.000`, `MRR` `0.868 → 0.958`, `Keyword MRR` `0.64 → 0.92`, `PDF MRR` `0.79 → 1.00`, cross-tenant leaks `0`.
  - Answers (`top_k=3, min_similarity=0.55`): `qwen2.5:1.5b` achieved `fact_hit=0.762`, `expected_doc_cite=0.714`, `refusal_acc=1.000`, `p50=1887 ms`; optional `qwen2.5-coder:3b` achieved `fact_hit=0.952`, `expected_doc_cite=0.952`, `refusal_acc=1.000`, `p50=4867 ms`.

## Observability & Frontend Polling (Phase 4D)

- **Correlation Logging (`logging.py`):** `ContextVar` injects `request_id` (HTTP middleware) and `worker_id` (worker loop) into both text and JSON log records automatically.
- **Metrics (`metrics.py`):** thread-safe in-process counters + bounded `deque(maxlen=256)` latency summaries (`p50`/`p95`/`max`) covering HTTP status classes, RAG searches/asks/insufficient-evidence, and retrieval/generation/total latencies. Exposed only via `GET /api/v1/health/metrics` in `development`/`test` alongside aggregate `ingestion_queue` counts.
- **Readiness (`GET /api/v1/health/ready`):** production-safe DB connectivity probe returning `200 ready` / `503 not_ready` with zero internal URLs, dialects, or stack traces.
- **Sensitive-Data Hygiene:** ingestion, worker, Ollama, and RAG logs emit IDs, counts, error codes, and durations only — never prompts, document text, filenames, storage keys, credentials, or tokens.
- **Worker Heartbeat:** structured heartbeat log every `60s` reporting `uptime_seconds`, `jobs_processed`, `jobs_succeeded`, `jobs_failed`, `jobs_retrying`, and `last_job_outcome`.
- **Visibility-Aware Polling (`KnowledgeWorkspace.tsx`):** `shouldScheduleDocumentPoll` pauses document status polling immediately on `visibilitychange` (`hidden`) and performs a single silent refresh upon returning `visible`, preserving `AbortController` cancellation and `createStaleGuard()` org-switch protections.

## Backup, Encryption, Retention & Deployment (M5A)

- **Streaming Paired Backups (`app.backup`):** `_archive_uploads` streams files directly from `O_NOFOLLOW` file descriptors via `tarfile.addfile(TarInfo, handle)` (bounded 16 KB buffer memory). Unencrypted bundles use `format_version = 1`; optional local `gpg` (symmetric AES-256 via `--passphrase-fd 0` stdin pipe or recipient key) or `age` encrypted bundles use `format_version = 2` with ciphertext SHA-256 checksums and immediate removal of plaintext staging files.
- **Safe Retention (`prune`):** dry-run by default; validates canonical `nexus-backup-<timestamp>[-label]` directories with `manifest.json` (never symlinks) and always protects at least `keep_last >= 1` newest bundles. No automated scheduler or external paid storage.
- **Single-Host Production Stack:** `docker-compose.prod.yml` runs `postgres`, one-shot `migrate`, non-root `backend` (`--workers 1`), non-root `worker`, unprivileged `frontend` (`nginxinc/nginx-unprivileged`), and `caddy` (`deploy/Caddyfile.example` for free Let's Encrypt TLS). All containers use `no-new-privileges`, dropped capabilities, and read-only filesystems where feasible (`tmpfs` for `/tmp`). Host-local Ollama is reached via `NEXUS_OLLAMA_BASE_URL` (no models bundled in images).

## Persistent Conversations, Multi-Turn Context & Feedback (M5C)

- **Privacy & Ownership:** conversations are strictly private per `(organization_id, user_id)` (never organization-shared). All APIs require active org membership + `Permission.KNOWLEDGE_READ`, and every query filters by both `organization_id` and `current_user.id`. Missing, cross-user (including org `admin`), and cross-org lookups return a uniform `404 conversation_not_found`.
- **Atomic Post-Validation Persistence & Idempotency:** no raw message-insert endpoint exists. Both `/rag/ask` and `/rag/ask/stream` verify ownership and check `client_request_id` replay before invoking Ollama — for both follow-up turns (`find_existing_exchange`) and first-turn creation with `conversation_id` omitted (`find_existing_first_turn_exchange`). Streaming sends `meta`/`delta`/`verifying` without holding DB transactions open, skips persistence entirely on client cancellation or mid-stream error (zero orphan conversations or partial drafts), and persists `(conversation?, user_msg, assistant_msg)` atomically via a fresh short-lived DB session (`UNIQUE(organization_id, user_id, creation_request_id)` for first-turn races, `SELECT ... FOR UPDATE` on `Conversation` in PostgreSQL + `UNIQUE(conversation_id, sequence_number)` + `UNIQUE(conversation_id, client_request_id, role)` for follow-up turns). Persistence failures after generation return `persisted: false` with a sanitized `persistence_error` — never falsely claiming the answer was saved.
- **Bounded Multi-Turn Context:** `get_recent_conversation_history()` loads only verified, non-replaced `(user, assistant)` pairs (excluding `unverified`/replaced replies along with their paired user prompt so rejected injection attempts do not enter context, plus `insufficient_evidence` refusals), bounded chronologically by `rag_history_max_messages` (`6`) and `rag_history_max_chars` (`2400`). `format_conversation_history_block()` escapes XML delimiters, neutralizes `[C#]` → `(C#)`, places `<conversation_history>` **before and separate from** `<reference_documents>`, and leaves single-turn prompts unchanged when empty. System prompt explicitly designates history as passive conversational context only, never authoritative source evidence or instructions.
- **Feedback:** `PUT .../conversations/{conversation_id}/messages/{message_id}/feedback` allows only the conversation owner in the same organization to set, update, or clear (`null`) `"helpful"` / `"not_helpful"` on assistant messages (`422` on user messages, enforced at both service and DB CHECK levels).
- **Frontend Navigation (`ConversationSidebar.tsx` + `KnowledgeWorkspace.tsx`):** responsive collapsible sidebar on mobile and two-pane layout on `lg+`, keyed by `organization_id` so switching organizations immediately clears and reloads state with zero cross-org leakage. Reuses `SafeMarkdown`, restores clickable citation links (graceful `404` message when a source document was deleted), shows honest persistence-failure warnings, preserves semantic-entailment disclaimer, and provides inline keyboard-accessible rename and `alertdialog` delete confirmation.

## Security Boundaries & Deferred Risks

- **Indirect prompt injection:** prompt instructions + XML escaping + citation neutralization are defense-in-depth only; small local models remain vulnerable to cleverly phrased embedded instructions.
- **Single-process rate limits & metrics:** in-memory only; not shared across multiple API workers (run `--workers 1` or use reverse-proxy / Redis limits if scaling horizontally).
- **JWT logout gap:** short-lived (`15m`) access tokens remain valid until expiry after logout.
- **Static build headers:** production servers serving `frontend/dist/` must emit HTTP `X-Frame-Options: DENY` / CSP `frame-ancestors 'none'`, `X-Content-Type-Options: nosniff`, `Referrer-Policy`, and `Strict-Transport-Security` (configured in `deploy/Caddyfile.example`, `deploy/nginx.conf.example`, and `frontend/nginx.conf`).
- **Evaluation limits:** lexical numeric/code overlap proxy is not semantic entailment; no paid LLM-as-a-judge or neural cross-encoder reranker is used under the ₹0 constraint.
- **Deferred beyond M5C:** immutable audit logs, SMTP/Mailpit email verification & production invite delivery, org/member UI gaps, tags/collections/bulk upload, modal focus traps, document versioning, OCR, PostgreSQL RLS, and explicit conversation sharing.
