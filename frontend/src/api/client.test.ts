import assert from "node:assert/strict";
import { describe, it } from "node:test";

import type { LockManagerLike } from "../state/authTabSync.ts";
import {
  ApiClientError,
  CSRF_HEADER_NAME,
  CSRF_HEADER_VALUE,
  createApiClient,
  parseSseFrames,
  resolveApiBaseUrl,
  type UploadProgressInfo,
  type XmlHttpRequestLike,
} from "./client.ts";

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

function createMockLockManager(): LockManagerLike {
  let chain: Promise<void> = Promise.resolve();
  return {
    async request<T>(_name: string, callback: () => Promise<T>): Promise<T> {
      const waitFor = chain;
      let release!: () => void;
      chain = new Promise<void>((resolve) => {
        release = resolve;
      });
      await waitFor;
      try {
        return await callback();
      } finally {
        release();
      }
    },
  };
}

describe("api client", () => {
  it("strips trailing slashes from base URLs", () => {
    assert.equal(resolveApiBaseUrl("http://127.0.0.1:8000///"), "http://127.0.0.1:8000");
    assert.equal(resolveApiBaseUrl("  "), "");
  });

  it("fetches backend health response", async () => {
    const seenUrls: string[] = [];
    const mockFetch: typeof fetch = async (input) => {
      seenUrls.push(String(input));
      return jsonResponse({
        status: "ok",
        app_name: "Nexus AI",
        version: "0.2.0",
        environment: "test",
        timestamp: "2026-12-28T00:00:00Z",
        uptime_seconds: 1.5,
        python_version: "3.13.5",
      });
    };

    const client = createApiClient("http://localhost:8000/", mockFetch, { locks: null });
    const result = await client.getHealth();
    assert.deepEqual(seenUrls, ["http://localhost:8000/api/v1/health"]);
    assert.equal(result.status, "ok");
    assert.equal(result.app_name, "Nexus AI");
  });

  it("maps structured API error envelopes into ApiClientError", async () => {
    const mockFetch: typeof fetch = async () =>
      jsonResponse(
        {
          error: {
            code: "not_found",
            message: "Route missing",
            request_id: "req-42",
          },
        },
        404,
      );

    const client = createApiClient("", mockFetch, { locks: null });
    await assert.rejects(
      () => client.getOllamaStatus(),
      (err: unknown) => {
        assert.ok(err instanceof ApiClientError);
        assert.equal(err.status, 404);
        assert.equal(err.code, "not_found");
        assert.equal(err.requestId, "req-42");
        assert.equal(err.message, "Route missing");
        return true;
      },
    );
  });

  it("stores access token in memory, sends CSRF header, and retries once after 401 refresh", async () => {
    const calls: Array<{
      url: string;
      auth: string | null;
      csrf: string | null;
      credentials?: RequestCredentials;
    }> = [];
    let meAttempts = 0;

    const mockFetch: typeof fetch = async (input, init) => {
      const url = String(input);
      const headers = new Headers(init?.headers);
      calls.push({
        url,
        auth: headers.get("Authorization"),
        csrf: headers.get(CSRF_HEADER_NAME),
        credentials: init?.credentials,
      });

      if (url === "/api/v1/auth/login") {
        return jsonResponse({
          access_token: "token-initial",
          token_type: "bearer",
          expires_in: 900,
          user: { id: "u1", email: "a@b.com", name: "Alice" },
          organizations: [],
        });
      }

      if (url === "/api/v1/auth/me") {
        meAttempts += 1;
        if (meAttempts === 1) {
          return jsonResponse(
            { error: { code: "access_token_expired", message: "Expired" } },
            401,
          );
        }
        return jsonResponse({
          user: { id: "u1", email: "a@b.com", name: "Alice" },
          organizations: [],
        });
      }

      if (url === "/api/v1/auth/refresh") {
        return jsonResponse({
          access_token: "token-rotated",
          token_type: "bearer",
          expires_in: 900,
          user: { id: "u1", email: "a@b.com", name: "Alice" },
          organizations: [],
        });
      }

      if (url === "/api/v1/auth/logout") {
        return jsonResponse({ logged_out: true });
      }

      return jsonResponse({ error: { code: "unexpected", message: url } }, 500);
    };

    const client = createApiClient("", mockFetch, { locks: null });
    await client.login({ email: "a@b.com", password: "StrongPassword!1" });
    assert.equal(client.getAccessToken(), "token-initial");

    const me = await client.getMe();
    assert.equal(me.user.email, "a@b.com");
    assert.equal(client.getAccessToken(), "token-rotated");
    assert.equal(meAttempts, 2);
    assert.equal(calls[1].auth, "Bearer token-initial");
    assert.equal(calls[2].url, "/api/v1/auth/refresh");
    assert.equal(calls[2].csrf, CSRF_HEADER_VALUE);
    assert.equal(calls[2].credentials, "include");
    assert.equal(calls[3].auth, "Bearer token-rotated");

    await client.logout();
    assert.equal(calls[4].url, "/api/v1/auth/logout");
    assert.equal(calls[4].csrf, CSRF_HEADER_VALUE);
    assert.equal(client.getAccessToken(), null);
  });

  it("invokes session expired handler on terminal 401 refresh error and preserves error code", async () => {
    let expiredCalls = 0;
    const mockFetch: typeof fetch = async (input) => {
      const url = String(input);
      if (url === "/api/v1/auth/me") {
        return jsonResponse({ error: { code: "access_token_expired", message: "Expired" } }, 401);
      }
      return jsonResponse({ error: { code: "refresh_token_reused", message: "Revoked" } }, 401);
    };

    const client = createApiClient("", mockFetch, { locks: null });
    client.setAccessToken("stale-token");
    client.setSessionExpiredHandler(() => {
      expiredCalls += 1;
    });

    await assert.rejects(
      () => client.getMe(),
      (err: unknown) => {
        assert.ok(err instanceof ApiClientError);
        assert.equal(err.code, "refresh_token_reused");
        return true;
      },
    );
    assert.equal(expiredCalls, 1);
    assert.equal(client.getAccessToken(), null);
  });

  it("does not clear session on transient 429 refresh failures", async () => {
    let expiredCalls = 0;
    const mockFetch: typeof fetch = async (input) => {
      const url = String(input);
      if (url === "/api/v1/auth/me") {
        return jsonResponse({ error: { code: "access_token_expired", message: "Expired" } }, 401);
      }
      return jsonResponse({ error: { code: "rate_limit_exceeded", message: "Too many" } }, 429);
    };

    const client = createApiClient("", mockFetch, { locks: null });
    client.setAccessToken("keep-token");
    client.setSessionExpiredHandler(() => {
      expiredCalls += 1;
    });

    await assert.rejects(
      () => client.getMe(),
      (err: unknown) => {
        assert.ok(err instanceof ApiClientError);
        assert.equal(err.status, 429);
        assert.equal(err.code, "rate_limit_exceeded");
        return true;
      },
    );
    assert.equal(expiredCalls, 0);
    assert.equal(client.getAccessToken(), "keep-token");
  });

  it("coordinates concurrent tab refreshes via shared Web Lock", async () => {
    const sharedLocks = createMockLockManager();
    let inFlight = 0;
    let maxConcurrent = 0;
    let counter = 0;

    const mockFetch: typeof fetch = async () => {
      inFlight += 1;
      maxConcurrent = Math.max(maxConcurrent, inFlight);
      await new Promise((r) => setTimeout(r, 15));
      counter += 1;
      inFlight -= 1;
      return jsonResponse({
        access_token: `token-${counter}`,
        token_type: "bearer",
        expires_in: 900,
        user: { id: "u1", email: "a@b.com", name: "Alice" },
        organizations: [],
      });
    };

    const tabA = createApiClient("", mockFetch, { locks: sharedLocks });
    const tabB = createApiClient("", mockFetch, { locks: sharedLocks });

    const [a, b] = await Promise.all([tabA.refreshSession(), tabB.refreshSession()]);
    assert.equal(maxConcurrent, 1);
    assert.equal(a.access_token, "token-1");
    assert.equal(b.access_token, "token-2");
  });

  it("detects stale identity mismatch on refresh and never retries with wrong account", async () => {
    let mismatchUserId: string | null = null;
    let meCalls = 0;

    const mockFetch: typeof fetch = async (input) => {
      const url = String(input);
      if (url === "/api/v1/auth/me") {
        meCalls += 1;
        return jsonResponse({ error: { code: "access_token_expired", message: "Expired" } }, 401);
      }
      return jsonResponse({
        access_token: "token-user-b",
        token_type: "bearer",
        expires_in: 900,
        user: { id: "user-b", email: "b@b.com", name: "Bob" },
        organizations: [],
      });
    };

    const client = createApiClient("", mockFetch, { locks: null });
    client.setAccessToken("token-user-a");
    client.setExpectedUserId("user-a");
    client.setIdentityMismatchHandler((id) => {
      mismatchUserId = id;
    });

    await assert.rejects(
      () => client.getMe(),
      (err: unknown) => {
        assert.ok(err instanceof ApiClientError);
        assert.equal(err.code, "session_identity_mismatch");
        return true;
      },
    );
    assert.equal(meCalls, 1);
    assert.equal(mismatchUserId, "user-b");
    assert.equal(client.getAccessToken(), null);
  });

  it("aborts queued refresh if authEpoch advances while waiting on the lock", async () => {
    let releaseFirst!: () => void;
    let firstLocked = false;
    let calls = 0;

    const blockingLock: LockManagerLike = {
      async request<T>(_name: string, callback: () => Promise<T>): Promise<T> {
        if (!firstLocked) {
          firstLocked = true;
          await new Promise<void>((resolve) => {
            releaseFirst = resolve;
          });
        }
        return callback();
      },
    };

    const mockFetch: typeof fetch = async () => {
      calls += 1;
      return jsonResponse({
        access_token: "unexpected-token",
        token_type: "bearer",
        expires_in: 900,
        user: { id: "u1", email: "a@b.com", name: "Alice" },
        organizations: [],
      });
    };

    const client = createApiClient("", mockFetch, { locks: blockingLock });
    const pendingRefresh = client.refreshSession();
    // Simulate logout/account-switch event arriving from another tab before lock is acquired.
    client.bumpAuthEpoch();
    releaseFirst();

    await assert.rejects(
      () => pendingRefresh,
      (err: unknown) => {
        assert.ok(err instanceof ApiClientError);
        assert.equal(err.code, "auth_state_changed");
        return true;
      },
    );
    assert.equal(calls, 0);
  });

  it("preserves access token and rejects when server logout fails", async () => {
    const mockFetch: typeof fetch = async () =>
      jsonResponse({ error: { code: "rate_limit_exceeded", message: "Too many requests" } }, 429);

    const client = createApiClient("", mockFetch, { locks: null });
    client.setAccessToken("active-token");
    client.setExpectedUserId("u1");

    await assert.rejects(
      () => client.logout(),
      (err: unknown) => {
        assert.ok(err instanceof ApiClientError);
        assert.equal(err.status, 429);
        assert.equal(err.code, "rate_limit_exceeded");
        return true;
      },
    );
    assert.equal(client.getAccessToken(), "active-token");
  });

  it("uploads multipart FormData without manual Content-Type boundary and supports progress + retry", async () => {
    const progressEvents: UploadProgressInfo[] = [];
    const seenHeaders: Array<Record<string, string>> = [];
    let attempt = 0;

    const fakeXhrFactory = (): XmlHttpRequestLike => {
      const headers: Record<string, string> = {};
      const xhr: XmlHttpRequestLike = {
        upload: { onprogress: null },
        onload: null,
        onerror: null,
        onabort: null,
        status: 0,
        responseText: "",
        withCredentials: false,
        open() {},
        setRequestHeader(name: string, value: string) {
          headers[name] = value;
        },
        getResponseHeader(name: string) {
          return name === "X-Request-ID" ? "req-upload-1" : null;
        },
        send(body: FormData) {
          seenHeaders.push({ ...headers });
          assert.ok(body.get("file") instanceof File);
          attempt += 1;
          xhr.upload.onprogress?.({ lengthComputable: true, loaded: 50, total: 100 });
          xhr.upload.onprogress?.({ lengthComputable: true, loaded: 100, total: 100 });
          if (attempt === 1) {
            xhr.status = 401;
            xhr.responseText = JSON.stringify({
              error: { code: "access_token_expired", message: "Expired" },
            });
          } else {
            xhr.status = 202;
            xhr.responseText = JSON.stringify({
              document: {
                id: "doc-1",
                organization_id: "org-1",
                uploaded_by_user_id: "u1",
                original_filename: "guide.md",
                file_extension: "md",
                mime_type: "text/markdown",
                size_bytes: 100,
                content_hash: "a".repeat(64),
                status: "pending",
                chunk_count: 0,
                embedding_model: null,
                error_code: null,
                error_message: null,
                created_at: "2026-12-30T00:00:00Z",
                updated_at: "2026-12-30T00:00:00Z",
                processed_at: null,
              },
              job: {
                id: "job-1",
                document_id: "doc-1",
                job_type: "ingest",
                status: "queued",
                attempt_count: 0,
                max_attempts: 3,
                error_code: null,
                error_message: null,
                next_run_at: "2026-12-30T00:00:00Z",
                started_at: null,
                finished_at: null,
                created_at: "2026-12-30T00:00:00Z",
                updated_at: "2026-12-30T00:00:00Z",
              },
            });
          }
          xhr.onload?.();
        },
        abort() {
          xhr.onabort?.();
        },
      };
      return xhr;
    };

    const mockFetch: typeof fetch = async (input) => {
      assert.equal(String(input), "/api/v1/auth/refresh");
      return jsonResponse({
        access_token: "fresh-token",
        token_type: "bearer",
        expires_in: 900,
        user: { id: "u1", email: "a@b.com", name: "Alice" },
        organizations: [],
      });
    };

    const client = createApiClient("", mockFetch, { locks: null, xhrFactory: fakeXhrFactory });
    client.setAccessToken("old-token");
    const file = new File(["# Hello"], "guide.md", { type: "text/markdown" });
    const result = await client.uploadDocument("org-1", file, {
      onProgress: (p) => progressEvents.push(p),
    });

    assert.equal(result.document.id, "doc-1");
    assert.equal(attempt, 2);
    assert.equal(seenHeaders[0].Authorization, "Bearer old-token");
    assert.equal(seenHeaders[1].Authorization, "Bearer fresh-token");
    assert.equal(seenHeaders[0]["Content-Type"], undefined);
    assert.equal(seenHeaders[1]["Content-Type"], undefined);
    assert.deepEqual(
      progressEvents.map((p) => p.percent),
      [50, 100, 50, 100],
    );
  });

  it("uploads multipart via fetch fallback without manual Content-Type and calls document & RAG APIs", async () => {
    const requests: Array<{ url: string; method: string; contentType: string | null; body: unknown }> = [];

    const mockFetch: typeof fetch = async (input, init) => {
      const url = String(input);
      const headers = new Headers(init?.headers);
      requests.push({
        url,
        method: init?.method ?? "GET",
        contentType: headers.get("Content-Type"),
        body: init?.body,
      });

      if (url.endsWith("/documents") && init?.method === "POST") {
        return jsonResponse({ document: { id: "d1" }, job: { id: "j1" } }, 202);
      }
      if (url.includes("/documents?limit=10&offset=10&status=ready")) {
        return jsonResponse({ items: [], total: 10, limit: 10, offset: 10 });
      }
      if (url.endsWith("/documents/d1") && (init?.method ?? "GET") === "GET") {
        return jsonResponse({ id: "d1", status: "ready", latest_job: null });
      }
      if (url.endsWith("/documents/d1/retry")) {
        return jsonResponse({ document: { id: "d1", status: "pending" }, job: { id: "j2" } }, 202);
      }
      if (url.endsWith("/documents/d1") && init?.method === "DELETE") {
        return jsonResponse({ message: "Document deleted." });
      }
      if (url.endsWith("/rag/search")) {
        return jsonResponse({ question: "leave", top_k: 5, results: [] });
      }
      if (url.endsWith("/rag/ask")) {
        return new Response(
          JSON.stringify({
            error: {
              code: "rate_limit_exceeded",
              message: "Rate limit exceeded.",
              request_id: "rl-99",
            },
          }),
          {
            status: 429,
            headers: { "Content-Type": "application/json", "Retry-After": "12" },
          },
        );
      }
      return jsonResponse({}, 404);
    };

    const client = createApiClient("", mockFetch, { locks: null, xhrFactory: null });
    client.setAccessToken("tok");

    await client.uploadDocument("org-1", new File(["hi"], "note.txt", { type: "text/plain" }));
    assert.ok(requests[0].body instanceof FormData);
    assert.equal(requests[0].contentType, null);

    await client.listDocuments("org-1", { limit: 10, offset: 10, status: "ready" });
    await client.getDocumentDetail("org-1", "d1");
    await client.retryDocumentIngestion("org-1", "d1");
    await client.deleteDocument("org-1", "d1");
    await client.searchKnowledge("org-1", { question: "leave" });

    await assert.rejects(
      () => client.askKnowledge("org-1", { question: "leave" }),
      (err: unknown) => {
        assert.ok(err instanceof ApiClientError);
        assert.equal(err.status, 429);
        assert.equal(err.requestId, "rl-99");
        assert.equal(err.retryAfterSeconds, 12);
        return true;
      },
    );

    assert.deepEqual(
      requests.slice(1).map((r) => `${r.method} ${r.url}`),
      [
        "GET /api/v1/organizations/org-1/documents?limit=10&offset=10&status=ready",
        "GET /api/v1/organizations/org-1/documents/d1",
        "POST /api/v1/organizations/org-1/documents/d1/retry",
        "DELETE /api/v1/organizations/org-1/documents/d1",
        "POST /api/v1/organizations/org-1/rag/search",
        "POST /api/v1/organizations/org-1/rag/ask",
      ],
    );
  });

  it("parses SSE frames across chunks and rejects malformed or unexpected events", () => {
    const partial = parseSseFrames('event: delta\ndata: {"text":"hi "}\n\nevent: del');
    assert.deepEqual(partial.events, [{ event: "delta", data: { text: "hi " } }]);
    assert.equal(partial.remainder, "event: del");

    assert.throws(
      () => parseSseFrames('event: unknown\ndata: {"x":1}\n\n'),
      /Unexpected streaming event/,
    );
    assert.throws(() => parseSseFrames("event: delta\ndata: {not-json}\n\n"), /malformed/i);
  });

  it("calls chunk inspection and safe document download APIs", async () => {
    const seenUrls: string[] = [];
    const mockFetch: typeof fetch = async (input) => {
      const url = String(input);
      seenUrls.push(url);
      if (url.includes("/chunks?")) {
        return jsonResponse({
          document_id: "d1",
          original_filename: "a.txt",
          document_status: "ready",
          active_generation: 1,
          items: [],
          total: 0,
          limit: 10,
          offset: 0,
        });
      }
      if (url.includes("/chunks/c1")) {
        return jsonResponse({
          document_id: "d1",
          original_filename: "a.txt",
          document_status: "ready",
          active_generation: 1,
          target_chunk: { id: "c1" },
          before: [],
          after: [],
        });
      }
      if (url.endsWith("/download")) {
        return new Response("file-bytes", {
          status: 200,
          headers: {
            "Content-Type": "application/octet-stream",
            "Content-Disposition": "attachment; filename=\"fallback.txt\"; filename*=UTF-8''report%20v1.txt",
          },
        });
      }
      return jsonResponse({}, 404);
    };

    const client = createApiClient("", mockFetch, { locks: null });
    client.setAccessToken("tok");
    await client.listDocumentChunks("org-1", "d1", { limit: 10, offset: 0 });
    await client.getDocumentChunkContext("org-1", "d1", "c1", 2);
    const dl = await client.downloadDocument("org-1", "d1", "default.txt");
    assert.equal(dl.filename, "report v1.txt");
    assert.equal(await dl.blob.text(), "file-bytes");
    assert.deepEqual(seenUrls, [
      "/api/v1/organizations/org-1/documents/d1/chunks?limit=10&offset=0",
      "/api/v1/organizations/org-1/documents/d1/chunks/c1?context_window=2",
      "/api/v1/organizations/org-1/documents/d1/download",
    ]);
  });

  it("streams SSE events progressively, retries 401 before open, and detects incomplete streams", async () => {
    const encoder = new TextEncoder();
    let streamCalls = 0;

    const mockFetch: typeof fetch = async (input) => {
      const url = String(input);
      if (url === "/api/v1/auth/refresh") {
        return jsonResponse({
          access_token: "fresh-stream-tok",
          token_type: "bearer",
          expires_in: 900,
          user: { id: "u1", email: "a@b.com", name: "Alice" },
          organizations: [],
        });
      }
      streamCalls += 1;
      if (streamCalls === 1) {
        return jsonResponse({ error: { code: "access_token_expired", message: "Expired" } }, 401);
      }
      const sseStream = new ReadableStream<Uint8Array>({
        start(controller) {
          controller.enqueue(
            encoder.encode(
              'event: delta\ndata: {"text":"24 "}\n\nevent: delta\ndata: {"text":"months [C1]."}\n\n',
            ),
          );
          controller.enqueue(
            encoder.encode(
              'event: verifying\ndata: {"status":"validating_citations"}\n\n' +
                'event: final\ndata: {"question":"q","answer":"24 months [C1].","citations":[],"insufficient_evidence":false,"verified":true,"replaced":false,"model":"m","retrieved_count":1}\n\n' +
                'event: done\ndata: {"ok":true}\n\n',
            ),
          );
          controller.close();
        },
      });
      return new Response(sseStream, {
        status: 200,
        headers: { "Content-Type": "text/event-stream" },
      });
    };

    const client = createApiClient("", mockFetch, { locks: null });
    client.setAccessToken("expired-tok");
    const seen: string[] = [];
    await client.streamAskKnowledge("org-1", { question: "warranty?" }, (evt) => {
      seen.push(evt.event);
    });
    assert.equal(streamCalls, 2);
    assert.deepEqual(seen, ["delta", "delta", "verifying", "final", "done"]);

    // Incomplete stream without done/cancelled throws incomplete_stream.
    const truncatedClient = createApiClient(
      "",
      async () =>
        new Response(
          new ReadableStream<Uint8Array>({
            start(controller) {
              controller.enqueue(encoder.encode('event: delta\ndata: {"text":"cut off"}\n\n'));
              controller.close();
            },
          }),
          { status: 200, headers: { "Content-Type": "text/event-stream" } },
        ),
      { locks: null },
    );
    await assert.rejects(
      () => truncatedClient.streamAskKnowledge("org-1", { question: "warranty?" }, () => {}),
      (err: unknown) => {
        assert.ok(err instanceof ApiClientError);
        assert.equal(err.code, "incomplete_stream");
        return true;
      },
    );
  });

  it("calls private conversation CRUD and assistant-message feedback APIs", async () => {
    const calls: Array<{ method: string; url: string; body: unknown }> = [];
    const mockFetch: typeof fetch = async (input, init) => {
      calls.push({
        method: init?.method ?? "GET",
        url: String(input),
        body: init?.body ? JSON.parse(String(init.body)) : null,
      });
      return jsonResponse({ ok: true });
    };

    const client = createApiClient("", mockFetch, { locks: null });
    client.setAccessToken("tok");
    await client.createConversation("org-1", { title: "Policy Q&A" });
    await client.listConversations("org-1", { limit: 20, offset: 0 });
    await client.getConversationDetail("org-1", "c1", { limit: 50, offset: 0 });
    await client.renameConversation("org-1", "c1", "Updated Title");
    await client.setMessageFeedback("org-1", "c1", "m2", "helpful");
    await client.deleteConversation("org-1", "c1");

    assert.deepEqual(
      calls.map((c) => `${c.method} ${c.url}`),
      [
        "POST /api/v1/organizations/org-1/conversations",
        "GET /api/v1/organizations/org-1/conversations?limit=20&offset=0",
        "GET /api/v1/organizations/org-1/conversations/c1?limit=50&offset=0",
        "PATCH /api/v1/organizations/org-1/conversations/c1",
        "PUT /api/v1/organizations/org-1/conversations/c1/messages/m2/feedback",
        "DELETE /api/v1/organizations/org-1/conversations/c1",
      ],
    );
    assert.deepEqual(calls[4].body, { feedback: "helpful" });
  });
});
