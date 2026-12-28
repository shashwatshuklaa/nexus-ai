import assert from "node:assert/strict";
import { describe, it } from "node:test";

import type { LockManagerLike } from "../state/authTabSync.ts";
import {
  ApiClientError,
  CSRF_HEADER_NAME,
  CSRF_HEADER_VALUE,
  createApiClient,
  resolveApiBaseUrl,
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
});
