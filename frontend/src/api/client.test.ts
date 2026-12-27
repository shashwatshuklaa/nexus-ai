import assert from "node:assert/strict";
import { describe, it } from "node:test";

import { ApiClientError, createApiClient, resolveApiBaseUrl } from "./client.ts";

describe("api client", () => {
  it("strips trailing slashes from base URLs", () => {
    assert.equal(resolveApiBaseUrl("http://127.0.0.1:8000///"), "http://127.0.0.1:8000");
    assert.equal(resolveApiBaseUrl("  "), "");
  });

  it("fetches backend health response", async () => {
    const seenUrls: string[] = [];
    const mockFetch: typeof fetch = async (input) => {
      seenUrls.push(String(input));
      return new Response(
        JSON.stringify({
          status: "ok",
          app_name: "Nexus AI",
          version: "0.1.0",
          environment: "test",
          timestamp: "2026-12-28T00:00:00Z",
          uptime_seconds: 1.5,
          python_version: "3.13.5",
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      );
    };

    const client = createApiClient("http://localhost:8000/", mockFetch);
    const result = await client.getHealth();
    assert.deepEqual(seenUrls, ["http://localhost:8000/api/v1/health"]);
    assert.equal(result.status, "ok");
    assert.equal(result.app_name, "Nexus AI");
  });

  it("maps structured API error envelopes into ApiClientError", async () => {
    const mockFetch: typeof fetch = async () =>
      new Response(
        JSON.stringify({
          error: {
            code: "not_found",
            message: "Route missing",
            request_id: "req-42",
          },
        }),
        { status: 404, headers: { "Content-Type": "application/json" } },
      );

    const client = createApiClient("", mockFetch);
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
});
