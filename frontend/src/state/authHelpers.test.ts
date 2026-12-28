import assert from "node:assert/strict";
import { describe, it } from "node:test";

import type {
  OrganizationMemberResponse,
  OrganizationMembershipSummary,
} from "../types/api.ts";
import {
  areDiagnosticsEnabled,
  canReactivateMember,
  classifyRestoreFailure,
  hasOrganizationPermission,
  normalizeAppPath,
  performLogoutFlow,
  readSessionHint,
  selectActiveOrganization,
  SESSION_HINT_KEY,
  writeSessionHint,
  type StorageLike,
} from "./authHelpers.ts";

const ORG_ALPHA: OrganizationMembershipSummary = {
  membership_id: "m1",
  organization_id: "org-1",
  name: "Alpha",
  slug: "alpha",
  role: "viewer",
  status: "active",
  permissions: ["org:read", "members:read", "knowledge:read"],
  created_at: "2026-12-28T00:00:00Z",
};

const ORG_BETA: OrganizationMembershipSummary = {
  membership_id: "m2",
  organization_id: "org-2",
  name: "Beta",
  slug: "beta",
  role: "admin",
  status: "active",
  permissions: ["org:read", "org:update", "members:manage", "roles:assign"],
  created_at: "2026-12-28T00:00:00Z",
};

function createMemoryStorage(): StorageLike {
  const map = new Map<string, string>();
  return {
    getItem: (key) => map.get(key) ?? null,
    setItem: (key, value) => {
      map.set(key, value);
    },
    removeItem: (key) => {
      map.delete(key);
    },
  };
}

describe("auth and organization helpers", () => {
  it("selects matching active organization or falls back to first", () => {
    assert.equal(selectActiveOrganization([], null), null);
    assert.equal(selectActiveOrganization([ORG_ALPHA, ORG_BETA], "org-2")?.slug, "beta");
    assert.equal(selectActiveOrganization([ORG_ALPHA, ORG_BETA], "missing")?.slug, "alpha");
  });

  it("checks organization-scoped permissions accurately", () => {
    assert.equal(hasOrganizationPermission(ORG_ALPHA, "org:read"), true);
    assert.equal(hasOrganizationPermission(ORG_ALPHA, "members:manage"), false);
    assert.equal(hasOrganizationPermission(ORG_BETA, "members:manage"), true);
    assert.equal(hasOrganizationPermission(null, "org:read"), false);
  });

  it("normalizes app routes to known paths", () => {
    assert.equal(normalizeAppPath("/login"), "/login");
    assert.equal(normalizeAppPath("/register"), "/register");
    assert.equal(normalizeAppPath("/"), "/");
    assert.equal(normalizeAppPath("/unknown/path"), "/");
  });

  it("tracks non-sensitive session hint and falls back safely when storage fails", () => {
    const storage = createMemoryStorage();
    assert.equal(readSessionHint(storage), false);
    writeSessionHint(true, storage);
    assert.equal(storage.getItem(SESSION_HINT_KEY), "1");
    assert.equal(readSessionHint(storage), true);
    writeSessionHint(false, storage);
    assert.equal(readSessionHint(storage), false);

    const brokenStorage: StorageLike = {
      getItem: () => {
        throw new Error("blocked");
      },
      setItem: () => {
        throw new Error("blocked");
      },
      removeItem: () => {
        throw new Error("blocked");
      },
    };
    assert.equal(readSessionHint(brokenStorage), true);
    assert.doesNotThrow(() => writeSessionHint(true, brokenStorage));
  });

  it("classifies session restore failures deliberately without hiding 403/429", () => {
    assert.deepEqual(
      classifyRestoreFailure({ status: 401, code: "missing_refresh_token", message: "Missing" }),
      { clearHint: true, notice: null, preserveState: false },
    );
    const expired = classifyRestoreFailure({
      status: 401,
      code: "refresh_token_expired",
      message: "Expired",
    });
    assert.equal(expired.clearHint, true);
    assert.ok(expired.notice);

    const limited = classifyRestoreFailure({
      status: 429,
      code: "rate_limit_exceeded",
      message: "Too many",
    });
    assert.equal(limited.clearHint, false);
    assert.match(limited.notice ?? "", /too many/i);

    const forbidden = classifyRestoreFailure({
      status: 403,
      code: "csrf_origin_denied",
      message: "CSRF failed",
    });
    assert.equal(forbidden.clearHint, false);
    assert.match(forbidden.notice ?? "", /origin verification/i);

    assert.deepEqual(
      classifyRestoreFailure({ status: 409, code: "auth_state_changed", message: "Changed" }),
      { clearHint: false, notice: null, preserveState: true },
    );
  });

  it("only clears local state and broadcasts logout when server logout succeeds", async () => {
    let cleared = 0;
    let hintCleared = 0;
    let broadcasted = 0;
    let notice = "";

    const failed = await performLogoutFlow({
      apiLogout: async () => {
        throw new Error("Network unavailable");
      },
      clearLocalState: () => {
        cleared += 1;
      },
      clearHint: () => {
        hintCleared += 1;
      },
      broadcastLogout: () => {
        broadcasted += 1;
      },
      setFailureNotice: (msg) => {
        notice = msg;
      },
    });
    assert.equal(failed, false);
    assert.equal(cleared, 0);
    assert.equal(hintCleared, 0);
    assert.equal(broadcasted, 0);
    assert.match(notice, /may still be active/i);

    const ok = await performLogoutFlow({
      apiLogout: async () => {},
      clearLocalState: () => {
        cleared += 1;
      },
      clearHint: () => {
        hintCleared += 1;
      },
      broadcastLogout: () => {
        broadcasted += 1;
      },
      setFailureNotice: (msg) => {
        notice = msg;
      },
    });
    assert.equal(ok, true);
    assert.equal(cleared, 1);
    assert.equal(hintCleared, 1);
    assert.equal(broadcasted, 1);
  });

  it("enables diagnostics only in development and test environments", () => {
    assert.equal(areDiagnosticsEnabled({ environment: "development" }), true);
    assert.equal(areDiagnosticsEnabled({ environment: "test" }), true);
    assert.equal(areDiagnosticsEnabled({ environment: "staging" }), false);
    assert.equal(areDiagnosticsEnabled({ environment: "production" }), false);
    assert.equal(areDiagnosticsEnabled({ environment: null }), false);
    assert.equal(areDiagnosticsEnabled({}), false);
    assert.equal(areDiagnosticsEnabled(null), false);
  });

  it("allows reactivating suspended members only for callers with members:manage", () => {
    const suspended: Pick<OrganizationMemberResponse, "status"> = { status: "suspended" };
    const active: Pick<OrganizationMemberResponse, "status"> = { status: "active" };
    const invited: Pick<OrganizationMemberResponse, "status"> = { status: "invited" };

    assert.equal(canReactivateMember(ORG_BETA, suspended), true);
    assert.equal(canReactivateMember(ORG_BETA, active), false);
    assert.equal(canReactivateMember(ORG_BETA, invited), false);
    assert.equal(canReactivateMember(ORG_ALPHA, suspended), false);
    assert.equal(canReactivateMember(null, suspended), false);
  });
});
