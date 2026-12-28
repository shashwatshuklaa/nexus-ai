import type {
  HealthResponse,
  OrganizationMemberResponse,
  OrganizationMembershipSummary,
} from "../types/api.ts";

// Non-sensitive client-side hint ONLY (never stores tokens, emails, or user IDs).
export const SESSION_HINT_KEY = "nexus_has_session";

export interface StorageLike {
  getItem(key: string): string | null;
  setItem(key: string, value: string): void;
  removeItem(key: string): void;
}

function getDefaultStorage(): StorageLike | null {
  try {
    if (typeof window !== "undefined" && window.localStorage) {
      return window.localStorage;
    }
  } catch {
    return null;
  }
  return null;
}

export function readSessionHint(storage: StorageLike | null = getDefaultStorage()): boolean {
  if (!storage) {
    // If storage is unavailable/blocked, fall back to attempting cookie refresh.
    return true;
  }
  try {
    return storage.getItem(SESSION_HINT_KEY) === "1";
  } catch {
    return true;
  }
}

export function writeSessionHint(
  hasSession: boolean,
  storage: StorageLike | null = getDefaultStorage(),
): void {
  if (!storage) {
    return;
  }
  try {
    if (hasSession) {
      storage.setItem(SESSION_HINT_KEY, "1");
    } else {
      storage.removeItem(SESSION_HINT_KEY);
    }
  } catch {
    // Ignore storage quota/privacy errors safely.
  }
}

export interface RestoreFailureDecision {
  clearHint: boolean;
  notice: string | null;
  preserveState: boolean;
}

export function classifyRestoreFailure(error: unknown): RestoreFailureDecision {
  const errObj =
    error && typeof error === "object"
      ? (error as { status?: unknown; code?: unknown; message?: unknown })
      : null;
  const status = typeof errObj?.status === "number" ? errObj.status : null;
  const code = typeof errObj?.code === "string" ? errObj.code : null;
  const message =
    typeof errObj?.message === "string" && errObj.message.trim().length > 0
      ? errObj.message
      : null;

  if (code === "auth_state_changed" || code === "session_identity_mismatch") {
    return { clearHint: false, notice: null, preserveState: true };
  }
  if (code === "missing_refresh_token") {
    return { clearHint: true, notice: null, preserveState: false };
  }
  if (
    code === "refresh_token_expired" ||
    code === "refresh_token_reused" ||
    code === "invalid_refresh_token" ||
    code === "account_inactive"
  ) {
    return {
      clearHint: true,
      notice: "Your session is no longer valid. Please sign in again.",
      preserveState: false,
    };
  }
  if (status === 429) {
    return {
      clearHint: false,
      notice: "Too many session restoration attempts. Please wait a moment and try again.",
      preserveState: false,
    };
  }
  if (status === 403) {
    return {
      clearHint: false,
      notice:
        "Session restoration was blocked by origin verification. Please open Nexus AI from an authorized URL.",
      preserveState: false,
    };
  }
  return {
    clearHint: false,
    notice:
      message ??
      "Unable to reach the authentication service. Please check your connection and try again.",
    preserveState: false,
  };
}

export async function performLogoutFlow(deps: {
  apiLogout: () => Promise<void>;
  clearLocalState: () => void;
  clearHint: () => void;
  broadcastLogout: () => void;
  setFailureNotice: (notice: string) => void;
}): Promise<boolean> {
  try {
    await deps.apiLogout();
  } catch (err) {
    const detail =
      err && typeof err === "object" && "message" in err && typeof err.message === "string"
        ? err.message
        : null;
    deps.setFailureNotice(
      detail
        ? `Sign out failed on the server (${detail}). Your session may still be active—please try again.`
        : "Sign out failed on the server. Your session may still be active—please check your connection and try again.",
    );
    return false;
  }

  deps.clearHint();
  deps.clearLocalState();
  deps.broadcastLogout();
  return true;
}

export function areDiagnosticsEnabled(health: Pick<HealthResponse, "environment"> | null): boolean {
  if (!health) {
    return false;
  }
  return health.environment === "development" || health.environment === "test";
}

export function canReactivateMember(
  organization: OrganizationMembershipSummary | null,
  member: Pick<OrganizationMemberResponse, "status">,
): boolean {
  return hasOrganizationPermission(organization, "members:manage") && member.status === "suspended";
}

export function selectActiveOrganization(
  organizations: OrganizationMembershipSummary[],
  activeOrganizationId: string | null,
): OrganizationMembershipSummary | null {
  if (organizations.length === 0) {
    return null;
  }
  if (activeOrganizationId) {
    const match = organizations.find((org) => org.organization_id === activeOrganizationId);
    if (match) {
      return match;
    }
  }
  return organizations[0];
}

export function hasOrganizationPermission(
  organization: OrganizationMembershipSummary | null,
  permission: string,
): boolean {
  if (!organization) {
    return false;
  }
  return organization.permissions.includes(permission);
}

export function normalizeAppPath(pathname: string): "/login" | "/register" | "/" {
  if (pathname === "/login") {
    return "/login";
  }
  if (pathname === "/register") {
    return "/register";
  }
  return "/";
}
