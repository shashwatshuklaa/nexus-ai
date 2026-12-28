import {
  createAuthTabSync,
  type AuthTabSync,
  type LockManagerLike,
} from "../state/authTabSync.ts";
import type {
  ApiErrorEnvelope,
  AuthSessionResponse,
  CurrentUserResponse,
  DatabaseStatusResponse,
  HealthResponse,
  InvitationAcceptResponse,
  InvitationCreateResponse,
  InvitationSummaryResponse,
  LoginPayload,
  MembershipStatus,
  OllamaStatusResponse,
  OrganizationMemberResponse,
  OrganizationResponse,
  OrganizationRole,
  OrganizationSwitchResponse,
  PendingUserInvitationResponse,
  RegisterPayload,
} from "../types/api.ts";

export const CSRF_HEADER_NAME = "X-Nexus-CSRF";
export const CSRF_HEADER_VALUE = "1";

const TERMINAL_REFRESH_ERROR_CODES = new Set([
  "missing_refresh_token",
  "invalid_refresh_token",
  "refresh_token_expired",
  "refresh_token_reused",
  "account_inactive",
]);

export class ApiClientError extends Error {
  readonly status: number;
  readonly code: string;
  readonly requestId?: string;
  readonly details?: unknown;

  constructor(
    message: string,
    status: number,
    code = "request_failed",
    requestId?: string,
    details?: unknown,
  ) {
    super(message);
    this.name = "ApiClientError";
    this.status = status;
    this.code = code;
    this.requestId = requestId;
    this.details = details;
  }
}

export function resolveApiBaseUrl(rawBaseUrl?: string): string {
  const trimmed = (rawBaseUrl ?? "").trim();
  return trimmed.replace(/\/+$/, "");
}

function getDefaultBaseUrl(): string {
  const metaEnv = (import.meta as { env?: Record<string, string | undefined> }).env;
  return resolveApiBaseUrl(metaEnv?.VITE_API_BASE_URL);
}

interface RequestOptions {
  method?: "GET" | "POST" | "PATCH" | "DELETE";
  body?: unknown;
  signal?: AbortSignal;
  auth?: boolean;
  csrf?: boolean;
  retryOnUnauthorized?: boolean;
}

export interface ApiClientOptions {
  locks?: LockManagerLike | null;
  tabSync?: Pick<AuthTabSync, "withLock">;
}

export function createApiClient(
  baseUrl = getDefaultBaseUrl(),
  fetchImpl: typeof fetch = fetch,
  options: ApiClientOptions = {},
) {
  const normalizedBase = resolveApiBaseUrl(baseUrl);
  // Access tokens are kept ONLY in memory (never localStorage or sessionStorage).
  let accessToken: string | null = null;
  let expectedUserId: string | null = null;
  let authEpoch = 0;
  let refreshInFlight: Promise<AuthSessionResponse> | null = null;
  let sessionExpiredHandler: ((error?: ApiClientError) => void) | null = null;
  let identityMismatchHandler: ((newUserId: string) => void) | null = null;

  const lockRunner: <T>(cb: () => Promise<T>) => Promise<T> = options.tabSync
    ? (cb) => options.tabSync!.withLock(cb)
    : options.locks !== undefined
      ? (cb) =>
          options.locks && typeof options.locks.request === "function"
            ? options.locks.request("nexus_auth_refresh", cb)
            : cb()
      : (cb) => {
          const locks =
            typeof navigator !== "undefined"
              ? (navigator as { locks?: LockManagerLike }).locks
              : undefined;
          if (locks && typeof locks.request === "function") {
            return locks.request("nexus_auth_refresh", cb);
          }
          return cb();
        };

  function setAccessToken(token: string | null): void {
    accessToken = token;
  }

  function getAccessToken(): string | null {
    return accessToken;
  }

  function setExpectedUserId(userId: string | null): void {
    expectedUserId = userId;
  }

  function bumpAuthEpoch(): number {
    authEpoch += 1;
    return authEpoch;
  }

  function setSessionExpiredHandler(handler: ((error?: ApiClientError) => void) | null): void {
    sessionExpiredHandler = handler;
  }

  function setIdentityMismatchHandler(handler: ((newUserId: string) => void) | null): void {
    identityMismatchHandler = handler;
  }

  async function parseError(response: Response): Promise<ApiClientError> {
    let message = `Request failed with HTTP ${response.status}`;
    let code = "http_error";
    let requestId = response.headers.get("X-Request-ID") ?? undefined;
    let details: unknown = undefined;

    try {
      const body = (await response.json()) as Partial<ApiErrorEnvelope>;
      if (body.error?.message) {
        message = body.error.message;
      }
      if (body.error?.code) {
        code = body.error.code;
      }
      if (body.error?.request_id) {
        requestId = body.error.request_id;
      }
      if (body.error?.details !== undefined) {
        details = body.error.details;
      }
    } catch {
      // Keep default HTTP error message when body is not JSON.
    }

    return new ApiClientError(message, response.status, code, requestId, details);
  }

  async function refreshSession(): Promise<AuthSessionResponse> {
    if (!refreshInFlight) {
      const epochAtStart = authEpoch;
      const expectedAtStart = expectedUserId;

      refreshInFlight = lockRunner(async () => {
        if (authEpoch !== epochAtStart) {
          throw new ApiClientError(
            "Authentication state changed while refreshing.",
            409,
            "auth_state_changed",
          );
        }

        const response = await fetchImpl(`${normalizedBase}/api/v1/auth/refresh`, {
          method: "POST",
          headers: {
            Accept: "application/json",
            [CSRF_HEADER_NAME]: CSRF_HEADER_VALUE,
          },
          credentials: "include",
        });

        if (!response.ok) {
          const error = await parseError(response);
          if (response.status === 401 && TERMINAL_REFRESH_ERROR_CODES.has(error.code)) {
            accessToken = null;
          }
          throw error;
        }

        const data = (await response.json()) as AuthSessionResponse;

        if (authEpoch !== epochAtStart) {
          accessToken = null;
          throw new ApiClientError(
            "Authentication state changed during refresh.",
            409,
            "auth_state_changed",
          );
        }

        if (expectedAtStart !== null && data.user.id !== expectedAtStart) {
          accessToken = null;
          expectedUserId = null;
          authEpoch += 1;
          identityMismatchHandler?.(data.user.id);
          throw new ApiClientError(
            "Your session changed to a different account in another tab.",
            409,
            "session_identity_mismatch",
          );
        }

        accessToken = data.access_token;
        expectedUserId = data.user.id;
        return data;
      }).finally(() => {
        refreshInFlight = null;
      });
    }
    return refreshInFlight;
  }

  async function requestJson<T>(path: string, options: RequestOptions = {}): Promise<T> {
    const {
      method = "GET",
      body,
      signal,
      auth = false,
      csrf = false,
      retryOnUnauthorized = true,
    } = options;

    const headers: Record<string, string> = { Accept: "application/json" };
    if (body !== undefined) {
      headers["Content-Type"] = "application/json";
    }
    if (csrf) {
      headers[CSRF_HEADER_NAME] = CSRF_HEADER_VALUE;
    }
    if (auth && accessToken) {
      headers.Authorization = `Bearer ${accessToken}`;
    }

    const response = await fetchImpl(`${normalizedBase}${path}`, {
      method,
      headers,
      body: body !== undefined ? JSON.stringify(body) : undefined,
      credentials: "include",
      signal,
    });

    if (response.status === 401 && auth && retryOnUnauthorized) {
      try {
        await refreshSession();
      } catch (refreshError) {
        if (
          refreshError instanceof ApiClientError &&
          refreshError.status === 401 &&
          TERMINAL_REFRESH_ERROR_CODES.has(refreshError.code)
        ) {
          accessToken = null;
          sessionExpiredHandler?.(refreshError);
        }
        throw refreshError;
      }

      return requestJson<T>(path, {
        ...options,
        retryOnUnauthorized: false,
      });
    }

    if (!response.ok) {
      throw await parseError(response);
    }

    return (await response.json()) as T;
  }

  return {
    setAccessToken,
    getAccessToken,
    setExpectedUserId,
    bumpAuthEpoch,
    setSessionExpiredHandler,
    setIdentityMismatchHandler,
    refreshSession,

    // Health & diagnostics
    getHealth(signal?: AbortSignal): Promise<HealthResponse> {
      return requestJson<HealthResponse>("/api/v1/health", { signal });
    },
    getDatabaseStatus(signal?: AbortSignal): Promise<DatabaseStatusResponse> {
      return requestJson<DatabaseStatusResponse>("/api/v1/health/db", { signal });
    },
    getOllamaStatus(signal?: AbortSignal): Promise<OllamaStatusResponse> {
      return requestJson<OllamaStatusResponse>("/api/v1/health/ollama", { signal });
    },

    // Auth
    async register(payload: RegisterPayload): Promise<AuthSessionResponse> {
      const data = await requestJson<AuthSessionResponse>("/api/v1/auth/register", {
        method: "POST",
        body: payload,
      });
      authEpoch += 1;
      accessToken = data.access_token;
      expectedUserId = data.user.id;
      return data;
    },
    async login(payload: LoginPayload): Promise<AuthSessionResponse> {
      const data = await requestJson<AuthSessionResponse>("/api/v1/auth/login", {
        method: "POST",
        body: payload,
      });
      authEpoch += 1;
      accessToken = data.access_token;
      expectedUserId = data.user.id;
      return data;
    },
    async logout(): Promise<void> {
      await lockRunner(async () => {
        await requestJson<{ logged_out: boolean }>("/api/v1/auth/logout", {
          method: "POST",
          csrf: true,
        });
      });
      // Only clear in-memory session state after the server confirms revocation.
      authEpoch += 1;
      accessToken = null;
      expectedUserId = null;
    },
    getMe(signal?: AbortSignal): Promise<CurrentUserResponse> {
      return requestJson<CurrentUserResponse>("/api/v1/auth/me", {
        auth: true,
        signal,
      });
    },

    // Organizations, memberships & consent-based invitations
    listOrganizations(signal?: AbortSignal): Promise<OrganizationResponse[]> {
      return requestJson<OrganizationResponse[]>("/api/v1/organizations", {
        auth: true,
        signal,
      });
    },
    createOrganization(payload: { name: string; slug?: string }): Promise<OrganizationResponse> {
      return requestJson<OrganizationResponse>("/api/v1/organizations", {
        method: "POST",
        body: payload,
        auth: true,
      });
    },
    switchOrganization(organizationId: string): Promise<OrganizationSwitchResponse> {
      return requestJson<OrganizationSwitchResponse>("/api/v1/organizations/switch", {
        method: "POST",
        body: { organization_id: organizationId },
        auth: true,
      });
    },
    listOrganizationMembers(
      organizationId: string,
      signal?: AbortSignal,
    ): Promise<OrganizationMemberResponse[]> {
      return requestJson<OrganizationMemberResponse[]>(
        `/api/v1/organizations/${organizationId}/members`,
        { auth: true, signal },
      );
    },
    addOrganizationMember(
      organizationId: string,
      payload: { email: string; role: OrganizationRole },
    ): Promise<InvitationCreateResponse> {
      return requestJson<InvitationCreateResponse>(
        `/api/v1/organizations/${organizationId}/invitations`,
        { method: "POST", body: payload, auth: true },
      );
    },
    createOrganizationInvitation(
      organizationId: string,
      payload: { email: string; role: OrganizationRole },
    ): Promise<InvitationCreateResponse> {
      return requestJson<InvitationCreateResponse>(
        `/api/v1/organizations/${organizationId}/invitations`,
        { method: "POST", body: payload, auth: true },
      );
    },
    listOrganizationInvitations(
      organizationId: string,
      signal?: AbortSignal,
    ): Promise<InvitationSummaryResponse[]> {
      return requestJson<InvitationSummaryResponse[]>(
        `/api/v1/organizations/${organizationId}/invitations`,
        { auth: true, signal },
      );
    },
    revokeOrganizationInvitation(
      organizationId: string,
      invitationId: string,
    ): Promise<{ message: string }> {
      return requestJson<{ message: string }>(
        `/api/v1/organizations/${organizationId}/invitations/${invitationId}`,
        { method: "DELETE", auth: true },
      );
    },
    listMyInvitations(signal?: AbortSignal): Promise<PendingUserInvitationResponse[]> {
      return requestJson<PendingUserInvitationResponse[]>("/api/v1/organizations/invitations/mine", {
        auth: true,
        signal,
      });
    },
    acceptInvitation(token: string, organizationId?: string): Promise<InvitationAcceptResponse> {
      const path = organizationId
        ? `/api/v1/organizations/${organizationId}/invitations/accept`
        : "/api/v1/organizations/invitations/accept";
      return requestJson<InvitationAcceptResponse>(path, {
        method: "POST",
        body: { token },
        auth: true,
      });
    },
    updateOrganizationMember(
      organizationId: string,
      membershipId: string,
      payload: { role?: OrganizationRole; status?: MembershipStatus },
    ): Promise<OrganizationMemberResponse> {
      return requestJson<OrganizationMemberResponse>(
        `/api/v1/organizations/${organizationId}/members/${membershipId}`,
        { method: "PATCH", body: payload, auth: true },
      );
    },
    removeOrganizationMember(
      organizationId: string,
      membershipId: string,
    ): Promise<{ message: string }> {
      return requestJson<{ message: string }>(
        `/api/v1/organizations/${organizationId}/members/${membershipId}`,
        { method: "DELETE", auth: true },
      );
    },
  };
}

let cachedDefaultTabSync: AuthTabSync | null = null;

export function getDefaultAuthTabSync(): AuthTabSync {
  if (!cachedDefaultTabSync) {
    cachedDefaultTabSync = createAuthTabSync();
  }
  return cachedDefaultTabSync;
}

export const apiClient = createApiClient(undefined, undefined, {
  tabSync: {
    withLock<T>(callback: () => Promise<T>): Promise<T> {
      return getDefaultAuthTabSync().withLock(callback);
    },
  },
});
