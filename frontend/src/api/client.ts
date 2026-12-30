import { extractFilenameFromDisposition } from "../state/knowledgeHelpers.ts";
import {
  createAuthTabSync,
  type AuthTabSync,
  type LockManagerLike,
} from "../state/authTabSync.ts";
import type {
  ApiErrorEnvelope,
  AuthSessionResponse,
  ConversationDetailResponse,
  ConversationListResponse,
  ConversationMessageResponse,
  ConversationSummaryResponse,
  CurrentUserResponse,
  DatabaseStatusResponse,
  DocumentChunkContextResponse,
  DocumentChunkListResponse,
  DocumentDetailResponse,
  DocumentListResponse,
  DocumentRetryResponse,
  DocumentStatus,
  DocumentUploadResponse,
  HealthResponse,
  InvitationAcceptResponse,
  InvitationCreateResponse,
  InvitationSummaryResponse,
  LoginPayload,
  MembershipStatus,
  MessageFeedback,
  OllamaStatusResponse,
  OrganizationMemberResponse,
  OrganizationResponse,
  OrganizationRole,
  OrganizationSwitchResponse,
  PendingUserInvitationResponse,
  RagAskResponse,
  RagQueryPayload,
  RagSearchResponse,
  RagStreamEvent,
  RegisterPayload,
} from "../types/api.ts";

const VALID_SSE_EVENTS = new Set([
  "meta",
  "delta",
  "verifying",
  "final",
  "error",
  "cancelled",
  "done",
]);

export interface ParsedSseBatch {
  events: RagStreamEvent[];
  remainder: string;
}

/**
 * Parse complete SSE frames from a raw UTF-8 buffer, returning remaining partial bytes.
 * Throws on invalid JSON payloads or unexpected event types so callers fail safely.
 */
export function parseSseFrames(buffer: string): ParsedSseBatch {
  const normalized = buffer.replace(/\r\n/g, "\n");
  const blocks = normalized.split("\n\n");
  const remainder = blocks.pop() ?? "";
  const events: RagStreamEvent[] = [];

  for (const rawBlock of blocks) {
    if (!rawBlock.trim()) {
      continue;
    }
    let eventName = "";
    const dataLines: string[] = [];
    for (const line of rawBlock.split("\n")) {
      if (line.startsWith(":")) {
        continue;
      }
      if (line.startsWith("event:")) {
        eventName = line.slice(6).trim();
      } else if (line.startsWith("data:")) {
        dataLines.push(line.slice(5).trimStart());
      }
    }
    if (!eventName && dataLines.length === 0) {
      continue;
    }
    if (!VALID_SSE_EVENTS.has(eventName)) {
      throw new ApiClientError(
        `Unexpected streaming event received (${eventName || "unknown"}).`,
        502,
        "invalid_stream_event",
      );
    }
    let parsed: unknown;
    try {
      parsed = JSON.parse(dataLines.join("\n"));
    } catch {
      throw new ApiClientError(
        "Malformed JSON payload in streaming response.",
        502,
        "invalid_stream_payload",
      );
    }
    if (!parsed || typeof parsed !== "object") {
      throw new ApiClientError(
        "Invalid streaming event payload structure.",
        502,
        "invalid_stream_payload",
      );
    }
    events.push({ event: eventName, data: parsed } as RagStreamEvent);
  }

  return { events, remainder };
}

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
  readonly retryAfterSeconds?: number;

  constructor(
    message: string,
    status: number,
    code = "request_failed",
    requestId?: string,
    details?: unknown,
    retryAfterSeconds?: number,
  ) {
    super(message);
    this.name = "ApiClientError";
    this.status = status;
    this.code = code;
    this.requestId = requestId;
    this.details = details;
    this.retryAfterSeconds = retryAfterSeconds;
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
  method?: "GET" | "POST" | "PUT" | "PATCH" | "DELETE";
  body?: unknown;
  signal?: AbortSignal;
  auth?: boolean;
  csrf?: boolean;
  retryOnUnauthorized?: boolean;
}

export interface UploadProgressInfo {
  loaded: number;
  total: number | null;
  percent: number | null;
}

export interface UploadRequestOptions {
  signal?: AbortSignal;
  onProgress?: (progress: UploadProgressInfo) => void;
}

export interface XmlHttpRequestLike {
  upload: {
    onprogress: ((event: { lengthComputable: boolean; loaded: number; total: number }) => void) | null;
  };
  onload: (() => void) | null;
  onerror: (() => void) | null;
  onabort: (() => void) | null;
  status: number;
  responseText: string;
  withCredentials: boolean;
  open(method: string, url: string, async?: boolean): void;
  setRequestHeader(name: string, value: string): void;
  getResponseHeader(name: string): string | null;
  send(body: FormData): void;
  abort(): void;
}

export interface ApiClientOptions {
  locks?: LockManagerLike | null;
  tabSync?: Pick<AuthTabSync, "withLock">;
  xhrFactory?: (() => XmlHttpRequestLike) | null;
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

  function parseRetryAfterHeader(raw: string | null): number | undefined {
    if (!raw) {
      return undefined;
    }
    const parsed = Number.parseInt(raw.trim(), 10);
    return Number.isFinite(parsed) && parsed > 0 ? parsed : undefined;
  }

  function buildErrorFromPayload(
    status: number,
    rawText: string,
    requestIdHeader: string | null,
    retryAfterHeader: string | null,
  ): ApiClientError {
    let message = `Request failed with HTTP ${status}`;
    let code = "http_error";
    let requestId = requestIdHeader ?? undefined;
    let details: unknown = undefined;
    const retryAfterSeconds = parseRetryAfterHeader(retryAfterHeader);

    if (rawText) {
      try {
        const body = JSON.parse(rawText) as Partial<ApiErrorEnvelope>;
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
    }

    return new ApiClientError(message, status, code, requestId, details, retryAfterSeconds);
  }

  async function parseError(response: Response): Promise<ApiClientError> {
    let rawText = "";
    try {
      rawText = await response.text();
    } catch {
      rawText = "";
    }
    return buildErrorFromPayload(
      response.status,
      rawText,
      response.headers.get("X-Request-ID"),
      response.headers.get("Retry-After"),
    );
  }

  function resolveXhrFactory(): (() => XmlHttpRequestLike) | null {
    if (options.xhrFactory !== undefined) {
      return options.xhrFactory;
    }
    // Use XHR only with real browser fetch so custom fetch mocks stay ergonomic in tests.
    if (fetchImpl === fetch && typeof XMLHttpRequest !== "undefined") {
      return () => new XMLHttpRequest() as unknown as XmlHttpRequestLike;
    }
    return null;
  }

  async function uploadMultipart<T>(
    path: string,
    formData: FormData,
    uploadOptions: UploadRequestOptions = {},
    retryOnUnauthorized = true,
  ): Promise<T> {
    const { signal, onProgress } = uploadOptions;
    if (signal?.aborted) {
      throw new DOMException("Upload cancelled.", "AbortError");
    }

    const xhrFactory = onProgress ? resolveXhrFactory() : null;

    if (xhrFactory) {
      const result = await new Promise<{ ok: true; data: T } | { ok: false; error: ApiClientError }>(
        (resolve, reject) => {
          const xhr = xhrFactory();
          const onAbortSignal = () => {
            xhr.abort();
          };
          if (signal) {
            signal.addEventListener("abort", onAbortSignal, { once: true });
          }

          const cleanup = () => {
            if (signal) {
              signal.removeEventListener("abort", onAbortSignal);
            }
          };

          xhr.open("POST", `${normalizedBase}${path}`, true);
          xhr.withCredentials = true;
          xhr.setRequestHeader("Accept", "application/json");
          // Do NOT set Content-Type manually; FormData boundary is generated by the browser.
          if (accessToken) {
            xhr.setRequestHeader("Authorization", `Bearer ${accessToken}`);
          }

          xhr.upload.onprogress = (event) => {
            if (event.lengthComputable && event.total > 0) {
              const percent = Math.min(100, Math.max(0, Math.round((event.loaded / event.total) * 100)));
              onProgress?.({ loaded: event.loaded, total: event.total, percent });
            } else {
              onProgress?.({ loaded: event.loaded, total: null, percent: null });
            }
          };

          xhr.onload = () => {
            cleanup();
            if (xhr.status >= 200 && xhr.status < 300) {
              try {
                resolve({ ok: true, data: JSON.parse(xhr.responseText) as T });
              } catch {
                resolve({
                  ok: false,
                  error: new ApiClientError(
                    "Invalid JSON response from server.",
                    xhr.status,
                    "invalid_response",
                    xhr.getResponseHeader("X-Request-ID") ?? undefined,
                  ),
                });
              }
              return;
            }
            resolve({
              ok: false,
              error: buildErrorFromPayload(
                xhr.status,
                xhr.responseText,
                xhr.getResponseHeader("X-Request-ID"),
                xhr.getResponseHeader("Retry-After"),
              ),
            });
          };

          xhr.onerror = () => {
            cleanup();
            reject(new TypeError("Network error while uploading document."));
          };

          xhr.onabort = () => {
            cleanup();
            reject(new DOMException("Upload cancelled.", "AbortError"));
          };

          xhr.send(formData);
        },
      );

      if (result.ok) {
        return result.data;
      }

      if (result.error.status === 401 && retryOnUnauthorized) {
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
        return uploadMultipart<T>(path, formData, uploadOptions, false);
      }

      throw result.error;
    }

    const headers: Record<string, string> = { Accept: "application/json" };
    // Never set Content-Type manually for FormData so the multipart boundary is preserved.
    if (accessToken) {
      headers.Authorization = `Bearer ${accessToken}`;
    }

    const response = await fetchImpl(`${normalizedBase}${path}`, {
      method: "POST",
      headers,
      body: formData,
      credentials: "include",
      signal,
    });

    if (response.status === 401 && retryOnUnauthorized) {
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
      return uploadMultipart<T>(path, formData, uploadOptions, false);
    }

    if (!response.ok) {
      throw await parseError(response);
    }

    return (await response.json()) as T;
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

    // Documents & asynchronous ingestion queue
    uploadDocument(
      organizationId: string,
      file: File,
      uploadOptions?: UploadRequestOptions,
    ): Promise<DocumentUploadResponse> {
      const formData = new FormData();
      formData.append("file", file, file.name);
      return uploadMultipart<DocumentUploadResponse>(
        `/api/v1/organizations/${organizationId}/documents`,
        formData,
        uploadOptions,
      );
    },
    listDocuments(
      organizationId: string,
      params: { limit?: number; offset?: number; status?: DocumentStatus } = {},
      signal?: AbortSignal,
    ): Promise<DocumentListResponse> {
      const query = new URLSearchParams();
      if (params.limit !== undefined) {
        query.set("limit", String(params.limit));
      }
      if (params.offset !== undefined) {
        query.set("offset", String(params.offset));
      }
      if (params.status) {
        query.set("status", params.status);
      }
      const qs = query.toString();
      return requestJson<DocumentListResponse>(
        `/api/v1/organizations/${organizationId}/documents${qs ? `?${qs}` : ""}`,
        { auth: true, signal },
      );
    },
    getDocumentDetail(
      organizationId: string,
      documentId: string,
      signal?: AbortSignal,
    ): Promise<DocumentDetailResponse> {
      return requestJson<DocumentDetailResponse>(
        `/api/v1/organizations/${organizationId}/documents/${documentId}`,
        { auth: true, signal },
      );
    },
    retryDocumentIngestion(
      organizationId: string,
      documentId: string,
    ): Promise<DocumentRetryResponse> {
      return requestJson<DocumentRetryResponse>(
        `/api/v1/organizations/${organizationId}/documents/${documentId}/retry`,
        { method: "POST", auth: true },
      );
    },
    deleteDocument(
      organizationId: string,
      documentId: string,
    ): Promise<{ message: string }> {
      return requestJson<{ message: string }>(
        `/api/v1/organizations/${organizationId}/documents/${documentId}`,
        { method: "DELETE", auth: true },
      );
    },
    listDocumentChunks(
      organizationId: string,
      documentId: string,
      params: { limit?: number; offset?: number } = {},
      signal?: AbortSignal,
    ): Promise<DocumentChunkListResponse> {
      const query = new URLSearchParams();
      if (params.limit !== undefined) {
        query.set("limit", String(params.limit));
      }
      if (params.offset !== undefined) {
        query.set("offset", String(params.offset));
      }
      const qs = query.toString();
      return requestJson<DocumentChunkListResponse>(
        `/api/v1/organizations/${organizationId}/documents/${documentId}/chunks${qs ? `?${qs}` : ""}`,
        { auth: true, signal },
      );
    },
    getDocumentChunkContext(
      organizationId: string,
      documentId: string,
      chunkId: string,
      contextWindow = 1,
      signal?: AbortSignal,
    ): Promise<DocumentChunkContextResponse> {
      const query = new URLSearchParams({ context_window: String(contextWindow) });
      return requestJson<DocumentChunkContextResponse>(
        `/api/v1/organizations/${organizationId}/documents/${documentId}/chunks/${chunkId}?${query.toString()}`,
        { auth: true, signal },
      );
    },
    async downloadDocument(
      organizationId: string,
      documentId: string,
      fallbackFilename = "document",
      signal?: AbortSignal,
      retryOnUnauthorized = true,
    ): Promise<{ blob: Blob; filename: string; contentType: string | null }> {
      const headers: Record<string, string> = {};
      if (accessToken) {
        headers.Authorization = `Bearer ${accessToken}`;
      }
      const response = await fetchImpl(
        `${normalizedBase}/api/v1/organizations/${organizationId}/documents/${documentId}/download`,
        {
          method: "GET",
          headers,
          credentials: "include",
          signal,
        },
      );
      if (response.status === 401 && retryOnUnauthorized) {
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
        return this.downloadDocument(organizationId, documentId, fallbackFilename, signal, false);
      }
      if (!response.ok) {
        throw await parseError(response);
      }
      const blob = await response.blob();
      const filename = extractFilenameFromDisposition(
        response.headers.get("Content-Disposition"),
        fallbackFilename,
      );
      return {
        blob,
        filename,
        contentType: response.headers.get("Content-Type"),
      };
    },

    // Tenant-scoped hybrid retrieval & grounded RAG (streaming + non-streaming)
    searchKnowledge(
      organizationId: string,
      payload: RagQueryPayload,
      signal?: AbortSignal,
    ): Promise<RagSearchResponse> {
      return requestJson<RagSearchResponse>(
        `/api/v1/organizations/${organizationId}/rag/search`,
        { method: "POST", body: payload, auth: true, signal },
      );
    },
    askKnowledge(
      organizationId: string,
      payload: RagQueryPayload,
      signal?: AbortSignal,
    ): Promise<RagAskResponse> {
      return requestJson<RagAskResponse>(
        `/api/v1/organizations/${organizationId}/rag/ask`,
        { method: "POST", body: payload, auth: true, signal },
      );
    },
    async streamAskKnowledge(
      organizationId: string,
      payload: RagQueryPayload,
      onEvent: (event: RagStreamEvent) => void,
      signal?: AbortSignal,
      retryOnUnauthorized = true,
    ): Promise<void> {
      const headers: Record<string, string> = {
        Accept: "text/event-stream",
        "Content-Type": "application/json",
      };
      if (accessToken) {
        headers.Authorization = `Bearer ${accessToken}`;
      }
      const response = await fetchImpl(
        `${normalizedBase}/api/v1/organizations/${organizationId}/rag/ask/stream`,
        {
          method: "POST",
          headers,
          body: JSON.stringify(payload),
          credentials: "include",
          signal,
        },
      );
      if (response.status === 401 && retryOnUnauthorized) {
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
        return this.streamAskKnowledge(organizationId, payload, onEvent, signal, false);
      }
      if (!response.ok) {
        throw await parseError(response);
      }
      if (!response.body) {
        throw new ApiClientError(
          "Streaming response body was unavailable.",
          502,
          "stream_unavailable",
        );
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder("utf-8");
      let buffer = "";
      let sawTerminal = false;

      try {
        while (true) {
          const { done, value } = await reader.read();
          if (done) {
            break;
          }
          buffer += decoder.decode(value, { stream: true });
          const parsed = parseSseFrames(buffer);
          buffer = parsed.remainder;
          for (const evt of parsed.events) {
            if (evt.event === "done" || evt.event === "cancelled") {
              sawTerminal = true;
            }
            onEvent(evt);
          }
        }
        buffer += decoder.decode();
        if (buffer.trim().length > 0) {
          const trailing = parseSseFrames(`${buffer}\n\n`);
          for (const evt of trailing.events) {
            if (evt.event === "done" || evt.event === "cancelled") {
              sawTerminal = true;
            }
            onEvent(evt);
          }
        }
        if (!sawTerminal && !signal?.aborted) {
          throw new ApiClientError(
            "Streaming connection ended unexpectedly before verification completed.",
            502,
            "incomplete_stream",
          );
        }
      } finally {
        try {
          reader.releaseLock();
        } catch {
          // Ignore already-released reader errors safely.
        }
      }
    },

    // Private per-(organization_id, user_id) persistent conversations & feedback
    createConversation(
      organizationId: string,
      payload: { title?: string } = {},
    ): Promise<ConversationSummaryResponse> {
      return requestJson<ConversationSummaryResponse>(
        `/api/v1/organizations/${organizationId}/conversations`,
        { method: "POST", body: payload, auth: true },
      );
    },
    listConversations(
      organizationId: string,
      params: { limit?: number; offset?: number } = {},
      signal?: AbortSignal,
    ): Promise<ConversationListResponse> {
      const query = new URLSearchParams();
      if (params.limit !== undefined) {
        query.set("limit", String(params.limit));
      }
      if (params.offset !== undefined) {
        query.set("offset", String(params.offset));
      }
      const qs = query.toString();
      return requestJson<ConversationListResponse>(
        `/api/v1/organizations/${organizationId}/conversations${qs ? `?${qs}` : ""}`,
        { auth: true, signal },
      );
    },
    getConversationDetail(
      organizationId: string,
      conversationId: string,
      params: { limit?: number; offset?: number } = {},
      signal?: AbortSignal,
    ): Promise<ConversationDetailResponse> {
      const query = new URLSearchParams();
      if (params.limit !== undefined) {
        query.set("limit", String(params.limit));
      }
      if (params.offset !== undefined) {
        query.set("offset", String(params.offset));
      }
      const qs = query.toString();
      return requestJson<ConversationDetailResponse>(
        `/api/v1/organizations/${organizationId}/conversations/${conversationId}${qs ? `?${qs}` : ""}`,
        { auth: true, signal },
      );
    },
    renameConversation(
      organizationId: string,
      conversationId: string,
      title: string,
    ): Promise<ConversationSummaryResponse> {
      return requestJson<ConversationSummaryResponse>(
        `/api/v1/organizations/${organizationId}/conversations/${conversationId}`,
        { method: "PATCH", body: { title }, auth: true },
      );
    },
    deleteConversation(
      organizationId: string,
      conversationId: string,
    ): Promise<{ message: string }> {
      return requestJson<{ message: string }>(
        `/api/v1/organizations/${organizationId}/conversations/${conversationId}`,
        { method: "DELETE", auth: true },
      );
    },
    setMessageFeedback(
      organizationId: string,
      conversationId: string,
      messageId: string,
      feedback: MessageFeedback | null,
    ): Promise<ConversationMessageResponse> {
      return requestJson<ConversationMessageResponse>(
        `/api/v1/organizations/${organizationId}/conversations/${conversationId}/messages/${messageId}/feedback`,
        { method: "PUT", body: { feedback }, auth: true },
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
