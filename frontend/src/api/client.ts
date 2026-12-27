import type {
  ApiErrorEnvelope,
  HealthResponse,
  OllamaStatusResponse,
} from "../types/api.ts";

export class ApiClientError extends Error {
  readonly status: number;
  readonly code: string;
  readonly requestId?: string;

  constructor(message: string, status: number, code = "request_failed", requestId?: string) {
    super(message);
    this.name = "ApiClientError";
    this.status = status;
    this.code = code;
    this.requestId = requestId;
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

export function createApiClient(
  baseUrl = getDefaultBaseUrl(),
  fetchImpl: typeof fetch = fetch,
) {
  const normalizedBase = resolveApiBaseUrl(baseUrl);

  async function requestJson<T>(path: string, signal?: AbortSignal): Promise<T> {
    const response = await fetchImpl(`${normalizedBase}${path}`, {
      method: "GET",
      headers: { Accept: "application/json" },
      signal,
    });

    if (!response.ok) {
      let message = `Request failed with HTTP ${response.status}`;
      let code = "http_error";
      let requestId = response.headers.get("X-Request-ID") ?? undefined;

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
      } catch {
        // Keep default HTTP error message when body is not JSON.
      }

      throw new ApiClientError(message, response.status, code, requestId);
    }

    return (await response.json()) as T;
  }

  return {
    getHealth(signal?: AbortSignal): Promise<HealthResponse> {
      return requestJson<HealthResponse>("/api/v1/health", signal);
    },
    getOllamaStatus(signal?: AbortSignal): Promise<OllamaStatusResponse> {
      return requestJson<OllamaStatusResponse>("/api/v1/health/ollama", signal);
    },
  };
}

export const apiClient = createApiClient();
