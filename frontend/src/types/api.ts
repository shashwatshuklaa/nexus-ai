export interface HealthResponse {
  status: "ok";
  app_name: string;
  version: string;
  environment: string;
  timestamp: string;
  uptime_seconds: number;
  python_version: string;
}

export interface OllamaModelInfo {
  name: string;
  size_bytes: number | null;
  family: string | null;
  parameter_size: string | null;
  quantization_level: string | null;
}

export interface OllamaStatusResponse {
  reachable: boolean;
  status: "connected" | "unavailable" | "error";
  base_url: string;
  model_count: number;
  models: OllamaModelInfo[];
  latency_ms: number | null;
  detail: string | null;
}

export interface ApiErrorEnvelope {
  error: {
    code: string;
    message: string;
    request_id?: string;
    details?: unknown;
  };
}
