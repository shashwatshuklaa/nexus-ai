import { useCallback, useEffect, useState } from "react";

import { apiClient } from "./api/client.ts";
import { ServiceCard } from "./components/ServiceCard.tsx";
import type { BadgeTone } from "./components/StatusBadge.tsx";
import type { HealthResponse, OllamaStatusResponse } from "./types/api.ts";

interface AsyncState<T> {
  loading: boolean;
  data: T | null;
  error: string | null;
}

const INITIAL_HEALTH: AsyncState<HealthResponse> = {
  loading: true,
  data: null,
  error: null,
};

const INITIAL_OLLAMA: AsyncState<OllamaStatusResponse> = {
  loading: true,
  data: null,
  error: null,
};

function formatBytes(bytes: number | null): string {
  if (bytes === null || bytes <= 0) {
    return "—";
  }
  const units = ["B", "KB", "MB", "GB"];
  let value = bytes;
  let idx = 0;
  while (value >= 1024 && idx < units.length - 1) {
    value /= 1024;
    idx += 1;
  }
  return `${value.toFixed(value >= 100 || idx === 0 ? 0 : 1)} ${units[idx]}`;
}

function formatUptime(seconds: number): string {
  if (seconds < 60) {
    return `${seconds.toFixed(1)}s`;
  }
  const mins = Math.floor(seconds / 60);
  const rem = Math.floor(seconds % 60);
  return `${mins}m ${rem}s`;
}

function getBackendStatus(state: AsyncState<HealthResponse>): { label: string; tone: BadgeTone } {
  if (state.loading && !state.data) {
    return { label: "Checking", tone: "checking" };
  }
  if (state.error || !state.data) {
    return { label: "Unreachable", tone: "offline" };
  }
  return { label: "Operational", tone: "healthy" };
}

function getOllamaStatus(
  state: AsyncState<OllamaStatusResponse>,
): { label: string; tone: BadgeTone } {
  if (state.loading && !state.data) {
    return { label: "Checking", tone: "checking" };
  }
  if (state.error || !state.data) {
    return { label: "Check Failed", tone: "offline" };
  }
  if (state.data.status === "connected") {
    return { label: "Connected", tone: "healthy" };
  }
  if (state.data.status === "error") {
    return { label: "Degraded", tone: "warning" };
  }
  return { label: "Offline", tone: "warning" };
}

const ROADMAP_ITEMS = [
  { name: "Foundation & Connectivity", detail: "FastAPI, React/TS, Ollama probe", status: "Active" },
  { name: "Identity & Multi-Tenancy", detail: "Auth, RBAC, tenant isolation", status: "Planned" },
  { name: "Document Ingestion", detail: "Parsing, chunking, indexing pipeline", status: "Planned" },
  { name: "Vector Storage & RAG", detail: "Embeddings, citations, grounded QA", status: "Planned" },
] as const;

export default function App() {
  const [health, setHealth] = useState<AsyncState<HealthResponse>>(INITIAL_HEALTH);
  const [ollama, setOllama] = useState<AsyncState<OllamaStatusResponse>>(INITIAL_OLLAMA);
  const [lastChecked, setLastChecked] = useState<Date | null>(null);
  const [isRefreshing, setIsRefreshing] = useState(false);

  const checkServices = useCallback(async (signal?: AbortSignal) => {
    setIsRefreshing(true);

    const [healthResult, ollamaResult] = await Promise.allSettled([
      apiClient.getHealth(signal),
      apiClient.getOllamaStatus(signal),
    ]);

    if (signal?.aborted) {
      return;
    }

    if (healthResult.status === "fulfilled") {
      setHealth({ loading: false, data: healthResult.value, error: null });
    } else {
      const message =
        healthResult.reason instanceof Error
          ? healthResult.reason.message
          : "Unable to reach backend API.";
      setHealth({ loading: false, data: null, error: message });
    }

    if (ollamaResult.status === "fulfilled") {
      setOllama({ loading: false, data: ollamaResult.value, error: null });
    } else {
      const message =
        ollamaResult.reason instanceof Error
          ? ollamaResult.reason.message
          : "Unable to query Ollama connectivity.";
      setOllama({ loading: false, data: null, error: message });
    }

    setLastChecked(new Date());
    setIsRefreshing(false);
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    void checkServices(controller.signal);
    return () => controller.abort();
  }, [checkServices]);

  const backendBadge = getBackendStatus(health);
  const ollamaBadge = getOllamaStatus(ollama);

  return (
    <div className="mx-auto flex min-h-screen max-w-6xl flex-col px-6 py-10 sm:px-8 lg:px-10">
      <header className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-800/80 pb-6">
        <div className="flex items-center gap-3.5">
          <img src="/nexus-mark.svg" alt="Nexus AI logo" className="h-10 w-10 rounded-xl shadow-lg shadow-indigo-500/20" />
          <div>
            <div className="flex items-center gap-2.5">
              <h1 className="text-xl font-semibold tracking-tight text-white">Nexus AI</h1>
              <span className="rounded-md border border-indigo-500/30 bg-indigo-500/10 px-2 py-0.5 text-[11px] font-medium text-indigo-300">
                Milestone 1
              </span>
            </div>
            <p className="text-sm text-slate-400">Enterprise AI Knowledge Assistant</p>
          </div>
        </div>

        <div className="flex items-center gap-3">
          {lastChecked && (
            <span className="text-xs text-slate-500">
              Updated {lastChecked.toLocaleTimeString()}
            </span>
          )}
          <button
            type="button"
            onClick={() => void checkServices()}
            disabled={isRefreshing}
            className="inline-flex cursor-pointer items-center gap-2 rounded-lg border border-slate-700 bg-slate-900 px-3.5 py-2 text-xs font-medium text-slate-200 transition hover:border-indigo-500/60 hover:bg-slate-800 disabled:cursor-not-allowed disabled:opacity-60"
          >
            <span
              className={`h-1.5 w-1.5 rounded-full bg-indigo-400 ${isRefreshing ? "animate-ping" : ""}`}
              aria-hidden="true"
            />
            {isRefreshing ? "Checking..." : "Refresh Status"}
          </button>
        </div>
      </header>

      <main className="mt-8 flex-1 space-y-8">
        <section className="rounded-2xl border border-slate-800/80 bg-gradient-to-br from-slate-900/90 via-slate-900/70 to-indigo-950/30 p-7">
          <p className="text-xs font-medium uppercase tracking-widest text-indigo-400">
            System Foundation
          </p>
          <h2 className="mt-2 max-w-2xl text-2xl font-semibold tracking-tight text-white sm:text-3xl">
            Local-first platform readiness dashboard
          </h2>
          <p className="mt-3 max-w-2xl text-sm leading-6 text-slate-400">
            This initial workspace verifies connectivity between the React client, the FastAPI
            backend, and the local Ollama runtime without loading or downloading any models.
          </p>
        </section>

        <div className="grid gap-6 lg:grid-cols-2">
          <ServiceCard
            title="Backend API"
            subtitle="FastAPI service health and runtime metadata (GET /api/v1/health)"
            statusLabel={backendBadge.label}
            tone={backendBadge.tone}
          >
            {health.data ? (
              <dl className="grid grid-cols-2 gap-4 text-sm">
                <div className="rounded-xl border border-slate-800/80 bg-slate-950/50 p-3.5">
                  <dt className="text-xs text-slate-500">Application</dt>
                  <dd className="mt-1 font-medium text-slate-100">{health.data.app_name}</dd>
                </div>
                <div className="rounded-xl border border-slate-800/80 bg-slate-950/50 p-3.5">
                  <dt className="text-xs text-slate-500">Version</dt>
                  <dd className="mt-1 font-mono text-slate-100">v{health.data.version}</dd>
                </div>
                <div className="rounded-xl border border-slate-800/80 bg-slate-950/50 p-3.5">
                  <dt className="text-xs text-slate-500">Environment</dt>
                  <dd className="mt-1 capitalize text-slate-100">{health.data.environment}</dd>
                </div>
                <div className="rounded-xl border border-slate-800/80 bg-slate-950/50 p-3.5">
                  <dt className="text-xs text-slate-500">Uptime / Python</dt>
                  <dd className="mt-1 font-mono text-slate-100">
                    {formatUptime(health.data.uptime_seconds)} · {health.data.python_version}
                  </dd>
                </div>
              </dl>
            ) : health.error ? (
              <div className="rounded-xl border border-rose-500/30 bg-rose-500/10 p-4 text-sm text-rose-200">
                <p className="font-medium">Unable to connect to the FastAPI backend.</p>
                <p className="mt-1 text-xs text-rose-300/90">{health.error}</p>
              </div>
            ) : (
              <p className="text-sm text-slate-400">Contacting backend API...</p>
            )}
          </ServiceCard>

          <ServiceCard
            title="Local AI Runtime (Ollama)"
            subtitle="Read-only model discovery via /api/tags (no model loading)"
            statusLabel={ollamaBadge.label}
            tone={ollamaBadge.tone}
          >
            {ollama.data ? (
              <div className="space-y-4">
                <dl className="grid grid-cols-3 gap-3 text-sm">
                  <div className="rounded-xl border border-slate-800/80 bg-slate-950/50 p-3">
                    <dt className="text-xs text-slate-500">Endpoint</dt>
                    <dd className="mt-1 truncate font-mono text-xs text-slate-200" title={ollama.data.base_url}>
                      {ollama.data.base_url.replace(/^https?:\/\//, "")}
                    </dd>
                  </div>
                  <div className="rounded-xl border border-slate-800/80 bg-slate-950/50 p-3">
                    <dt className="text-xs text-slate-500">Models</dt>
                    <dd className="mt-1 font-medium text-slate-100">{ollama.data.model_count}</dd>
                  </div>
                  <div className="rounded-xl border border-slate-800/80 bg-slate-950/50 p-3">
                    <dt className="text-xs text-slate-500">Latency</dt>
                    <dd className="mt-1 font-mono text-xs text-slate-200">
                      {ollama.data.latency_ms !== null ? `${ollama.data.latency_ms} ms` : "—"}
                    </dd>
                  </div>
                </dl>

                {ollama.data.detail && (
                  <p className="rounded-xl border border-amber-500/30 bg-amber-500/10 px-3.5 py-2.5 text-xs text-amber-200">
                    {ollama.data.detail}
                  </p>
                )}

                {ollama.data.models.length > 0 ? (
                  <ul className="divide-y divide-slate-800/80 overflow-hidden rounded-xl border border-slate-800/80 bg-slate-950/40">
                    {ollama.data.models.map((model) => (
                      <li
                        key={model.name}
                        className="flex items-center justify-between gap-4 px-4 py-2.5 text-xs"
                      >
                        <div className="min-w-0">
                          <p className="truncate font-mono font-medium text-slate-100">
                            {model.name}
                          </p>
                          <p className="text-slate-500">
                            {[model.family, model.parameter_size, model.quantization_level]
                              .filter(Boolean)
                              .join(" · ") || "Local GGUF model"}
                          </p>
                        </div>
                        <span className="shrink-0 font-mono text-slate-400">
                          {formatBytes(model.size_bytes)}
                        </span>
                      </li>
                    ))}
                  </ul>
                ) : ollama.data.reachable && ollama.data.status === "connected" ? (
                  <p className="text-xs text-slate-500">
                    Ollama is reachable, with no local models reported.
                  </p>
                ) : null}
              </div>
            ) : ollama.error ? (
              <div className="rounded-xl border border-rose-500/30 bg-rose-500/10 p-4 text-sm text-rose-200">
                <p className="font-medium">Could not complete Ollama status check.</p>
                <p className="mt-1 text-xs text-rose-300/90">{ollama.error}</p>
              </div>
            ) : (
              <p className="text-sm text-slate-400">Querying Ollama connectivity...</p>
            )}
          </ServiceCard>
        </div>

        <section className="rounded-2xl border border-slate-800/80 bg-slate-900/50 p-6">
          <h3 className="text-sm font-semibold text-white">Delivery Roadmap</h3>
          <div className="mt-4 grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
            {ROADMAP_ITEMS.map((item) => (
              <div
                key={item.name}
                className={`rounded-xl border p-4 ${
                  item.status === "Active"
                    ? "border-indigo-500/40 bg-indigo-500/10"
                    : "border-slate-800/80 bg-slate-950/40"
                }`}
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="text-xs font-medium text-slate-200">{item.name}</span>
                  <span
                    className={`rounded px-1.5 py-0.5 text-[10px] font-medium ${
                      item.status === "Active"
                        ? "bg-indigo-500/20 text-indigo-300"
                        : "bg-slate-800 text-slate-400"
                    }`}
                  >
                    {item.status}
                  </span>
                </div>
                <p className="mt-2 text-xs text-slate-400">{item.detail}</p>
              </div>
            ))}
          </div>
        </section>
      </main>

      <footer className="mt-10 flex flex-wrap items-center justify-between gap-2 border-t border-slate-800/70 pt-5 text-xs text-slate-500">
        <span>Nexus AI · Local CPU-friendly foundation</span>
        <span>Auth, ingestion, vector storage, and RAG are intentionally deferred</span>
      </footer>
    </div>
  );
}
