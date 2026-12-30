import { useCallback, useEffect, useState } from "react";

import { apiClient } from "./api/client.ts";
import { AuthPage } from "./components/AuthPage.tsx";
import { KnowledgeWorkspace } from "./components/KnowledgeWorkspace.tsx";
import { OrganizationWorkspace } from "./components/OrganizationWorkspace.tsx";
import { ServiceCard } from "./components/ServiceCard.tsx";
import type { BadgeTone } from "./components/StatusBadge.tsx";
import { AuthProvider, useAuth } from "./context/AuthContext.tsx";
import { areDiagnosticsEnabled, normalizeAppPath } from "./state/authHelpers.ts";
import type {
  DatabaseStatusResponse,
  HealthResponse,
  OllamaStatusResponse,
} from "./types/api.ts";

interface AsyncState<T> {
  loading: boolean;
  data: T | null;
  error: string | null;
}

const INITIAL_HEALTH: AsyncState<HealthResponse> = { loading: true, data: null, error: null };
const INITIAL_DB: AsyncState<DatabaseStatusResponse> = { loading: true, data: null, error: null };
const INITIAL_OLLAMA: AsyncState<OllamaStatusResponse> = { loading: true, data: null, error: null };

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
  if (state.loading && !state.data) return { label: "Checking", tone: "checking" };
  if (state.error || !state.data) return { label: "Unreachable", tone: "offline" };
  return { label: "Operational", tone: "healthy" };
}

function getDbStatus(
  state: AsyncState<DatabaseStatusResponse>,
  diagnosticsDisabled: boolean,
): { label: string; tone: BadgeTone } {
  if (diagnosticsDisabled) return { label: "Disabled", tone: "checking" };
  if (state.loading && !state.data) return { label: "Checking", tone: "checking" };
  if (state.error || !state.data) return { label: "Check Failed", tone: "offline" };
  if (state.data.status === "connected") return { label: "Connected", tone: "healthy" };
  return { label: "Unavailable", tone: "offline" };
}

function getOllamaStatus(
  state: AsyncState<OllamaStatusResponse>,
  diagnosticsDisabled: boolean,
): { label: string; tone: BadgeTone } {
  if (diagnosticsDisabled) return { label: "Disabled", tone: "checking" };
  if (state.loading && !state.data) return { label: "Checking", tone: "checking" };
  if (state.error || !state.data) return { label: "Check Failed", tone: "offline" };
  if (state.data.status === "connected") return { label: "Connected", tone: "healthy" };
  if (state.data.status === "error") return { label: "Degraded", tone: "warning" };
  return { label: "Offline", tone: "warning" };
}

const ROADMAP_ITEMS = [
  { name: "Foundation & Auth", detail: "FastAPI, React/TS, Argon2, JWT, RBAC", status: "Done" },
  { name: "Ingestion & Hybrid RAG", detail: "Safe uploads, pgvector HNSW, FTS+RRF", status: "Done" },
  { name: "Hardening & Streaming (M4–5B)", detail: "Safe reindex, backups, CI, inspection & SSE", status: "Done" },
  { name: "Conversations & Nav (M5C)", detail: "Private threads, history, feedback", status: "Active" },
] as const;

function Dashboard({ onLogout }: { onLogout: () => Promise<void> }) {
  const { user, activeOrganization, sessionNotice, clearSessionNotice } = useAuth();
  const [health, setHealth] = useState<AsyncState<HealthResponse>>(INITIAL_HEALTH);
  const [dbStatus, setDbStatus] = useState<AsyncState<DatabaseStatusResponse>>(INITIAL_DB);
  const [ollama, setOllama] = useState<AsyncState<OllamaStatusResponse>>(INITIAL_OLLAMA);
  const [diagnosticsDisabled, setDiagnosticsDisabled] = useState(false);
  const [lastChecked, setLastChecked] = useState<Date | null>(null);
  const [isRefreshing, setIsRefreshing] = useState(false);

  const checkServices = useCallback(async (signal?: AbortSignal) => {
    setIsRefreshing(true);

    let healthData: HealthResponse | null = null;
    try {
      healthData = await apiClient.getHealth(signal);
      if (signal?.aborted) {
        return;
      }
      setHealth({ loading: false, data: healthData, error: null });
    } catch (err) {
      if (signal?.aborted) {
        return;
      }
      setHealth({
        loading: false,
        data: null,
        error: err instanceof Error ? err.message : "Unable to reach backend API.",
      });
      setDiagnosticsDisabled(false);
      setDbStatus({ loading: false, data: null, error: "Backend API is unreachable." });
      setOllama({ loading: false, data: null, error: "Backend API is unreachable." });
      setLastChecked(new Date());
      setIsRefreshing(false);
      return;
    }

    // Do not call /health/db or /health/ollama when diagnostics are disabled in staging/prod.
    if (!areDiagnosticsEnabled(healthData)) {
      setDiagnosticsDisabled(true);
      setDbStatus({ loading: false, data: null, error: null });
      setOllama({ loading: false, data: null, error: null });
      setLastChecked(new Date());
      setIsRefreshing(false);
      return;
    }

    setDiagnosticsDisabled(false);
    const [dbResult, ollamaResult] = await Promise.allSettled([
      apiClient.getDatabaseStatus(signal),
      apiClient.getOllamaStatus(signal),
    ]);

    if (signal?.aborted) {
      return;
    }

    setDbStatus(
      dbResult.status === "fulfilled"
        ? { loading: false, data: dbResult.value, error: null }
        : {
            loading: false,
            data: null,
            error:
              dbResult.reason instanceof Error
                ? dbResult.reason.message
                : "Unable to check database status.",
          },
    );

    setOllama(
      ollamaResult.status === "fulfilled"
        ? { loading: false, data: ollamaResult.value, error: null }
        : {
            loading: false,
            data: null,
            error:
              ollamaResult.reason instanceof Error
                ? ollamaResult.reason.message
                : "Unable to query Ollama connectivity.",
          },
    );

    setLastChecked(new Date());
    setIsRefreshing(false);
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    void checkServices(controller.signal);
    return () => controller.abort();
  }, [checkServices]);

  const backendBadge = getBackendStatus(health);
  const dbBadge = getDbStatus(dbStatus, diagnosticsDisabled);
  const ollamaBadge = getOllamaStatus(ollama, diagnosticsDisabled);

  return (
    <div className="mx-auto flex min-h-screen max-w-7xl flex-col px-6 py-10 sm:px-8 lg:px-10">
      <header className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-800/80 pb-6">
        <div className="flex items-center gap-3.5">
          <img
            src="/nexus-mark.svg"
            alt="Nexus AI logo"
            className="h-10 w-10 rounded-xl shadow-lg shadow-indigo-500/20"
          />
          <div>
            <div className="flex items-center gap-2.5">
              <h1 className="text-xl font-semibold tracking-tight text-white">Nexus AI</h1>
              <span className="rounded-md border border-indigo-500/30 bg-indigo-500/10 px-2 py-0.5 text-[11px] font-medium text-indigo-300">
                Milestone 5C
              </span>
            </div>
            <p className="text-sm text-slate-400">Enterprise AI Knowledge Assistant</p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          {user && (
            <div className="hidden text-right sm:block">
              <p className="text-xs font-medium text-slate-200">{user.name}</p>
              <p className="text-[11px] text-slate-500">{user.email}</p>
            </div>
          )}
          {lastChecked && (
            <span className="hidden text-xs text-slate-500 md:inline">
              Updated {lastChecked.toLocaleTimeString()}
            </span>
          )}
          <button
            type="button"
            onClick={() => void checkServices()}
            disabled={isRefreshing}
            className="inline-flex cursor-pointer items-center gap-2 rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-xs font-medium text-slate-200 transition hover:border-indigo-500/60 hover:bg-slate-800 disabled:cursor-not-allowed disabled:opacity-60"
          >
            <span
              className={`h-1.5 w-1.5 rounded-full bg-indigo-400 ${isRefreshing ? "animate-ping" : ""}`}
              aria-hidden="true"
            />
            {isRefreshing ? "Checking..." : "Refresh"}
          </button>
          <button
            type="button"
            onClick={() => void onLogout()}
            className="cursor-pointer rounded-lg border border-slate-700/80 bg-slate-950 px-3 py-2 text-xs font-medium text-slate-300 transition hover:border-rose-500/50 hover:text-rose-200"
          >
            Sign Out
          </button>
        </div>
      </header>

      <main className="mt-8 flex-1 space-y-8">
        {sessionNotice && (
          <div
            role="alert"
            className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-amber-500/30 bg-amber-500/10 px-4 py-3 text-xs text-amber-200"
          >
            <span>{sessionNotice}</span>
            <button
              type="button"
              onClick={clearSessionNotice}
              className="cursor-pointer rounded-md border border-amber-400/30 px-2 py-0.5 text-[11px] font-medium text-amber-100 hover:bg-amber-500/20"
            >
              Dismiss
            </button>
          </div>
        )}
        {activeOrganization && (
          <KnowledgeWorkspace
            key={activeOrganization.organization_id}
            organization={activeOrganization}
          />
        )}
        <OrganizationWorkspace />

        <div className="grid gap-6 lg:grid-cols-3">
          <ServiceCard
            title="Backend API"
            subtitle="FastAPI liveness (GET /api/v1/health)"
            statusLabel={backendBadge.label}
            tone={backendBadge.tone}
          >
            {health.data ? (
              <dl className="grid grid-cols-2 gap-3 text-xs">
                <div className="rounded-xl border border-slate-800/80 bg-slate-950/50 p-3">
                  <dt className="text-slate-500">Version</dt>
                  <dd className="mt-1 font-mono text-slate-100">v{health.data.version}</dd>
                </div>
                <div className="rounded-xl border border-slate-800/80 bg-slate-950/50 p-3">
                  <dt className="text-slate-500">Environment</dt>
                  <dd className="mt-1 capitalize text-slate-100">
                    {health.data.environment ?? "production"}
                  </dd>
                </div>
                <div className="col-span-2 rounded-xl border border-slate-800/80 bg-slate-950/50 p-3">
                  <dt className="text-slate-500">Uptime / Python</dt>
                  <dd className="mt-1 font-mono text-slate-100">
                    {health.data.uptime_seconds != null
                      ? formatUptime(health.data.uptime_seconds)
                      : "—"}{" "}
                    · {health.data.python_version ?? "—"}
                  </dd>
                </div>
              </dl>
            ) : health.error ? (
              <p className="rounded-xl border border-rose-500/30 bg-rose-500/10 p-3 text-xs text-rose-200">
                {health.error}
              </p>
            ) : (
              <p className="text-xs text-slate-400">Contacting backend API...</p>
            )}
          </ServiceCard>

          <ServiceCard
            title="Database"
            subtitle="PostgreSQL probe (GET /api/v1/health/db)"
            statusLabel={dbBadge.label}
            tone={dbBadge.tone}
          >
            {diagnosticsDisabled ? (
              <p className="rounded-xl border border-slate-800/80 bg-slate-950/50 p-3 text-xs text-slate-400">
                Database diagnostics are disabled in staging/production.
              </p>
            ) : dbStatus.data ? (
              <dl className="grid grid-cols-2 gap-3 text-xs">
                <div className="rounded-xl border border-slate-800/80 bg-slate-950/50 p-3">
                  <dt className="text-slate-500">Dialect</dt>
                  <dd className="mt-1 font-mono text-slate-100">
                    {dbStatus.data.dialect ?? "—"}
                  </dd>
                </div>
                <div className="rounded-xl border border-slate-800/80 bg-slate-950/50 p-3">
                  <dt className="text-slate-500">Latency</dt>
                  <dd className="mt-1 font-mono text-slate-100">
                    {dbStatus.data.latency_ms !== null ? `${dbStatus.data.latency_ms} ms` : "—"}
                  </dd>
                </div>
                {dbStatus.data.detail && (
                  <div className="col-span-2 rounded-xl border border-rose-500/30 bg-rose-500/10 p-3 text-rose-200">
                    {dbStatus.data.detail}
                  </div>
                )}
              </dl>
            ) : dbStatus.error ? (
              <p className="rounded-xl border border-rose-500/30 bg-rose-500/10 p-3 text-xs text-rose-200">
                {dbStatus.error}
              </p>
            ) : (
              <p className="text-xs text-slate-400">Checking database connectivity...</p>
            )}
          </ServiceCard>

          <ServiceCard
            title="Local AI (Ollama)"
            subtitle="Model discovery via /api/tags"
            statusLabel={ollamaBadge.label}
            tone={ollamaBadge.tone}
          >
            {diagnosticsDisabled ? (
              <p className="rounded-xl border border-slate-800/80 bg-slate-950/50 p-3 text-xs text-slate-400">
                Ollama diagnostics are disabled in staging/production.
              </p>
            ) : ollama.data ? (
              <div className="space-y-3">
                <dl className="grid grid-cols-2 gap-3 text-xs">
                  <div className="rounded-xl border border-slate-800/80 bg-slate-950/50 p-3">
                    <dt className="text-slate-500">Models</dt>
                    <dd className="mt-1 font-medium text-slate-100">{ollama.data.model_count}</dd>
                  </div>
                  <div className="rounded-xl border border-slate-800/80 bg-slate-950/50 p-3">
                    <dt className="text-slate-500">Latency</dt>
                    <dd className="mt-1 font-mono text-slate-100">
                      {ollama.data.latency_ms !== null ? `${ollama.data.latency_ms} ms` : "—"}
                    </dd>
                  </div>
                </dl>

                {ollama.data.models.length > 0 && (
                  <ul className="divide-y divide-slate-800/80 overflow-hidden rounded-xl border border-slate-800/80 bg-slate-950/40">
                    {ollama.data.models.map((model) => (
                      <li
                        key={model.name}
                        className="flex items-center justify-between gap-3 px-3 py-2 text-xs"
                      >
                        <span className="truncate font-mono text-slate-200">{model.name}</span>
                        <span className="shrink-0 font-mono text-slate-500">
                          {formatBytes(model.size_bytes)}
                        </span>
                      </li>
                    ))}
                  </ul>
                )}
              </div>
            ) : ollama.error ? (
              <p className="rounded-xl border border-rose-500/30 bg-rose-500/10 p-3 text-xs text-rose-200">
                {ollama.error}
              </p>
            ) : (
              <p className="text-xs text-slate-400">Querying Ollama connectivity...</p>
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
                    : item.status === "Done"
                      ? "border-emerald-500/30 bg-emerald-500/5"
                      : "border-slate-800/80 bg-slate-950/40"
                }`}
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="text-xs font-medium text-slate-200">{item.name}</span>
                  <span
                    className={`rounded px-1.5 py-0.5 text-[10px] font-medium ${
                      item.status === "Active"
                        ? "bg-indigo-500/20 text-indigo-300"
                        : item.status === "Done"
                          ? "bg-emerald-500/20 text-emerald-300"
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
        <span>Nexus AI · Multi-tenant hybrid pgvector RAG workspace</span>
        <span>Local-first document ingestion and grounded citations via Ollama</span>
      </footer>
    </div>
  );
}

function AppRouter() {
  const { user, isInitializing, logout } = useAuth();
  const [path, setPath] = useState<"/login" | "/register" | "/">(() =>
    normalizeAppPath(window.location.pathname),
  );

  const navigate = useCallback((target: "/login" | "/register" | "/") => {
    if (window.location.pathname !== target) {
      window.history.pushState({}, "", target);
    }
    setPath(target);
  }, []);

  useEffect(() => {
    const onPopState = () => setPath(normalizeAppPath(window.location.pathname));
    window.addEventListener("popstate", onPopState);
    return () => window.removeEventListener("popstate", onPopState);
  }, []);

  useEffect(() => {
    if (isInitializing) {
      return;
    }
    if (!user && path === "/") {
      navigate("/login");
    } else if (user && (path === "/login" || path === "/register")) {
      navigate("/");
    }
  }, [isInitializing, user, path, navigate]);

  if (isInitializing) {
    return (
      <div className="flex min-h-screen items-center justify-center">
        <div className="flex items-center gap-3 text-sm text-slate-400">
          <span className="h-2 w-2 animate-ping rounded-full bg-indigo-400" />
          Restoring session...
        </div>
      </div>
    );
  }

  if (!user) {
    return <AuthPage mode={path === "/register" ? "register" : "login"} onNavigate={navigate} />;
  }

  return (
    <Dashboard
      onLogout={async () => {
        const loggedOut = await logout();
        if (loggedOut) {
          navigate("/login");
        }
      }}
    />
  );
}

export default function App() {
  return (
    <AuthProvider>
      <AppRouter />
    </AuthProvider>
  );
}
