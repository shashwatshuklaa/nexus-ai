import { useEffect, useRef, useState } from "react";

import { apiClient } from "../api/client.ts";
import {
  createStaleGuard,
  formatFileSize,
  formatKnowledgeApiError,
  getDocumentStatusMeta,
} from "../state/knowledgeHelpers.ts";
import type { DocumentDetailResponse } from "../types/api.ts";
import { StatusBadge } from "./StatusBadge.tsx";

interface DocumentDetailDialogProps {
  organizationId: string;
  documentId: string;
  onClose: () => void;
}

function formatTimestamp(raw: string | null): string {
  if (!raw) {
    return "—";
  }
  const date = new Date(raw);
  if (Number.isNaN(date.getTime())) {
    return "—";
  }
  return date.toLocaleString();
}

export function DocumentDetailDialog({
  organizationId,
  documentId,
  onClose,
}: DocumentDetailDialogProps) {
  const [detail, setDetail] = useState<DocumentDetailResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<{ message: string; requestId: string | null } | null>(null);
  const closeButtonRef = useRef<HTMLButtonElement | null>(null);
  const guardRef = useRef(createStaleGuard());

  useEffect(() => {
    closeButtonRef.current?.focus();
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        onClose();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [onClose]);

  useEffect(() => {
    const controller = new AbortController();
    const token = guardRef.current.next(`${organizationId}:${documentId}`);
    setLoading(true);
    setError(null);
    setDetail(null);

    void apiClient
      .getDocumentDetail(organizationId, documentId, controller.signal)
      .then((data) => {
        if (controller.signal.aborted || !guardRef.current.isCurrent(`${organizationId}:${documentId}`, token)) {
          return;
        }
        setDetail(data);
        setLoading(false);
      })
      .catch((err) => {
        if (controller.signal.aborted || !guardRef.current.isCurrent(`${organizationId}:${documentId}`, token)) {
          return;
        }
        const formatted = formatKnowledgeApiError(err, "Unable to load document details.");
        setError({ message: formatted.message, requestId: formatted.requestId });
        setLoading(false);
      });

    return () => {
      controller.abort();
      guardRef.current.invalidate();
    };
  }, [organizationId, documentId]);

  const statusMeta = detail ? getDocumentStatusMeta(detail.status) : null;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/80 p-4 backdrop-blur-sm"
      role="dialog"
      aria-modal="true"
      aria-labelledby="document-detail-title"
      onMouseDown={(event) => {
        if (event.target === event.currentTarget) {
          onClose();
        }
      }}
    >
      <div className="w-full max-w-lg rounded-2xl border border-slate-700/80 bg-slate-900 p-6 shadow-2xl shadow-slate-950/80">
        <div className="flex items-start justify-between gap-4 border-b border-slate-800 pb-4">
          <div className="min-w-0">
            <h3
              id="document-detail-title"
              className="truncate text-base font-semibold text-white"
              title={detail?.original_filename ?? "Document Details"}
            >
              {detail ? detail.original_filename : "Document Details"}
            </h3>
            <p className="mt-1 text-xs text-slate-400">
              Organization-scoped metadata and latest ingestion job status
            </p>
          </div>
          <button
            ref={closeButtonRef}
            type="button"
            onClick={onClose}
            aria-label="Close document details"
            className="shrink-0 cursor-pointer rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1 text-xs font-medium text-slate-300 transition hover:border-indigo-500/60 hover:text-white focus:outline-none focus:ring-2 focus:ring-indigo-500/50"
          >
            Close
          </button>
        </div>

        <div className="mt-5 space-y-4">
          {loading ? (
            <p className="text-xs text-slate-400">Loading document metadata...</p>
          ) : error ? (
            <div
              role="alert"
              className="rounded-xl border border-rose-500/30 bg-rose-500/10 p-3.5 text-xs text-rose-200"
            >
              <p>{error.message}</p>
              {error.requestId && (
                <p className="mt-1 font-mono text-[11px] text-rose-300/80">
                  Request ID: {error.requestId}
                </p>
              )}
            </div>
          ) : detail && statusMeta ? (
            <>
              <div className="flex flex-wrap items-center gap-2">
                <StatusBadge label={statusMeta.label} tone={statusMeta.tone} />
                <span className="rounded-md border border-slate-700 bg-slate-950 px-2 py-0.5 font-mono text-[11px] uppercase text-slate-300">
                  {detail.file_extension}
                </span>
                <span className="font-mono text-xs text-slate-400">
                  {formatFileSize(detail.size_bytes)}
                </span>
              </div>

              <dl className="grid grid-cols-2 gap-3 text-xs">
                <div className="rounded-xl border border-slate-800/80 bg-slate-950/50 p-3">
                  <dt className="text-slate-500">Chunks Indexed</dt>
                  <dd className="mt-1 font-mono text-slate-100">{detail.chunk_count}</dd>
                </div>
                <div className="rounded-xl border border-slate-800/80 bg-slate-950/50 p-3">
                  <dt className="text-slate-500">Embedding Model</dt>
                  <dd className="mt-1 truncate font-mono text-slate-100">
                    {detail.embedding_model ?? "—"}
                  </dd>
                </div>
                <div className="rounded-xl border border-slate-800/80 bg-slate-950/50 p-3">
                  <dt className="text-slate-500">Uploaded</dt>
                  <dd className="mt-1 text-slate-200">{formatTimestamp(detail.created_at)}</dd>
                </div>
                <div className="rounded-xl border border-slate-800/80 bg-slate-950/50 p-3">
                  <dt className="text-slate-500">Processed</dt>
                  <dd className="mt-1 text-slate-200">{formatTimestamp(detail.processed_at)}</dd>
                </div>
                <div className="col-span-2 rounded-xl border border-slate-800/80 bg-slate-950/50 p-3">
                  <dt className="text-slate-500">Content SHA-256</dt>
                  <dd className="mt-1 break-all font-mono text-[11px] text-slate-300">
                    {detail.content_hash}
                  </dd>
                </div>
              </dl>

              {detail.error_message && (
                <div className="rounded-xl border border-rose-500/30 bg-rose-500/10 p-3 text-xs text-rose-200">
                  <p className="font-medium text-rose-100">Processing Error</p>
                  <p className="mt-1">{detail.error_message}</p>
                  {detail.error_code && (
                    <p className="mt-1 font-mono text-[11px] text-rose-300/80">
                      Code: {detail.error_code}
                    </p>
                  )}
                </div>
              )}

              {detail.latest_job && (
                <div className="rounded-xl border border-slate-800/80 bg-slate-950/40 p-3.5 text-xs">
                  <div className="flex items-center justify-between gap-2">
                    <p className="font-medium text-slate-200">Latest Ingestion Job</p>
                    <span className="rounded border border-slate-700 bg-slate-900 px-2 py-0.5 font-mono text-[11px] capitalize text-slate-300">
                      {detail.latest_job.status}
                    </span>
                  </div>
                  <dl className="mt-2.5 grid grid-cols-2 gap-2 text-[11px]">
                    <div>
                      <dt className="text-slate-500">Attempts</dt>
                      <dd className="mt-0.5 font-mono text-slate-200">
                        {detail.latest_job.attempt_count} / {detail.latest_job.max_attempts}
                      </dd>
                    </div>
                    <div>
                      <dt className="text-slate-500">Job Type</dt>
                      <dd className="mt-0.5 capitalize text-slate-200">
                        {detail.latest_job.job_type}
                      </dd>
                    </div>
                    <div>
                      <dt className="text-slate-500">Started</dt>
                      <dd className="mt-0.5 text-slate-300">
                        {formatTimestamp(detail.latest_job.started_at)}
                      </dd>
                    </div>
                    <div>
                      <dt className="text-slate-500">Finished</dt>
                      <dd className="mt-0.5 text-slate-300">
                        {formatTimestamp(detail.latest_job.finished_at)}
                      </dd>
                    </div>
                  </dl>
                  {detail.latest_job.error_message && (
                    <p className="mt-2 rounded-lg border border-rose-500/20 bg-rose-500/5 px-2.5 py-1.5 text-[11px] text-rose-200">
                      {detail.latest_job.error_message}
                    </p>
                  )}
                </div>
              )}
            </>
          ) : null}
        </div>
      </div>
    </div>
  );
}
