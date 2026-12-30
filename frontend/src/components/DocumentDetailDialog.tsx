import { useEffect, useRef, useState } from "react";

import { apiClient } from "../api/client.ts";
import {
  createStaleGuard,
  formatFileSize,
  formatKnowledgeApiError,
  getDocumentStatusMeta,
  getPaginationRange,
} from "../state/knowledgeHelpers.ts";
import type {
  DocumentChunkContextResponse,
  DocumentChunkListResponse,
  DocumentChunkResponse,
  DocumentDetailResponse,
} from "../types/api.ts";
import { StatusBadge } from "./StatusBadge.tsx";

type DetailTab = "overview" | "chunks";

const CHUNK_PAGE_SIZE = 10;

interface DocumentDetailDialogProps {
  organizationId: string;
  documentId: string;
  initialTab?: DetailTab;
  initialChunkId?: string | null;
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

function ChunkCard({
  chunk,
  highlighted = false,
  label,
}: {
  chunk: DocumentChunkResponse;
  highlighted?: boolean;
  label?: string;
}) {
  return (
    <article
      className={`rounded-xl border p-3 text-xs ${
        highlighted
          ? "border-indigo-500/50 bg-indigo-500/10"
          : "border-slate-800/80 bg-slate-950/50"
      }`}
    >
      <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
        <div className="flex flex-wrap items-center gap-2">
          <span
            className={`font-mono font-semibold ${highlighted ? "text-indigo-200" : "text-slate-300"}`}
          >
            Chunk {chunk.chunk_index + 1}
          </span>
          {label && (
            <span className="rounded border border-indigo-400/30 bg-indigo-500/15 px-1.5 py-0.5 text-[10px] font-medium text-indigo-200">
              {label}
            </span>
          )}
          {chunk.page_number !== null && (
            <span className="text-slate-400">Page {chunk.page_number}</span>
          )}
          {chunk.section_title && (
            <span className="truncate text-slate-400" title={chunk.section_title}>
              {chunk.section_title}
            </span>
          )}
        </div>
        <span className="font-mono text-[10px] text-slate-500">{chunk.char_count} chars</span>
      </div>
      <p className="mt-2 whitespace-pre-wrap break-words rounded-lg border border-slate-800/70 bg-slate-950/70 p-2.5 text-[11px] leading-relaxed text-slate-200">
        {chunk.content}
      </p>
    </article>
  );
}

export function DocumentDetailDialog({
  organizationId,
  documentId,
  initialTab,
  initialChunkId = null,
  onClose,
}: DocumentDetailDialogProps) {
  const [activeTab, setActiveTab] = useState<DetailTab>(
    initialTab ?? (initialChunkId ? "chunks" : "overview"),
  );
  const [detail, setDetail] = useState<DocumentDetailResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<{ message: string; requestId: string | null } | null>(null);

  const [chunkOffset, setChunkOffset] = useState(0);
  const [chunksData, setChunksData] = useState<DocumentChunkListResponse | null>(null);
  const [chunksLoading, setChunksLoading] = useState(false);
  const [chunksError, setChunksError] = useState<{
    message: string;
    requestId: string | null;
  } | null>(null);

  const [selectedChunkId, setSelectedChunkId] = useState<string | null>(initialChunkId);
  const [chunkContext, setChunkContext] = useState<DocumentChunkContextResponse | null>(null);
  const [contextLoading, setContextLoading] = useState(false);
  const [contextError, setContextError] = useState<{
    message: string;
    requestId: string | null;
  } | null>(null);

  const [downloading, setDownloading] = useState(false);
  const [downloadError, setDownloadError] = useState<{
    message: string;
    requestId: string | null;
  } | null>(null);

  const closeButtonRef = useRef<HTMLButtonElement | null>(null);
  const detailGuardRef = useRef(createStaleGuard());
  const chunksGuardRef = useRef(createStaleGuard());
  const contextGuardRef = useRef(createStaleGuard());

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
    const token = detailGuardRef.current.next(`${organizationId}:${documentId}`);
    setLoading(true);
    setError(null);
    setDetail(null);
    setDownloadError(null);

    void apiClient
      .getDocumentDetail(organizationId, documentId, controller.signal)
      .then((data) => {
        if (
          controller.signal.aborted ||
          !detailGuardRef.current.isCurrent(`${organizationId}:${documentId}`, token)
        ) {
          return;
        }
        setDetail(data);
        setLoading(false);
      })
      .catch((err) => {
        if (
          controller.signal.aborted ||
          !detailGuardRef.current.isCurrent(`${organizationId}:${documentId}`, token)
        ) {
          return;
        }
        const formatted = formatKnowledgeApiError(err, "Unable to load document details.");
        const friendlyMessage =
          err &&
          typeof err === "object" &&
          "status" in err &&
          (err as { status?: unknown }).status === 404
            ? "Source document is no longer available (it may have been deleted)."
            : formatted.message;
        setError({ message: friendlyMessage, requestId: formatted.requestId });
        setLoading(false);
      });

    return () => {
      controller.abort();
      detailGuardRef.current.invalidate();
    };
  }, [organizationId, documentId]);

  useEffect(() => {
    if (activeTab !== "chunks") {
      return;
    }
    const controller = new AbortController();
    const key = `${organizationId}:${documentId}:${chunkOffset}`;
    const token = chunksGuardRef.current.next(key);
    setChunksLoading(true);
    setChunksError(null);

    void apiClient
      .listDocumentChunks(
        organizationId,
        documentId,
        { limit: CHUNK_PAGE_SIZE, offset: chunkOffset },
        controller.signal,
      )
      .then((data) => {
        if (controller.signal.aborted || !chunksGuardRef.current.isCurrent(key, token)) {
          return;
        }
        setChunksData(data);
        setChunksLoading(false);
      })
      .catch((err) => {
        if (controller.signal.aborted || !chunksGuardRef.current.isCurrent(key, token)) {
          return;
        }
        const formatted = formatKnowledgeApiError(err, "Unable to load document chunks.");
        setChunksError({ message: formatted.message, requestId: formatted.requestId });
        setChunksLoading(false);
      });

    return () => {
      controller.abort();
      chunksGuardRef.current.invalidate();
    };
  }, [activeTab, chunkOffset, documentId, organizationId]);

  useEffect(() => {
    if (activeTab !== "chunks" || !selectedChunkId) {
      setChunkContext(null);
      setContextError(null);
      setContextLoading(false);
      return;
    }
    const controller = new AbortController();
    const key = `${organizationId}:${documentId}:${selectedChunkId}`;
    const token = contextGuardRef.current.next(key);
    setContextLoading(true);
    setContextError(null);
    setChunkContext(null);

    void apiClient
      .getDocumentChunkContext(organizationId, documentId, selectedChunkId, 1, controller.signal)
      .then((data) => {
        if (controller.signal.aborted || !contextGuardRef.current.isCurrent(key, token)) {
          return;
        }
        setChunkContext(data);
        setContextLoading(false);
      })
      .catch((err) => {
        if (controller.signal.aborted || !contextGuardRef.current.isCurrent(key, token)) {
          return;
        }
        const formatted = formatKnowledgeApiError(err, "Unable to load chunk context.");
        setContextError({ message: formatted.message, requestId: formatted.requestId });
        setContextLoading(false);
      });

    return () => {
      controller.abort();
      contextGuardRef.current.invalidate();
    };
  }, [activeTab, documentId, organizationId, selectedChunkId]);

  async function handleDownload() {
    if (downloading || !detail) {
      return;
    }
    setDownloading(true);
    setDownloadError(null);
    try {
      const result = await apiClient.downloadDocument(
        organizationId,
        documentId,
        detail.original_filename,
      );
      const objectUrl = URL.createObjectURL(result.blob);
      const link = document.createElement("a");
      link.href = objectUrl;
      link.download = result.filename;
      link.rel = "noopener noreferrer";
      document.body.appendChild(link);
      link.click();
      document.body.removeChild(link);
      window.setTimeout(() => URL.revokeObjectURL(objectUrl), 1000);
    } catch (err) {
      const formatted = formatKnowledgeApiError(err, "Unable to download the original document.");
      setDownloadError({ message: formatted.message, requestId: formatted.requestId });
    } finally {
      setDownloading(false);
    }
  }

  const statusMeta = detail ? getDocumentStatusMeta(detail.status) : null;
  const chunkRange = chunksData
    ? getPaginationRange(chunkOffset, chunksData.items.length, chunksData.total)
    : null;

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
      <div className="flex max-h-[90vh] w-full max-w-2xl flex-col rounded-2xl border border-slate-700/80 bg-slate-900 p-6 shadow-2xl shadow-slate-950/80">
        <div className="flex flex-wrap items-start justify-between gap-4 border-b border-slate-800 pb-4">
          <div className="min-w-0 flex-1">
            <h3
              id="document-detail-title"
              className="truncate text-base font-semibold text-white"
              title={detail?.original_filename ?? "Document Details"}
            >
              {detail ? detail.original_filename : "Document Details"}
            </h3>
            <p className="mt-1 text-xs text-slate-400">
              Organization-scoped metadata, original file download, and active-generation chunks
            </p>
          </div>
          <div className="flex shrink-0 items-center gap-2">
            {detail && (
              <button
                type="button"
                disabled={downloading}
                onClick={() => void handleDownload()}
                className="cursor-pointer rounded-lg border border-indigo-500/40 bg-indigo-500/15 px-3 py-1 text-xs font-medium text-indigo-100 transition hover:border-indigo-400/70 hover:bg-indigo-500/25 focus:outline-none focus:ring-2 focus:ring-indigo-500/50 disabled:cursor-not-allowed disabled:opacity-60"
              >
                {downloading ? "Downloading..." : "Download Original"}
              </button>
            )}
            <button
              ref={closeButtonRef}
              type="button"
              onClick={onClose}
              aria-label="Close document details"
              className="cursor-pointer rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1 text-xs font-medium text-slate-300 transition hover:border-indigo-500/60 hover:text-white focus:outline-none focus:ring-2 focus:ring-indigo-500/50"
            >
              Close
            </button>
          </div>
        </div>

        <div className="mt-4 flex items-center justify-between gap-3">
          <div
            role="tablist"
            aria-label="Document detail sections"
            className="inline-flex rounded-lg border border-slate-800 bg-slate-950/80 p-0.5 text-xs"
          >
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === "overview"}
              onClick={() => setActiveTab("overview")}
              className={`cursor-pointer rounded-md px-3 py-1 font-medium transition ${
                activeTab === "overview"
                  ? "bg-indigo-600 text-white"
                  : "text-slate-400 hover:text-slate-200"
              }`}
            >
              Overview
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === "chunks"}
              onClick={() => setActiveTab("chunks")}
              className={`cursor-pointer rounded-md px-3 py-1 font-medium transition ${
                activeTab === "chunks"
                  ? "bg-indigo-600 text-white"
                  : "text-slate-400 hover:text-slate-200"
              }`}
            >
              Chunks{detail ? ` (${detail.chunk_count})` : ""}
            </button>
          </div>

          {activeTab === "chunks" && chunksData && (
            <span className="font-mono text-[11px] text-slate-400">
              Active gen v{chunksData.active_generation} · {chunksData.total} chunks
            </span>
          )}
        </div>

        {downloadError && (
          <div
            role="alert"
            className="mt-3 rounded-xl border border-rose-500/30 bg-rose-500/10 p-3 text-xs text-rose-200"
          >
            <p>{downloadError.message}</p>
            {downloadError.requestId && (
              <p className="mt-1 font-mono text-[11px] text-rose-300/80">
                Request ID: {downloadError.requestId}
              </p>
            )}
          </div>
        )}

        <div className="mt-4 min-h-0 flex-1 space-y-4 overflow-y-auto pr-1">
          {activeTab === "overview" ? (
            loading ? (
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
            ) : null
          ) : selectedChunkId ? (
            <div className="space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <p className="text-xs text-slate-300">Adjacent chunk context (±1 active chunk)</p>
                <button
                  type="button"
                  onClick={() => setSelectedChunkId(null)}
                  className="cursor-pointer rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1 text-[11px] font-medium text-slate-300 hover:border-indigo-500/60 hover:text-white"
                >
                  Back to chunk list
                </button>
              </div>
              {contextLoading ? (
                <p className="text-xs text-slate-400">Loading chunk context...</p>
              ) : contextError ? (
                <div
                  role="alert"
                  className="rounded-xl border border-rose-500/30 bg-rose-500/10 p-3 text-xs text-rose-200"
                >
                  <p>{contextError.message}</p>
                  {contextError.requestId && (
                    <p className="mt-1 font-mono text-[11px] text-rose-300/80">
                      Request ID: {contextError.requestId}
                    </p>
                  )}
                </div>
              ) : chunkContext ? (
                <div className="space-y-2.5">
                  {chunkContext.before.map((chunk) => (
                    <ChunkCard key={chunk.id} chunk={chunk} label="Previous" />
                  ))}
                  <ChunkCard chunk={chunkContext.target_chunk} highlighted label="Selected" />
                  {chunkContext.after.map((chunk) => (
                    <ChunkCard key={chunk.id} chunk={chunk} label="Next" />
                  ))}
                </div>
              ) : null}
            </div>
          ) : chunksLoading ? (
            <p className="text-xs text-slate-400">Loading active-generation chunks...</p>
          ) : chunksError ? (
            <div
              role="alert"
              className="rounded-xl border border-rose-500/30 bg-rose-500/10 p-3.5 text-xs text-rose-200"
            >
              <p>{chunksError.message}</p>
              {chunksError.requestId && (
                <p className="mt-1 font-mono text-[11px] text-rose-300/80">
                  Request ID: {chunksError.requestId}
                </p>
              )}
            </div>
          ) : chunksData && chunksData.items.length === 0 ? (
            <div className="rounded-xl border border-dashed border-slate-800 bg-slate-950/40 p-6 text-center text-xs text-slate-400">
              {chunksData.document_status === "ready"
                ? "No active-generation chunks are available for this document."
                : `Document status is "${chunksData.document_status}". Chunks appear here once indexing completes. Staging reindex generations are never exposed.`}
            </div>
          ) : chunksData ? (
            <div className="space-y-3">
              <p className="text-[11px] text-slate-400">
                Select any chunk to inspect adjacent active-generation context. Staging reindex
                generations are never exposed.
              </p>
              <ul className="space-y-2.5">
                {chunksData.items.map((chunk) => (
                  <li key={chunk.id}>
                    <button
                      type="button"
                      onClick={() => setSelectedChunkId(chunk.id)}
                      className="w-full cursor-pointer rounded-xl border border-slate-800/90 bg-slate-950/50 p-3 text-left text-xs transition hover:border-indigo-500/50 hover:bg-slate-950/80 focus:outline-none focus:ring-2 focus:ring-indigo-500/40"
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
                        <div className="flex flex-wrap items-center gap-2">
                          <span className="font-mono font-semibold text-indigo-300">
                            Chunk {chunk.chunk_index + 1}
                          </span>
                          {chunk.page_number !== null && (
                            <span className="text-slate-400">Page {chunk.page_number}</span>
                          )}
                          {chunk.section_title && (
                            <span className="truncate text-slate-400" title={chunk.section_title}>
                              {chunk.section_title}
                            </span>
                          )}
                        </div>
                        <span className="font-mono text-[10px] text-slate-500">
                          {chunk.char_count} chars · View context →
                        </span>
                      </div>
                      <p className="mt-1.5 line-clamp-3 whitespace-pre-wrap break-words text-[11px] leading-relaxed text-slate-200">
                        {chunk.content}
                      </p>
                    </button>
                  </li>
                ))}
              </ul>

              {chunkRange && (chunkRange.hasPrev || chunkRange.hasNext) && (
                <div className="flex flex-wrap items-center justify-between gap-2 pt-1 text-xs text-slate-400">
                  <span>
                    Showing {chunkRange.start}–{chunkRange.end} of {chunksData.total}
                  </span>
                  <div className="flex gap-2">
                    <button
                      type="button"
                      disabled={!chunkRange.hasPrev || chunksLoading}
                      onClick={() => setChunkOffset(Math.max(0, chunkOffset - CHUNK_PAGE_SIZE))}
                      className="cursor-pointer rounded-lg border border-slate-700 bg-slate-950 px-3 py-1 text-[11px] font-medium text-slate-200 hover:border-indigo-500/50 disabled:cursor-not-allowed disabled:opacity-40"
                    >
                      Previous
                    </button>
                    <button
                      type="button"
                      disabled={!chunkRange.hasNext || chunksLoading}
                      onClick={() => setChunkOffset(chunkOffset + CHUNK_PAGE_SIZE)}
                      className="cursor-pointer rounded-lg border border-slate-700 bg-slate-950 px-3 py-1 text-[11px] font-medium text-slate-200 hover:border-indigo-500/50 disabled:cursor-not-allowed disabled:opacity-40"
                    >
                      Next
                    </button>
                  </div>
                </div>
              )}
            </div>
          ) : null}
        </div>
      </div>
    </div>
  );
}
