import {
  useCallback,
  useEffect,
  useRef,
  useState,
  type ChangeEvent,
  type DragEvent,
} from "react";

import { apiClient, type UploadProgressInfo } from "../api/client.ts";
import {
  canDeleteDocument,
  canReadKnowledge,
  canRetryDocument,
  canWriteKnowledge,
  createStaleGuard,
  DEFAULT_CONVERSATION_PAGE_SIZE,
  DEFAULT_DOCUMENT_PAGE_SIZE,
  DEFAULT_MAX_UPLOAD_BYTES,
  DEFAULT_POLL_INTERVAL_MS,
  DOCUMENT_ACCEPT_ATTR,
  formatFileSize,
  formatKnowledgeApiError,
  getDocumentStatusMeta,
  getPaginationRange,
  shouldPollDocuments,
  shouldScheduleDocumentPoll,
  validateUploadFile,
} from "../state/knowledgeHelpers.ts";
import type {
  ConversationMessageResponse,
  ConversationSummaryResponse,
  DocumentStatus,
  DocumentSummaryResponse,
  OrganizationMembershipSummary,
} from "../types/api.ts";
import { AskNexusPanel } from "./AskNexusPanel.tsx";
import { ConversationSidebar } from "./ConversationSidebar.tsx";
import { DocumentDetailDialog } from "./DocumentDetailDialog.tsx";
import { StatusBadge } from "./StatusBadge.tsx";

const CONVERSATION_MESSAGES_PAGE_SIZE = 50;

interface KnowledgeWorkspaceProps {
  organization: OrganizationMembershipSummary;
  pollIntervalMs?: number;
}

const STATUS_FILTERS: ReadonlyArray<{ label: string; value: DocumentStatus | "all" }> = [
  { label: "All", value: "all" },
  { label: "Pending", value: "pending" },
  { label: "Processing", value: "processing" },
  { label: "Ready", value: "ready" },
  { label: "Failed", value: "failed" },
];

export function KnowledgeWorkspace({
  organization,
  pollIntervalMs = DEFAULT_POLL_INTERVAL_MS,
}: KnowledgeWorkspaceProps) {
  const orgId = organization.organization_id;
  const canRead = canReadKnowledge(organization);
  const canWrite = canWriteKnowledge(organization);

  const [documents, setDocuments] = useState<DocumentSummaryResponse[]>([]);
  const [total, setTotal] = useState(0);
  const [unfilteredStats, setUnfilteredStats] = useState({
    total: 0,
    hasReady: false,
    hasActive: false,
  });
  const [offset, setOffset] = useState(0);
  const [statusFilter, setStatusFilter] = useState<DocumentStatus | "all">("all");
  const [loading, setLoading] = useState(true);
  const [listError, setListError] = useState<{ message: string; requestId: string | null } | null>(
    null,
  );
  const [notice, setNotice] = useState<string | null>(null);

  const [isDragging, setIsDragging] = useState(false);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [uploadingFile, setUploadingFile] = useState<{ name: string; size: number } | null>(null);
  const [uploadProgress, setUploadProgress] = useState<UploadProgressInfo | null>(null);
  const [busyDocId, setBusyDocId] = useState<string | null>(null);

  const [selectedDocumentId, setSelectedDocumentId] = useState<string | null>(null);
  const [selectedChunkId, setSelectedChunkId] = useState<string | null>(null);
  const [knownReadyDocuments, setKnownReadyDocuments] = useState<
    Array<{ id: string; original_filename: string }>
  >([]);
  const [deleteTarget, setDeleteTarget] = useState<DocumentSummaryResponse | null>(null);
  const [isTabVisible, setIsTabVisible] = useState<boolean>(() =>
    typeof document === "undefined" ? true : document.visibilityState !== "hidden",
  );

  // Private per-(org, user) conversation workspace state (cleared on org switch via key={orgId}).
  const [conversations, setConversations] = useState<ConversationSummaryResponse[]>([]);
  const [conversationsTotal, setConversationsTotal] = useState(0);
  const [conversationsOffset, setConversationsOffset] = useState(0);
  const [conversationsLoading, setConversationsLoading] = useState(true);
  const [conversationsError, setConversationsError] = useState<{
    message: string;
    requestId: string | null;
  } | null>(null);
  const [activeConversationId, setActiveConversationId] = useState<string | null>(null);
  const [activeConversationTitle, setActiveConversationTitle] = useState<string | null>(null);
  const [loadedMessages, setLoadedMessages] = useState<ConversationMessageResponse[] | null>(null);
  const [messagesOffset, setMessagesOffset] = useState(0);
  const [messagesTotal, setMessagesTotal] = useState(0);
  const [conversationLoading, setConversationLoading] = useState(false);
  const [conversationError, setConversationError] = useState<{
    message: string;
    requestId: string | null;
  } | null>(null);
  const [isChatStreaming, setIsChatStreaming] = useState(false);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const uploadAbortRef = useRef<AbortController | null>(null);
  const listAbortRef = useRef<AbortController | null>(null);
  const listGuardRef = useRef(createStaleGuard());
  const convListAbortRef = useRef<AbortController | null>(null);
  const convListGuardRef = useRef(createStaleGuard());
  const convDetailAbortRef = useRef<AbortController | null>(null);
  const convDetailGuardRef = useRef(createStaleGuard());
  const pollTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const cancelDeleteRef = useRef<HTMLButtonElement | null>(null);
  const wasHiddenRef = useRef<boolean>(false);

  const loadDocuments = useCallback(
    async (opts: { silent?: boolean; targetOffset?: number; targetStatus?: DocumentStatus | "all" } = {}) => {
      if (!canRead) {
        setLoading(false);
        return;
      }

      const effectiveOffset = opts.targetOffset ?? offset;
      const effectiveStatus = opts.targetStatus ?? statusFilter;

      listAbortRef.current?.abort();
      const controller = new AbortController();
      listAbortRef.current = controller;
      const token = listGuardRef.current.next(orgId);

      if (!opts.silent) {
        setLoading(true);
      }
      setListError(null);

      try {
        const response = await apiClient.listDocuments(
          orgId,
          {
            limit: DEFAULT_DOCUMENT_PAGE_SIZE,
            offset: effectiveOffset,
            status: effectiveStatus === "all" ? undefined : effectiveStatus,
          },
          controller.signal,
        );
        if (controller.signal.aborted || !listGuardRef.current.isCurrent(orgId, token)) {
          return;
        }
        setDocuments(response.items);
        setTotal(response.total);
        if (effectiveStatus === "all") {
          setUnfilteredStats({
            total: response.total,
            hasReady: response.items.some((doc) => doc.status === "ready"),
            hasActive: shouldPollDocuments(response.items),
          });
          setKnownReadyDocuments(
            response.items
              .filter((doc) => doc.status === "ready")
              .map((doc) => ({ id: doc.id, original_filename: doc.original_filename })),
          );
        }
      } catch (err) {
        if (controller.signal.aborted || !listGuardRef.current.isCurrent(orgId, token)) {
          return;
        }
        const formatted = formatKnowledgeApiError(err, "Failed to load documents.");
        setListError({ message: formatted.message, requestId: formatted.requestId });
      } finally {
        if (listGuardRef.current.isCurrent(orgId, token)) {
          setLoading(false);
          listAbortRef.current = null;
        }
      }
    },
    [canRead, offset, orgId, statusFilter],
  );

  const loadConversations = useCallback(
    async (opts: { silent?: boolean; targetOffset?: number } = {}) => {
      if (!canRead) {
        setConversationsLoading(false);
        return;
      }
      const effectiveOffset = opts.targetOffset ?? conversationsOffset;
      convListAbortRef.current?.abort();
      const controller = new AbortController();
      convListAbortRef.current = controller;
      const token = convListGuardRef.current.next(orgId);
      if (!opts.silent) {
        setConversationsLoading(true);
      }
      setConversationsError(null);
      try {
        const res = await apiClient.listConversations(
          orgId,
          { limit: DEFAULT_CONVERSATION_PAGE_SIZE, offset: effectiveOffset },
          controller.signal,
        );
        if (controller.signal.aborted || !convListGuardRef.current.isCurrent(orgId, token)) {
          return;
        }
        setConversations(res.items);
        setConversationsTotal(res.total);
      } catch (err) {
        if (controller.signal.aborted || !convListGuardRef.current.isCurrent(orgId, token)) {
          return;
        }
        const formatted = formatKnowledgeApiError(err, "Unable to load conversations.");
        setConversationsError({ message: formatted.message, requestId: formatted.requestId });
      } finally {
        if (convListGuardRef.current.isCurrent(orgId, token)) {
          setConversationsLoading(false);
          convListAbortRef.current = null;
        }
      }
    },
    [canRead, conversationsOffset, orgId],
  );

  const loadConversationDetail = useCallback(
    async (conversationId: string, targetOffset = 0) => {
      convDetailAbortRef.current?.abort();
      const controller = new AbortController();
      convDetailAbortRef.current = controller;
      const key = `${orgId}:${conversationId}`;
      const token = convDetailGuardRef.current.next(key);
      setConversationLoading(true);
      setConversationError(null);
      try {
        const detail = await apiClient.getConversationDetail(
          orgId,
          conversationId,
          { limit: CONVERSATION_MESSAGES_PAGE_SIZE, offset: targetOffset },
          controller.signal,
        );
        if (controller.signal.aborted || !convDetailGuardRef.current.isCurrent(key, token)) {
          return;
        }
        setActiveConversationId(detail.conversation.id);
        setActiveConversationTitle(detail.conversation.title);
        setLoadedMessages(detail.items);
        setMessagesOffset(detail.offset);
        setMessagesTotal(detail.total);
      } catch (err) {
        if (controller.signal.aborted || !convDetailGuardRef.current.isCurrent(key, token)) {
          return;
        }
        const formatted = formatKnowledgeApiError(err, "Unable to load conversation messages.");
        setConversationError({ message: formatted.message, requestId: formatted.requestId });
      } finally {
        if (convDetailGuardRef.current.isCurrent(key, token)) {
          setConversationLoading(false);
          convDetailAbortRef.current = null;
        }
      }
    },
    [orgId],
  );

  useEffect(() => {
    void loadDocuments();
    return () => {
      listAbortRef.current?.abort();
      listGuardRef.current.invalidate();
      uploadAbortRef.current?.abort();
      if (pollTimerRef.current !== null) {
        clearTimeout(pollTimerRef.current);
        pollTimerRef.current = null;
      }
    };
  }, [loadDocuments]);

  useEffect(() => {
    void loadConversations();
    return () => {
      convListAbortRef.current?.abort();
      convListGuardRef.current.invalidate();
      convDetailAbortRef.current?.abort();
      convDetailGuardRef.current.invalidate();
    };
  }, [loadConversations]);

  function handleSelectConversation(conversationId: string) {
    setActiveConversationId(conversationId);
    setLoadedMessages(null);
    setMessagesOffset(0);
    void loadConversationDetail(conversationId, 0);
  }

  function handleNewConversation() {
    convDetailAbortRef.current?.abort();
    convDetailGuardRef.current.invalidate();
    setActiveConversationId(null);
    setActiveConversationTitle(null);
    setLoadedMessages(null);
    setMessagesOffset(0);
    setMessagesTotal(0);
    setConversationError(null);
    setConversationLoading(false);
  }

  async function handleRenameConversation(conversationId: string, newTitle: string) {
    const updated = await apiClient.renameConversation(orgId, conversationId, newTitle);
    setConversations((prev) =>
      prev.map((c) => (c.id === updated.id ? { ...c, title: updated.title, updated_at: updated.updated_at } : c)),
    );
    if (activeConversationId === updated.id) {
      setActiveConversationTitle(updated.title);
    }
  }

  async function handleDeleteConversation(conversationId: string) {
    await apiClient.deleteConversation(orgId, conversationId);
    if (activeConversationId === conversationId) {
      handleNewConversation();
    }
    const nextOffset =
      conversations.length === 1 && conversationsOffset >= DEFAULT_CONVERSATION_PAGE_SIZE
        ? conversationsOffset - DEFAULT_CONVERSATION_PAGE_SIZE
        : conversationsOffset;
    if (nextOffset === conversationsOffset) {
      await loadConversations({ targetOffset: nextOffset });
    } else {
      setConversationsOffset(nextOffset);
    }
  }

  function handleConversationPersisted(conversationId: string, title?: string | null) {
    if (activeConversationId !== conversationId) {
      setActiveConversationId(conversationId);
    }
    if (title) {
      setActiveConversationTitle(title);
    }
    void loadConversations({ silent: true, targetOffset: 0 });
    if (conversationsOffset !== 0) {
      setConversationsOffset(0);
    }
  }

  // Track browser tab visibility so polling pauses immediately while hidden.
  useEffect(() => {
    if (typeof document === "undefined") {
      return;
    }
    const handleVisibilityChange = () => {
      const visible = document.visibilityState !== "hidden";
      setIsTabVisible(visible);
      if (!visible) {
        wasHiddenRef.current = true;
        if (pollTimerRef.current !== null) {
          clearTimeout(pollTimerRef.current);
          pollTimerRef.current = null;
        }
      }
    };
    document.addEventListener("visibilitychange", handleVisibilityChange);
    return () => {
      document.removeEventListener("visibilitychange", handleVisibilityChange);
    };
  }, []);

  // Poll quietly with non-overlapping setTimeout only while tab is visible and docs are active.
  useEffect(() => {
    if (pollTimerRef.current !== null) {
      clearTimeout(pollTimerRef.current);
      pollTimerRef.current = null;
    }
    const shouldPoll = shouldScheduleDocumentPoll({
      canRead,
      loading,
      hasError: Boolean(listError),
      documents,
      isDocumentVisible: isTabVisible,
    });
    if (!shouldPoll) {
      return;
    }
    if (wasHiddenRef.current) {
      wasHiddenRef.current = false;
      void loadDocuments({ silent: true });
      return;
    }
    pollTimerRef.current = setTimeout(() => {
      pollTimerRef.current = null;
      void loadDocuments({ silent: true });
    }, Math.max(1000, pollIntervalMs));

    return () => {
      if (pollTimerRef.current !== null) {
        clearTimeout(pollTimerRef.current);
        pollTimerRef.current = null;
      }
    };
  }, [canRead, documents, isTabVisible, listError, loadDocuments, loading, pollIntervalMs]);

  useEffect(() => {
    if (!deleteTarget) {
      return;
    }
    cancelDeleteRef.current?.focus();
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape" && busyDocId === null) {
        setDeleteTarget(null);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [busyDocId, deleteTarget]);

  async function handleFileSelected(file: File | null | undefined) {
    if (!file || !canWrite || uploadingFile) {
      return;
    }
    setNotice(null);
    const validation = validateUploadFile(file, DEFAULT_MAX_UPLOAD_BYTES);
    if (!validation.valid) {
      setUploadError(validation.error);
      if (fileInputRef.current) {
        fileInputRef.current.value = "";
      }
      return;
    }

    setUploadError(null);
    setUploadingFile({ name: file.name, size: file.size });
    setUploadProgress({ loaded: 0, total: file.size, percent: 0 });

    const controller = new AbortController();
    uploadAbortRef.current = controller;

    try {
      const response = await apiClient.uploadDocument(orgId, file, {
        signal: controller.signal,
        onProgress: (progress) => {
          setUploadProgress(progress);
        },
      });
      if (controller.signal.aborted) {
        return;
      }
      setNotice(
        `Uploaded "${response.document.original_filename}". Processing has been queued.`,
      );
      if (statusFilter === "all" && offset === 0) {
        await loadDocuments({ targetOffset: 0, targetStatus: "all" });
      } else {
        setStatusFilter("all");
        setOffset(0);
      }
    } catch (err) {
      if (controller.signal.aborted) {
        setUploadError("Upload cancelled.");
      } else {
        const formatted = formatKnowledgeApiError(err, "Upload failed.");
        setUploadError(
          formatted.requestId
            ? `${formatted.message} (Request ID: ${formatted.requestId})`
            : formatted.message,
        );
      }
    } finally {
      uploadAbortRef.current = null;
      setUploadingFile(null);
      setUploadProgress(null);
      if (fileInputRef.current) {
        fileInputRef.current.value = "";
      }
    }
  }

  function handleFileInputChange(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    void handleFileSelected(file);
  }

  function handleDrop(event: DragEvent<HTMLDivElement>) {
    event.preventDefault();
    setIsDragging(false);
    if (!canWrite || uploadingFile) {
      return;
    }
    const file = event.dataTransfer.files?.[0];
    void handleFileSelected(file);
  }

  async function handleRetry(doc: DocumentSummaryResponse) {
    if (!canRetryDocument(organization, doc) || busyDocId) {
      return;
    }
    setBusyDocId(doc.id);
    setNotice(null);
    setListError(null);
    try {
      await apiClient.retryDocumentIngestion(orgId, doc.id);
      setNotice(`Queued retry for "${doc.original_filename}".`);
      await loadDocuments({ silent: true });
    } catch (err) {
      const formatted = formatKnowledgeApiError(err, "Failed to retry document ingestion.");
      setListError({ message: formatted.message, requestId: formatted.requestId });
    } finally {
      setBusyDocId(null);
    }
  }

  async function handleConfirmDelete() {
    if (!deleteTarget || !canDeleteDocument(organization) || busyDocId) {
      return;
    }
    const target = deleteTarget;
    setBusyDocId(target.id);
    setNotice(null);
    setListError(null);
    try {
      await apiClient.deleteDocument(orgId, target.id);
      setDeleteTarget(null);
      if (selectedDocumentId === target.id) {
        setSelectedDocumentId(null);
        setSelectedChunkId(null);
      }
      setKnownReadyDocuments((prev) => prev.filter((doc) => doc.id !== target.id));
      setNotice(`Deleted "${target.original_filename}".`);
      const nextOffset =
        documents.length === 1 && offset >= DEFAULT_DOCUMENT_PAGE_SIZE
          ? offset - DEFAULT_DOCUMENT_PAGE_SIZE
          : offset;
      if (nextOffset === offset) {
        await loadDocuments({ targetOffset: nextOffset });
      } else {
        setOffset(nextOffset);
      }
    } catch (err) {
      setDeleteTarget(null);
      const formatted = formatKnowledgeApiError(err, "Failed to delete document.");
      setListError({ message: formatted.message, requestId: formatted.requestId });
    } finally {
      setBusyDocId(null);
    }
  }

  if (!canRead) {
    return null;
  }

  const pageRange = getPaginationRange(offset, documents.length, total);
  const hasActiveDocuments = shouldPollDocuments(documents);
  const askTotalDocs = statusFilter === "all" ? total : unfilteredStats.total;
  const askHasReady =
    statusFilter === "all"
      ? documents.some((doc) => doc.status === "ready")
      : unfilteredStats.hasReady;
  const askHasActive = statusFilter === "all" ? hasActiveDocuments : unfilteredStats.hasActive;

  return (
    <section
      aria-labelledby="knowledge-workspace-heading"
      className="rounded-2xl border border-slate-800/90 bg-slate-900/70 p-6 shadow-xl shadow-slate-950/40 backdrop-blur-sm"
    >
      <div className="flex flex-wrap items-start justify-between gap-4 border-b border-slate-800/80 pb-4">
        <div>
          <div className="flex flex-wrap items-center gap-2.5">
            <h2 id="knowledge-workspace-heading" className="text-base font-semibold text-white">
              Knowledge Workspace
            </h2>
            <span className="rounded-full border border-indigo-500/30 bg-indigo-500/10 px-2.5 py-0.5 text-[11px] font-medium text-indigo-300">
              {total} {total === 1 ? "document" : "documents"}
            </span>
            {hasActiveDocuments && (
              <span className="inline-flex items-center gap-1.5 rounded-full border border-amber-500/30 bg-amber-500/10 px-2.5 py-0.5 text-[10px] font-medium text-amber-200">
                <span
                  className={`h-1.5 w-1.5 rounded-full bg-amber-400 ${isTabVisible ? "animate-pulse" : ""}`}
                />
                {isTabVisible ? "Live status updates" : "Updates paused"}
              </span>
            )}
          </div>
          <p className="mt-1 text-sm text-slate-400">
            Upload PDF, DOCX, TXT, or MD files for{" "}
            <span className="text-slate-200">{organization.name}</span> and ask grounded questions
            with verified citations
          </p>
        </div>

        <button
          type="button"
          onClick={() => void loadDocuments()}
          disabled={loading}
          className="inline-flex cursor-pointer items-center gap-2 rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs font-medium text-slate-200 transition hover:border-indigo-500/60 hover:bg-slate-800 disabled:cursor-not-allowed disabled:opacity-60"
        >
          {loading ? "Refreshing..." : "Refresh Docs"}
        </button>
      </div>

      <div className="mt-5 grid gap-4 lg:grid-cols-[260px_minmax(0,1fr)]">
        <ConversationSidebar
          conversations={conversations}
          total={conversationsTotal}
          offset={conversationsOffset}
          loading={conversationsLoading}
          error={conversationsError}
          activeConversationId={activeConversationId}
          busy={isChatStreaming}
          onSelectConversation={handleSelectConversation}
          onNewConversation={handleNewConversation}
          onRenameConversation={handleRenameConversation}
          onDeleteConversation={handleDeleteConversation}
          onPageChange={setConversationsOffset}
          onRetry={() => void loadConversations()}
        />

        <AskNexusPanel
          organizationId={orgId}
          organizationName={organization.name}
          totalDocuments={askTotalDocs}
          hasReadyDocuments={askHasReady}
          hasActiveDocuments={askHasActive}
          readyDocuments={knownReadyDocuments}
          activeConversationId={activeConversationId}
          activeConversationTitle={activeConversationTitle}
          loadedMessages={loadedMessages}
          conversationLoading={conversationLoading}
          conversationError={conversationError}
          conversationHasMore={messagesOffset + CONVERSATION_MESSAGES_PAGE_SIZE < messagesTotal}
          conversationHasPrev={messagesOffset > 0}
          onLoadMessagePage={(dir) => {
            if (!activeConversationId) {
              return;
            }
            const nextOffset =
              dir === "prev"
                ? Math.max(0, messagesOffset - CONVERSATION_MESSAGES_PAGE_SIZE)
                : messagesOffset + CONVERSATION_MESSAGES_PAGE_SIZE;
            void loadConversationDetail(activeConversationId, nextOffset);
          }}
          onRetryConversation={() => {
            if (activeConversationId) {
              void loadConversationDetail(activeConversationId, messagesOffset);
            }
          }}
          onConversationPersisted={handleConversationPersisted}
          onStreamingChange={setIsChatStreaming}
          onOpenDocument={(docId, chunkId) => {
            setSelectedChunkId(chunkId ?? null);
            setSelectedDocumentId(docId);
          }}
        />
      </div>

      <div className="mt-6 border-t border-slate-800/80 pt-5">
        <div className="min-w-0 space-y-4">
          {canWrite ? (
            <div
              onDragOver={(event) => {
                event.preventDefault();
                if (!uploadingFile) {
                  setIsDragging(true);
                }
              }}
              onDragLeave={() => setIsDragging(false)}
              onDrop={handleDrop}
              className={`rounded-2xl border border-dashed p-5 transition ${
                isDragging
                  ? "border-indigo-400 bg-indigo-500/10"
                  : "border-slate-700/90 bg-slate-950/40"
              }`}
            >
              <div className="flex flex-wrap items-center justify-between gap-4">
                <div>
                  <p className="text-sm font-medium text-slate-100">Upload knowledge document</p>
                  <p className="mt-1 text-xs text-slate-400">
                    Drag and drop a file here or browse. Formats: PDF, DOCX, TXT, MD (max{" "}
                    {formatFileSize(DEFAULT_MAX_UPLOAD_BYTES)}).
                  </p>
                </div>

                <div>
                  <input
                    ref={fileInputRef}
                    id="knowledge-file-input"
                    type="file"
                    accept={DOCUMENT_ACCEPT_ATTR}
                    disabled={uploadingFile !== null}
                    onChange={handleFileInputChange}
                    className="sr-only"
                  />
                  <label
                    htmlFor="knowledge-file-input"
                    className={`inline-flex items-center rounded-xl bg-indigo-600 px-3.5 py-2 text-xs font-medium text-white transition focus-within:ring-2 focus-within:ring-indigo-400 ${
                      uploadingFile
                        ? "cursor-not-allowed opacity-60"
                        : "cursor-pointer hover:bg-indigo-500"
                    }`}
                  >
                    {uploadingFile ? "Uploading..." : "Choose File"}
                  </label>
                </div>
              </div>

              {uploadingFile && uploadProgress && (
                <div className="mt-4 space-y-2 rounded-xl border border-indigo-500/20 bg-slate-900/70 p-3">
                  <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                    <span className="truncate font-medium text-slate-200">
                      {uploadingFile.name} ({formatFileSize(uploadingFile.size)})
                    </span>
                    <div className="flex items-center gap-2">
                      <span className="font-mono text-[11px] text-indigo-300">
                        {uploadProgress.percent !== null
                          ? `${uploadProgress.percent}%`
                          : formatFileSize(uploadProgress.loaded)}
                      </span>
                      <button
                        type="button"
                        onClick={() => uploadAbortRef.current?.abort()}
                        className="cursor-pointer rounded border border-slate-700 px-2 py-0.5 text-[10px] text-slate-300 hover:border-rose-500/50 hover:text-rose-200"
                      >
                        Cancel
                      </button>
                    </div>
                  </div>
                  <div
                    role="progressbar"
                    aria-label="Document upload progress"
                    aria-valuemin={0}
                    aria-valuemax={100}
                    aria-valuenow={uploadProgress.percent ?? undefined}
                    className="h-1.5 w-full overflow-hidden rounded-full bg-slate-800"
                  >
                    <div
                      className={`h-full rounded-full bg-indigo-500 transition-all ${
                        uploadProgress.percent === null ? "w-1/2 animate-pulse" : ""
                      }`}
                      style={
                        uploadProgress.percent !== null
                          ? { width: `${uploadProgress.percent}%` }
                          : undefined
                      }
                    />
                  </div>
                </div>
              )}

              {uploadError && (
                <p
                  role="alert"
                  className="mt-3 rounded-xl border border-rose-500/30 bg-rose-500/10 px-3 py-2 text-xs text-rose-200"
                >
                  {uploadError}
                </p>
              )}
            </div>
          ) : (
            <div className="rounded-xl border border-slate-800 bg-slate-950/40 px-4 py-3 text-xs text-slate-400">
              Read-only access ({organization.role}): you can inspect document status and query Ask
              Nexus. Upload, retry, and delete actions require{" "}
              <span className="font-mono text-slate-300">knowledge:write</span>.
            </div>
          )}

          {notice && (
            <div
              role="status"
              className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-emerald-500/30 bg-emerald-500/10 px-3.5 py-2 text-xs text-emerald-200"
            >
              <span>{notice}</span>
              <button
                type="button"
                onClick={() => setNotice(null)}
                className="cursor-pointer rounded border border-emerald-400/30 px-2 py-0.5 text-[10px] hover:bg-emerald-500/20"
              >
                Dismiss
              </button>
            </div>
          )}

          {listError && (
            <div
              role="alert"
              className="rounded-xl border border-rose-500/30 bg-rose-500/10 px-3.5 py-2.5 text-xs text-rose-200"
            >
              <p>{listError.message}</p>
              {listError.requestId && (
                <p className="mt-1 font-mono text-[10px] text-rose-300/80">
                  Request ID: {listError.requestId}
                </p>
              )}
            </div>
          )}

          <div className="flex flex-wrap items-center justify-between gap-2">
            <div
              role="group"
              aria-label="Filter documents by processing status"
              className="flex flex-wrap gap-1.5"
            >
              {STATUS_FILTERS.map((filter) => (
                <button
                  key={filter.value}
                  type="button"
                  onClick={() => {
                    setStatusFilter(filter.value);
                    setOffset(0);
                  }}
                  aria-pressed={statusFilter === filter.value}
                  className={`cursor-pointer rounded-lg border px-2.5 py-1 text-[11px] font-medium transition ${
                    statusFilter === filter.value
                      ? "border-indigo-500/50 bg-indigo-500/20 text-indigo-200"
                      : "border-slate-800 bg-slate-950/60 text-slate-400 hover:border-slate-700 hover:text-slate-200"
                  }`}
                >
                  {filter.label}
                </button>
              ))}
            </div>
          </div>

          {loading ? (
            <div className="rounded-xl border border-slate-800 bg-slate-950/40 p-6 text-center text-xs text-slate-400">
              Loading organization documents...
            </div>
          ) : documents.length === 0 ? (
            <div className="rounded-xl border border-dashed border-slate-800 bg-slate-950/30 p-8 text-center">
              <p className="text-sm font-medium text-slate-200">
                {statusFilter === "all"
                  ? "No documents in this organization yet"
                  : `No ${statusFilter} documents found`}
              </p>
              <p className="mt-1 text-xs text-slate-500">
                {statusFilter === "all"
                  ? canWrite
                    ? "Upload a PDF, DOCX, TXT, or MD file above to index it into PostgreSQL pgvector."
                    : "Ask a workspace member or admin to upload knowledge documents."
                  : "Switch the status filter back to All to see every uploaded document."}
              </p>
            </div>
          ) : (
            <ul className="divide-y divide-slate-800/80 overflow-hidden rounded-xl border border-slate-800/80 bg-slate-950/40">
              {documents.map((doc) => {
                const statusMeta = getDocumentStatusMeta(doc.status);
                const allowRetry = canRetryDocument(organization, doc);
                const allowDelete = canDeleteDocument(organization);
                const isBusy = busyDocId === doc.id;
                return (
                  <li key={doc.id} className="space-y-2 px-4 py-3 text-xs">
                    <div className="flex flex-wrap items-start justify-between gap-3">
                      <div className="min-w-0 flex-1">
                        <div className="flex flex-wrap items-center gap-2">
                          <p
                            className="truncate font-medium text-slate-100"
                            title={doc.original_filename}
                          >
                            {doc.original_filename}
                          </p>
                          <span className="shrink-0 rounded border border-slate-700 bg-slate-900 px-1.5 py-0.5 font-mono text-[10px] uppercase text-slate-300">
                            {doc.file_extension}
                          </span>
                        </div>
                        <p className="mt-1 flex flex-wrap items-center gap-2 text-[11px] text-slate-500">
                          <span className="font-mono">{formatFileSize(doc.size_bytes)}</span>
                          {doc.status === "ready" && (
                            <span>
                              · {doc.chunk_count} {doc.chunk_count === 1 ? "chunk" : "chunks"}
                            </span>
                          )}
                          <span>· {new Date(doc.created_at).toLocaleDateString()}</span>
                        </p>
                      </div>

                      <StatusBadge label={statusMeta.label} tone={statusMeta.tone} />
                    </div>

                    {doc.status === "failed" && doc.error_message && (
                      <p className="rounded-lg border border-rose-500/20 bg-rose-500/5 px-2.5 py-1.5 text-[11px] text-rose-200">
                        {doc.error_message}
                      </p>
                    )}

                    <div className="flex flex-wrap items-center gap-2">
                      <button
                        type="button"
                        onClick={() => {
                          setSelectedChunkId(null);
                          setSelectedDocumentId(doc.id);
                        }}
                        className="cursor-pointer rounded-lg border border-slate-700/80 bg-slate-900 px-2.5 py-1 text-[11px] font-medium text-slate-200 transition hover:border-indigo-500/50 hover:text-white focus:outline-none focus:ring-2 focus:ring-indigo-500/40"
                      >
                        Details
                      </button>

                      {allowRetry && (
                        <button
                          type="button"
                          disabled={isBusy}
                          onClick={() => void handleRetry(doc)}
                          className="cursor-pointer rounded-lg border border-amber-500/30 bg-amber-500/10 px-2.5 py-1 text-[11px] font-medium text-amber-200 transition hover:bg-amber-500/20 disabled:cursor-not-allowed disabled:opacity-50"
                        >
                          {isBusy ? "Retrying..." : "Retry"}
                        </button>
                      )}

                      {allowDelete && (
                        <button
                          type="button"
                          disabled={isBusy}
                          onClick={() => setDeleteTarget(doc)}
                          className="cursor-pointer rounded-lg border border-rose-500/30 bg-rose-500/10 px-2.5 py-1 text-[11px] font-medium text-rose-300 transition hover:bg-rose-500/20 disabled:cursor-not-allowed disabled:opacity-50"
                        >
                          Delete
                        </button>
                      )}
                    </div>
                  </li>
                );
              })}
            </ul>
          )}

          {(pageRange.hasPrev || pageRange.hasNext) && (
            <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-400">
              <span>
                Showing {pageRange.start}–{pageRange.end} of {total}
              </span>
              <div className="flex gap-2">
                <button
                  type="button"
                  disabled={!pageRange.hasPrev || loading}
                  onClick={() => setOffset(Math.max(0, offset - DEFAULT_DOCUMENT_PAGE_SIZE))}
                  className="cursor-pointer rounded-lg border border-slate-700 bg-slate-950 px-3 py-1 text-[11px] font-medium text-slate-200 hover:border-indigo-500/50 disabled:cursor-not-allowed disabled:opacity-40"
                >
                  Previous
                </button>
                <button
                  type="button"
                  disabled={!pageRange.hasNext || loading}
                  onClick={() => setOffset(offset + DEFAULT_DOCUMENT_PAGE_SIZE)}
                  className="cursor-pointer rounded-lg border border-slate-700 bg-slate-950 px-3 py-1 text-[11px] font-medium text-slate-200 hover:border-indigo-500/50 disabled:cursor-not-allowed disabled:opacity-40"
                >
                  Next
                </button>
              </div>
            </div>
          )}
        </div>
      </div>

      {selectedDocumentId && (
        <DocumentDetailDialog
          organizationId={orgId}
          documentId={selectedDocumentId}
          initialTab={selectedChunkId ? "chunks" : "overview"}
          initialChunkId={selectedChunkId}
          onClose={() => {
            setSelectedDocumentId(null);
            setSelectedChunkId(null);
          }}
        />
      )}

      {deleteTarget && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/80 p-4 backdrop-blur-sm"
          role="alertdialog"
          aria-modal="true"
          aria-labelledby="delete-doc-title"
          aria-describedby="delete-doc-desc"
          onMouseDown={(event) => {
            if (event.target === event.currentTarget && busyDocId === null) {
              setDeleteTarget(null);
            }
          }}
        >
          <div className="w-full max-w-md rounded-2xl border border-rose-500/30 bg-slate-900 p-6 shadow-2xl shadow-slate-950/80">
            <h3 id="delete-doc-title" className="text-base font-semibold text-white">
              Delete document?
            </h3>
            <p id="delete-doc-desc" className="mt-2 text-xs leading-relaxed text-slate-300">
              This will permanently remove{" "}
              <span className="break-all font-medium text-white">
                {deleteTarget.original_filename}
              </span>
              , its indexed chunks, ingestion history, and stored file from{" "}
              <span className="text-slate-100">{organization.name}</span>.
            </p>
            <div className="mt-5 flex justify-end gap-2">
              <button
                ref={cancelDeleteRef}
                type="button"
                disabled={busyDocId !== null}
                onClick={() => setDeleteTarget(null)}
                className="cursor-pointer rounded-xl border border-slate-700 bg-slate-950 px-3.5 py-2 text-xs font-medium text-slate-200 transition hover:bg-slate-800 disabled:opacity-50"
              >
                Cancel
              </button>
              <button
                type="button"
                disabled={busyDocId !== null}
                onClick={() => void handleConfirmDelete()}
                className="cursor-pointer rounded-xl bg-rose-600 px-3.5 py-2 text-xs font-medium text-white transition hover:bg-rose-500 disabled:cursor-not-allowed disabled:opacity-60"
              >
                {busyDocId === deleteTarget.id ? "Deleting..." : "Delete Document"}
              </button>
            </div>
          </div>
        </div>
      )}
    </section>
  );
}
