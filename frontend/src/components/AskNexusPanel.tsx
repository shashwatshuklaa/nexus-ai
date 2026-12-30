import { useEffect, useMemo, useRef, useState, type FormEvent, type KeyboardEvent } from "react";

import { apiClient } from "../api/client.ts";
import {
  createStaleGuard,
  formatCitationMeta,
  formatKnowledgeApiError,
  formatRankSummary,
  formatRetrievalSourceLabel,
  MAX_RAG_QUESTION_CHARS,
  shouldSubmitQuestionKey,
  validateRagQuestion,
} from "../state/knowledgeHelpers.ts";
import type {
  DocumentSummaryResponse,
  RagCitation,
  RagRetrievedChunk,
  RagStreamEvent,
  RagStreamSourceCandidate,
} from "../types/api.ts";
import { SafeMarkdown } from "./SafeMarkdown.tsx";

type RagMode = "ask" | "search";

type StreamState = "connecting" | "streaming" | "verifying" | "complete" | "cancelled" | "error";

interface AskMessage {
  id: string;
  role: "user" | "assistant";
  text: string;
  streamState?: StreamState;
  candidateSources?: RagStreamSourceCandidate[];
  citations?: RagCitation[];
  insufficientEvidence?: boolean;
  verified?: boolean;
  replaced?: boolean;
  model?: string;
  retrievedCount?: number;
  error?: { message: string; requestId: string | null };
}

interface SearchResultEntry {
  id: string;
  question: string;
  results: RagRetrievedChunk[];
  error?: { message: string; requestId: string | null };
}

interface AskNexusPanelProps {
  organizationId: string;
  organizationName: string;
  totalDocuments: number;
  hasReadyDocuments: boolean;
  hasActiveDocuments: boolean;
  readyDocuments: ReadonlyArray<Pick<DocumentSummaryResponse, "id" | "original_filename">>;
  onOpenDocument: (documentId: string, chunkId?: string) => void;
}

function getSourceBadgeClass(source?: "dense" | "lexical" | "both" | null): string {
  switch (source) {
    case "both":
      return "border-emerald-500/30 bg-emerald-500/10 text-emerald-300";
    case "lexical":
      return "border-amber-500/30 bg-amber-500/10 text-amber-200";
    case "dense":
    default:
      return "border-sky-500/30 bg-sky-500/10 text-sky-200";
  }
}

export function AskNexusPanel({
  organizationId,
  organizationName,
  totalDocuments,
  hasReadyDocuments,
  hasActiveDocuments,
  readyDocuments,
  onOpenDocument,
}: AskNexusPanelProps) {
  const [mode, setMode] = useState<RagMode>("ask");
  const [question, setQuestion] = useState("");
  const [validationError, setValidationError] = useState<string | null>(null);
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [messages, setMessages] = useState<AskMessage[]>([]);
  const [lastSearch, setLastSearch] = useState<SearchResultEntry | null>(null);
  const [selectedScopeIds, setSelectedScopeIds] = useState<string[]>([]);
  const [scopeExpanded, setScopeExpanded] = useState(false);

  const inFlightControllerRef = useRef<AbortController | null>(null);
  const activeStreamMsgIdRef = useRef<string | null>(null);
  const staleGuardRef = useRef(createStaleGuard());
  const messageCounterRef = useRef(0);
  const endOfListRef = useRef<HTMLDivElement | null>(null);

  const validReadyIds = useMemo(
    () => new Set(readyDocuments.map((doc) => doc.id)),
    [readyDocuments],
  );
  const activeScopeIds = useMemo(
    () => selectedScopeIds.filter((id) => validReadyIds.has(id)),
    [selectedScopeIds, validReadyIds],
  );

  useEffect(() => {
    return () => {
      inFlightControllerRef.current?.abort();
      staleGuardRef.current.invalidate();
    };
  }, []);

  useEffect(() => {
    if (mode === "ask" && messages.length > 0) {
      endOfListRef.current?.scrollIntoView({ behavior: "auto", block: "nearest" });
    }
  }, [messages.length, isSubmitting, mode]);

  function nextId(prefix: string): string {
    messageCounterRef.current += 1;
    return `${prefix}-${messageCounterRef.current}`;
  }

  function toggleScopeDocument(docId: string) {
    setSelectedScopeIds((prev) =>
      prev.includes(docId) ? prev.filter((id) => id !== docId) : [...prev, docId],
    );
  }

  function updateAssistantMessage(msgId: string, updater: (current: AskMessage) => AskMessage) {
    setMessages((prev) => prev.map((msg) => (msg.id === msgId ? updater(msg) : msg)));
  }

  function handleCancelStream() {
    const activeController = inFlightControllerRef.current;
    if (!activeController) {
      return;
    }
    const msgId = activeStreamMsgIdRef.current;
    activeController.abort();
    inFlightControllerRef.current = null;
    activeStreamMsgIdRef.current = null;
    staleGuardRef.current.invalidate();
    setIsSubmitting(false);
    if (msgId) {
      updateAssistantMessage(msgId, (msg) =>
        msg.streamState === "complete" || msg.streamState === "error"
          ? msg
          : { ...msg, streamState: "cancelled", verified: false },
      );
    }
  }

  async function submitCurrentQuestion() {
    if (isSubmitting) {
      return;
    }

    const validation = validateRagQuestion(question);
    if (!validation.valid) {
      setValidationError(validation.error);
      return;
    }

    setValidationError(null);
    setIsSubmitting(true);
    const submittedText = validation.normalized;
    setQuestion("");

    inFlightControllerRef.current?.abort();
    const controller = new AbortController();
    inFlightControllerRef.current = controller;
    const token = staleGuardRef.current.next(organizationId);
    const scopedDocIds = activeScopeIds.length > 0 ? activeScopeIds : undefined;

    if (mode === "search") {
      try {
        const response = await apiClient.searchKnowledge(
          organizationId,
          { question: submittedText, document_ids: scopedDocIds },
          controller.signal,
        );
        if (controller.signal.aborted || !staleGuardRef.current.isCurrent(organizationId, token)) {
          return;
        }
        setLastSearch({
          id: nextId("search"),
          question: response.question,
          results: response.results,
        });
      } catch (err) {
        if (controller.signal.aborted || !staleGuardRef.current.isCurrent(organizationId, token)) {
          return;
        }
        const formatted = formatKnowledgeApiError(err, "Unable to search knowledge sources.");
        setLastSearch({
          id: nextId("search"),
          question: submittedText,
          results: [],
          error: { message: formatted.message, requestId: formatted.requestId },
        });
      } finally {
        if (staleGuardRef.current.isCurrent(organizationId, token)) {
          setIsSubmitting(false);
          inFlightControllerRef.current = null;
        }
      }
      return;
    }

    const userMsgId = nextId("user");
    const assistantMsgId = nextId("assistant");
    activeStreamMsgIdRef.current = assistantMsgId;
    setMessages((prev) => [
      ...prev,
      { id: userMsgId, role: "user", text: submittedText },
      {
        id: assistantMsgId,
        role: "assistant",
        text: "",
        streamState: "connecting",
        verified: false,
      },
    ]);

    let sawTerminal = false;
    let sawError = false;
    let sawFinal = false;

    const handleStreamEvent = (evt: RagStreamEvent) => {
      if (controller.signal.aborted || !staleGuardRef.current.isCurrent(organizationId, token)) {
        return;
      }
      switch (evt.event) {
        case "meta":
          updateAssistantMessage(assistantMsgId, (msg) => ({
            ...msg,
            model: evt.data.model,
            retrievedCount: evt.data.retrieved_count,
            candidateSources: evt.data.sources,
            streamState: "streaming",
            verified: false,
          }));
          break;
        case "delta":
          updateAssistantMessage(assistantMsgId, (msg) => {
            if (msg.streamState !== "connecting" && msg.streamState !== "streaming") {
              return msg;
            }
            return {
              ...msg,
              text: `${msg.text}${evt.data.text}`,
              streamState: "streaming",
              verified: false,
            };
          });
          break;
        case "verifying":
          updateAssistantMessage(assistantMsgId, (msg) =>
            sawFinal || sawError
              ? msg
              : { ...msg, streamState: "verifying", verified: false },
          );
          break;
        case "final":
          sawFinal = true;
          updateAssistantMessage(assistantMsgId, (msg) => ({
            ...msg,
            text: evt.data.answer,
            citations: evt.data.citations,
            insufficientEvidence: evt.data.insufficient_evidence,
            verified: evt.data.verified,
            replaced: evt.data.replaced,
            model: evt.data.model,
            retrievedCount: evt.data.retrieved_count,
            streamState: "complete",
          }));
          break;
        case "error":
          sawError = true;
          updateAssistantMessage(assistantMsgId, (msg) => ({
            ...msg,
            streamState: "error",
            verified: false,
            error: {
              message: evt.data.message || "Streaming generation failed.",
              requestId: evt.data.request_id ?? null,
            },
          }));
          break;
        case "cancelled":
          sawTerminal = true;
          updateAssistantMessage(assistantMsgId, (msg) =>
            sawFinal || sawError ? msg : { ...msg, streamState: "cancelled", verified: false },
          );
          break;
        case "done":
          sawTerminal = true;
          if (!evt.data.ok && !sawError) {
            updateAssistantMessage(assistantMsgId, (msg) => ({
              ...msg,
              streamState: "error",
              verified: false,
              error: {
                message: "The stream ended without a verified final answer.",
                requestId: null,
              },
            }));
          } else if (evt.data.ok && !sawFinal && !sawError) {
            updateAssistantMessage(assistantMsgId, (msg) => ({
              ...msg,
              streamState: "error",
              verified: false,
              error: {
                message: "Invalid stream sequence: completed without citation verification.",
                requestId: null,
              },
            }));
          }
          break;
      }
    };

    try {
      await apiClient.streamAskKnowledge(
        organizationId,
        { question: submittedText, document_ids: scopedDocIds },
        handleStreamEvent,
        controller.signal,
      );
      if (
        !controller.signal.aborted &&
        staleGuardRef.current.isCurrent(organizationId, token) &&
        !sawTerminal &&
        !sawError
      ) {
        updateAssistantMessage(assistantMsgId, (msg) => ({
          ...msg,
          streamState: "error",
          verified: false,
          error: {
            message: "Streaming connection closed before completion.",
            requestId: null,
          },
        }));
      }
    } catch (err) {
      if (controller.signal.aborted || !staleGuardRef.current.isCurrent(organizationId, token)) {
        return;
      }
      const formatted = formatKnowledgeApiError(err, "Failed to stream answer.");
      updateAssistantMessage(assistantMsgId, (msg) => ({
        ...msg,
        streamState: "error",
        verified: false,
        error: { message: formatted.message, requestId: formatted.requestId },
      }));
    } finally {
      if (activeStreamMsgIdRef.current === assistantMsgId) {
        activeStreamMsgIdRef.current = null;
      }
      if (staleGuardRef.current.isCurrent(organizationId, token)) {
        setIsSubmitting(false);
        inFlightControllerRef.current = null;
      }
    }
  }

  function handleFormSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    void submitCurrentQuestion();
  }

  function handleKeyDown(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (
      shouldSubmitQuestionKey({
        key: event.key,
        shiftKey: event.shiftKey,
        isComposing: event.nativeEvent.isComposing,
      })
    ) {
      event.preventDefault();
      void submitCurrentQuestion();
    }
  }

  function handleClear() {
    if (mode === "ask") {
      setMessages([]);
    } else {
      setLastSearch(null);
    }
    setValidationError(null);
  }

  const hasContent = mode === "ask" ? messages.length > 0 : lastSearch !== null;
  const remainingChars = MAX_RAG_QUESTION_CHARS - question.length;

  return (
    <div className="flex h-full min-h-[480px] flex-col rounded-2xl border border-slate-800/90 bg-slate-950/50 p-4">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800/80 pb-3">
        <div>
          <h3 className="text-sm font-semibold text-white">Ask Nexus</h3>
          <p className="text-xs text-slate-400">
            Streaming grounded answers for <span className="text-slate-200">{organizationName}</span>
          </p>
        </div>

        <div className="flex items-center gap-2">
          <div
            role="tablist"
            aria-label="Knowledge query mode"
            className="inline-flex rounded-lg border border-slate-800 bg-slate-900 p-0.5 text-[11px]"
          >
            <button
              type="button"
              role="tab"
              aria-selected={mode === "ask"}
              disabled={isSubmitting}
              onClick={() => {
                setMode("ask");
                setValidationError(null);
              }}
              className={`cursor-pointer rounded-md px-2.5 py-1 font-medium transition disabled:cursor-not-allowed ${
                mode === "ask"
                  ? "bg-indigo-600 text-white"
                  : "text-slate-400 hover:text-slate-200"
              }`}
            >
              Answer
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={mode === "search"}
              disabled={isSubmitting}
              onClick={() => {
                setMode("search");
                setValidationError(null);
              }}
              className={`cursor-pointer rounded-md px-2.5 py-1 font-medium transition disabled:cursor-not-allowed ${
                mode === "search"
                  ? "bg-indigo-600 text-white"
                  : "text-slate-400 hover:text-slate-200"
              }`}
            >
              Search Chunks
            </button>
          </div>

          {hasContent && !isSubmitting && (
            <button
              type="button"
              onClick={handleClear}
              className="cursor-pointer rounded-lg border border-slate-700/80 bg-slate-900 px-2.5 py-1 text-[11px] font-medium text-slate-300 transition hover:border-slate-500 hover:text-white"
            >
              Clear
            </button>
          )}
        </div>
      </div>

      {readyDocuments.length > 0 && (
        <div className="mt-2.5 rounded-xl border border-slate-800/80 bg-slate-900/50 px-3 py-2 text-[11px]">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <button
              type="button"
              aria-expanded={scopeExpanded}
              onClick={() => setScopeExpanded((prev) => !prev)}
              className="cursor-pointer font-medium text-slate-300 hover:text-white"
            >
              Scope:{" "}
              <span className="text-indigo-300">
                {activeScopeIds.length === 0
                  ? "All ready documents"
                  : `${activeScopeIds.length} selected document${activeScopeIds.length === 1 ? "" : "s"}`}
              </span>{" "}
              {scopeExpanded ? "▾" : "▸"}
            </button>
            {activeScopeIds.length > 0 && (
              <button
                type="button"
                disabled={isSubmitting}
                onClick={() => setSelectedScopeIds([])}
                className="cursor-pointer text-[10px] text-slate-400 hover:text-slate-200 disabled:cursor-not-allowed"
              >
                Clear scope
              </button>
            )}
          </div>
          {scopeExpanded && (
            <div className="mt-2 space-y-1.5">
              <div className="flex flex-wrap gap-1.5">
                {readyDocuments.map((doc) => {
                  const checked = activeScopeIds.includes(doc.id);
                  return (
                    <label
                      key={doc.id}
                      className={`inline-flex cursor-pointer items-center gap-1.5 rounded-lg border px-2 py-1 transition ${
                        checked
                          ? "border-indigo-500/50 bg-indigo-500/15 text-indigo-100"
                          : "border-slate-700/80 bg-slate-950/60 text-slate-300 hover:border-slate-600"
                      }`}
                    >
                      <input
                        type="checkbox"
                        checked={checked}
                        disabled={isSubmitting}
                        onChange={() => toggleScopeDocument(doc.id)}
                        className="accent-indigo-500"
                      />
                      <span className="max-w-[180px] truncate" title={doc.original_filename}>
                        {doc.original_filename}
                      </span>
                    </label>
                  );
                })}
              </div>
              <p className="text-[10px] text-slate-500">
                Leave all unchecked to search every ready document in this organization.
              </p>
            </div>
          )}
        </div>
      )}

      <div className="mt-3 flex-1 space-y-3 overflow-y-auto pr-1" aria-live="polite">
        {mode === "ask" ? (
          messages.length === 0 ? (
            <div className="flex h-full min-h-[220px] flex-col items-center justify-center rounded-xl border border-dashed border-slate-800 bg-slate-900/30 px-6 py-8 text-center">
              <p className="text-sm font-medium text-slate-200">
                {totalDocuments === 0
                  ? "No documents uploaded yet"
                  : hasReadyDocuments
                    ? "Ask a question about your ready documents"
                    : hasActiveDocuments
                      ? "Documents are still processing"
                      : "No ready documents available"}
              </p>
              <p className="mt-1.5 max-w-sm text-xs text-slate-400">
                {totalDocuments === 0
                  ? "Upload PDF, DOCX, TXT, or MD files in the Knowledge Documents panel to start querying with verified citations."
                  : hasReadyDocuments
                    ? "Answers stream progressively as a draft and are marked verified only after server-side citation checks finish."
                    : hasActiveDocuments
                      ? "Wait for pending or processing documents to finish indexing so Nexus can retrieve and cite them."
                      : "Retry failed uploads or add new documents before asking questions."}
              </p>
            </div>
          ) : (
            messages.map((msg) => {
              if (msg.role === "user") {
                return (
                  <div key={msg.id} className="flex justify-end">
                    <div className="max-w-[85%] rounded-2xl rounded-tr-sm border border-indigo-500/30 bg-indigo-600/20 px-3.5 py-2.5 text-xs leading-relaxed text-indigo-50 whitespace-pre-wrap break-words">
                      {msg.text}
                    </div>
                  </div>
                );
              }

              const isVerifiedFinal =
                msg.streamState === "complete" &&
                Boolean(msg.verified) &&
                !msg.insufficientEvidence;
              const verifiedCitations = isVerifiedFinal ? msg.citations ?? [] : [];
              const verifiedCitationMap = new Map(
                verifiedCitations.map((citation) => [citation.citation_id.toUpperCase(), citation]),
              );
              const verifiedCitationIds = new Set(verifiedCitationMap.keys());
              const isDrafting =
                msg.streamState === "connecting" || msg.streamState === "streaming";
              const isVerifying = msg.streamState === "verifying";

              return (
                <div
                  key={msg.id}
                  className={`max-w-[95%] rounded-2xl rounded-tl-sm border px-3.5 py-3 text-xs ${
                    msg.streamState === "error"
                      ? "border-rose-500/30 bg-rose-500/10 text-rose-200"
                      : msg.streamState === "cancelled"
                        ? "border-slate-700 bg-slate-900/70 text-slate-300"
                        : msg.insufficientEvidence
                          ? "border-amber-500/30 bg-amber-500/10 text-amber-100"
                          : "border-slate-800 bg-slate-900/90 text-slate-100"
                  }`}
                >
                  <div className="mb-1.5 flex flex-wrap items-center gap-2">
                    <span className="font-medium text-white">Nexus AI</span>
                    {msg.streamState === "connecting" && (
                      <span className="rounded border border-indigo-400/30 bg-indigo-500/15 px-1.5 py-0.5 text-[10px] font-medium text-indigo-200">
                        Retrieving sources…
                      </span>
                    )}
                    {msg.streamState === "streaming" && (
                      <span className="rounded border border-sky-400/30 bg-sky-500/15 px-1.5 py-0.5 text-[10px] font-medium text-sky-200">
                        Draft — unverified
                      </span>
                    )}
                    {msg.streamState === "verifying" && (
                      <span className="rounded border border-amber-400/40 bg-amber-500/15 px-1.5 py-0.5 text-[10px] font-medium text-amber-200">
                        Verifying citations…
                      </span>
                    )}
                    {msg.streamState === "cancelled" && (
                      <span className="rounded border border-slate-600 bg-slate-800 px-1.5 py-0.5 text-[10px] font-medium text-slate-300">
                        Stopped — unverified draft
                      </span>
                    )}
                    {msg.streamState === "error" && (
                      <span className="rounded border border-rose-400/40 bg-rose-500/20 px-1.5 py-0.5 text-[10px] font-medium text-rose-200">
                        Error
                      </span>
                    )}
                    {msg.streamState === "complete" && msg.insufficientEvidence && (
                      <span className="rounded border border-amber-400/40 bg-amber-500/20 px-1.5 py-0.5 text-[10px] font-medium text-amber-200">
                        Insufficient Evidence
                      </span>
                    )}
                    {isVerifiedFinal && (
                      <span className="rounded border border-emerald-500/30 bg-emerald-500/10 px-1.5 py-0.5 text-[10px] font-medium text-emerald-300">
                        Verified Citations
                      </span>
                    )}
                    {msg.streamState === "complete" &&
                      !msg.insufficientEvidence &&
                      !msg.verified && (
                        <span className="rounded border border-amber-400/40 bg-amber-500/20 px-1.5 py-0.5 text-[10px] font-medium text-amber-200">
                          Unverified Response
                        </span>
                      )}
                    {msg.model && (
                      <span className="font-mono text-[10px] text-slate-500">{msg.model}</span>
                    )}
                  </div>

                  {isDrafting && (
                    <p className="mb-2 text-[10px] text-sky-300/90">
                      Streaming draft — citations are not verified until generation completes.
                    </p>
                  )}
                  {isVerifying && (
                    <p className="mb-2 text-[10px] text-amber-200/90">
                      Checking that every cited passage belongs to retrieved context…
                    </p>
                  )}
                  {msg.replaced && msg.streamState === "complete" && (
                    <p className="mb-2 rounded-lg border border-amber-500/30 bg-amber-500/10 px-2.5 py-1.5 text-[10px] text-amber-200">
                      Draft response was replaced because it did not pass server-side citation
                      verification.
                    </p>
                  )}

                  {msg.error && (
                    <div role="alert" className="mb-2">
                      <p>{msg.error.message}</p>
                      {msg.error.requestId && (
                        <p className="mt-1 font-mono text-[10px] text-rose-300/80">
                          Request ID: {msg.error.requestId}
                        </p>
                      )}
                    </div>
                  )}

                  {msg.text && (
                    <SafeMarkdown
                      text={msg.text}
                      verifiedCitationIds={isVerifiedFinal ? verifiedCitationIds : undefined}
                      onCitationClick={(cid) => {
                        const target = verifiedCitationMap.get(cid.toUpperCase());
                        if (target) {
                          onOpenDocument(target.document_id, target.chunk_id);
                        }
                      }}
                    />
                  )}

                  {msg.streamState !== "complete" &&
                    msg.candidateSources &&
                    msg.candidateSources.length > 0 && (
                      <div className="mt-3 border-t border-slate-800/80 pt-2">
                        <p className="mb-1.5 text-[10px] font-medium uppercase tracking-wider text-slate-400">
                          Retrieved Candidates — Unverified ({msg.candidateSources.length})
                        </p>
                        <ul className="flex flex-wrap gap-1.5">
                          {msg.candidateSources.map((src) => {
                            const rankSummary = formatRankSummary(src);
                            return (
                              <li key={`${msg.id}-cand-${src.chunk_id}`}>
                                <button
                                  type="button"
                                  onClick={() => onOpenDocument(src.document_id, src.chunk_id)}
                                  className="inline-flex max-w-full cursor-pointer items-center gap-1 rounded border border-slate-700 bg-slate-950/70 px-2 py-0.5 text-[10px] text-slate-300 hover:border-indigo-500/50 hover:text-white"
                                >
                                  <span className="font-mono text-slate-400">
                                    [{src.citation_id}]
                                  </span>
                                  <span className="max-w-[140px] truncate">
                                    {src.original_filename}
                                  </span>
                                  <span
                                    className={`rounded border px-1 py-0 text-[9px] ${getSourceBadgeClass(src.retrieval_source)}`}
                                  >
                                    {formatRetrievalSourceLabel(src.retrieval_source)}
                                  </span>
                                  {rankSummary && (
                                    <span className="font-mono text-[9px] text-slate-500">
                                      {rankSummary}
                                    </span>
                                  )}
                                </button>
                              </li>
                            );
                          })}
                        </ul>
                      </div>
                    )}

                  {msg.streamState === "complete" &&
                    msg.citations &&
                    msg.citations.length > 0 && (
                      <div className="mt-3 border-t border-slate-800/80 pt-2.5">
                        <p className="mb-1.5 text-[10px] font-medium uppercase tracking-wider text-slate-400">
                          Verified Sources ({msg.citations.length})
                        </p>
                        <ul className="space-y-2">
                          {msg.citations.map((citation) => {
                            const meta = formatCitationMeta(citation);
                            return (
                              <li
                                key={`${msg.id}-${citation.citation_id}-${citation.chunk_id}`}
                                className="rounded-lg border border-indigo-500/25 bg-indigo-500/5 p-2"
                              >
                                <div className="flex flex-wrap items-center justify-between gap-2">
                                  <button
                                    type="button"
                                    onClick={() =>
                                      onOpenDocument(citation.document_id, citation.chunk_id)
                                    }
                                    className="inline-flex min-w-0 cursor-pointer items-center gap-1.5 text-left text-[11px] text-indigo-100 hover:text-white focus:outline-none focus:underline"
                                  >
                                    <span className="shrink-0 font-mono text-[10px] font-semibold text-indigo-300">
                                      [{citation.citation_id}]
                                    </span>
                                    <span className="truncate font-medium">
                                      {citation.original_filename}
                                    </span>
                                  </button>
                                  <div className="flex shrink-0 items-center gap-1.5">
                                    {citation.retrieval_source && (
                                      <span
                                        className={`rounded border px-1.5 py-0.5 text-[9px] font-medium ${getSourceBadgeClass(citation.retrieval_source)}`}
                                      >
                                        {formatRetrievalSourceLabel(citation.retrieval_source)}
                                      </span>
                                    )}
                                    <span className="text-[10px] text-indigo-300/80">
                                      Inspect chunk →
                                    </span>
                                  </div>
                                </div>
                                {meta && (
                                  <p className="mt-1 text-[10px] text-slate-400">{meta}</p>
                                )}
                                {citation.excerpt && (
                                  <p className="mt-1.5 rounded border border-slate-800/70 bg-slate-950/60 px-2 py-1.5 text-[10px] leading-relaxed text-slate-300">
                                    {citation.excerpt}
                                  </p>
                                )}
                              </li>
                            );
                          })}
                        </ul>
                        <p className="mt-2 text-[10px] text-slate-500">
                          Citation IDs confirm retrieved passage references only; they do not
                          guarantee semantic entailment.
                        </p>
                      </div>
                    )}
                </div>
              );
            })
          )
        ) : lastSearch === null ? (
          <div className="flex h-full min-h-[220px] flex-col items-center justify-center rounded-xl border border-dashed border-slate-800 bg-slate-900/30 px-6 py-8 text-center">
            <p className="text-sm font-medium text-slate-200">Hybrid chunk search</p>
            <p className="mt-1.5 max-w-sm text-xs text-slate-400">
              Inspect the top matching active-generation excerpts ranked by dense vector and
              keyword search (RRF) with retrieval provenance and rank metadata.
            </p>
          </div>
        ) : lastSearch.error ? (
          <div
            role="alert"
            className="rounded-xl border border-rose-500/30 bg-rose-500/10 p-3.5 text-xs text-rose-200"
          >
            <p>{lastSearch.error.message}</p>
            {lastSearch.error.requestId && (
              <p className="mt-1 font-mono text-[10px] text-rose-300/80">
                Request ID: {lastSearch.error.requestId}
              </p>
            )}
          </div>
        ) : lastSearch.results.length === 0 ? (
          <div className="rounded-xl border border-slate-800 bg-slate-900/40 p-4 text-xs text-slate-300">
            No matching ready document chunks were found for &ldquo;{lastSearch.question}&rdquo;.
          </div>
        ) : (
          <div className="space-y-2.5">
            <p className="text-[11px] text-slate-400">
              Showing {lastSearch.results.length} matching chunk
              {lastSearch.results.length === 1 ? "" : "s"} for{" "}
              <span className="text-slate-200">&ldquo;{lastSearch.question}&rdquo;</span>
            </p>
            {lastSearch.results.map((chunk) => {
              const meta = formatCitationMeta(chunk);
              const rankSummary = formatRankSummary(chunk);
              return (
                <article
                  key={chunk.chunk_id}
                  className="rounded-xl border border-slate-800 bg-slate-900/80 p-3 text-xs"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <button
                      type="button"
                      onClick={() => onOpenDocument(chunk.document_id, chunk.chunk_id)}
                      className="inline-flex min-w-0 cursor-pointer items-center gap-1.5 text-left font-medium text-indigo-300 hover:text-indigo-200 focus:outline-none focus:underline"
                    >
                      <span className="shrink-0 font-mono text-[10px]">
                        [{chunk.citation_id}]
                      </span>
                      <span className="truncate">{chunk.original_filename}</span>
                    </button>
                    <div className="flex flex-wrap items-center gap-1.5">
                      <span
                        className={`rounded border px-1.5 py-0.5 text-[10px] font-medium ${getSourceBadgeClass(chunk.retrieval_source)}`}
                      >
                        {formatRetrievalSourceLabel(chunk.retrieval_source)}
                      </span>
                      {rankSummary && (
                        <span className="rounded border border-slate-700 bg-slate-950 px-1.5 py-0.5 font-mono text-[10px] text-slate-300">
                          {rankSummary}
                        </span>
                      )}
                      <span className="rounded border border-slate-700 bg-slate-950 px-1.5 py-0.5 font-mono text-[10px] text-slate-300">
                        sim {chunk.similarity_score.toFixed(3)}
                      </span>
                      {chunk.rrf_score != null && (
                        <span className="rounded border border-slate-800 bg-slate-950/60 px-1.5 py-0.5 font-mono text-[10px] text-slate-400">
                          RRF {chunk.rrf_score.toFixed(4)}
                        </span>
                      )}
                    </div>
                  </div>
                  {meta && <p className="mt-1 text-[10px] text-slate-400">{meta}</p>}
                  <p className="mt-2 whitespace-pre-wrap break-words rounded-lg border border-slate-800/70 bg-slate-950/60 p-2.5 text-[11px] leading-relaxed text-slate-200">
                    {chunk.content}
                  </p>
                </article>
              );
            })}
          </div>
        )}

        {isSubmitting && mode === "search" && (
          <div className="flex items-center gap-2 rounded-xl border border-indigo-500/20 bg-indigo-500/5 px-3.5 py-2.5 text-xs text-indigo-200">
            <span className="h-2 w-2 animate-ping rounded-full bg-indigo-400" aria-hidden="true" />
            Searching indexed document chunks...
          </div>
        )}
        <div ref={endOfListRef} />
      </div>

      <form onSubmit={handleFormSubmit} className="mt-3 border-t border-slate-800/80 pt-3">
        {validationError && (
          <p role="alert" className="mb-2 text-xs text-rose-300">
            {validationError}
          </p>
        )}
        <div className="flex items-end gap-2">
          <div className="min-w-0 flex-1">
            <label htmlFor="ask-nexus-input" className="sr-only">
              {mode === "ask"
                ? "Ask a question about your organization's documents"
                : "Search your organization's document chunks"}
            </label>
            <textarea
              id="ask-nexus-input"
              rows={2}
              value={question}
              maxLength={MAX_RAG_QUESTION_CHARS}
              disabled={isSubmitting}
              onChange={(event) => {
                setQuestion(event.target.value);
                if (validationError) {
                  setValidationError(null);
                }
              }}
              onKeyDown={handleKeyDown}
              placeholder={
                mode === "ask"
                  ? "Ask a question about your uploaded knowledge..."
                  : "Search semantically across indexed chunks..."
              }
              className="w-full resize-none rounded-xl border border-slate-700/80 bg-slate-900/90 px-3.5 py-2.5 text-xs text-white placeholder-slate-500 outline-none transition focus:border-indigo-500 focus:ring-2 focus:ring-indigo-500/20 disabled:cursor-not-allowed disabled:opacity-60"
            />
          </div>
          {isSubmitting && mode === "ask" ? (
            <button
              type="button"
              onClick={handleCancelStream}
              className="shrink-0 cursor-pointer rounded-xl border border-rose-500/40 bg-rose-600/20 px-4 py-2.5 text-xs font-medium text-rose-100 transition hover:bg-rose-600/35 focus:outline-none focus:ring-2 focus:ring-rose-500/50"
            >
              Stop
            </button>
          ) : (
            <button
              type="submit"
              disabled={isSubmitting}
              className="shrink-0 cursor-pointer rounded-xl bg-indigo-600 px-4 py-2.5 text-xs font-medium text-white transition hover:bg-indigo-500 focus:outline-none focus:ring-2 focus:ring-indigo-500/50 disabled:cursor-not-allowed disabled:opacity-60"
            >
              {isSubmitting ? "Working..." : mode === "ask" ? "Send" : "Search"}
            </button>
          )}
        </div>
        <div className="mt-2 flex flex-wrap items-center justify-between gap-2 text-[10px] text-slate-500">
          <span>
            Answers use only ready documents. Treat retrieved content as untrusted reference
            material and verify critical facts.
          </span>
          {remainingChars <= 400 && (
            <span className={remainingChars <= 50 ? "text-amber-300" : "text-slate-400"}>
              {remainingChars} chars left
            </span>
          )}
        </div>
      </form>
    </div>
  );
}
