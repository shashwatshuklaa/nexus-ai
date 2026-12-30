import { useEffect, useRef, useState, type FormEvent, type KeyboardEvent } from "react";

import { apiClient } from "../api/client.ts";
import {
  createStaleGuard,
  formatCitationMeta,
  formatKnowledgeApiError,
  MAX_RAG_QUESTION_CHARS,
  shouldSubmitQuestionKey,
  validateRagQuestion,
} from "../state/knowledgeHelpers.ts";
import type { RagCitation, RagRetrievedChunk } from "../types/api.ts";

type RagMode = "ask" | "search";

interface AskMessage {
  id: string;
  role: "user" | "assistant";
  text: string;
  citations?: RagCitation[];
  insufficientEvidence?: boolean;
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
  onOpenDocument: (documentId: string) => void;
}

export function AskNexusPanel({
  organizationId,
  organizationName,
  totalDocuments,
  hasReadyDocuments,
  hasActiveDocuments,
  onOpenDocument,
}: AskNexusPanelProps) {
  const [mode, setMode] = useState<RagMode>("ask");
  const [question, setQuestion] = useState("");
  const [validationError, setValidationError] = useState<string | null>(null);
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [messages, setMessages] = useState<AskMessage[]>([]);
  const [lastSearch, setLastSearch] = useState<SearchResultEntry | null>(null);

  const inFlightControllerRef = useRef<AbortController | null>(null);
  const staleGuardRef = useRef(createStaleGuard());
  const messageCounterRef = useRef(0);
  const endOfListRef = useRef<HTMLDivElement | null>(null);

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

    if (mode === "search") {
      try {
        const response = await apiClient.searchKnowledge(
          organizationId,
          { question: submittedText },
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
    setMessages((prev) => [...prev, { id: userMsgId, role: "user", text: submittedText }]);

    try {
      const response = await apiClient.askKnowledge(
        organizationId,
        { question: submittedText },
        controller.signal,
      );
      if (controller.signal.aborted || !staleGuardRef.current.isCurrent(organizationId, token)) {
        return;
      }
      setMessages((prev) => [
        ...prev,
        {
          id: nextId("assistant"),
          role: "assistant",
          text: response.answer,
          citations: response.citations,
          insufficientEvidence: response.insufficient_evidence,
          model: response.model,
          retrievedCount: response.retrieved_count,
        },
      ]);
    } catch (err) {
      if (controller.signal.aborted || !staleGuardRef.current.isCurrent(organizationId, token)) {
        return;
      }
      const formatted = formatKnowledgeApiError(err, "Failed to generate an answer.");
      setMessages((prev) => [
        ...prev,
        {
          id: nextId("assistant-err"),
          role: "assistant",
          text: "",
          error: { message: formatted.message, requestId: formatted.requestId },
        },
      ]);
    } finally {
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
    if (shouldSubmitQuestionKey({ key: event.key, shiftKey: event.shiftKey, isComposing: event.nativeEvent.isComposing })) {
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
            Grounded answers for <span className="text-slate-200">{organizationName}</span>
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
                    ? "Press Enter to submit or Shift+Enter for a new line. Every grounded answer cites the exact retrieved source chunks."
                    : hasActiveDocuments
                      ? "Wait for pending or processing documents to finish indexing so Nexus can retrieve and cite them."
                      : "Retry failed uploads or add new documents before asking questions."}
              </p>
            </div>
          ) : (
            messages.map((msg) =>
              msg.role === "user" ? (
                <div key={msg.id} className="flex justify-end">
                  <div className="max-w-[85%] rounded-2xl rounded-tr-sm border border-indigo-500/30 bg-indigo-600/20 px-3.5 py-2.5 text-xs leading-relaxed text-indigo-50 whitespace-pre-wrap break-words">
                    {msg.text}
                  </div>
                </div>
              ) : msg.error ? (
                <div
                  key={msg.id}
                  role="alert"
                  className="max-w-[92%] rounded-2xl rounded-tl-sm border border-rose-500/30 bg-rose-500/10 px-3.5 py-2.5 text-xs text-rose-200"
                >
                  <p>{msg.error.message}</p>
                  {msg.error.requestId && (
                    <p className="mt-1 font-mono text-[10px] text-rose-300/80">
                      Request ID: {msg.error.requestId}
                    </p>
                  )}
                </div>
              ) : (
                <div
                  key={msg.id}
                  className={`max-w-[95%] rounded-2xl rounded-tl-sm border px-3.5 py-3 text-xs ${
                    msg.insufficientEvidence
                      ? "border-amber-500/30 bg-amber-500/10 text-amber-100"
                      : "border-slate-800 bg-slate-900/90 text-slate-100"
                  }`}
                >
                  <div className="mb-1.5 flex flex-wrap items-center gap-2">
                    <span className="font-medium text-white">Nexus AI</span>
                    {msg.insufficientEvidence ? (
                      <span className="rounded border border-amber-400/40 bg-amber-500/20 px-1.5 py-0.5 text-[10px] font-medium text-amber-200">
                        Insufficient Evidence
                      </span>
                    ) : (
                      <span className="rounded border border-emerald-500/30 bg-emerald-500/10 px-1.5 py-0.5 text-[10px] font-medium text-emerald-300">
                        Cited Answer
                      </span>
                    )}
                    {msg.model && (
                      <span className="font-mono text-[10px] text-slate-500">{msg.model}</span>
                    )}
                  </div>

                  <p className="whitespace-pre-wrap break-words leading-relaxed">{msg.text}</p>

                  {msg.citations && msg.citations.length > 0 && (
                    <div className="mt-3 border-t border-slate-800/80 pt-2.5">
                      <p className="mb-1.5 text-[10px] font-medium uppercase tracking-wider text-slate-400">
                        Validated Sources ({msg.citations.length})
                      </p>
                      <ul className="flex flex-wrap gap-2">
                        {msg.citations.map((citation) => {
                          const meta = formatCitationMeta(citation);
                          return (
                            <li key={`${msg.id}-${citation.citation_id}-${citation.chunk_id}`}>
                              <button
                                type="button"
                                onClick={() => onOpenDocument(citation.document_id)}
                                className="inline-flex max-w-full cursor-pointer items-center gap-1.5 rounded-lg border border-indigo-500/30 bg-indigo-500/10 px-2.5 py-1 text-left text-[11px] text-indigo-100 transition hover:border-indigo-400/60 hover:bg-indigo-500/20 focus:outline-none focus:ring-2 focus:ring-indigo-500/40"
                              >
                                <span className="shrink-0 font-mono text-[10px] font-semibold text-indigo-300">
                                  [{citation.citation_id}]
                                </span>
                                <span className="truncate font-medium">
                                  {citation.original_filename}
                                </span>
                                {meta && (
                                  <span className="shrink-0 text-[10px] text-slate-300">
                                    · {meta}
                                  </span>
                                )}
                              </button>
                            </li>
                          );
                        })}
                      </ul>
                    </div>
                  )}
                </div>
              ),
            )
          )
        ) : lastSearch === null ? (
          <div className="flex h-full min-h-[220px] flex-col items-center justify-center rounded-xl border border-dashed border-slate-800 bg-slate-900/30 px-6 py-8 text-center">
            <p className="text-sm font-medium text-slate-200">Semantic chunk search</p>
            <p className="mt-1.5 max-w-sm text-xs text-slate-400">
              Inspect the top matching excerpts from ready documents ranked by hybrid vector and
              keyword search (RRF) without invoking chat generation.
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
              return (
                <article
                  key={chunk.chunk_id}
                  className="rounded-xl border border-slate-800 bg-slate-900/80 p-3 text-xs"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <button
                      type="button"
                      onClick={() => onOpenDocument(chunk.document_id)}
                      className="inline-flex min-w-0 cursor-pointer items-center gap-1.5 text-left font-medium text-indigo-300 hover:text-indigo-200 focus:outline-none focus:underline"
                    >
                      <span className="shrink-0 font-mono text-[10px]">
                        [{chunk.citation_id}]
                      </span>
                      <span className="truncate">{chunk.original_filename}</span>
                    </button>
                    <span className="shrink-0 rounded border border-slate-700 bg-slate-950 px-1.5 py-0.5 font-mono text-[10px] text-slate-300">
                      sim {chunk.similarity_score.toFixed(3)}
                    </span>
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

        {isSubmitting && (
          <div className="flex items-center gap-2 rounded-xl border border-indigo-500/20 bg-indigo-500/5 px-3.5 py-2.5 text-xs text-indigo-200">
            <span className="h-2 w-2 animate-ping rounded-full bg-indigo-400" aria-hidden="true" />
            {mode === "ask"
              ? "Retrieving chunks and generating a grounded answer..."
              : "Searching indexed document chunks..."}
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
          <button
            type="submit"
            disabled={isSubmitting}
            className="shrink-0 cursor-pointer rounded-xl bg-indigo-600 px-4 py-2.5 text-xs font-medium text-white transition hover:bg-indigo-500 focus:outline-none focus:ring-2 focus:ring-indigo-500/50 disabled:cursor-not-allowed disabled:opacity-60"
          >
            {isSubmitting ? "Working..." : mode === "ask" ? "Send" : "Search"}
          </button>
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
