import { useEffect, useRef, useState, type FormEvent } from "react";

import {
  DEFAULT_CONVERSATION_PAGE_SIZE,
  getPaginationRange,
  MAX_CONVERSATION_TITLE_CHARS,
  validateConversationTitle,
} from "../state/knowledgeHelpers.ts";
import type { ConversationSummaryResponse } from "../types/api.ts";

interface ConversationSidebarProps {
  conversations: ReadonlyArray<ConversationSummaryResponse>;
  total: number;
  offset: number;
  loading: boolean;
  error: { message: string; requestId: string | null } | null;
  activeConversationId: string | null;
  busy: boolean;
  onSelectConversation: (conversationId: string) => void;
  onNewConversation: () => void;
  onRenameConversation: (conversationId: string, newTitle: string) => Promise<void>;
  onDeleteConversation: (conversationId: string) => Promise<void>;
  onPageChange: (nextOffset: number) => void;
  onRetry: () => void;
}

export function ConversationSidebar({
  conversations,
  total,
  offset,
  loading,
  error,
  activeConversationId,
  busy,
  onSelectConversation,
  onNewConversation,
  onRenameConversation,
  onDeleteConversation,
  onPageChange,
  onRetry,
}: ConversationSidebarProps) {
  const [mobileOpen, setMobileOpen] = useState(false);
  const [editingId, setEditingId] = useState<string | null>(null);
  const [editTitle, setEditTitle] = useState("");
  const [editError, setEditError] = useState<string | null>(null);
  const [savingId, setSavingId] = useState<string | null>(null);
  const [deleteTarget, setDeleteTarget] = useState<ConversationSummaryResponse | null>(null);
  const [deleteError, setDeleteError] = useState<string | null>(null);

  const cancelDeleteRef = useRef<HTMLButtonElement | null>(null);
  const renameInputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    if (editingId) {
      renameInputRef.current?.focus();
      renameInputRef.current?.select();
    }
  }, [editingId]);

  useEffect(() => {
    if (!deleteTarget) {
      return;
    }
    cancelDeleteRef.current?.focus();
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape" && !savingId) {
        setDeleteTarget(null);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [deleteTarget, savingId]);

  function startRename(conv: ConversationSummaryResponse) {
    setEditingId(conv.id);
    setEditTitle(conv.title);
    setEditError(null);
  }

  function cancelRename() {
    setEditingId(null);
    setEditTitle("");
    setEditError(null);
  }

  async function submitRename(event: FormEvent<HTMLFormElement>, conversationId: string) {
    event.preventDefault();
    const check = validateConversationTitle(editTitle);
    if (!check.valid) {
      setEditError(check.error);
      return;
    }
    setSavingId(conversationId);
    setEditError(null);
    try {
      await onRenameConversation(conversationId, check.normalized);
      cancelRename();
    } catch (err) {
      setEditError(err instanceof Error ? err.message : "Failed to rename conversation.");
    } finally {
      setSavingId(null);
    }
  }

  async function confirmDelete() {
    if (!deleteTarget) {
      return;
    }
    const target = deleteTarget;
    setSavingId(target.id);
    setDeleteError(null);
    try {
      await onDeleteConversation(target.id);
      setDeleteTarget(null);
    } catch (err) {
      setDeleteError(err instanceof Error ? err.message : "Failed to delete conversation.");
    } finally {
      setSavingId(null);
    }
  }

  const pageRange = getPaginationRange(offset, conversations.length, total);

  return (
    <aside
      aria-label="Private conversations"
      className="flex flex-col rounded-2xl border border-slate-800/90 bg-slate-950/60 p-3"
    >
      <div className="flex items-center justify-between gap-2">
        <button
          type="button"
          aria-expanded={mobileOpen}
          onClick={() => setMobileOpen((prev) => !prev)}
          className="flex cursor-pointer items-center gap-2 text-left text-xs font-semibold text-white lg:pointer-events-none"
        >
          <span>Conversations</span>
          <span className="rounded border border-slate-700 bg-slate-900 px-1.5 py-0.5 font-mono text-[10px] font-normal text-slate-300">
            {total}
          </span>
          <span className="text-[10px] text-slate-400 lg:hidden">{mobileOpen ? "▾" : "▸"}</span>
        </button>

        <button
          type="button"
          disabled={busy}
          onClick={() => {
            setMobileOpen(false);
            onNewConversation();
          }}
          className="cursor-pointer rounded-lg border border-indigo-500/40 bg-indigo-500/15 px-2.5 py-1 text-[11px] font-medium text-indigo-100 transition hover:bg-indigo-500/25 focus:outline-none focus:ring-2 focus:ring-indigo-500/50 disabled:cursor-not-allowed disabled:opacity-50"
        >
          + New Chat
        </button>
      </div>

      <p className="mt-1 text-[10px] text-slate-500">
        Private to you in this organization
      </p>

      <div className={`${mobileOpen ? "mt-3 block" : "mt-3 hidden lg:block"} min-h-0 flex-1 space-y-2`}>
        {loading ? (
          <p className="py-4 text-center text-[11px] text-slate-400">Loading conversations...</p>
        ) : error ? (
          <div
            role="alert"
            className="space-y-2 rounded-xl border border-rose-500/30 bg-rose-500/10 p-3 text-[11px] text-rose-200"
          >
            <p>{error.message}</p>
            {error.requestId && (
              <p className="font-mono text-[10px] text-rose-300/80">
                Request ID: {error.requestId}
              </p>
            )}
            <button
              type="button"
              onClick={onRetry}
              className="cursor-pointer rounded-md border border-rose-400/40 px-2 py-0.5 text-[10px] font-medium text-rose-100 hover:bg-rose-500/20"
            >
              Retry
            </button>
          </div>
        ) : conversations.length === 0 ? (
          <div className="rounded-xl border border-dashed border-slate-800 bg-slate-900/30 p-4 text-center text-[11px] text-slate-400">
            No saved conversations yet. Ask a question to start one automatically.
          </div>
        ) : (
          <ul className="max-h-[360px] space-y-1.5 overflow-y-auto pr-0.5">
            {conversations.map((conv) => {
              const isActive = conv.id === activeConversationId;
              const isEditing = conv.id === editingId;
              const isSaving = conv.id === savingId;

              if (isEditing) {
                return (
                  <li
                    key={conv.id}
                    className="rounded-xl border border-indigo-500/50 bg-slate-900 p-2"
                  >
                    <form onSubmit={(event) => void submitRename(event, conv.id)} className="space-y-1.5">
                      <label htmlFor={`rename-conv-${conv.id}`} className="sr-only">
                        Rename conversation
                      </label>
                      <input
                        ref={renameInputRef}
                        id={`rename-conv-${conv.id}`}
                        type="text"
                        value={editTitle}
                        maxLength={MAX_CONVERSATION_TITLE_CHARS}
                        disabled={isSaving}
                        onChange={(event) => {
                          setEditTitle(event.target.value);
                          if (editError) {
                            setEditError(null);
                          }
                        }}
                        onKeyDown={(event) => {
                          if (event.key === "Escape") {
                            cancelRename();
                          }
                        }}
                        className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2 py-1 text-xs text-white outline-none focus:border-indigo-500 focus:ring-2 focus:ring-indigo-500/30"
                      />
                      {editError && (
                        <p role="alert" className="text-[10px] text-rose-300">
                          {editError}
                        </p>
                      )}
                      <div className="flex justify-end gap-1.5">
                        <button
                          type="button"
                          disabled={isSaving}
                          onClick={cancelRename}
                          className="cursor-pointer rounded border border-slate-700 px-2 py-0.5 text-[10px] text-slate-300 hover:bg-slate-800"
                        >
                          Cancel
                        </button>
                        <button
                          type="submit"
                          disabled={isSaving}
                          className="cursor-pointer rounded bg-indigo-600 px-2 py-0.5 text-[10px] font-medium text-white hover:bg-indigo-500 disabled:opacity-60"
                        >
                          {isSaving ? "Saving..." : "Save"}
                        </button>
                      </div>
                    </form>
                  </li>
                );
              }

              return (
                <li
                  key={conv.id}
                  className={`rounded-xl border transition ${
                    isActive
                      ? "border-indigo-500/50 bg-indigo-500/15"
                      : "border-slate-800/80 bg-slate-900/50 hover:border-slate-700"
                  }`}
                >
                  <button
                    type="button"
                    aria-current={isActive ? "true" : undefined}
                    disabled={busy}
                    onClick={() => {
                      setMobileOpen(false);
                      onSelectConversation(conv.id);
                    }}
                    className="w-full cursor-pointer px-2.5 pt-2 text-left focus:outline-none focus:ring-2 focus:ring-inset focus:ring-indigo-500/40 disabled:cursor-not-allowed"
                  >
                    <p
                      className={`truncate text-xs font-medium ${isActive ? "text-white" : "text-slate-200"}`}
                      title={conv.title}
                    >
                      {conv.title}
                    </p>
                    <p className="mt-0.5 flex items-center justify-between gap-2 text-[10px] text-slate-500">
                      <span>
                        {conv.message_count} {conv.message_count === 1 ? "msg" : "msgs"}
                      </span>
                      <span>{new Date(conv.updated_at).toLocaleDateString()}</span>
                    </p>
                  </button>
                  <div className="flex items-center justify-end gap-1 px-2 pb-1.5 pt-1">
                    <button
                      type="button"
                      disabled={busy}
                      aria-label={`Rename conversation ${conv.title}`}
                      onClick={() => startRename(conv)}
                      className="cursor-pointer rounded px-1.5 py-0.5 text-[10px] text-slate-400 transition hover:bg-slate-800 hover:text-slate-100 disabled:cursor-not-allowed disabled:opacity-40"
                    >
                      Rename
                    </button>
                    <button
                      type="button"
                      disabled={busy}
                      aria-label={`Delete conversation ${conv.title}`}
                      onClick={() => {
                        setDeleteError(null);
                        setDeleteTarget(conv);
                      }}
                      className="cursor-pointer rounded px-1.5 py-0.5 text-[10px] text-slate-400 transition hover:bg-rose-500/15 hover:text-rose-200 disabled:cursor-not-allowed disabled:opacity-40"
                    >
                      Delete
                    </button>
                  </div>
                </li>
              );
            })}
          </ul>
        )}

        {(pageRange.hasPrev || pageRange.hasNext) && (
          <div className="flex items-center justify-between gap-2 pt-1 text-[10px] text-slate-400">
            <span>
              {pageRange.start}–{pageRange.end} of {total}
            </span>
            <div className="flex gap-1">
              <button
                type="button"
                disabled={!pageRange.hasPrev || loading}
                onClick={() => onPageChange(Math.max(0, offset - DEFAULT_CONVERSATION_PAGE_SIZE))}
                className="cursor-pointer rounded border border-slate-700 px-2 py-0.5 text-slate-200 hover:border-indigo-500/50 disabled:cursor-not-allowed disabled:opacity-40"
              >
                Prev
              </button>
              <button
                type="button"
                disabled={!pageRange.hasNext || loading}
                onClick={() => onPageChange(offset + DEFAULT_CONVERSATION_PAGE_SIZE)}
                className="cursor-pointer rounded border border-slate-700 px-2 py-0.5 text-slate-200 hover:border-indigo-500/50 disabled:cursor-not-allowed disabled:opacity-40"
              >
                Next
              </button>
            </div>
          </div>
        )}
      </div>

      {deleteTarget && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/80 p-4 backdrop-blur-sm"
          role="alertdialog"
          aria-modal="true"
          aria-labelledby="delete-conv-title"
          aria-describedby="delete-conv-desc"
          onMouseDown={(event) => {
            if (event.target === event.currentTarget && !savingId) {
              setDeleteTarget(null);
            }
          }}
        >
          <div className="w-full max-w-md rounded-2xl border border-rose-500/30 bg-slate-900 p-6 shadow-2xl shadow-slate-950/80">
            <h3 id="delete-conv-title" className="text-base font-semibold text-white">
              Delete conversation?
            </h3>
            <p id="delete-conv-desc" className="mt-2 text-xs leading-relaxed text-slate-300">
              This will permanently remove{" "}
              <span className="break-all font-medium text-white">{deleteTarget.title}</span> and
              all of its saved messages and feedback.
            </p>
            {deleteError && (
              <p
                role="alert"
                className="mt-3 rounded-lg border border-rose-500/30 bg-rose-500/10 px-3 py-2 text-xs text-rose-200"
              >
                {deleteError}
              </p>
            )}
            <div className="mt-5 flex justify-end gap-2">
              <button
                ref={cancelDeleteRef}
                type="button"
                disabled={savingId !== null}
                onClick={() => setDeleteTarget(null)}
                className="cursor-pointer rounded-xl border border-slate-700 bg-slate-950 px-3.5 py-2 text-xs font-medium text-slate-200 transition hover:bg-slate-800 disabled:opacity-50"
              >
                Cancel
              </button>
              <button
                type="button"
                disabled={savingId !== null}
                onClick={() => void confirmDelete()}
                className="cursor-pointer rounded-xl bg-rose-600 px-3.5 py-2 text-xs font-medium text-white transition hover:bg-rose-500 disabled:cursor-not-allowed disabled:opacity-60"
              >
                {savingId === deleteTarget.id ? "Deleting..." : "Delete Conversation"}
              </button>
            </div>
          </div>
        </div>
      )}
    </aside>
  );
}
