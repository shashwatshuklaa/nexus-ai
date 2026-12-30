import type {
  DocumentExtension,
  DocumentStatus,
  DocumentSummaryResponse,
  OrganizationMembershipSummary,
  RagCitation,
} from "../types/api.ts";
import { hasOrganizationPermission } from "./authHelpers.ts";

export const ALLOWED_DOCUMENT_EXTENSIONS: readonly DocumentExtension[] = [
  "pdf",
  "docx",
  "txt",
  "md",
];
export const DOCUMENT_ACCEPT_ATTR = ".pdf,.docx,.txt,.md";
export const DEFAULT_MAX_UPLOAD_BYTES = 10 * 1024 * 1024;
export const DEFAULT_DOCUMENT_PAGE_SIZE = 10;
export const DEFAULT_POLL_INTERVAL_MS = 3000;
export const MAX_RAG_QUESTION_CHARS = 2000;
export const MIN_RAG_QUESTION_CHARS = 2;

export function canReadKnowledge(organization: OrganizationMembershipSummary | null): boolean {
  return hasOrganizationPermission(organization, "knowledge:read");
}

export function canWriteKnowledge(organization: OrganizationMembershipSummary | null): boolean {
  return hasOrganizationPermission(organization, "knowledge:write");
}

export function extractFileExtension(filename: string): string {
  const dotIndex = filename.lastIndexOf(".");
  if (dotIndex <= 0 || dotIndex === filename.length - 1) {
    return "";
  }
  return filename.slice(dotIndex + 1).trim().toLowerCase();
}

export interface FileValidationResult {
  valid: boolean;
  error: string | null;
  extension: DocumentExtension | null;
}

export function validateUploadFile(
  file: { name: string; size: number },
  maxBytes: number = DEFAULT_MAX_UPLOAD_BYTES,
): FileValidationResult {
  const name = file.name.trim();
  if (!name) {
    return { valid: false, error: "File must have a valid name.", extension: null };
  }
  const ext = extractFileExtension(name);
  if (!ALLOWED_DOCUMENT_EXTENSIONS.includes(ext as DocumentExtension)) {
    return {
      valid: false,
      error: "Unsupported file format. Allowed formats: PDF, DOCX, TXT, and MD.",
      extension: null,
    };
  }
  if (!Number.isFinite(file.size) || file.size <= 0) {
    return { valid: false, error: "File is empty. Choose a non-empty document.", extension: null };
  }
  if (file.size > maxBytes) {
    return {
      valid: false,
      error: `File exceeds the maximum upload size of ${formatFileSize(maxBytes)}.`,
      extension: null,
    };
  }
  return { valid: true, error: null, extension: ext as DocumentExtension };
}

export function formatFileSize(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes < 0) {
    return "—";
  }
  if (bytes < 1024) {
    return `${bytes} B`;
  }
  const kb = bytes / 1024;
  if (kb < 1024) {
    return `${kb >= 100 ? kb.toFixed(0) : kb.toFixed(1)} KB`;
  }
  const mb = kb / 1024;
  return `${mb >= 100 ? mb.toFixed(0) : mb.toFixed(1)} MB`;
}

export type DocumentStatusTone = "healthy" | "warning" | "offline" | "checking";

export interface DocumentStatusMeta {
  label: string;
  tone: DocumentStatusTone;
  isActive: boolean;
}

export function getDocumentStatusMeta(status: DocumentStatus): DocumentStatusMeta {
  switch (status) {
    case "pending":
      return { label: "Pending", tone: "checking", isActive: true };
    case "processing":
      return { label: "Processing", tone: "warning", isActive: true };
    case "ready":
      return { label: "Ready", tone: "healthy", isActive: false };
    case "failed":
      return { label: "Failed", tone: "offline", isActive: false };
  }
}

export function shouldPollDocuments(documents: ReadonlyArray<Pick<DocumentSummaryResponse, "status">>): boolean {
  return documents.some((doc) => doc.status === "pending" || doc.status === "processing");
}

export interface DocumentPollScheduleInput {
  canRead: boolean;
  loading: boolean;
  hasError: boolean;
  documents: ReadonlyArray<Pick<DocumentSummaryResponse, "status">>;
  isDocumentVisible: boolean;
}

export function shouldScheduleDocumentPoll(input: DocumentPollScheduleInput): boolean {
  return (
    input.canRead &&
    !input.loading &&
    !input.hasError &&
    input.isDocumentVisible &&
    shouldPollDocuments(input.documents)
  );
}

export function canRetryDocument(
  organization: OrganizationMembershipSummary | null,
  document: Pick<DocumentSummaryResponse, "status">,
): boolean {
  return canWriteKnowledge(organization) && document.status === "failed";
}

export function canDeleteDocument(organization: OrganizationMembershipSummary | null): boolean {
  return canWriteKnowledge(organization);
}

export function formatCitationMeta(
  citation: Pick<RagCitation, "page_number" | "section_title" | "chunk_index">,
): string {
  const parts: string[] = [];
  if (citation.page_number !== null) {
    parts.push(`Page ${citation.page_number}`);
  }
  if (citation.chunk_index !== undefined && citation.chunk_index !== null) {
    parts.push(`Chunk ${citation.chunk_index + 1}`);
  }
  if (citation.section_title && citation.section_title.trim().length > 0) {
    parts.push(citation.section_title.trim());
  }
  return parts.join(" · ");
}

export function formatRetrievalSourceLabel(source?: "dense" | "lexical" | "both" | null): string {
  switch (source) {
    case "both":
      return "Hybrid";
    case "lexical":
      return "Lexical";
    case "dense":
      return "Dense";
    default:
      return "Dense";
  }
}

export function formatRankSummary(meta: {
  dense_rank?: number | null;
  lexical_rank?: number | null;
  fused_rank?: number | null;
}): string {
  const parts: string[] = [];
  if (meta.fused_rank != null) {
    parts.push(`F#${meta.fused_rank}`);
  }
  if (meta.dense_rank != null) {
    parts.push(`D#${meta.dense_rank}`);
  }
  if (meta.lexical_rank != null) {
    parts.push(`L#${meta.lexical_rank}`);
  }
  return parts.join(" · ");
}

export function extractFilenameFromDisposition(
  disposition: string | null,
  fallback = "document",
): string {
  if (!disposition) {
    return fallback;
  }
  const utf8Match = /filename\*=UTF-8''([^;]+)/i.exec(disposition);
  if (utf8Match && utf8Match[1]) {
    try {
      const decoded = decodeURIComponent(utf8Match[1].trim()).replace(/[\\/]/g, "_").trim();
      if (decoded && decoded !== "." && decoded !== "..") {
        return decoded;
      }
    } catch {
      // Fall back to quoted filename or default.
    }
  }
  const plainMatch = /filename="([^"]+)"/i.exec(disposition);
  if (plainMatch && plainMatch[1]) {
    const cleaned = plainMatch[1].replace(/[\\/]/g, "_").trim();
    if (cleaned && cleaned !== "." && cleaned !== "..") {
      return cleaned;
    }
  }
  return fallback;
}

export interface QuestionValidationResult {
  valid: boolean;
  normalized: string;
  error: string | null;
}

export function validateRagQuestion(raw: string): QuestionValidationResult {
  const normalized = raw.replace(/\s+/g, " ").trim();
  if (normalized.length < MIN_RAG_QUESTION_CHARS) {
    return {
      valid: false,
      normalized,
      error: `Enter a question of at least ${MIN_RAG_QUESTION_CHARS} characters.`,
    };
  }
  if (raw.length > MAX_RAG_QUESTION_CHARS) {
    return {
      valid: false,
      normalized,
      error: `Question must not exceed ${MAX_RAG_QUESTION_CHARS} characters.`,
    };
  }
  return { valid: true, normalized, error: null };
}

export interface FormattedApiError {
  message: string;
  requestId: string | null;
  retryable: boolean;
}

export function formatKnowledgeApiError(error: unknown, fallbackMessage: string): FormattedApiError {
  if (error && typeof error === "object" && "status" in error && "code" in error) {
    const err = error as {
      status?: unknown;
      code?: unknown;
      message?: unknown;
      requestId?: unknown;
      retryAfterSeconds?: unknown;
    };
    const status = typeof err.status === "number" ? err.status : null;
    const code = typeof err.code === "string" ? err.code : "";
    const requestId =
      typeof err.requestId === "string" && err.requestId.trim().length > 0 ? err.requestId : null;
    const rawMessage =
      typeof err.message === "string" && err.message.trim().length > 0
        ? err.message
        : fallbackMessage;
    const retryAfter =
      typeof err.retryAfterSeconds === "number" && err.retryAfterSeconds > 0
        ? err.retryAfterSeconds
        : null;

    if (status === 429 || code === "rate_limit_exceeded") {
      const waitHint = retryAfter ? ` Please wait ${retryAfter}s and try again.` : " Please wait a moment and try again.";
      return {
        message: `Rate limit reached.${waitHint}`,
        requestId,
        retryable: true,
      };
    }
    if (code === "ollama_unreachable" || code === "ollama_network_error") {
      return {
        message: "Local AI runtime (Ollama) is unavailable right now. Start Ollama and retry.",
        requestId,
        retryable: true,
      };
    }
    if (code === "ollama_timeout" || status === 504) {
      return {
        message: "The AI runtime timed out before completing this request. Please try again.",
        requestId,
        retryable: true,
      };
    }
    if (code === "vector_search_unavailable") {
      return {
        message: "Semantic search requires PostgreSQL with pgvector enabled.",
        requestId,
        retryable: false,
      };
    }
    if (code === "duplicate_document" || status === 409) {
      return {
        message: rawMessage,
        requestId,
        retryable: false,
      };
    }
    return {
      message: rawMessage,
      requestId,
      retryable: status !== null && status >= 500,
    };
  }

  if (error instanceof DOMException && error.name === "AbortError") {
    return { message: "Request was cancelled.", requestId: null, retryable: false };
  }

  if (error instanceof TypeError) {
    return {
      message: "Network error. Check that the backend server is running and try again.",
      requestId: null,
      retryable: true,
    };
  }

  if (error instanceof Error && error.message.trim().length > 0) {
    return { message: error.message, requestId: null, retryable: false };
  }

  return { message: fallbackMessage, requestId: null, retryable: false };
}

export function getPaginationRange(
  offset: number,
  count: number,
  total: number,
): { start: number; end: number; hasPrev: boolean; hasNext: boolean } {
  if (total === 0 || count === 0) {
    return { start: 0, end: 0, hasPrev: offset > 0, hasNext: false };
  }
  const start = offset + 1;
  const end = Math.min(total, offset + count);
  return {
    start,
    end,
    hasPrev: offset > 0,
    hasNext: offset + count < total,
  };
}

export interface StaleGuard {
  next(orgId: string): number;
  isCurrent(orgId: string, token: number): boolean;
  invalidate(): void;
}

export function createStaleGuard(): StaleGuard {
  let activeToken = 0;
  let activeOrgId: string | null = null;

  return {
    next(orgId: string): number {
      activeToken += 1;
      activeOrgId = orgId;
      return activeToken;
    },
    isCurrent(orgId: string, token: number): boolean {
      return activeOrgId === orgId && activeToken === token;
    },
    invalidate(): void {
      activeToken += 1;
      activeOrgId = null;
    },
  };
}

export function shouldSubmitQuestionKey(event: {
  key: string;
  shiftKey: boolean;
  isComposing?: boolean;
}): boolean {
  return event.key === "Enter" && !event.shiftKey && !event.isComposing;
}

export const MAX_CONVERSATION_TITLE_CHARS = 160;
export const DEFAULT_CONVERSATION_PAGE_SIZE = 20;

export function validateConversationTitle(raw: string): {
  valid: boolean;
  normalized: string;
  error: string | null;
} {
  const normalized = raw.replace(/\s+/g, " ").trim();
  if (!normalized) {
    return { valid: false, normalized, error: "Conversation title cannot be empty." };
  }
  if (normalized.length > MAX_CONVERSATION_TITLE_CHARS) {
    return {
      valid: false,
      normalized,
      error: `Title must not exceed ${MAX_CONVERSATION_TITLE_CHARS} characters.`,
    };
  }
  return { valid: true, normalized, error: null };
}

export function generateClientRequestId(): string {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return crypto.randomUUID();
  }
  return `req-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
}
