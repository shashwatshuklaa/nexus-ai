import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, it } from "node:test";

import { ApiClientError } from "../api/client.ts";
import type { OrganizationMembershipSummary } from "../types/api.ts";
import {
  canDeleteDocument,
  canReadKnowledge,
  canRetryDocument,
  canWriteKnowledge,
  createStaleGuard,
  DEFAULT_MAX_UPLOAD_BYTES,
  extractFilenameFromDisposition,
  formatCitationMeta,
  formatFileSize,
  formatKnowledgeApiError,
  formatRankSummary,
  formatRetrievalSourceLabel,
  generateClientRequestId,
  getDocumentStatusMeta,
  getPaginationRange,
  MAX_CONVERSATION_TITLE_CHARS,
  MAX_RAG_QUESTION_CHARS,
  shouldPollDocuments,
  shouldScheduleDocumentPoll,
  shouldSubmitQuestionKey,
  validateConversationTitle,
  validateRagQuestion,
  validateUploadFile,
} from "./knowledgeHelpers.ts";

const VIEWER_ORG: OrganizationMembershipSummary = {
  membership_id: "m-viewer",
  organization_id: "org-a",
  name: "Org A",
  slug: "org-a",
  role: "viewer",
  status: "active",
  permissions: ["org:read", "members:read", "knowledge:read"],
  created_at: "2026-12-30T00:00:00Z",
};

const MEMBER_ORG: OrganizationMembershipSummary = {
  membership_id: "m-member",
  organization_id: "org-a",
  name: "Org A",
  slug: "org-a",
  role: "member",
  status: "active",
  permissions: ["org:read", "members:read", "knowledge:read", "knowledge:write"],
  created_at: "2026-12-30T00:00:00Z",
};

const NO_KNOWLEDGE_ORG: OrganizationMembershipSummary = {
  membership_id: "m-none",
  organization_id: "org-b",
  name: "Org B",
  slug: "org-b",
  role: "viewer",
  status: "active",
  permissions: ["org:read"],
  created_at: "2026-12-30T00:00:00Z",
};

describe("knowledge workspace helpers", () => {
  it("enforces knowledge:read and knowledge:write permission gates", () => {
    assert.equal(canReadKnowledge(VIEWER_ORG), true);
    assert.equal(canWriteKnowledge(VIEWER_ORG), false);
    assert.equal(canDeleteDocument(VIEWER_ORG), false);
    assert.equal(canRetryDocument(VIEWER_ORG, { status: "failed" }), false);

    assert.equal(canReadKnowledge(MEMBER_ORG), true);
    assert.equal(canWriteKnowledge(MEMBER_ORG), true);
    assert.equal(canDeleteDocument(MEMBER_ORG), true);
    assert.equal(canRetryDocument(MEMBER_ORG, { status: "failed" }), true);
    assert.equal(canRetryDocument(MEMBER_ORG, { status: "ready" }), false);
    assert.equal(canRetryDocument(MEMBER_ORG, { status: "pending" }), false);
    assert.equal(canRetryDocument(MEMBER_ORG, { status: "processing" }), false);

    assert.equal(canReadKnowledge(NO_KNOWLEDGE_ORG), false);
    assert.equal(canWriteKnowledge(NO_KNOWLEDGE_ORG), false);
    assert.equal(canReadKnowledge(null), false);
    assert.equal(canWriteKnowledge(null), false);
  });

  it("validates allowed upload formats, empty files, and size limits", () => {
    for (const validName of ["report.pdf", "spec.DOCX", "notes.txt", "README.md"]) {
      const result = validateUploadFile({ name: validName, size: 1024 });
      assert.equal(result.valid, true, validName);
      assert.equal(result.error, null);
    }

    assert.equal(validateUploadFile({ name: "script.exe", size: 100 }).valid, false);
    assert.equal(validateUploadFile({ name: "photo.png", size: 100 }).valid, false);
    assert.equal(validateUploadFile({ name: "noext", size: 100 }).valid, false);
    assert.equal(validateUploadFile({ name: "   ", size: 100 }).valid, false);
    assert.equal(validateUploadFile({ name: "empty.txt", size: 0 }).valid, false);

    const oversized = validateUploadFile({
      name: "huge.pdf",
      size: DEFAULT_MAX_UPLOAD_BYTES + 1,
    });
    assert.equal(oversized.valid, false);
    assert.match(oversized.error ?? "", /10\.0 MB/);
  });

  it("formats file sizes cleanly across B, KB, and MB", () => {
    assert.equal(formatFileSize(512), "512 B");
    assert.equal(formatFileSize(2048), "2.0 KB");
    assert.equal(formatFileSize(150 * 1024), "150 KB");
    assert.equal(formatFileSize(10 * 1024 * 1024), "10.0 MB");
    assert.equal(formatFileSize(-1), "—");
  });

  it("maps document statuses and decides when polling should run", () => {
    assert.deepEqual(getDocumentStatusMeta("pending"), {
      label: "Pending",
      tone: "checking",
      isActive: true,
    });
    assert.deepEqual(getDocumentStatusMeta("processing"), {
      label: "Processing",
      tone: "warning",
      isActive: true,
    });
    assert.deepEqual(getDocumentStatusMeta("ready"), {
      label: "Ready",
      tone: "healthy",
      isActive: false,
    });
    assert.deepEqual(getDocumentStatusMeta("failed"), {
      label: "Failed",
      tone: "offline",
      isActive: false,
    });

    assert.equal(shouldPollDocuments([]), false);
    assert.equal(shouldPollDocuments([{ status: "ready" }, { status: "failed" }]), false);
    assert.equal(shouldPollDocuments([{ status: "ready" }, { status: "pending" }]), true);
    assert.equal(shouldPollDocuments([{ status: "processing" }]), true);
  });

  it("formats citation metadata only when page, chunk, or section values exist", () => {
    assert.equal(
      formatCitationMeta({ page_number: 3, section_title: "Security Policy" }),
      "Page 3 · Security Policy",
    );
    assert.equal(
      formatCitationMeta({ page_number: 2, chunk_index: 0, section_title: "Intro" }),
      "Page 2 · Chunk 1 · Intro",
    );
    assert.equal(formatCitationMeta({ page_number: 1, section_title: null }), "Page 1");
    assert.equal(formatCitationMeta({ page_number: null, section_title: "Overview" }), "Overview");
    assert.equal(formatCitationMeta({ page_number: null, section_title: "   " }), "");
  });

  it("formats retrieval provenance, rank summaries, and RFC 5987 download filenames", () => {
    assert.equal(formatRetrievalSourceLabel("both"), "Hybrid");
    assert.equal(formatRetrievalSourceLabel("lexical"), "Lexical");
    assert.equal(formatRetrievalSourceLabel("dense"), "Dense");
    assert.equal(
      formatRankSummary({ fused_rank: 1, dense_rank: 3, lexical_rank: 1 }),
      "F#1 · D#3 · L#1",
    );
    assert.equal(formatRankSummary({ fused_rank: 2, dense_rank: null, lexical_rank: 1 }), "F#2 · L#1");
    assert.equal(
      extractFilenameFromDisposition(
        'attachment; filename="fallback.pdf"; filename*=UTF-8\'\'handbook%20v2.pdf',
      ),
      "handbook v2.pdf",
    );
    assert.equal(
      extractFilenameFromDisposition('attachment; filename="../secret.txt"'),
      ".._secret.txt",
    );
    assert.equal(extractFilenameFromDisposition(null, "default.bin"), "default.bin");
  });

  it("validates Ask Nexus questions and keyboard submission rules", () => {
    assert.equal(validateRagQuestion("   \n  ").valid, false);
    assert.equal(validateRagQuestion("a").valid, false);
    assert.equal(validateRagQuestion("q".repeat(MAX_RAG_QUESTION_CHARS + 1)).valid, false);

    const ok = validateRagQuestion("  What is   the retention policy?\n");
    assert.equal(ok.valid, true);
    assert.equal(ok.normalized, "What is the retention policy?");

    assert.equal(shouldSubmitQuestionKey({ key: "Enter", shiftKey: false }), true);
    assert.equal(shouldSubmitQuestionKey({ key: "Enter", shiftKey: true }), false);
    assert.equal(
      shouldSubmitQuestionKey({ key: "Enter", shiftKey: false, isComposing: true }),
      false,
    );
    assert.equal(shouldSubmitQuestionKey({ key: "a", shiftKey: false }), false);
  });

  it("formats network, 429 rate-limit, Ollama unavailable, timeout, and duplicate errors safely", () => {
    const rateLimited = formatKnowledgeApiError(
      new ApiClientError("Too many", 429, "rate_limit_exceeded", "req-rl", undefined, 15),
      "Fallback",
    );
    assert.match(rateLimited.message, /Rate limit reached.*15s/);
    assert.equal(rateLimited.requestId, "req-rl");
    assert.equal(rateLimited.retryable, true);

    const ollamaDown = formatKnowledgeApiError(
      new ApiClientError("Down", 503, "ollama_unreachable", "req-ol"),
      "Fallback",
    );
    assert.match(ollamaDown.message, /Ollama.*unavailable/i);
    assert.equal(ollamaDown.requestId, "req-ol");

    const timeout = formatKnowledgeApiError(
      new ApiClientError("Timed out", 504, "ollama_timeout"),
      "Fallback",
    );
    assert.match(timeout.message, /timed out/i);

    const duplicate = formatKnowledgeApiError(
      new ApiClientError("Already uploaded in this organization.", 409, "duplicate_document"),
      "Fallback",
    );
    assert.equal(duplicate.message, "Already uploaded in this organization.");
    assert.equal(duplicate.retryable, false);

    const network = formatKnowledgeApiError(new TypeError("Failed to fetch"), "Fallback");
    assert.match(network.message, /Network error/i);
  });

  it("computes pagination ranges and protects against stale cross-org responses", () => {
    assert.deepEqual(getPaginationRange(0, 0, 0), {
      start: 0,
      end: 0,
      hasPrev: false,
      hasNext: false,
    });
    assert.deepEqual(getPaginationRange(0, 10, 24), {
      start: 1,
      end: 10,
      hasPrev: false,
      hasNext: true,
    });
    assert.deepEqual(getPaginationRange(20, 4, 24), {
      start: 21,
      end: 24,
      hasPrev: true,
      hasNext: false,
    });

    const guard = createStaleGuard();
    const orgAToken = guard.next("org-a");
    assert.equal(guard.isCurrent("org-a", orgAToken), true);

    const orgBToken = guard.next("org-b");
    assert.equal(guard.isCurrent("org-a", orgAToken), false);
    assert.equal(guard.isCurrent("org-b", orgBToken), true);

    guard.invalidate();
    assert.equal(guard.isCurrent("org-b", orgBToken), false);
  });

  it("pauses document polling when the browser tab is hidden", () => {
    const activeDocs = [{ status: "processing" as const }];
    const readyDocs = [{ status: "ready" as const }];

    assert.equal(
      shouldScheduleDocumentPoll({
        canRead: true,
        loading: false,
        hasError: false,
        documents: activeDocs,
        isDocumentVisible: true,
      }),
      true,
    );
    assert.equal(
      shouldScheduleDocumentPoll({
        canRead: true,
        loading: false,
        hasError: false,
        documents: activeDocs,
        isDocumentVisible: false,
      }),
      false,
    );
    assert.equal(
      shouldScheduleDocumentPoll({
        canRead: true,
        loading: false,
        hasError: false,
        documents: readyDocs,
        isDocumentVisible: true,
      }),
      false,
    );
    assert.equal(
      shouldScheduleDocumentPoll({
        canRead: true,
        loading: false,
        hasError: true,
        documents: activeDocs,
        isDocumentVisible: true,
      }),
      false,
    );
  });

  it("never uses dangerouslySetInnerHTML or exposes storage keys in Knowledge components", () => {
    const files = [
      "src/components/KnowledgeWorkspace.tsx",
      "src/components/AskNexusPanel.tsx",
      "src/components/DocumentDetailDialog.tsx",
      "src/components/SafeMarkdown.tsx",
      "src/components/ConversationSidebar.tsx",
    ];
    for (const relPath of files) {
      const source = readFileSync(resolve(process.cwd(), relPath), "utf-8");
      assert.equal(source.includes("dangerouslySetInnerHTML"), false, relPath);
      assert.equal(source.includes("storage_key"), false, relPath);
      assert.equal(source.includes("innerHTML"), false, relPath);
    }
  });

  it("validates conversation titles and generates unique client request IDs", () => {
    assert.equal(validateConversationTitle("   ").valid, false);
    assert.equal(
      validateConversationTitle("a".repeat(MAX_CONVERSATION_TITLE_CHARS + 1)).valid,
      false,
    );
    const ok = validateConversationTitle("  Policy   review  ");
    assert.equal(ok.valid, true);
    assert.equal(ok.normalized, "Policy review");

    const id1 = generateClientRequestId();
    const id2 = generateClientRequestId();
    assert.ok(id1.length >= 8);
    assert.notEqual(id1, id2);
  });
});
