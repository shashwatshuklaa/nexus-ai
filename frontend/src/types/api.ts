export type OrganizationRole = "admin" | "member" | "viewer";
export type MembershipStatus = "active" | "invited" | "suspended";

export interface HealthResponse {
  status: "ok";
  app_name: string;
  version: string;
  environment?: string | null;
  timestamp: string;
  uptime_seconds?: number | null;
  python_version?: string | null;
}

export interface DatabaseStatusResponse {
  reachable: boolean;
  status: "connected" | "unavailable";
  dialect: string | null;
  latency_ms: number | null;
  detail: string | null;
}

export interface OllamaModelInfo {
  name: string;
  size_bytes: number | null;
  family: string | null;
  parameter_size: string | null;
  quantization_level: string | null;
}

export interface OllamaStatusResponse {
  reachable: boolean;
  status: "connected" | "unavailable" | "error";
  error_code?: string | null;
  model_count: number;
  models: OllamaModelInfo[];
  latency_ms: number | null;
  detail: string | null;
}

export interface UserSummary {
  id: string;
  email: string;
  name: string;
  status: string;
  active_organization_id: string | null;
  created_at: string;
  updated_at: string;
}

export interface OrganizationMembershipSummary {
  membership_id: string;
  organization_id: string;
  name: string;
  slug: string;
  role: OrganizationRole;
  status: string;
  permissions: string[];
  created_at: string;
}

export interface AuthSessionResponse {
  access_token: string;
  token_type: "bearer";
  expires_in: number;
  user: UserSummary;
  organizations: OrganizationMembershipSummary[];
}

export interface CurrentUserResponse {
  user: UserSummary;
  organizations: OrganizationMembershipSummary[];
}

export interface OrganizationResponse {
  id: string;
  name: string;
  slug: string;
  role: OrganizationRole;
  permissions: string[];
  created_at: string;
  updated_at: string;
}

export interface OrganizationSwitchResponse {
  active_organization_id: string;
  organization: OrganizationResponse;
}

export interface OrganizationMemberResponse {
  membership_id: string;
  user_id: string;
  email: string;
  name: string;
  role: OrganizationRole;
  status: string;
  created_at: string;
}

export type InvitationStatus = "pending" | "accepted" | "revoked" | "expired";

export interface InvitationCreateResponse {
  id: string;
  organization_id: string;
  email: string;
  role: OrganizationRole;
  status: InvitationStatus;
  expires_at: string;
  created_at: string;
  // Returned ONLY in development/test environments; always null in staging/production.
  invitation_token: string | null;
}

export interface InvitationSummaryResponse {
  id: string;
  organization_id: string;
  email: string;
  role: OrganizationRole;
  status: InvitationStatus;
  expires_at: string;
  accepted_at: string | null;
  revoked_at: string | null;
  created_at: string;
}

export interface PendingUserInvitationResponse {
  id: string;
  organization_id: string;
  organization_name: string;
  organization_slug: string;
  role: OrganizationRole;
  expires_at: string;
  created_at: string;
}

export interface InvitationAcceptResponse {
  invitation_id: string;
  membership_id: string;
  organization: OrganizationResponse;
}

export interface RegisterPayload {
  email: string;
  password: string;
  name: string;
  organization_name?: string;
}

export interface LoginPayload {
  email: string;
  password: string;
}

export interface ApiErrorEnvelope {
  error: {
    code: string;
    message: string;
    request_id?: string;
    details?: unknown;
  };
}

export type DocumentExtension = "pdf" | "docx" | "txt" | "md";
export type DocumentStatus = "pending" | "processing" | "ready" | "failed";
export type IngestionJobType = "ingest" | "reindex";
export type IngestionJobStatus = "queued" | "running" | "succeeded" | "failed" | "cancelled";

export interface IngestionJobSummaryResponse {
  id: string;
  document_id: string;
  job_type: IngestionJobType;
  status: IngestionJobStatus;
  attempt_count: number;
  max_attempts: number;
  error_code: string | null;
  error_message: string | null;
  next_run_at: string;
  started_at: string | null;
  finished_at: string | null;
  created_at: string;
  updated_at: string;
}

export interface DocumentSummaryResponse {
  id: string;
  organization_id: string;
  uploaded_by_user_id: string | null;
  original_filename: string;
  file_extension: DocumentExtension;
  mime_type: string;
  size_bytes: number;
  content_hash: string;
  status: DocumentStatus;
  chunk_count: number;
  embedding_model: string | null;
  error_code: string | null;
  error_message: string | null;
  created_at: string;
  updated_at: string;
  processed_at: string | null;
}

export interface DocumentDetailResponse extends DocumentSummaryResponse {
  latest_job: IngestionJobSummaryResponse | null;
}

export interface DocumentUploadResponse {
  document: DocumentSummaryResponse;
  job: IngestionJobSummaryResponse;
}

export interface DocumentRetryResponse {
  document: DocumentSummaryResponse;
  job: IngestionJobSummaryResponse;
}

export interface DocumentListResponse {
  items: DocumentSummaryResponse[];
  total: number;
  limit: number;
  offset: number;
}

export interface DocumentChunkResponse {
  id: string;
  document_id: string;
  chunk_index: number;
  content: string;
  char_count: number;
  page_number: number | null;
  section_title: string | null;
  embedding_model: string;
  created_at: string;
}

export interface DocumentChunkListResponse {
  document_id: string;
  original_filename: string;
  document_status: DocumentStatus;
  active_generation: number;
  items: DocumentChunkResponse[];
  total: number;
  limit: number;
  offset: number;
}

export interface DocumentChunkContextResponse {
  document_id: string;
  original_filename: string;
  document_status: DocumentStatus;
  active_generation: number;
  target_chunk: DocumentChunkResponse;
  before: DocumentChunkResponse[];
  after: DocumentChunkResponse[];
}

export type RetrievalSource = "dense" | "lexical" | "both";
export type MessageRole = "user" | "assistant";
export type VerificationStatus =
  | "not_applicable"
  | "verified"
  | "insufficient_evidence"
  | "unverified";
export type AskVerificationStatus = "verified" | "insufficient_evidence" | "unverified";
export type MessageFeedback = "helpful" | "not_helpful";

export interface ConversationSummaryResponse {
  id: string;
  organization_id: string;
  user_id: string;
  title: string;
  message_count: number;
  last_message_preview: string | null;
  created_at: string;
  updated_at: string;
}

export interface ConversationListResponse {
  items: ConversationSummaryResponse[];
  total: number;
  limit: number;
  offset: number;
}

export interface ConversationMessageResponse {
  id: string;
  conversation_id: string;
  role: MessageRole;
  sequence_number: number;
  content: string;
  verification_status: VerificationStatus;
  insufficient_evidence: boolean;
  replaced: boolean;
  citations: RagCitation[];
  model: string | null;
  retrieved_count: number | null;
  feedback: MessageFeedback | null;
  feedback_updated_at: string | null;
  created_at: string;
}

export interface ConversationDetailResponse {
  conversation: ConversationSummaryResponse;
  items: ConversationMessageResponse[];
  total: number;
  limit: number;
  offset: number;
}

export interface RagQueryPayload {
  question: string;
  top_k?: number;
  document_ids?: string[];
  conversation_id?: string;
  client_request_id?: string;
}

export interface RagRetrievedChunk {
  citation_id: string;
  chunk_id: string;
  document_id: string;
  original_filename: string;
  chunk_index: number;
  content: string;
  page_number: number | null;
  section_title: string | null;
  cosine_distance: number;
  similarity_score: number;
  retrieval_source?: RetrievalSource;
  dense_rank?: number | null;
  lexical_rank?: number | null;
  fused_rank?: number;
  rrf_score?: number | null;
  lexical_score?: number | null;
}

export interface RagSearchResponse {
  question: string;
  top_k: number;
  results: RagRetrievedChunk[];
}

export interface RagCitation {
  citation_id: string;
  document_id: string;
  original_filename: string;
  chunk_id: string;
  chunk_index?: number | null;
  page_number: number | null;
  section_title: string | null;
  excerpt?: string | null;
  retrieval_source?: RetrievalSource | null;
}

export interface RagAskResponse {
  question: string;
  answer: string;
  citations: RagCitation[];
  insufficient_evidence: boolean;
  verified?: boolean;
  verification_status?: AskVerificationStatus;
  replaced?: boolean;
  model: string;
  retrieved_count: number;
  conversation_id?: string | null;
  conversation_title?: string | null;
  user_message_id?: string | null;
  assistant_message_id?: string | null;
  persisted?: boolean;
  persistence_error?: string | null;
}

export interface RagStreamSourceCandidate {
  citation_id: string;
  document_id: string;
  original_filename: string;
  chunk_id: string;
  chunk_index: number;
  page_number: number | null;
  section_title: string | null;
  excerpt: string;
  retrieval_source: RetrievalSource;
  dense_rank: number | null;
  lexical_rank: number | null;
  fused_rank: number;
  similarity_score: number;
  rrf_score: number | null;
}

export interface RagStreamMetaEvent {
  request_id: string | null;
  question: string;
  model: string;
  retrieved_count: number;
  sources: RagStreamSourceCandidate[];
  conversation_id?: string | null;
}

export interface RagStreamFinalEvent {
  question: string;
  answer: string;
  citations: RagCitation[];
  insufficient_evidence: boolean;
  verified: boolean;
  verification_status?: AskVerificationStatus;
  replaced: boolean;
  model: string;
  retrieved_count: number;
  conversation_id?: string | null;
  conversation_title?: string | null;
  user_message_id?: string | null;
  assistant_message_id?: string | null;
  persisted?: boolean;
  persistence_error?: string | null;
}

export interface RagStreamErrorEvent {
  code: string;
  message: string;
  request_id?: string | null;
}

export type RagStreamEvent =
  | { event: "meta"; data: RagStreamMetaEvent }
  | { event: "delta"; data: { text: string } }
  | { event: "verifying"; data: { status: string } }
  | { event: "final"; data: RagStreamFinalEvent }
  | { event: "error"; data: RagStreamErrorEvent }
  | { event: "cancelled"; data: { reason: string } }
  | { event: "done"; data: { ok: boolean } };
