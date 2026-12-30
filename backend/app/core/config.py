"""Environment-based application settings with strict production security guards."""

import ipaddress
from functools import lru_cache
from typing import Literal
from urllib.parse import urlsplit

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_KNOWN_PLACEHOLDER_MARKERS = (
    "replace-with",
    "changeme",
    "change-me",
    "default-secret",
    "example-secret",
    "your-secret",
    "placeholder",
    "test-only",
    "insecure",
    "nexus-secret",
    "jwt-secret-key",
)

_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "0.0.0.0"})


def _validate_origin_format(origin: str) -> tuple[str, str]:
    """Validate an origin string and return `(scheme, hostname)` lowercase."""
    cleaned = origin.strip()
    if not cleaned or cleaned == "*" or cleaned.lower() == "null":
        raise ValueError("CORS origins must be explicit HTTP(S) origins (no wildcards or null).")
    try:
        parsed = urlsplit(cleaned)
        _ = parsed.port
    except ValueError as exc:
        raise ValueError("Malformed CORS origin configured.") from exc

    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https"):
        raise ValueError("CORS origins must use http or https scheme.")
    if (
        not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.path not in ("", "/")
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("CORS origins must contain only scheme, host, and optional port.")
    return scheme, parsed.hostname.lower()


def _is_weak_or_placeholder_secret(secret: str) -> bool:
    """Return True if a signing secret is obviously weak or placeholder-like."""
    lowered = secret.lower()
    if any(marker in lowered for marker in _KNOWN_PLACEHOLDER_MARKERS):
        return True
    # Reject very low character diversity (e.g., repeated characters).
    return len(set(secret)) < 10


class Settings(BaseSettings):
    """Typed runtime configuration loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_prefix="NEXUS_",
        env_file=("../.env", ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_name: str = "Nexus AI"
    app_version: str = "0.2.0"
    environment: Literal["development", "staging", "production", "test"] = "development"
    debug: bool = False
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    log_format: Literal["text", "json"] = "text"
    api_v1_prefix: str = "/api/v1"
    cors_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:5173", "http://127.0.0.1:5173"]
    )
    # Explicit trusted reverse-proxy IPs/CIDRs. Empty = never trust forwarded headers.
    trusted_proxies: list[str] = Field(default_factory=list)
    enable_hsts: bool = True

    # Database
    database_url: str | None = None
    db_pool_size: int = Field(default=5, ge=1, le=50)
    db_max_overflow: int = Field(default=10, ge=0, le=50)
    db_pool_timeout_seconds: float = Field(default=10.0, gt=0.0, le=60.0)
    db_pool_recycle_seconds: int = Field(default=1800, ge=60)
    db_statement_timeout_ms: int = Field(default=10_000, ge=500, le=120_000)
    db_lock_timeout_ms: int = Field(default=5_000, ge=500, le=60_000)

    # Authentication & JWT (no hardcoded signing secrets)
    jwt_secret_key: str | None = None
    jwt_algorithm: Literal["HS256", "HS384", "HS512"] = "HS256"
    jwt_issuer: str = "nexus-ai"
    jwt_audience: str = "nexus-ai-api"
    access_token_expire_minutes: int = Field(default=15, ge=1, le=120)
    refresh_token_expire_days: int = Field(default=7, ge=1, le=90)
    refresh_token_family_max_days: int = Field(default=30, ge=1, le=365)

    # Refresh-token cookie & CSRF settings
    cookie_name: str = "nexus_refresh_token"
    cookie_secure: bool = False
    cookie_samesite: Literal["lax", "strict", "none"] = "lax"
    cookie_domain: str | None = None
    csrf_header_name: str = "X-Nexus-CSRF"
    csrf_header_value: str = "1"
    invitation_expire_days: int = Field(default=7, ge=1, le=30)

    # In-memory rate limiting (single-process only; not shared across multiple workers)
    auth_rate_limit_enabled: bool = True
    auth_rate_limit_max_requests: int = Field(default=20, ge=1, le=1000)
    auth_login_account_max_requests: int = Field(default=10, ge=1, le=1000)
    auth_rate_limit_window_seconds: int = Field(default=60, ge=1, le=3600)
    auth_rate_limit_max_keys: int = Field(default=10_000, ge=16, le=100_000)

    # Ollama
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_timeout_seconds: float = Field(default=3.0, gt=0.0, le=30.0)
    ollama_embed_model: str = "nomic-embed-text"
    ollama_chat_model: str = "qwen2.5:1.5b"
    ollama_embed_dimension: int = Field(default=768, ge=1, le=4096)
    ollama_rag_timeout_seconds: float = Field(default=60.0, gt=0.0, le=300.0)
    ollama_max_concurrent_embed_requests: int = Field(default=2, ge=1, le=32)
    ollama_max_concurrent_chat_requests: int = Field(default=2, ge=1, le=32)
    ollama_concurrency_acquire_timeout_seconds: float = Field(default=5.0, gt=0.0, le=60.0)

    # Document storage & ingestion limits
    document_storage_dir: str = "../data/uploads"
    document_max_upload_bytes: int = Field(default=10 * 1024 * 1024, ge=1024, le=100 * 1024 * 1024)
    document_max_pdf_pages: int = Field(default=200, ge=1, le=2000)
    document_max_docx_uncompressed_bytes: int = Field(
        default=50 * 1024 * 1024, ge=65_536, le=500 * 1024 * 1024
    )
    document_max_extracted_chars: int = Field(default=500_000, ge=1000, le=10_000_000)

    # Chunking & RAG retrieval settings
    chunk_size_chars: int = Field(default=1000, ge=100, le=8000)
    chunk_overlap_chars: int = Field(default=150, ge=0, le=2000)
    document_max_chunks: int = Field(default=2000, ge=1, le=50_000)
    rag_top_k_default: int = Field(default=3, ge=1, le=20)
    rag_top_k_max: int = Field(default=10, ge=1, le=50)
    rag_max_context_chars: int = Field(default=8000, ge=500, le=100_000)
    rag_min_similarity: float = Field(default=0.55, ge=-1.0, le=1.0)
    rag_hybrid_enabled: bool = True
    rag_rrf_k: int = Field(default=60, ge=1, le=500)
    rag_hybrid_lexical_min_score: float = Field(default=0.1, ge=0.0, le=100.0)
    rag_hybrid_lexical_min_similarity: float = Field(default=0.35, ge=-1.0, le=1.0)
    rag_history_max_messages: int = Field(default=6, ge=0, le=20)
    rag_history_max_chars: int = Field(default=2400, ge=0, le=20_000)
    # Asymmetric task prefixes calibrated for `nomic-embed-text`. Changing these requires
    # running `python -m app.ops reindex --apply` for existing corpora.
    embed_prefix_document: str = "search_document: "
    embed_prefix_query: str = "search_query: "

    # Background ingestion worker settings (PostgreSQL-backed queue)
    worker_poll_interval_seconds: float = Field(default=1.5, gt=0.05, le=60.0)
    worker_lease_seconds: int = Field(default=300, ge=30, le=3600)
    worker_max_attempts: int = Field(default=3, ge=1, le=10)
    worker_heartbeat_interval_seconds: float = Field(default=15.0, ge=1.0, le=300.0)
    worker_stale_after_seconds: int = Field(default=90, ge=5, le=3600)

    # Optional local backup encryption & safe retention defaults (no paid service / scheduler)
    backup_encryption: Literal["none", "gpg", "age"] = "none"
    backup_gpg_recipient: str | None = None
    backup_age_recipient: str | None = None
    backup_retention_keep_last: int = Field(default=5, ge=1, le=1000)
    backup_retention_max_age_days: int | None = Field(default=None, ge=1, le=3650)

    @field_validator("ollama_base_url")
    @classmethod
    def strip_trailing_slash(cls, value: str) -> str:
        return value.rstrip("/")

    @field_validator("api_v1_prefix")
    @classmethod
    def normalize_prefix(cls, value: str) -> str:
        normalized = "/" + value.strip("/")
        return "" if normalized == "/" else normalized

    @field_validator("cookie_domain", "backup_gpg_recipient", "backup_age_recipient")
    @classmethod
    def empty_optional_string_to_none(cls, value: str | None) -> str | None:
        if value is None or not value.strip():
            return None
        return value.strip()

    @field_validator("jwt_secret_key")
    @classmethod
    def empty_secret_to_none(cls, value: str | None) -> str | None:
        if value is None or not value.strip():
            return None
        return value.strip()

    @field_validator("jwt_issuer", "jwt_audience")
    @classmethod
    def require_non_empty_jwt_claim(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("JWT issuer and audience must be non-empty.")
        return cleaned

    @field_validator("embed_prefix_document", "embed_prefix_query")
    @classmethod
    def bound_embed_prefix(cls, value: str) -> str:
        if len(value) > 64:
            raise ValueError("Embedding task prefixes must not exceed 64 characters.")
        return value

    @field_validator("ollama_embed_model", "ollama_chat_model", "document_storage_dir")
    @classmethod
    def require_non_empty_setting(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Model names and document storage directory must be non-empty.")
        return cleaned

    @field_validator("trusted_proxies")
    @classmethod
    def validate_trusted_proxies(cls, values: list[str]) -> list[str]:
        normalized: list[str] = []
        for entry in values:
            cleaned = entry.strip()
            if not cleaned:
                continue
            try:
                net = ipaddress.ip_network(cleaned, strict=False)
            except ValueError as exc:
                raise ValueError("Invalid IP or CIDR entry in NEXUS_TRUSTED_PROXIES.") from exc
            normalized.append(str(net))
        return normalized

    @field_validator("cors_origins")
    @classmethod
    def validate_cors_origins_format(cls, values: list[str]) -> list[str]:
        cleaned_list: list[str] = []
        for origin in values:
            cleaned = origin.strip().rstrip("/")
            if cleaned == "*":
                # Wildcards are strictly rejected in staging/production below.
                cleaned_list.append(cleaned)
                continue
            _validate_origin_format(cleaned)
            cleaned_list.append(cleaned)
        return cleaned_list

    @model_validator(mode="after")
    def validate_production_security(self) -> "Settings":
        if self.cookie_samesite == "none" and not self.cookie_secure:
            raise ValueError("NEXUS_COOKIE_SECURE must be true when NEXUS_COOKIE_SAMESITE='none'.")

        if self.refresh_token_family_max_days < self.refresh_token_expire_days:
            raise ValueError(
                "NEXUS_REFRESH_TOKEN_FAMILY_MAX_DAYS must be greater than or equal to "
                "NEXUS_REFRESH_TOKEN_EXPIRE_DAYS."
            )

        if self.chunk_overlap_chars >= self.chunk_size_chars:
            raise ValueError(
                "NEXUS_CHUNK_OVERLAP_CHARS must be strictly less than NEXUS_CHUNK_SIZE_CHARS."
            )

        if self.rag_top_k_default > self.rag_top_k_max:
            raise ValueError(
                "NEXUS_RAG_TOP_K_DEFAULT must be less than or equal to NEXUS_RAG_TOP_K_MAX."
            )

        if self.rag_hybrid_lexical_min_similarity > self.rag_min_similarity:
            raise ValueError(
                "NEXUS_RAG_HYBRID_LEXICAL_MIN_SIMILARITY must be less than or equal to "
                "NEXUS_RAG_MIN_SIMILARITY."
            )

        if self.document_max_docx_uncompressed_bytes < self.document_max_upload_bytes:
            raise ValueError(
                "NEXUS_DOCUMENT_MAX_DOCX_UNCOMPRESSED_BYTES must be greater than or equal to "
                "NEXUS_DOCUMENT_MAX_UPLOAD_BYTES."
            )

        if self.worker_stale_after_seconds < self.worker_heartbeat_interval_seconds * 2:
            raise ValueError(
                "NEXUS_WORKER_STALE_AFTER_SECONDS must be at least twice "
                "NEXUS_WORKER_HEARTBEAT_INTERVAL_SECONDS."
            )

        if self.environment in ("production", "staging"):
            if self.debug:
                raise ValueError("NEXUS_DEBUG must be false in staging/production.")
            if not self.auth_rate_limit_enabled:
                raise ValueError(
                    "NEXUS_AUTH_RATE_LIMIT_ENABLED must be true in staging/production."
                )
            if not self.jwt_secret_key or len(self.jwt_secret_key) < 32:
                raise ValueError(
                    "NEXUS_JWT_SECRET_KEY must be set and at least 32 characters "
                    "in staging/production."
                )
            if _is_weak_or_placeholder_secret(self.jwt_secret_key):
                raise ValueError(
                    "NEXUS_JWT_SECRET_KEY must not be a placeholder or low-entropy secret "
                    "in staging/production."
                )
            if not self.database_url:
                raise ValueError("NEXUS_DATABASE_URL must be set in staging/production.")
            if not self.cookie_secure:
                raise ValueError("NEXUS_COOKIE_SECURE must be true in staging/production.")
            if not self.cors_origins:
                raise ValueError(
                    "NEXUS_CORS_ORIGINS must contain at least one explicit HTTPS origin "
                    "in staging/production."
                )
            for origin in self.cors_origins:
                if "*" in origin:
                    raise ValueError("Wildcard CORS origins are not allowed in staging/production.")
                scheme, host = _validate_origin_format(origin)
                if scheme != "https":
                    raise ValueError("NEXUS_CORS_ORIGINS must use https:// in staging/production.")
                if self.environment == "production" and (
                    host in _LOOPBACK_HOSTS
                    or host.endswith(".localhost")
                    or host.endswith(".local")
                ):
                    raise ValueError(
                        "Loopback or local CORS origins are not allowed in production."
                    )
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached runtime settings instance."""
    return Settings()
