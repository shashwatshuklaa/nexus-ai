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

    @field_validator("ollama_base_url")
    @classmethod
    def strip_trailing_slash(cls, value: str) -> str:
        return value.rstrip("/")

    @field_validator("api_v1_prefix")
    @classmethod
    def normalize_prefix(cls, value: str) -> str:
        normalized = "/" + value.strip("/")
        return "" if normalized == "/" else normalized

    @field_validator("cookie_domain")
    @classmethod
    def empty_domain_to_none(cls, value: str | None) -> str | None:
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
