"""Bounded single-process sliding-window rate limiter with per-bucket isolation.

IMPORTANT: This in-memory limiter is single-process only. Counts reset on restart
and scale independently per worker process. Do NOT rely on it as a shared
production rate limiter across multiple workers or replicas.
"""

import hashlib
import hmac
import ipaddress
import math
import re
import secrets
import threading
import time
from collections import OrderedDict, deque

from fastapi import Request, status

from app.core.config import Settings
from app.core.errors import AppError

_SAFE_KEY_PART_RE = re.compile(r"^[A-Za-z0-9._:@/\[\]-]{1,128}$")
_MAX_FORWARDED_HEADER_LENGTH = 512
_MAX_FORWARDED_HOPS = 10
_MAX_EXPIRED_EVICTIONS_PER_CHECK = 32

# Relative capacity shares inside `max_keys` so flooding one bucket (especially login)
# cannot starve session management, document APIs, or RAG queries.
_DEFAULT_PARTITION_WEIGHTS: tuple[tuple[str, int], ...] = (
    ("login_pair", 20),
    ("login_acct", 15),
    ("login_ip", 15),
    ("register", 8),
    ("refresh", 10),
    ("logout", 5),
    ("documents", 6),
    ("rag", 6),
    ("organizations", 6),
    ("health", 3),
    ("default", 6),
)


def build_default_bucket_limits(max_keys: int) -> dict[str, int]:
    """Partition `max_keys` across known API buckets so no single flood starves others."""
    safe_total = max(1, max_keys)
    partition_count = len(_DEFAULT_PARTITION_WEIGHTS)
    if safe_total < partition_count:
        return {}

    limits: dict[str, int] = {}
    allocated = 0
    for name, weight in _DEFAULT_PARTITION_WEIGHTS[:-1]:
        cap = max(1, (safe_total * weight) // 100)
        limits[name] = cap
        allocated += cap

    last_name, _ = _DEFAULT_PARTITION_WEIGHTS[-1]
    limits[last_name] = max(1, safe_total - allocated)
    # Trim excess if integer floor/max pushed allocated slightly over safe_total.
    while sum(limits.values()) > safe_total:
        largest = max(limits, key=lambda key: limits[key])
        if limits[largest] <= 1:
            break
        limits[largest] -= 1
    return limits


def resolve_rate_limit_partition(bucket: str) -> str:
    """Map a fine-grained bucket name (`doc_upload:ip`, `rag_ask:user`) to its pool."""
    base = bucket.split(":", 1)[0].strip().lower()
    if base in ("login_pair", "login_acct", "login_ip", "register", "refresh", "logout"):
        return base
    if base.startswith("doc_"):
        return "documents"
    if base.startswith(("rag_", "conv_")):
        return "rag"
    if base.startswith(("org_", "invite_", "member_")):
        return "organizations"
    if base.startswith("health_"):
        return "health"
    return "default"


def _sanitize_key_part(raw: str) -> str:
    """Normalize arbitrary key parts into bounded safe identifiers."""
    cleaned = raw.strip()
    if _SAFE_KEY_PART_RE.fullmatch(cleaned):
        return cleaned
    digest = hashlib.sha256(cleaned.encode("utf-8", errors="replace")).hexdigest()[:32]
    return f"h:{digest}"


def _parse_ip(raw: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    try:
        return ipaddress.ip_address(raw.strip())
    except ValueError:
        return None


def _is_trusted_proxy(
    ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address,
    trusted_networks: list[ipaddress.IPv4Network | ipaddress.IPv6Network],
) -> bool:
    return any(ip_obj in net for net in trusted_networks)


def is_request_from_trusted_proxy(request: Request, settings: Settings) -> bool:
    """Return True only when the immediate peer IP belongs to configured trusted proxies."""
    if not settings.trusted_proxies or not request.client or not request.client.host:
        return False
    direct_ip = _parse_ip(request.client.host)
    if direct_ip is None:
        return False
    networks = [ipaddress.ip_network(entry, strict=False) for entry in settings.trusted_proxies]
    return _is_trusted_proxy(direct_ip, networks)


class InMemoryRateLimiter:
    """Thread-safe bounded, bucket-partitioned LRU sliding-window rate limiter."""

    def __init__(
        self,
        *,
        max_requests: int,
        window_seconds: int,
        max_keys: int = 10_000,
        hash_secret: str | None = None,
        bucket_limits: dict[str, int] | None = None,
    ) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self.max_keys = max(1, max_keys)
        self._bucket_limits = dict(bucket_limits) if bucket_limits else {}
        self._partitions: dict[str, OrderedDict[str, deque[float]]] = {}
        self._total_keys = 0
        self._lock = threading.Lock()
        # Ephemeral per-process HMAC key when no signing secret is configured.
        self._hash_key = hash_secret.encode("utf-8") if hash_secret else secrets.token_bytes(32)

    def hash_identifier(self, value: str) -> str:
        """Return a keyed HMAC-SHA256 digest so raw emails are never stored in memory."""
        normalized = value.strip().lower().encode("utf-8", errors="replace")
        return hmac.new(self._hash_key, normalized, hashlib.sha256).hexdigest()[:32]

    def _resolve_namespace(self, safe_key: str, namespace: str | None) -> str:
        if namespace is not None:
            cleaned = namespace.strip().lower()
            if cleaned in self._bucket_limits or not self._bucket_limits:
                return cleaned or "default"
            return "default"
        if ":" not in safe_key:
            return "default"
        prefix = safe_key.split(":", 1)[0].strip().lower()
        if not self._bucket_limits:
            return prefix or "default"
        return resolve_rate_limit_partition(prefix)

    def _partition_cap(self, namespace: str) -> int:
        if not self._bucket_limits:
            return self.max_keys
        return max(1, self._bucket_limits.get(namespace, self._bucket_limits.get("default", 1)))

    def _evict_expired_from_head(
        self,
        partition: OrderedDict[str, deque[float]],
        cutoff: float,
        limit: int,
    ) -> None:
        """Evict up to `limit` expired buckets from one partition's LRU front."""
        for _ in range(limit):
            if not partition:
                return
            oldest_key, oldest_entries = next(iter(partition.items()))
            if not oldest_entries or oldest_entries[-1] <= cutoff:
                del partition[oldest_key]
                self._total_keys -= 1
            else:
                return

    def check(
        self,
        key: str,
        *,
        max_requests: int | None = None,
        namespace: str | None = None,
    ) -> tuple[bool, int]:
        """Record a hit and return `(allowed, retry_after_seconds)`."""
        limit = self.max_requests if max_requests is None else max_requests
        safe_key = _sanitize_key_part(key)
        resolved_ns = self._resolve_namespace(safe_key, namespace)
        ns_cap = self._partition_cap(resolved_ns)
        now = time.monotonic()
        cutoff = now - self.window_seconds

        with self._lock:
            partition = self._partitions.get(resolved_ns)
            if partition is None:
                partition = OrderedDict()
                self._partitions[resolved_ns] = partition

            self._evict_expired_from_head(partition, cutoff, _MAX_EXPIRED_EVICTIONS_PER_CHECK)

            timestamps = partition.get(safe_key)
            if timestamps is None:
                if len(partition) >= ns_cap or self._total_keys >= self.max_keys:
                    # Try one more bounded sweep inside this partition; fail closed within
                    # the saturated partition so attackers cannot evict blocked keys or
                    # starve other isolated partitions.
                    self._evict_expired_from_head(
                        partition, cutoff, _MAX_EXPIRED_EVICTIONS_PER_CHECK
                    )
                if self._total_keys >= self.max_keys:
                    remaining = _MAX_EXPIRED_EVICTIONS_PER_CHECK
                    for other_name, other_part in self._partitions.items():
                        if other_name == resolved_ns or remaining <= 0:
                            continue
                        before = self._total_keys
                        self._evict_expired_from_head(other_part, cutoff, remaining)
                        remaining -= before - self._total_keys
                        if self._total_keys < self.max_keys:
                            break
                if len(partition) >= ns_cap or self._total_keys >= self.max_keys:
                    head = next(iter(partition.values()), None)
                    oldest = head[-1] if head else now
                    retry_after = max(1, math.ceil(self.window_seconds - (now - oldest)))
                    return False, retry_after
                timestamps = deque()
                partition[safe_key] = timestamps
                self._total_keys += 1
            else:
                partition.move_to_end(safe_key)

            while timestamps and timestamps[0] <= cutoff:
                timestamps.popleft()

            if len(timestamps) >= limit:
                oldest = timestamps[0]
                retry_after = max(1, math.ceil(self.window_seconds - (now - oldest)))
                return False, retry_after

            timestamps.append(now)

        return True, 0

    def reset(self) -> None:
        """Clear all recorded hits across all partitions (intended for tests)."""
        with self._lock:
            self._partitions.clear()
            self._total_keys = 0

    @property
    def tracked_key_count(self) -> int:
        with self._lock:
            return self._total_keys

    def partition_key_count(self, namespace: str) -> int:
        with self._lock:
            partition = self._partitions.get(namespace)
            return len(partition) if partition is not None else 0

    def tracked_keys(self) -> list[str]:
        """Return a snapshot of all currently tracked sanitized keys."""
        with self._lock:
            return [key for part in self._partitions.values() for key in part]


def get_client_identifier(request: Request, settings: Settings | None = None) -> str:
    """Return client IP without blindly trusting forwarded headers.

    Walks `X-Forwarded-For` right-to-left ONLY when the direct peer IP is explicitly
    listed in `settings.trusted_proxies`.
    """
    direct_host = request.client.host if request.client and request.client.host else "unknown"
    if not settings or not settings.trusted_proxies:
        return _sanitize_key_part(direct_host)

    direct_ip = _parse_ip(direct_host)
    if direct_ip is None:
        return _sanitize_key_part(direct_host)

    trusted_networks = [
        ipaddress.ip_network(entry, strict=False) for entry in settings.trusted_proxies
    ]
    if not _is_trusted_proxy(direct_ip, trusted_networks):
        return str(direct_ip)

    raw_xff = request.headers.get("X-Forwarded-For")
    if not raw_xff or len(raw_xff) > _MAX_FORWARDED_HEADER_LENGTH:
        return str(direct_ip)

    hops = [part.strip() for part in raw_xff.split(",") if part.strip()]
    if not hops or len(hops) > _MAX_FORWARDED_HOPS:
        return str(direct_ip)

    for hop in reversed(hops):
        hop_ip = _parse_ip(hop)
        if hop_ip is None:
            # Malformed forwarded entry: stop trusting the header chain safely.
            return str(direct_ip)
        if not _is_trusted_proxy(hop_ip, trusted_networks):
            return str(hop_ip)

    return str(direct_ip)


def enforce_rate_limit(
    request: Request,
    *,
    bucket: str,
    settings: Settings,
    limiter: InMemoryRateLimiter,
    subject: str | None = None,
    max_requests: int | None = None,
) -> None:
    """Raise HTTP 429 AppError if the caller exceeds the configured limit."""
    if not settings.auth_rate_limit_enabled:
        return

    raw_identifier = subject if subject is not None else get_client_identifier(request, settings)
    safe_identifier = _sanitize_key_part(raw_identifier)
    partition = resolve_rate_limit_partition(bucket)
    allowed, retry_after = limiter.check(
        f"{bucket}:{safe_identifier}",
        max_requests=max_requests,
        namespace=partition,
    )
    if not allowed:
        raise AppError(
            "Too many requests. Please try again later.",
            code="rate_limit_exceeded",
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            details={"retry_after_seconds": retry_after},
        )


def enforce_login_rate_limits(
    request: Request,
    *,
    email: str,
    settings: Settings,
    limiter: InMemoryRateLimiter,
) -> None:
    """Apply layered per-account+IP, per-account, and per-IP login throttling.

    Checking per-account limits BEFORE the shared IP bucket prevents one user behind
    a NAT/proxy from exhausting the IP budget for everyone else.
    """
    if not settings.auth_rate_limit_enabled:
        return

    client_ip = get_client_identifier(request, settings)
    email_hash = limiter.hash_identifier(email)
    account_limit = min(
        settings.auth_login_account_max_requests, settings.auth_rate_limit_max_requests
    )

    enforce_rate_limit(
        request,
        bucket="login_pair",
        settings=settings,
        limiter=limiter,
        subject=f"{client_ip}:{email_hash}",
        max_requests=account_limit,
    )
    enforce_rate_limit(
        request,
        bucket="login_acct",
        settings=settings,
        limiter=limiter,
        subject=email_hash,
        max_requests=account_limit,
    )
    enforce_rate_limit(
        request,
        bucket="login_ip",
        settings=settings,
        limiter=limiter,
        subject=client_ip,
        max_requests=settings.auth_rate_limit_max_requests,
    )
