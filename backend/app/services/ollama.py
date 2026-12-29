"""Ollama connectivity client and bounded local embedding client."""

import logging
import math
import time
from collections.abc import Sequence
from typing import Any

import httpx
from fastapi import status

from app.core.errors import AppError
from app.schemas.health import OllamaModelInfo, OllamaStatusResponse

logger = logging.getLogger(__name__)


class OllamaEmbeddingError(AppError):
    """Sanitized error raised when local Ollama embedding generation fails."""

    def __init__(
        self,
        message: str,
        *,
        code: str,
        status_code: int = status.HTTP_503_SERVICE_UNAVAILABLE,
        retryable: bool = False,
    ) -> None:
        super().__init__(message, code=code, status_code=status_code)
        self.retryable = retryable


def _parse_models(payload: Any) -> list[OllamaModelInfo]:
    if not isinstance(payload, dict):
        raise ValueError("Ollama response root must be a JSON object.")
    raw_models = payload.get("models")
    if raw_models is None:
        return []
    if not isinstance(raw_models, list):
        raise ValueError("Ollama response field 'models' must be a list.")

    parsed: list[OllamaModelInfo] = []
    for item in raw_models:
        if not isinstance(item, dict):
            continue
        name = item.get("name") or item.get("model")
        if not isinstance(name, str) or not name:
            continue
        details = item.get("details") if isinstance(item.get("details"), dict) else {}
        size_raw = item.get("size")
        size_bytes = size_raw if isinstance(size_raw, int) and size_raw >= 0 else None
        parsed.append(
            OllamaModelInfo(
                name=name,
                size_bytes=size_bytes,
                family=details.get("family") if isinstance(details.get("family"), str) else None,
                parameter_size=(
                    details.get("parameter_size")
                    if isinstance(details.get("parameter_size"), str)
                    else None
                ),
                quantization_level=(
                    details.get("quantization_level")
                    if isinstance(details.get("quantization_level"), str)
                    else None
                ),
            )
        )
    return parsed


def _validate_embeddings_payload(
    payload: Any,
    *,
    expected_count: int,
    expected_dimension: int,
) -> list[list[float]]:
    """Validate Ollama `/api/embed` output count, dimension, and finite float values."""
    if not isinstance(payload, dict):
        raise OllamaEmbeddingError(
            "Embedding runtime returned an invalid response payload.",
            code="ollama_invalid_response",
            status_code=status.HTTP_502_BAD_GATEWAY,
            retryable=False,
        )
    raw_embeddings = payload.get("embeddings")
    if not isinstance(raw_embeddings, list):
        raise OllamaEmbeddingError(
            "Embedding runtime response is missing embeddings.",
            code="ollama_invalid_response",
            status_code=status.HTTP_502_BAD_GATEWAY,
            retryable=False,
        )
    if len(raw_embeddings) != expected_count:
        raise OllamaEmbeddingError(
            "Embedding runtime returned an unexpected number of vectors.",
            code="embedding_count_mismatch",
            status_code=status.HTTP_502_BAD_GATEWAY,
            retryable=False,
        )

    validated: list[list[float]] = []
    for vector in raw_embeddings:
        if not isinstance(vector, list) or len(vector) != expected_dimension:
            raise OllamaEmbeddingError(
                "Embedding vector dimension does not match the configured schema.",
                code="embedding_dimension_mismatch",
                status_code=status.HTTP_502_BAD_GATEWAY,
                retryable=False,
            )
        parsed_vector: list[float] = []
        for value in vector:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise OllamaEmbeddingError(
                    "Embedding vector contains a non-numeric value.",
                    code="embedding_invalid_value",
                    status_code=status.HTTP_502_BAD_GATEWAY,
                    retryable=False,
                )
            numeric = float(value)
            if not math.isfinite(numeric):
                raise OllamaEmbeddingError(
                    "Embedding vector contains a non-finite value.",
                    code="embedding_invalid_value",
                    status_code=status.HTTP_502_BAD_GATEWAY,
                    retryable=False,
                )
            parsed_vector.append(numeric)
        validated.append(parsed_vector)

    return validated


class OllamaService:
    """Checks connectivity and generates bounded local embeddings via Ollama."""

    def __init__(
        self,
        base_url: str,
        *,
        timeout_seconds: float = 3.0,
        transport: httpx.AsyncBaseTransport | None = None,
        sync_transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self._transport = transport
        self._sync_transport = sync_transport

    async def check_status(self) -> OllamaStatusResponse:
        """Query Ollama `/api/tags` without exposing internal URLs or raw exceptions."""
        url = f"{self.base_url}/api/tags"
        started = time.perf_counter()

        try:
            async with httpx.AsyncClient(
                timeout=self.timeout_seconds,
                transport=self._transport,
            ) as client:
                response = await client.get(url)
                latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
                response.raise_for_status()
                models = _parse_models(response.json())
        except httpx.TimeoutException:
            latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
            logger.warning(
                "Ollama connectivity check timed out",
                extra={"timeout_seconds": self.timeout_seconds, "latency_ms": latency_ms},
            )
            return OllamaStatusResponse(
                reachable=False,
                status="unavailable",
                error_code="ollama_timeout",
                latency_ms=latency_ms,
                detail="AI runtime health check timed out.",
            )
        except httpx.ConnectError:
            logger.info("Ollama server is not reachable")
            return OllamaStatusResponse(
                reachable=False,
                status="unavailable",
                error_code="ollama_unreachable",
                detail="Unable to connect to the AI runtime.",
            )
        except httpx.HTTPStatusError as exc:
            latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
            status_code = exc.response.status_code
            logger.warning(
                "Ollama returned non-success status",
                extra={"status_code": status_code, "latency_ms": latency_ms},
            )
            return OllamaStatusResponse(
                reachable=True,
                status="error",
                error_code="ollama_http_error",
                latency_ms=latency_ms,
                detail="AI runtime returned an unexpected error status.",
            )
        except httpx.RequestError as exc:
            logger.warning(
                "Ollama request failed",
                extra={"error_type": type(exc).__name__},
            )
            return OllamaStatusResponse(
                reachable=False,
                status="unavailable",
                error_code="ollama_network_error",
                detail="Network error while contacting the AI runtime.",
            )
        except ValueError as exc:
            latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
            logger.warning(
                "Ollama returned invalid JSON payload",
                extra={"error_type": type(exc).__name__, "latency_ms": latency_ms},
            )
            return OllamaStatusResponse(
                reachable=True,
                status="error",
                error_code="ollama_invalid_response",
                latency_ms=latency_ms,
                detail="AI runtime returned an invalid response payload.",
            )

        return OllamaStatusResponse(
            reachable=True,
            status="connected",
            model_count=len(models),
            models=models,
            latency_ms=latency_ms,
        )

    def embed_texts_sync(
        self,
        texts: Sequence[str],
        *,
        model: str,
        expected_dimension: int,
        batch_size: int = 16,
        timeout_seconds: float | None = None,
    ) -> list[list[float]]:
        """Generate validated embeddings synchronously in bounded batches via `/api/embed`."""
        if not texts:
            return []

        safe_batch_size = max(1, min(batch_size, 64))
        effective_timeout = self.timeout_seconds if timeout_seconds is None else timeout_seconds
        url = f"{self.base_url}/api/embed"
        all_embeddings: list[list[float]] = []

        with httpx.Client(
            timeout=effective_timeout,
            transport=self._sync_transport,
        ) as client:
            for start in range(0, len(texts), safe_batch_size):
                batch = list(texts[start : start + safe_batch_size])
                started = time.perf_counter()
                try:
                    response = client.post(url, json={"model": model, "input": batch})
                    latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
                    response.raise_for_status()
                    payload = response.json()
                except httpx.TimeoutException as exc:
                    latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
                    logger.warning(
                        "Ollama embedding request timed out",
                        extra={"batch_size": len(batch), "latency_ms": latency_ms},
                    )
                    raise OllamaEmbeddingError(
                        "Embedding generation timed out.",
                        code="ollama_timeout",
                        status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                        retryable=True,
                    ) from exc
                except httpx.ConnectError as exc:
                    logger.warning("Ollama embedding service is unreachable")
                    raise OllamaEmbeddingError(
                        "Embedding runtime is currently unavailable.",
                        code="ollama_unreachable",
                        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                        retryable=True,
                    ) from exc
                except httpx.HTTPStatusError as exc:
                    latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
                    status_code = exc.response.status_code
                    is_retryable = status_code >= 500 or status_code == 429
                    logger.warning(
                        "Ollama embedding endpoint returned non-success status",
                        extra={
                            "status_code": status_code,
                            "batch_size": len(batch),
                            "latency_ms": latency_ms,
                        },
                    )
                    raise OllamaEmbeddingError(
                        "Embedding runtime returned an error response.",
                        code="ollama_http_error",
                        status_code=(
                            status.HTTP_503_SERVICE_UNAVAILABLE
                            if is_retryable
                            else status.HTTP_502_BAD_GATEWAY
                        ),
                        retryable=is_retryable,
                    ) from exc
                except httpx.RequestError as exc:
                    logger.warning(
                        "Ollama embedding request failed",
                        extra={"error_type": type(exc).__name__},
                    )
                    raise OllamaEmbeddingError(
                        "Network error while contacting the embedding runtime.",
                        code="ollama_network_error",
                        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                        retryable=True,
                    ) from exc
                except ValueError as exc:
                    logger.warning(
                        "Ollama embedding response was invalid JSON",
                        extra={"error_type": type(exc).__name__},
                    )
                    raise OllamaEmbeddingError(
                        "Embedding runtime returned an invalid response payload.",
                        code="ollama_invalid_response",
                        status_code=status.HTTP_502_BAD_GATEWAY,
                        retryable=False,
                    ) from exc

                batch_vectors = _validate_embeddings_payload(
                    payload,
                    expected_count=len(batch),
                    expected_dimension=expected_dimension,
                )
                all_embeddings.extend(batch_vectors)

        return all_embeddings
