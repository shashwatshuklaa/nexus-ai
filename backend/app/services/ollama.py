"""Read-only Ollama connectivity client (never loads or downloads models)."""

import logging
import time
from typing import Any

import httpx

from app.schemas.health import OllamaModelInfo, OllamaStatusResponse

logger = logging.getLogger(__name__)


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


class OllamaService:
    """Checks connectivity to a local Ollama server via `GET /api/tags`."""

    def __init__(
        self,
        base_url: str,
        *,
        timeout_seconds: float = 3.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self._transport = transport

    async def check_status(self) -> OllamaStatusResponse:
        """Query Ollama `/api/tags` without loading any model into memory."""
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
            logger.warning("Ollama connectivity check timed out", extra={"url": url})
            return OllamaStatusResponse(
                reachable=False,
                status="unavailable",
                base_url=self.base_url,
                latency_ms=latency_ms,
                detail=f"Timed out after {self.timeout_seconds}s connecting to Ollama.",
            )
        except httpx.ConnectError:
            logger.info("Ollama server is not reachable", extra={"url": url})
            return OllamaStatusResponse(
                reachable=False,
                status="unavailable",
                base_url=self.base_url,
                detail="Unable to connect to local Ollama server.",
            )
        except httpx.HTTPStatusError as exc:
            latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
            status_code = exc.response.status_code
            logger.warning(
                "Ollama returned non-success status",
                extra={"url": url, "status_code": status_code},
            )
            return OllamaStatusResponse(
                reachable=True,
                status="error",
                base_url=self.base_url,
                latency_ms=latency_ms,
                detail=f"Ollama returned HTTP {status_code}.",
            )
        except httpx.RequestError as exc:
            logger.warning("Ollama request failed", extra={"url": url, "error": str(exc)})
            return OllamaStatusResponse(
                reachable=False,
                status="unavailable",
                base_url=self.base_url,
                detail="Network error while contacting Ollama.",
            )
        except ValueError as exc:
            latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
            logger.warning("Ollama returned invalid JSON payload", extra={"url": url})
            return OllamaStatusResponse(
                reachable=True,
                status="error",
                base_url=self.base_url,
                latency_ms=latency_ms,
                detail=f"Invalid response payload from Ollama: {exc}",
            )

        return OllamaStatusResponse(
            reachable=True,
            status="connected",
            base_url=self.base_url,
            model_count=len(models),
            models=models,
            latency_ms=latency_ms,
        )
