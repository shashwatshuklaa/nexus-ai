"""Disposable self-contained backend + worker + stub Ollama server for Playwright E2E tests.

Usage (from `backend/`):
  NEXUS_E2E_DATABASE_URL="postgresql+psycopg://..." uv run python -m evals.e2e_server
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import uvicorn
from sqlalchemy import text

from app.core.config import Settings
from app.db.session import create_db_engine
from app.main import create_app
from app.models.entities import EMBEDDING_DIMENSION
from app.worker import run_worker


def _embedding_for_text(value: str) -> list[float]:
    lowered = value.lower()
    vec = [0.0] * EMBEDDING_DIMENSION
    if any(k in lowered for k in ("warranty", "vacation", "leave", "policy", "handbook", "nexus")):
        vec[0] = 1.0
    elif any(k in lowered for k in ("mars", "sourdough", "cricket", "unrelated", "recipe")):
        vec[2] = 1.0
    else:
        vec[1] = 1.0
    return vec


class _StubOllamaHandler(BaseHTTPRequestHandler):
    def log_message(self, _format: str, *_args: Any) -> None:
        return

    def _send_json(self, status_code: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path == "/api/tags":
            self._send_json(
                200,
                {
                    "models": [
                        {"name": "nomic-embed-text:latest", "size": 274_000_000},
                        {"name": "qwen2.5:1.5b", "size": 986_000_000},
                    ]
                },
            )
            return
        self._send_json(404, {"error": "not found"})

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length).decode("utf-8") if length else "{}"
        body = json.loads(raw)

        if self.path == "/api/embed":
            inputs = body.get("input", [])
            if isinstance(inputs, str):
                inputs = [inputs]
            self._send_json(200, {"embeddings": [_embedding_for_text(x) for x in inputs]})
            return

        if self.path == "/api/chat":
            user_text = " ".join(
                m.get("content", "") for m in body.get("messages", []) if m.get("role") == "user"
            ).lower()
            if "warranty" in user_text:
                reply = "The standard warranty period is 24 months [C1]."
            elif "vacation" in user_text or "leave" in user_text:
                reply = "Full-time employees receive 24 days of paid annual leave [C1]."
            else:
                reply = "INSUFFICIENT_EVIDENCE"
            if body.get("stream") is True:
                words = reply.split(" ")
                chunks = [
                    json.dumps(
                        {
                            "message": {
                                "role": "assistant",
                                "content": (w + (" " if idx < len(words) - 1 else "")),
                            },
                            "done": False,
                        }
                    )
                    for idx, w in enumerate(words)
                ]
                chunks.append(
                    json.dumps({"message": {"role": "assistant", "content": ""}, "done": True})
                )
                raw_ndjson = ("\n".join(chunks) + "\n").encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.send_header("Content-Length", str(len(raw_ndjson)))
                self.end_headers()
                self.wfile.write(raw_ndjson)
                return
            self._send_json(200, {"message": {"role": "assistant", "content": reply}})
            return

        self._send_json(404, {"error": "not found"})


def main() -> int:
    db_url = os.environ.get("NEXUS_E2E_DATABASE_URL", "").strip()
    if not db_url.startswith("postgresql"):
        raise RuntimeError("NEXUS_E2E_DATABASE_URL must point to a disposable PostgreSQL DB.")

    port = int(os.environ.get("NEXUS_E2E_PORT", "8000"))
    ollama_server = ThreadingHTTPServer(("127.0.0.1", 0), _StubOllamaHandler)
    ollama_port = ollama_server.server_address[1]
    ollama_thread = threading.Thread(target=ollama_server.serve_forever, daemon=True)
    ollama_thread.start()

    jwt_secret = "e2e-only-ephemeral-signing-secret-never-used-in-prod-0123456789"
    with tempfile.TemporaryDirectory(prefix="nexus_e2e_uploads_") as uploads_dir:
        settings = Settings(
            environment="test",
            debug=False,
            database_url=db_url,
            jwt_secret_key=jwt_secret,
            cors_origins=[
                "http://127.0.0.1:5173",
                "http://localhost:5173",
                "http://127.0.0.1:4173",
                "http://localhost:4173",
            ],
            cookie_secure=False,
            auth_rate_limit_enabled=True,
            auth_rate_limit_max_requests=200,
            auth_login_account_max_requests=200,
            ollama_base_url=f"http://127.0.0.1:{ollama_port}",
            ollama_timeout_seconds=3.0,
            ollama_rag_timeout_seconds=10.0,
            document_storage_dir=str(Path(uploads_dir)),
            worker_poll_interval_seconds=0.25,
            worker_lease_seconds=60,
            worker_max_attempts=2,
            rag_min_similarity=0.55,
            rag_top_k_default=3,
        )

        # Reset disposable database and migrate via Alembic so schema matches production.
        engine = create_db_engine(settings)
        assert engine is not None
        with engine.begin() as conn:
            conn.execute(text("DROP SCHEMA public CASCADE; CREATE SCHEMA public;"))
        engine.dispose()

        env = {
            **os.environ,
            "NEXUS_DATABASE_URL": db_url,
            "NEXUS_JWT_SECRET_KEY": jwt_secret,
        }
        subprocess.run([sys.executable, "-m", "alembic", "upgrade", "head"], check=True, env=env)

        stop_worker = threading.Event()
        worker_thread = threading.Thread(
            target=run_worker,
            kwargs={"settings": settings, "stop_event": stop_worker},
            daemon=True,
        )
        worker_thread.start()

        app = create_app(settings=settings)
        try:
            uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
        finally:
            stop_worker.set()
            worker_thread.join(timeout=5.0)
            ollama_server.shutdown()
            ollama_server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
