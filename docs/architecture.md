# Nexus AI — Milestone 1 Architecture

This document summarizes the Milestone 1 foundation for **Nexus AI**.

## Goals of Milestone 1

- Establish a clean, minimal, CPU-friendly monorepo layout (`backend/`, `frontend/`, `docs/`).
- Isolate backend dependencies inside `backend/.venv` using `uv`.
- Provide a FastAPI service with environment-based configuration, structured logging, request IDs, and standardized JSON error responses.
- Expose:
  - `GET /api/v1/health` — independent backend liveness/metadata endpoint (never fails if Ollama is offline).
  - `GET /api/v1/health/ollama` — non-destructive check against Ollama's `/api/tags` endpoint (does not load or download models).
- Provide a strict TypeScript React + Vite + Tailwind CSS dashboard displaying live connectivity status.

## Out of Scope for Milestone 1

The following are intentionally deferred to later milestones:

- Authentication, authorization, and RBAC
- Multi-tenancy and relational database / migrations
- Document upload, parsing, and chunking pipelines
- Embeddings, vector storage (e.g., ChromaDB), and RAG orchestration
- Chat UI and streaming LLM generation
- Container orchestration, Redis, and PostgreSQL

## Component Flow

```text
Browser (React + Vite :5173)
        │
        │  GET /api/v1/health
        │  GET /api/v1/health/ollama
        ▼
Vite Dev Proxy (/api → http://127.0.0.1:8000)
        │
        ▼
FastAPI Backend (:8000)
  ├── Middleware: Request ID + Access Logging + CORS
  ├── Error Handlers: AppError / HTTP / Validation / 500 JSON
  └── OllamaClient (HTTPX) ── GET /api/tags ──▶ Local Ollama (:11434)
```

## Design Notes

- **Non-blocking startup:** FastAPI starts cleanly even if Ollama is stopped or unreachable.
- **Zero-secret repository:** All settings are loaded via `NEXUS_`-prefixed environment variables or an untracked `.env` file.
- **Lightweight footprint:** No PyTorch, Sentence Transformers, LangChain, or heavy ML libraries are installed in this milestone.
- **Python version note:** Python 3.12 was not pre-installed on this host. Milestone 1 uses system Python 3.13.5 because all current dependencies (FastAPI, Pydantic v2, HTTPX, Uvicorn, pytest, Ruff) support Python 3.13 natively. Future ML milestones can pin Python 3.12 via `uv` if any vector/embedding library lags on 3.13.
