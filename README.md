# Nexus AI — Enterprise AI Knowledge Assistant

**Nexus AI** is a local-first, enterprise-grade AI knowledge assistant built around Retrieval-Augmented Generation (RAG).

This repository currently implements **Milestone 1**: a clean, minimal, CPU-friendly full-stack foundation connecting a React + TypeScript frontend, a FastAPI backend, and a non-destructive connectivity check to a local Ollama runtime.

> **Out of scope in Milestone 1:** authentication, RBAC, multi-tenancy, databases/migrations, document ingestion, embeddings, vector storage, chat UI, and RAG orchestration.

---

## Architecture Overview

```text
nexus/
├── backend/
│   ├── app/
│   │   ├── api/
│   │   │   └── v1/
│   │   │       ├── health.py      # GET /api/v1/health & /api/v1/health/ollama
│   │   │       └── router.py      # v1 router registration
│   │   ├── core/
│   │   │   ├── config.py          # pydantic-settings configuration
│   │   │   ├── errors.py          # Structured JSON error handling
│   │   │   └── logging.py         # Text / JSON structured logging
│   │   ├── schemas/
│   │   │   ├── common.py          # Shared error envelope schemas
│   │   │   └── health.py          # Health & Ollama status schemas
│   │   ├── services/
│   │   │   └── ollama.py          # Read-only HTTPX client (/api/tags only)
│   │   └── main.py                # FastAPI app factory, lifespan, middleware
│   ├── tests/                     # pytest suite (app, health, mocked Ollama)
│   └── pyproject.toml             # uv-managed dependencies, Ruff & pytest config
├── frontend/
│   ├── public/
│   │   └── nexus-mark.svg
│   ├── src/
│   │   ├── api/
│   │   │   ├── client.ts          # Typed backend API client
│   │   │   └── client.test.ts     # Zero-dependency Node test suite
│   │   ├── components/
│   │   │   ├── ServiceCard.tsx
│   │   │   └── StatusBadge.tsx
│   │   ├── types/
│   │   │   └── api.ts
│   │   ├── App.tsx                # Nexus AI readiness dashboard
│   │   ├── index.css              # Tailwind CSS v4 entry
│   │   └── main.tsx
│   ├── index.html
│   ├── package.json
│   ├── tsconfig*.json
│   └── vite.config.ts             # React + Tailwind + /api dev proxy
├── docs/
│   └── architecture.md
├── .env.example
└── .gitignore
```

See [docs/architecture.md](docs/architecture.md) for component flow and design notes.

---

## Prerequisites

- **Python** `>=3.11,<3.14` (this machine uses system Python `3.13.5`)
- **[uv](https://docs.astral.sh/uv/)** `>=0.5`
- **Node.js** `>=22` and **npm** `>=10`
- *(Optional)* **Ollama** running locally on `http://127.0.0.1:11434` (the backend starts and passes health checks even when Ollama is offline)

No Docker, PostgreSQL, Redis, GPU, PyTorch, or paid API keys are required for Milestone 1.

---

## Environment Configuration

Copy the example configuration file if you want local overrides:

```bash
cp .env.example .env
```

| Variable | Default | Purpose |
|---|---|---|
| `NEXUS_APP_NAME` | `Nexus AI` | Display name returned by the API |
| `NEXUS_APP_VERSION` | `0.1.0` | Application version |
| `NEXUS_ENVIRONMENT` | `development` | `development`, `staging`, `production`, or `test` |
| `NEXUS_DEBUG` | `false` | FastAPI debug mode |
| `NEXUS_LOG_LEVEL` | `INFO` | Logging verbosity (`DEBUG`–`CRITICAL`) |
| `NEXUS_LOG_FORMAT` | `text` | `text` or `json` structured logs |
| `NEXUS_API_V1_PREFIX` | `/api/v1` | URL prefix for API v1 routes |
| `NEXUS_CORS_ORIGINS` | `["http://localhost:5173","http://127.0.0.1:5173"]` | Allowed browser origins (JSON array) |
| `NEXUS_OLLAMA_BASE_URL` | `http://127.0.0.1:11434` | Local Ollama server base URL |
| `NEXUS_OLLAMA_TIMEOUT_SECONDS` | `3.0` | Request timeout for `/api/tags` probe |
| `VITE_API_BASE_URL` | `""` | Frontend API origin (leave empty in dev to use Vite's `/api` proxy) |

Never commit `.env` files or secrets to source control.

---

## Backend Setup

> If another Python virtual environment (such as `/home/krishna/ml/.venv`) is active in your shell, prefix `uv` commands with `env -u VIRTUAL_ENV` or run `deactivate` first so dependencies stay isolated inside `backend/.venv`.

```bash
cd backend
env -u VIRTUAL_ENV uv sync
```

### Run Backend (Development)

```bash
cd backend
.venv/bin/uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Endpoints:
- `GET http://127.0.0.1:8000/api/v1/health` — independent backend health & metadata
- `GET http://127.0.0.1:8000/api/v1/health/ollama` — read-only Ollama `/api/tags` check (never loads models)
- `GET http://127.0.0.1:8000/docs` — interactive OpenAPI documentation

---

## Frontend Setup

```bash
cd frontend
npm install
```

### Run Frontend (Development)

```bash
cd frontend
npm run dev
```

Open `http://127.0.0.1:5173` in your browser. Vite proxies `/api` requests to `http://127.0.0.1:8000`.

### Build Frontend (Production)

```bash
cd frontend
npm run build
npm run preview
```

---

## Testing & Verification Commands

### Backend

```bash
cd backend
.venv/bin/pytest
.venv/bin/ruff check .
.venv/bin/ruff format --check .
```

### Frontend

```bash
cd frontend
npm run typecheck
npm test
npm run build
```
