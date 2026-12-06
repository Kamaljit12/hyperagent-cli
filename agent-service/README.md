# Hyper-coder (`agent-service`)

A standalone **multi-agent automated bug-resolution microservice** built with **FastAPI**, **LangGraph**, **Redis + RQ**, **LiteLLM**, **Tree-sitter**, and **ripgrep**.

Hyper-coder integrates with an external issue tracker or developer portal over HTTP + HMAC-signed webhooks. Given a bug report and repository URL, it orchestrates two autonomous agents—**Architect** and **Coder**—to diagnose the root cause, generate an actionable `TechnicalSpec`, implement a fix on an isolated Git branch, verify it against allowlisted test/lint commands, and report results back asynchronously.

---

## Architecture Overview

```text
Bug Tracker / Client App                 Hyper-coder (agent-service)
────────────────────────                 ───────────────────────────
POST /agent/analyze              ─────▶  FastAPI (202 Accepted) ──▶ Redis Queue (RQ)
                                                                        │
POST {callback_url}              ◀─────  Architect Agent (LangGraph) ───┘
  Event: SPEC_GENERATED                   1. prepare_repo (bare cache + worktree)
  X-Agent-Signature: sha256=...           2. investigate_code (ripgrep + Tree-sitter AST)
                                          3. synthesize_spec (TechnicalSpec JSON)
                                          4. dispatch_spec (signed webhook)

[Human / App approves TechnicalSpec]

POST /agent/execute              ─────▶  FastAPI (202 Accepted) ──▶ Redis Queue (RQ)
                                                                        │
POST {callback_url}              ◀─────  Coder Agent (LangGraph) ───────┘
  Event: PR_READY / RUN_FAILED            1. checkout_branch (fix/{task_id}-{slug})
  X-Agent-Signature: sha256=...           2. apply_changes (AST-validated edits)
                                          3. run_verification (allowlisted commands)
                                          4. self_correct (retry loop on failure)
                                          5. commit_and_push (commit, push, webhook)
```

---

## Key Features

- **Decoupled Two-Stage Pipeline:** Analysis (`Architect`) and code execution (`Coder`) run behind separate endpoints so specifications can be reviewed before any code is modified or pushed.
- **Durable Async Execution & Checkpointing:** Jobs run in **Redis + RQ** (`agent-jobs` queue) with **LangGraph `SqliteSaver`** checkpointing (`/workspaces/checkpoints/agent_checkpoints.db`), allowing failed or stopped runs to resume from the last completed node.
- **Provider-Agnostic LLM Router:** Powered by **LiteLLM**, supporting per-role model bindings (`ARCHITECT`, `CODER`, `SELF_CORRECT`, `EMBEDDER`), automatic fallback chains, and structured Pydantic output parsing with automatic reformat retries.
- **Runtime LLM Profiles:** Models, API keys, custom `api_base` URLs (e.g., Ollama/vLLM), and per-profile run budgets are managed at runtime via `/config/llm` and stored in Redis—no service restarts required.
- **Hard Run Budgets:** Enforces limits on `max_tokens`, `max_usd`, `max_wallclock_seconds`, and `max_retries`. Exceeding any limit halts the run and emits a `BUDGET_EXCEEDED` webhook.
- **Syntax-Safe & Sandboxed Tooling:**
  - `ripgrep` fast code search (`tools/search.py`)
  - Tree-sitter AST symbol extraction & post-edit syntax validation for Python, TypeScript, TSX, and JavaScript (`tools/ast_reader.py`, `tools/editor.py`)
  - Path-traversal protection on file modifications (`agents/coder/nodes.py`)
  - Allowlisted verification runner (`project.verifier.json` or built-in defaults) with secret-stripped subprocess environments (`tools/verifier.py`)
  - Protected-branch guard (`main`, `master`, `production`, `release/*`) on Git operations (`tools/git_ops.py`)
- **HMAC-Signed Webhooks:** Every lifecycle event (`SPEC_GENERATED`, `PR_READY`, `BUDGET_EXCEEDED`, `RUN_FAILED`) is signed with `X-Agent-Signature: sha256=<hex>`.

---

## Project Structure

```text
Hyper-coder/
├── README.md
├── AGENT_INTEGRATION.md                 # Integration guide for Hono/TypeScript callers
├── CHECKPOINT_PLAN.md                   # Design notes for LangGraph SQLite checkpointing
├── multi_agent_coding_system_spec.md    # Full v2.0 technical specification
└── agent-service/
    ├── Dockerfile
    ├── docker-compose.yml               # redis, api (port 8000), and rq worker
    ├── pyproject.toml
    ├── .env.example
    ├── tests/
    │   └── test_fixes.py
    └── agent_service/
        ├── main.py                      # FastAPI app & job/checkpoint endpoints
        ├── worker.py                    # RQ worker entrypoint
        ├── config.py                    # Pydantic settings (.env)
        ├── checkpointer.py              # LangGraph SqliteSaver singleton & cleanup
        ├── workspace.py                 # Bare-repo cache + git worktree manager
        ├── webhook.py                   # HMAC-SHA256 signed webhook client
        ├── routes/
        │   └── config.py                # /config/llm admin endpoints
        ├── schemas/
        │   ├── requests.py              # AnalyzeRequest, ExecuteRequest
        │   ├── state.py                 # TechnicalSpec, FileModificationPlan, state helpers
        │   └── webhooks.py              # WebhookPayload, BudgetReport, LLMCallSummary
        ├── llm/
        │   ├── router.py                # LiteLLM unified router + fallbacks + metering
        │   ├── structured.py            # Provider-aware JSON schema & reformat adapter
        │   ├── profile_store.py         # Redis-backed LLM profile CRUD & health check
        │   └── budget.py                # RunBudget & BudgetExceededError
        ├── tools/
        │   ├── search.py                # ripgrep search wrapper
        │   ├── ast_reader.py            # Tree-sitter symbol reader (py/ts/tsx/js)
        │   ├── editor.py                # Syntax-validated file edit/create/delete + snapshots
        │   ├── git_ops.py               # Branching, diffing, committing, pushing
        │   └── verifier.py              # Allowlisted test/lint subprocess runner
        └── agents/
            ├── architect/
            │   ├── graph.py             # Architect LangGraph definition
            │   └── nodes.py             # prepare_repo, investigate_code, synthesize_spec, dispatch_spec
            └── coder/
                ├── graph.py             # Coder LangGraph definition
                └── nodes.py             # checkout_branch, apply_changes, run_verification, self_correct, commit_and_push
```

---

## Getting Started

### 1. Configure Environment

Copy `agent-service/.env.example` to `agent-service/.env` and set your secrets:

```bash
cd agent-service
cp .env.example .env
```

Generate strong secrets for `ADMIN_API_KEY` and `WEBHOOK_HMAC_SECRET`:

```bash
python -c "import secrets; print(secrets.token_hex(32))"
```

#### Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `ADMIN_API_KEY` | `""` | Required in `X-Admin-Key` header for `/config/llm` endpoints. |
| `WEBHOOK_HMAC_SECRET` | `"change-me"` | Shared secret used to sign `X-Agent-Signature` webhook headers. |
| `GITHUB_TOKEN` | `""` | Fine-grained PAT (`contents: read/write`, `pull-requests: write`) for HTTPS pushes. |
| `REDIS_URL` | `redis://localhost:6379/0` | Redis connection URL (set to `redis://redis:6379/0` in Docker Compose). |
| `WORKSPACE_BASE_DIR` | `/workspaces` | Base directory for per-task git worktrees and SQLite checkpoints. |
| `REPO_CACHE_DIR` | `/repo-cache` | Base directory for shared bare-repo caches. |
| `RUN_MAX_TOKENS` | `1500000` | Fallback max tokens per run (overridden by profile budget). |
| `RUN_MAX_USD` | `5.0` | Fallback max USD cost per run (overridden by profile budget). |
| `RUN_MAX_WALLCLOCK_SECONDS` | `1800` | Fallback wall-clock timeout in seconds (overridden by profile budget). |
| `RUN_MAX_RETRIES` | `3` | Fallback max `self_correct` retries (overridden by profile budget). |
| `LANGFUSE_PUBLIC_KEY` | `None` | Optional Langfuse public key for observability. |
| `LANGFUSE_SECRET_KEY` | `None` | Optional Langfuse secret key. |
| `LANGFUSE_HOST` | `https://cloud.langfuse.com` | Langfuse host URL. |

### 2. Run with Docker Compose (Recommended)

```bash
cd agent-service
docker compose up --build
```

This starts:
- `redis` on port `6379`
- `api` (FastAPI/Uvicorn) on port `8000`
- `worker` (`python -m agent_service.worker`)

Verify the service is healthy:

```bash
curl http://localhost:8000/health
# {"status":"ok","version":"1.0.0"}
```

### 3. Run Locally (Development)

Requires Python 3.11+, `git`, `ripgrep` (`rg`), and a running Redis instance:

```bash
cd agent-service
pip install -e ".[dev]"

# Terminal 1: API server
uvicorn agent_service.main:app --reload --port 8000

# Terminal 2: RQ worker
python -m agent_service.worker
```

---

## Configure an LLM Profile

LLM provider credentials are configured at runtime via `/config/llm` (requires `X-Admin-Key`):

```bash
curl -X POST http://localhost:8000/config/llm \
  -H "Content-Type: application/json" \
  -H "X-Admin-Key: <your-ADMIN_API_KEY>" \
  -d '{
    "profile": "default",
    "roles": {
      "ARCHITECT": {
        "provider": "gemini",
        "model": "gemini-2.5-pro",
        "api_key": "<your-key>"
      },
      "CODER": {
        "provider": "anthropic",
        "model": "claude-sonnet-4-5",
        "api_key": "<your-key>",
        "fallbacks": [
          { "provider": "openai", "model": "gpt-4.1", "api_key": "<your-key>" }
        ]
      },
      "SELF_CORRECT": {
        "provider": "groq",
        "model": "llama-3.3-70b-versatile",
        "api_key": "<your-key>"
      }
    },
    "budget": {
      "max_tokens": 1500000,
      "max_usd": 5.0,
      "max_wallclock_seconds": 1800,
      "max_retries": 3
    }
  }'
```

---

## API Reference

### Health & Configuration
- `GET /health` — Service liveness check.
- `POST /config/llm` — Create or update an LLM profile (`X-Admin-Key` required).
- `GET /config/llm` — List all profiles with masked API keys (`X-Admin-Key` required).
- `GET /config/llm/{profile_name}` — Get a single profile with masked keys (`X-Admin-Key` required).
- `DELETE /config/llm/{profile_name}` — Delete a profile (`X-Admin-Key` required; `default` cannot be deleted).
- `POST /config/llm/test` — Test a provider/model/key combination before saving (`X-Admin-Key` required).

### Agent Execution
- `POST /agent/analyze` (`202 Accepted`) — Enqueues the **Architect** job (`analyze-{task_id}`).
- `POST /agent/execute` (`202 Accepted`) — Enqueues the **Coder** job (`execute-{task_id}`) with an approved `TechnicalSpec`.
- `DELETE /agent/jobs/{job_id}` — Cancels a queued or running RQ job.
- `DELETE /agent/checkpoints/{thread_id}` — Deletes SQLite checkpoint state (`analyze-{task_id}` or `execute-{task_id}`) to force a fresh run.

See [AGENT_INTEGRATION.md](file:///c:/Users/hts/Desktop/practice/Hyper-coder/AGENT_INTEGRATION.md) for complete request/webhook schemas and TypeScript/Hono integration examples.

---

## Verification Allowlist (`project.verifier.json`)

The Coder agent never executes arbitrary shell strings from an LLM. Target repositories can define allowed verification commands in `project.verifier.json` at the repo root:

```json
{
  "commands": [
    "pytest",
    "ruff check ."
  ]
}
```

If `project.verifier.json` is absent, `tools/verifier.py` falls back to a built-in allowlist (`npm test`, `npm run test`, `npm run lint`, `npm run build`, `npx tsc --noEmit`, `pytest`, `pytest -x`, `python -m pytest`, `ruff check .`, `mypy .`). Non-allowlisted commands are skipped.

---

## Running Tests

```bash
cd agent-service
PYTHONPATH=. pytest tests/ -v
```

---

## Hyper Agent CLI (`hyperagent`) — Global Install & Update Guide

`agent-service` includes a Claude Code-style interactive terminal coding agent (`hyperagent`) with live Markdown rendering, tool call tracing, outside-workspace permission gates, and free DuckDuckGo `web_search` / `web_fetch`.

### 1. Global Installation
From `Hyper-coder/`:

```bash
uv tool install --editable ./agent-service
uv tool update-shell
```

Close and reopen your terminal (in Git Bash / MINGW64, if `hyperagent` is not found, run `echo 'export PATH="$HOME/.local/bin:$PATH"' >> ~/.bashrc && source ~/.bashrc`).

### 2. Using `hyperagent` in Any Project
```bash
cd /path/to/any-project
hyperagent
```

Useful slash commands inside `hyperagent`:
- `/model` — configure provider (`ollama_chat`, `ollama_cloud`, `gemini`, `openai`, `anthropic`, `groq`, `mistral`)
- `/mode [ask|edit|agent]` — show or switch agent mode
- `/policy [safe|auto_edit|full_auto]` — show or switch approval policy
- `/session` or `/status` — view session, model, and context usage
- `/rename <name>` — rename the current session
- `/files`, `/diff`, `/undo`, `/compact`, `/usage`, `/context`, `/copy`, `/doctor`, `/clear`, `/help`

### 3. Updating After Changes
- **Python edits in `agent_service/`** (when installed with `--editable`): just restart `hyperagent`.
- **Dependency edits in `pyproject.toml`** (or non-editable installs):
  ```bash
  uv tool install --editable --reinstall ./agent-service
  ```
- **Docker sandbox image (`sandbox.Dockerfile`)**:
  ```bash
  docker build -f agent-service/sandbox.Dockerfile -t hyperagent-sandbox:latest agent-service
  ```

---

## Web IDE API (`/ide/*`) & Sandbox

In addition to `/agent/*`, `agent-service` exposes interactive Web IDE endpoints under `/ide`:
- `GET /ide/browse` — browse local directories (when `ALLOW_LOCAL_BROWSE=true`)
- `POST /ide/sessions`, `GET /ide/sessions`, `DELETE /ide/sessions/{session_id}` — manage IDE sessions
- `GET/PUT/DELETE /ide/sessions/{session_id}/file`, `POST /ide/sessions/{session_id}/mkdir`, `POST /ide/sessions/{session_id}/rename` — workspace file operations
- `WS /ide/sessions/{session_id}/ws` — streaming agent chat & approval gates
- `WS /ide/sessions/{session_id}/terminal/ws` — interactive Linux PTY terminal inside Docker (`SANDBOX_MODE=docker`)
