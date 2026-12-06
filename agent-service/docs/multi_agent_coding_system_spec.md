# Multi-Agent Automated Bug Resolution System: Technical Specification & Implementation Plan

> **Version 2.0** — Adds provider-agnostic LLM layer (Groq, Ollama, OpenAI, Gemini, Anthropic, Mistral, etc.), durable job queue, hard run budgets, observability, and monorepo-safe workspace handling.

## 1. Executive Summary & System Overview

This document defines the technical architecture, workflow design, and phased implementation roadmap for an autonomous multi-agent bug resolution platform. The system integrates an existing **Hono + TypeScript + Zod** bug-tracking application (featuring **Admin**, **Developer**, and **Tester** portals) with a dedicated **Python-based Multi-Agent Microservice** powered by **LangGraph**, **LlamaIndex**, **Tree-sitter**, **ripgrep**, and a **pluggable multi-provider LLM layer** (LiteLLM-backed).

When a Tester raises an issue against an assigned project feature, the system orchestrates two specialized autonomous agents — **Architect** and **Coder** — to diagnose the root cause across the connected GitHub repository, generate an actionable technical specification, implement code modifications on an isolated Git branch, verify changes, and report status back to the core application via asynchronous webhooks.

Each agent role (Architect, Coder, Self-Correct, Embedder) can be bound to a different model/provider through configuration — e.g. **Gemini 2.5 Pro** for large-context planning, **Claude Sonnet 5.5** for code generation, **Groq Llama-3.3-70B** for fast retries, **Ollama** for local/offline development — without any code change.

---

## 2. High-Level System Architecture

### 2.1 Microservice Topology & Separation of Concerns

```
+-----------------------------------------------------------------------+
|                Core Application (Hono + TypeScript + Zod)             |
|  [Admin Portal]          [Tester Portal]          [Developer Portal]  |
+---------+-----------------------+-------------------------+-----------+
          |                       |                         |
          |  1. Tester raises     |                         |  7. Dev reviews
          |     bug report        |                         |     & merges PR
          v                       |                         |
+---------------------------------+-------------------------+-----------+
|                  Hono API Gateway & Webhook Receiver                  |
|  - POST /api/issues/:id/analyze  (Zod validated -> 202 Accepted)      |
|  - POST /api/issues/:id/execute  (Zod validated -> 202 Accepted)      |
|  - POST /api/webhooks/agent      (HMAC verified state updates)        |
+---------+-----------------------------------+-------------------------+
          |                                   ^
          | 2. Async HTTP Trigger             | 6. Webhook Callbacks
          v                                   |    (Spec, Diff, Branch)
+-----------------------------------------------------------------------+
|       Python Multi-Agent Microservice (FastAPI + LangGraph + RQ)      |
|                                                                       |
|  +-----------------------------------------------------------------+  |
|  |   LLM PROVIDER LAYER (LiteLLM)                                  |  |
|  |   Gemini | Anthropic | OpenAI | Groq | Ollama | Mistral | ...   |  |
|  |   role -> model routing, fallback chains, cost + token metering |  |
|  +-----------------------------------------------------------------+  |
|                                                                       |
|  +-------------------------------+   +-----------------------------+  |
|  |       AGENT 1: ARCHITECT      |   |       AGENT 2: CODER        |  |
|  |      (Contextual Planner)     |   |   (Autonomous Implementer)  |  |
|  |                               |   |                             |  |
|  | - Clones/pulls target repo    |   | - Checks out feature branch |  |
|  | - ripgrep fast text search    |-->| - Reads JSON Technical Spec |  |
|  | - LlamaIndex + AST parsing    |   | - Tree-sitter AST editing   |  |
|  | - Outputs JSON Technical Spec |   | - Runs linter/test suite    |  |
|  +-------------------------------+   | - GitPython commit & push   |  |
|                                      +-----------------------------+  |
|                                                                       |
|  Redis Queue (RQ)  +  Workspace Janitor  +  Observability (Langfuse)  |
+-----------------------------------------------------------------------+
```

### 2.2 Core Design Principles

1. **Decoupled Endpoints & Fault Isolation:** Analysis (`Architect`) and code execution (`Coder`) run behind separate endpoints (`/agent/analyze` and `/agent/execute`). Failures during code generation do not corrupt issue diagnostics, and specifications can be reviewed or approved before write operations occur.
2. **Asynchronous & Durable Execution:** Jobs are enqueued in **Redis + RQ** (survives crashes/restarts) keyed by `issue_id` for idempotency. Hono returns `202 Accepted` immediately; progress flows via signed webhook callbacks.
3. **Provider-Agnostic LLM Access:** All model calls go through a single `llm_router` module backed by **LiteLLM**. Each agent role maps to a configured `provider/model` pair and a fallback chain — swapping Gemini for Claude or a local Ollama model is an env-var change, not a code change.
4. **Hybrid Codebase Navigation (No Blind Vector-Only RAG):** `Architect` combines live `ripgrep` regex/symbol search with `LlamaIndex` AST structural mapping to inspect exact repository state rather than relying on stale embeddings.
5. **AST-Aware Code Mutation & Branch Isolation:** `Coder` uses `Tree-sitter` syntax-aware editing alongside structured file operations, executing changes exclusively on newly created issue branches (`fix/issue-<id>-<slug>`) — never directly on `main` or `staging`.
6. **Hard Budgets per Run:** Every agent run enforces explicit ceilings on tokens, wall-clock time, retries, and estimated USD cost. Exceeding any budget halts the run and reports `BUDGET_EXCEEDED` instead of thrashing.
7. **Mandatory Human-in-the-Loop for v1:** Every generated spec requires explicit Developer/Admin approval before `Coder` executes. Auto-approval is a v2 feature contingent on calibrated risk scoring from real run data.

---

## 3. Technology Stack

| Layer | Technology / Library | Purpose |
| :--- | :--- | :--- |
| **Core Web & API Backend** | Hono, TypeScript, Zod | Existing bug-tracker API, role portals, strict request/webhook schema validation. |
| **Agent Microservice API** | Python 3.11+, FastAPI, Uvicorn, Pydantic v2 | High-concurrency REST endpoints (`/agent/analyze`, `/agent/execute`). |
| **Job Queue & State** | Redis 7+, RQ (`rq`), RQ-Scheduler | Durable background jobs, idempotency by `issue_id`, retries, and dead-letter queue. |
| **Agent Orchestration** | LangGraph (`langgraph`) | Stateful cyclic graph execution, node routing, retries, and checkpoint persistence. |
| **LLM Provider Layer** | **LiteLLM** (`litellm`), Pydantic | Unified interface to Gemini, Anthropic, OpenAI, Groq, Ollama, Mistral, Cohere, Bedrock, Vertex. Role→model routing, fallback chains, cost + token metering. |
| **Supported Providers (v1)** | Google Gemini, Anthropic Claude, OpenAI, Groq, Ollama (local), Mistral | `gemini-2.5-pro`, `claude-sonnet-5-5`, `gpt-4.1`, `groq/llama-3.3-70b-versatile`, `ollama/qwen2.5-coder:32b`, `mistral-large-latest`. |
| **Code Search & Indexing** | `ripgrep` (`rg`), LlamaIndex + `tree-sitter` | Sub-second text/regex search combined with AST symbol/dependency mapping. |
| **Code Mutation & Git** | `tree-sitter`, `GitPython` | Syntax-validated code modifications, branch creation, diff generation, commits, and remote pushes. |
| **Security & Sandboxing** | Docker / Subprocess isolation, HMAC-SHA256 | Sandboxed test/linter execution, scoped GitHub PAT/Deploy Keys, signed webhook payloads. |
| **Observability** | Langfuse (self-hosted) **or** LangSmith, structured JSON logs, Prometheus metrics | Per-run traces, token/cost/latency per model, success rate dashboards. |

---

## 4. LLM Provider Layer (New in v2)

### 4.1 Design Goals

- One call site for every model request in the codebase (`llm_router.complete(role=..., messages=..., schema=...)`).
- Role-based binding: `ARCHITECT`, `CODER`, `SELF_CORRECT`, `EMBEDDER` each resolve to a configured model.
- Transparent fallback: if the primary provider rate-limits or errors, the router walks a declared fallback chain before giving up.
- Consistent structured output (JSON / Pydantic) across providers that natively support JSON mode (OpenAI, Anthropic, Gemini) and those that don't (Ollama, some Groq models) via a `StructuredOutputAdapter`.
- Per-call cost and token metering surfaced into the run's budget tracker and observability traces.

### 4.2 Configuration (env-driven)

```env
# Per-role model binding — change the model, not the code.
LLM_ARCHITECT_MODEL=gemini/gemini-2.5-pro
LLM_ARCHITECT_FALLBACKS=anthropic/claude-sonnet-5-5,openai/gpt-4.1

LLM_CODER_MODEL=anthropic/claude-sonnet-5-5
LLM_CODER_FALLBACKS=openai/gpt-4.1,gemini/gemini-2.5-pro

LLM_SELF_CORRECT_MODEL=groq/llama-3.3-70b-versatile
LLM_SELF_CORRECT_FALLBACKS=anthropic/claude-haiku-5-5

LLM_EMBEDDER_MODEL=ollama/nomic-embed-text
LLM_EMBEDDER_FALLBACKS=openai/text-embedding-3-large

# Provider credentials (only the ones you use need to be set).
GEMINI_API_KEY=...
ANTHROPIC_API_KEY=...
OPENAI_API_KEY=...
GROQ_API_KEY=...
MISTRAL_API_KEY=...
OLLAMA_BASE_URL=http://localhost:11434

# Per-run budget ceilings (hard stops).
RUN_MAX_TOKENS=1500000
RUN_MAX_USD=5.00
RUN_MAX_WALLCLOCK_SECONDS=1800
RUN_MAX_RETRIES=3
```

### 4.3 Router Interface

```python
# llm/router.py
from typing import Literal, Optional, Type
from pydantic import BaseModel

Role = Literal["ARCHITECT", "CODER", "SELF_CORRECT", "EMBEDDER"]

class LLMResponse(BaseModel):
    content: str
    parsed: Optional[BaseModel]       # when response_schema is provided
    model_used: str                   # resolved after fallback
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    latency_ms: int

class LLMRouter:
    async def complete(
        self,
        role: Role,
        messages: list[dict],
        response_schema: Optional[Type[BaseModel]] = None,
        tools: Optional[list[dict]] = None,
        temperature: float = 0.2,
        run_budget: "RunBudget" = ...,
    ) -> LLMResponse: ...
```

### 4.4 Fallback & Retry Policy

- Primary model is attempted once per call.
- On `RateLimitError`, `ServiceUnavailable`, `TimeoutError`, or malformed-JSON validation failure (after 1 reformat attempt), the router advances to the next fallback.
- A call that exhausts all fallbacks raises `AllProvidersFailed` — the node handles this as a terminal failure and emits `VERIFICATION_FAILED` to Hono.
- Fallback chain is per-role, so a cheap/fast model can fall back to a more capable one and vice versa.

### 4.5 Structured Output Handling

| Provider | Native JSON mode | Strategy |
| :--- | :--- | :--- |
| OpenAI | yes (`response_format={"type":"json_schema"}`) | Direct schema binding. |
| Anthropic | yes (tool-use with forced tool choice) | Forced tool call + Pydantic parse. |
| Gemini | yes (`response_mime_type="application/json"` + schema) | Direct schema binding. |
| Groq | partial (JSON mode, no schema) | JSON mode + Pydantic validation + 1 reformat retry. |
| Ollama | varies by model | Prompt-based JSON + Pydantic validation + 1 reformat retry. |
| Mistral | yes | Direct schema binding. |

`StructuredOutputAdapter` picks the right path per provider and always returns a validated Pydantic object or raises `StructuredOutputError`.

### 4.6 Using Your Own LLM (Local or Self-Hosted)

Because every agent call routes through `LLMRouter`, switching from a hosted provider (Gemini, Claude, OpenAI) to a model you run yourself is a **one env-var change per role** — no code touches the agents, tools, or graphs. Three recipes:

#### Recipe A — Local Ollama (same machine as the agent service)

Ollama exposes an OpenAI-compatible API on `http://localhost:11434`. LiteLLM supports it natively.

```env
LLM_CODER_MODEL=ollama/qwen2.5-coder:32b
LLM_CODER_FALLBACKS=anthropic/claude-sonnet-5-5
OLLAMA_BASE_URL=http://localhost:11434
```

Pull the model once (`ollama pull qwen2.5-coder:32b`) and the router handles the rest. Great for offline dev, free retries, and privacy-sensitive repos.

#### Recipe B — Ollama on a Remote Server (your infra)

Same as Recipe A, just point `OLLAMA_BASE_URL` at your server:

```env
LLM_CODER_MODEL=ollama/qwen2.5-coder:32b
OLLAMA_BASE_URL=https://ollama.internal.yourcompany.com
```

**Important:** Ollama has no built-in authentication. Put it behind nginx + a bearer token, mTLS, or a VPN before exposing it beyond localhost.

#### Recipe C — Custom LLM Server (vLLM, TGI, llama.cpp-server, LocalAI, LM Studio, etc.)

If your server exposes the **OpenAI-compatible `/v1/chat/completions`** endpoint (vLLM, Text Generation Inference, llama.cpp-server, LocalAI, and LM Studio all do), use LiteLLM's `openai/`-style provider with a custom base URL:

```env
LLM_CODER_MODEL=openai/your-model-name
OPENAI_API_BASE=https://llm.internal.yourcompany.com/v1
OPENAI_API_KEY=whatever-token-your-server-expects
```

If the server is **not** OpenAI-compatible, implement a ~30-line adapter in `llm/providers/custom.py` and register it via LiteLLM's `custom_llm_provider` hook. The router API stays identical; only the adapter module is new.

#### Mixing Hosted and Self-Hosted Models

Because binding is per-role, you can split work across providers for cost, speed, or privacy:

```env
# Big-context planning on a hosted model
LLM_ARCHITECT_MODEL=gemini/gemini-2.5-pro

# Code generation on your own server — source code never leaves your network
LLM_CODER_MODEL=openai/qwen2.5-coder-32b-instruct
OPENAI_API_BASE=https://llm.internal.yourcompany.com/v1

# Fast, free retries on local Ollama
LLM_SELF_CORRECT_MODEL=ollama/qwen2.5-coder:7b
OLLAMA_BASE_URL=http://localhost:11434
```

#### Operational Notes for Self-Hosted Models

- **Context window:** Set the model's real context limit in LiteLLM config so the router can truncate/split safely. Mismatches cause silent truncation.
- **Structured output:** Self-hosted models vary in JSON-mode support. `StructuredOutputAdapter` already falls back to prompt-based JSON + Pydantic validation, but expect more reformat retries vs. hosted frontier models.
- **Cost metering:** Hosted providers report USD per call; self-hosted shows `cost_usd=0.0`. Budget guards still track tokens and wall-clock, so `RUN_MAX_TOKENS` and `RUN_MAX_WALLCLOCK_SECONDS` remain your protection.
- **Quality floor:** For the Coder role, use at least a 32B-class coding model (Qwen2.5-Coder, DeepSeek-Coder, Codestral). Smaller models tend to produce specs that pass JSON validation but miss real bugs.

---

## 5. End-to-End Workflow & State Management

### 5.1 Step-by-Step Operational Lifecycle

1. **Project & Feature Setup (Admin):** Admin creates a project, links the GitHub repository URL and target base branch (e.g., `staging` or `develop`), defines testable features, and selects the **LLM profile** (which role→model binding to use for this project).
2. **Issue Reporting (Tester):** Tester validates an assigned feature, encounters a defect, and submits a bug report containing reproduction steps, expected vs. actual behavior, and logs/screenshots.
3. **Analysis Dispatch (Hono → Architect):** Hono validates the issue payload with Zod and sends an async POST to `/agent/analyze`. The agent service enqueues an RQ job keyed by `issue_id` (duplicates are deduped) and returns `202 Accepted` to the UI.
4. **Root Cause Diagnosis (Architect Agent):**
   - Fetches or shallow-clones (`--depth=1` + `--filter=blob:none`) the base branch into an isolated workspace (`/workspaces/<issue_id>`).
   - For repos > 500 MB or already cloned once, uses a **shared bare-repo cache** with `git worktree add` to avoid re-downloading.
   - Uses `ripgrep` to locate keywords, error strings, route handlers, and component names.
   - Uses `LlamaIndex` with AST parsing to trace function call hierarchies and module dependencies.
   - Synthesizes a validated **JSON Technical Specification** detailing root cause, affected files, line ranges, step-by-step fix instructions, and verification commands.
   - Posts the specification back to Hono via `/api/webhooks/agent`.
5. **Human-in-the-Loop Gate (Mandatory in v1):** Developer or Admin reviews the generated specification in the portal, optionally edits it, and explicitly approves before code execution.
6. **Implementation & Verification (Hono → Coder):**
   - Hono dispatches the approved JSON specification to `/agent/execute`.
   - `Coder` creates a new branch (`fix/issue-<id>-<short-title>`) from the base branch.
   - Applies targeted edits using AST-aware and diff-based file tools.
   - Runs project linters, type-checkers, and unit/integration tests via a sandboxed subprocess runner (Docker in prod), feeding `stderr` back into a self-correction loop (up to `RUN_MAX_RETRIES`) if checks fail.
   - Commits changes via `GitPython`, pushes the new branch to GitHub, and sends the commit SHA, diff summary, and test report back to Hono via webhook.
7. **Review & Merge (Developer):** Developer inspects the branch/PR on GitHub and merges it into `staging` for Tester re-verification.
8. **Workspace Cleanup:** On terminal state (`completed`, `failed`, `budget_exceeded`), workspace is removed in a `finally` block; a janitor cron sweeps orphans older than 24h.

### 5.2 Shared LangGraph State Schema

```python
from typing import TypedDict, List, Optional, Literal
from pydantic import BaseModel

class FileModificationPlan(BaseModel):
    file_path: str
    target_symbol: Optional[str]
    change_type: Literal["modify", "create", "delete"]
    rationale: str
    implementation_instructions: str

class TechnicalSpec(BaseModel):
    issue_id: str
    root_cause_summary: str
    confidence_score: float
    affected_files: List[str]
    modification_plan: List[FileModificationPlan]
    verification_commands: List[str]
    risk_notes: Optional[str]

class RunBudget(BaseModel):
    max_tokens: int
    max_usd: float
    max_wallclock_seconds: int
    max_retries: int
    tokens_used: int = 0
    usd_spent: float = 0.0
    started_at: float                  # unix ts
    retries_used: int = 0

class LLMCallTrace(BaseModel):
    role: str
    model_used: str
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    latency_ms: int
    fell_back: bool

class AgentWorkflowState(TypedDict):
    # Input Metadata
    issue_id: str
    repo_url: str
    base_branch: str
    issue_title: str
    issue_description: str
    reproduction_steps: str
    workspace_path: str
    llm_profile: str                   # which role->model binding to use

    # Architect Outputs
    search_hits: List[dict]
    ast_context: str
    technical_spec: Optional[dict]

    # Coder Execution & Verification State
    feature_branch: Optional[str]
    applied_diffs: List[str]
    test_stdout: str
    test_stderr: str
    test_exit_code: Optional[int]

    # Budget & Observability
    budget: RunBudget
    llm_calls: List[LLMCallTrace]
    trace_id: str                      # Langfuse/LangSmith trace id

    # Lifecycle Status
    status: Literal[
        "queued", "analyzing", "spec_ready",
        "coding", "verifying", "completed",
        "failed", "budget_exceeded"
    ]
    error_message: Optional[str]
```

---

## 6. Phased Implementation Plan & To-Do List

### Phase 0: LLM Provider Layer & Run Budgets *(New — do this first)*
*Goal: One call site for every model request, with role routing, fallbacks, structured output, and hard budgets. Enables local-only dev via Ollama from day one.*

- [ ] **0.1 Install & Configure LiteLLM:** Add `litellm`, `pydantic`, `tenacity` to `pyproject.toml`. Wire provider credentials via env schema.
- [ ] **0.2 Define `LLMRouter` (`llm/router.py`):** Implement `complete()` with role→model resolution, fallback chain traversal, token/cost metering, and Langfuse trace emission per call.
- [ ] **0.3 Build `StructuredOutputAdapter` (`llm/structured.py`):** Provider-aware JSON/schema handling; one reformat retry on validation failure before falling back.
- [ ] **0.4 Build `RunBudget` enforcement (`llm/budget.py`):** Pre-call check (`would_exceed()`) and post-call accounting; raises `BudgetExceededError` to halt the graph.
- [ ] **0.5 Local-first smoke test:** Verify end-to-end `complete()` works against Ollama (`qwen2.5-coder:32b`) with no API keys set, then against Gemini and Claude with keys.

---

### Phase 1: Python Microservice Foundation, Queue & Workspace Isolation
*Goal: Standalone Python agent service with durable job queue, secure repository cloning, and workspace management.*

- [ ] **1.1 Initialize Python Project Structure:** Set up FastAPI, LangGraph, LiteLLM, `llama-index`, `tree-sitter`, `GitPython`, `rq`, `redis`, and `pydantic` inside a dedicated `agent-service/` directory with virtual environment and `pyproject.toml`.
- [ ] **1.2 Configure Environment & Secrets:** Define `.env` schema for provider keys, `GITHUB_TOKEN` (fine-grained PAT with repo read/write scope), `HONO_WEBHOOK_URL`, `WEBHOOK_HMAC_SECRET`, `REDIS_URL`, and all `RUN_MAX_*` ceilings.
- [ ] **1.3 Stand Up Redis + RQ:** Docker-compose service for Redis; `worker.py` entrypoint running `rq worker agent-jobs`. Enqueue by `issue_id` as idempotency key — a duplicate submission for the same issue is a no-op if already queued/running.
- [ ] **1.4 Build Workspace Manager (`workspace.py`):** Per-issue workspaces under `/workspaces/<issue_id>`. Shallow clone + partial-clone for large repos; shared bare-repo cache with `git worktree add` for repeat work on the same repo. `finally`-block cleanup + daily janitor cron for orphans.
- [ ] **1.5 Implement Webhook Client (`webhook.py`):** Async HTTP client (`httpx`) that signs JSON payloads with `HMAC-SHA256` (`X-Agent-Signature`) and posts lifecycle events (`SPEC_GENERATED`, `PATCH_APPLIED`, `VERIFICATION_FAILED`, `BUDGET_EXCEEDED`, `PR_READY`) to Hono with exponential-backoff retries.
- [ ] **1.6 Observability Baseline:** Structured JSON logging with `trace_id`; Langfuse (self-hosted) or LangSmith integration behind a feature flag; `/metrics` endpoint exposing Prometheus counters (runs started/succeeded/failed, tokens, USD).

---

### Phase 2: Core Tooling Layer (Search, AST, File Mutation, Git)
*Goal: Deterministic, safe tools that both agents invoke during execution.*

- [ ] **2.1 Build `ripgrep` Search Tool (`tools/search.py`):** Wrap `rg --json` in a Python tool supporting regex queries, file-glob filters, and max-result caps to prevent context overflow.
- [ ] **2.2 Build AST & Symbol Reader (`tools/ast_reader.py`):** Configure `LlamaIndex` with `CodeSplitter` (`tree-sitter`) to parse functions, classes, imports, and line-numbered file slices so agents read exact code blocks rather than entire large files. Grammar set for v1: TypeScript/TSX, JavaScript, Python. (Go/Rust/Java deferred to v2.)
- [ ] **2.3 Build Syntax-Safe File Editor (`tools/editor.py`):** Targeted line/block replacement and file creation that validate syntax via `tree-sitter` before writing to disk and save pre-edit snapshots for rollback.
- [ ] **2.4 Build `GitPython` Operations Tool (`tools/git_ops.py`):** Branch creation (`fix/issue-<id>-<slug>`), `git diff` extraction, structured commits, and remote branch pushes while blocking pushes to protected branches (`main`, `master`, `production`, `release/*`).
- [ ] **2.5 Build Sandboxed Verification Runner (`tools/verifier.py`):** Subprocess runner with strict timeouts (default 120s, configurable per project), CPU/memory caps, read-only filesystem for everything outside the workspace, no network, and directory scoping. Captures `stdout`, `stderr`, exit codes. Docker-backed in prod, plain subprocess in dev.
- [ ] **2.6 Per-Project Verifier Config:** A `project.verifier.json` (or resolved from `package.json`/`pyproject.toml`) declares the allowlisted commands for lint/typecheck/test. No arbitrary shell strings from the LLM.

---

### Phase 3: Architect Agent (Issue Analysis & Spec Generation)
*Goal: `Contextual Planner` LangGraph workflow that turns bug reports into structured JSON specs.*

- [ ] **3.1 Define `TechnicalSpec` Pydantic Schema:** Enforce strict structured output from the configured Architect model containing root cause, affected file paths, symbol targets, implementation steps, and test commands.
- [ ] **3.2 Build Architect LangGraph Nodes:**
  - `node_prepare_repo`: Clones/checks out `base_branch` and extracts repository directory tree.
  - `node_investigate_code`: Iterative tool-calling loop (`llm_router(role="ARCHITECT")`) with `ripgrep` and `ast_reader` to trace the bug across modules.
  - `node_synthesize_spec`: Generates and validates the final `TechnicalSpec` JSON object via `StructuredOutputAdapter`.
  - `node_dispatch_spec`: Sends the completed specification to Hono via webhook.
  - **Budget guard** on every LLM call — exit early with `budget_exceeded` if any ceiling is hit.
- [ ] **3.3 Expose `/agent/analyze` FastAPI Endpoint:** Validate incoming issue payload via Pydantic, enqueue the Architect graph as an RQ job, and return `202 Accepted` with `job_id` and `trace_id`.

---

### Phase 4: Coder Agent (Execution, Self-Correction & Commit)
*Goal: `Autonomous Implementer` LangGraph workflow that executes approved specs on a new branch.*

- [ ] **4.1 Build Coder LangGraph Nodes:**
  - `node_checkout_branch`: Creates and switches to `fix/issue-<id>-<slug>` from `base_branch`.
  - `node_apply_changes`: Iterates through `modification_plan` in `TechnicalSpec`, using `ast_reader` and `editor` tools to apply changes. Model call via `llm_router(role="CODER")`.
  - `node_run_verification`: Executes `verification_commands` via the sandboxed runner.
  - `node_self_correct`: Conditional edge — if `test_exit_code != 0` and `retries_used < max_retries`, feeds `test_stderr` and current `git diff` to `llm_router(role="SELF_CORRECT")` (typically the fast/cheap model) to patch errors and re-verify.
  - `node_commit_and_push`: Commits verified changes via `GitPython`, pushes the branch to GitHub, and dispatches the completion webhook.
  - **Budget guard** on every LLM call.
- [ ] **4.2 Expose `/agent/execute` FastAPI Endpoint:** Accept `issue_id`, `repo_url`, `base_branch`, approved `technical_spec`, and `llm_profile`; enqueue the Coder graph; return `202 Accepted`.

---

### Phase 5: Hono + TypeScript + Zod Integration
*Goal: Connect the existing bug-tracker backend and UI portals to the Python agent service.*

- [ ] **5.1 Define Shared Zod Schemas (`src/schemas/agent.schema.ts`):**
  - `AnalyzeIssueRequestSchema`: Validates `issueId`, `repoUrl`, `baseBranch`, `title`, `description`, `stepsToReproduce`, `llmProfile`.
  - `ExecuteSpecRequestSchema`: Validates `issueId`, `repoUrl`, `baseBranch`, `technicalSpec`, `llmProfile`.
  - `AgentWebhookPayloadSchema`: Validates incoming status updates, `technicalSpec`, `branchName`, `commitSha`, `diffSummary`, `errorMessage`, `budgetReport` (tokens/USD/duration), and `llmCalls[]` trace summary.
- [ ] **5.2 Create Hono Dispatch Routes (`src/routes/agent.routes.ts`):**
  - `POST /api/issues/:id/analyze`: Fetches issue details, validates with Zod, fires `fetch()` to Python `/agent/analyze`, updates issue status to `ANALYZING`, and returns `202`.
  - `POST /api/issues/:id/execute`: Validates approved spec, fires `fetch()` to Python `/agent/execute`, updates issue status to `FIX_IN_PROGRESS`, and returns `202`.
- [ ] **5.3 Create Hono Webhook Receiver (`src/routes/webhooks.routes.ts`):**
  - `POST /api/webhooks/agent`: Verifies `X-Agent-Signature` HMAC header, validates payload with `AgentWebhookPayloadSchema`, persists the spec or branch/diff metadata (including budget and per-call LLM trace) in the database, and notifies the Developer/Tester portals.
- [ ] **5.4 Update Portal UI Workflows:**
  - Admin: **LLM Profile** selector per project (which role→model binding to use).
  - Tester: **"Generate AI Spec"** action on newly reported issues.
  - Developer: Display the structured **Technical Specification** on the issue detail view with **"Approve & Auto-Fix"** and **"Edit Spec"** controls; show estimated cost before approval.
  - Render the resulting GitHub branch link, commit diff summary, test verification status, and actual cost / tokens / duration once `Coder` finishes.

---

### Phase 6: End-to-End Testing, Guardrails & Deployment
*Goal: Harden security, verify reliability on real repositories, and deploy both services.*

- [ ] **6.1 Enforce Security Guardrails:**
  - Verifier runs only commands from the project's allowlist (`project.verifier.json`); no arbitrary shell from the LLM.
  - Block `.env`, `*.pem`, `*.key`, and anything matching `.gitignore` secret patterns from reads/commits in agent file tools.
  - Enforce `RUN_MAX_*` budgets per agent run.
  - Protected-branch push guard in `git_ops` (hard-fail on `main`/`master`/`production`/`release/*`).
  - Docker sandbox for the verifier in prod: no network, read-only FS outside workspace, dropped capabilities, CPU/memory caps.
- [ ] **6.2 Run End-to-End Staging Tests:** Full lifecycle on a sample TS/Python repo — Tester logs bug → `Architect` produces spec → Developer approves → `Coder` fixes bug on new branch → tests pass → branch pushed → Developer merges PR. Repeat across each configured LLM profile (Gemini-primary, Claude-primary, Ollama-only offline).
- [ ] **6.3 Observability Dashboards:** Langfuse/LangSmith traces linked from each issue in the portal; Grafana dashboards for success rate, median cost per issue, retry distribution, and provider fallback rate.
- [ ] **6.4 Containerize & Deploy:** Package the Python agent service in a Docker container (including `ripgrep`, `git`, language runtimes needed for test suites) alongside the Hono TypeScript backend, Redis, and Langfuse. Deploy via docker-compose for self-host or k8s manifests for cloud.

---

## 7. Deferred to v2

- Auto-approval of low-risk specs (needs calibrated risk scoring from v1 run data).
- Multi-language support beyond TS/JS/Python (Go, Rust, Java, C#).
- Monorepo-aware partial checkouts via `sparse-checkout`.
- Cross-issue learning (fine-tune or retrieval over past specs/fixes).
- Automatic PR creation (v1 only pushes branches; developer opens the PR).
