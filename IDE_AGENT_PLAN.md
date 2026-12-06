# Interactive IDE Coding Agent — Expert Architecture & Product Plan

## 1. Vision & Scope

Extend `agent-service` into a **full interactive coding IDE backend** (comparable to Claude Code / Cursor / Antigravity) while keeping all existing bug-tracker endpoints (`/agent/analyze`, `/agent/execute`, `/agent/jobs/*`, `/agent/checkpoints/*`, `/config/llm`) **100% isolated and unchanged**.

### Two Seamless Modes on One Platform
1. **Bug-Tracker Review Mode (existing + enhanced):** When the background `Coder` agent finishes a fix for an issue, a developer opens that issue's workspace directly in the IDE UI to inspect diffs, tweak code manually, ask the agent for follow-ups (*"add a null check here"*), re-run tests, and push.
2. **Interactive Coding Mode (new):** A user opens any local folder or GitHub repository in the IDE, prompts the agent in natural language, watches it search/read/edit/test in real time, approves or rejects changes, and commits/pushes when satisfied.

---

## 2. System Architecture

```text
┌───────────────────────────────────────────────────────────────────────────┐
│                Frontend IDE (React / Next.js + Monaco + xterm.js)         │
│  [File Explorer]  [Monaco Editor & Diff View]  [Agent Chat & Approvals]   │
│                        [Terminal / Verifier Drawer]                       │
└───────────────────────────────┬───────────────────────┬───────────────────┘
                                │ REST (/ide/sessions)  │ WS/SSE (/ide/ws)
                                ▼                       ▼
┌───────────────────────────────────────────────────────────────────────────┐
│                     FastAPI Gateway (agent_service)                       │
│                                                                           │
│  ┌──────────────────────────────────┐  ┌───────────────────────────────┐  │
│  │  Bug-Tracker API (Unchanged)     │  │  Interactive IDE API (New)    │  │
│  │  POST /agent/analyze             │  │  /ide/sessions/* (CRUD/Files) │  │
│  │  POST /agent/execute             │  │  /ide/sessions/{id}/ws        │  │
│  │  DELETE /agent/jobs/{id}         │  │  /ide/sessions/{id}/approve   │  │
│  │  POST /config/llm                │  │  /ide/sessions/{id}/rollback  │  │
│  └──────────────┬───────────────────┘  └──────────────┬────────────────┘  │
│                 │                                     │                   │
│                 ▼                                     ▼                   │
│        RQ Worker (Async)                   IDE Agent (LangGraph Loop)     │
│        Architect & Coder                   ReAct + interrupt() + Budget   │
│                 │                                     │                   │
│                 └──────────────┬──────────────────────┘                   │
│                                ▼                                          │
│     Shared Core: LLMRouter (LiteLLM) • RunBudget • Tools • SqliteSaver    │
└───────────────────────────────────────────────────────────────────────────┘
```

---

## 3. UI Design & User Experience

### 3.1 Workspace Layout (4-Zone IDE)

```text
┌─────────────────────────────────────────────────────────────────────────────┐
│ Top Bar: [Issue/Repo Context] [Branch: fix/123] [Model Profile] [Budget HUD]│
├──────────────┬───────────────────────────────────────┬──────────────────────┤
│              │ Tabs: [app.py] [test_app.py] [Diff]   │ Agent Mode:          │
│ File Tree    ├───────────────────────────────────────┤ [Ask | Edit | Agent] │
│              │                                       │                      │
│  src/        │   Monaco Editor / Inline Diff View    │  Chat Stream:        │
│   app.py     │   - Syntax highlighting               │  - Thinking/Plan     │
│   utils.py   │   - Accept / Reject hunks             │  - Tool call cards   │
│  tests/      │   - Jump-to-symbol (AST)              │  - File diff badges  │
│              │                                       │  - Approval prompts  │
│  [Git Diffs] │                                       ├──────────────────────┤
│  (changed    ├───────────────────────────────────────┤ @file @symbol @diff  │
│   files)     │ Bottom Drawer: [Tests] [Terminal]     │ [ Prompt Input ... ] │
└──────────────┴───────────────────────────────────────┴──────────────────────┘
```

### 3.2 Key UI Features & Options
- **Agent Modes (Mode Selector in Chat):**
  - **Ask (Read-Only):** Agent can search, read files, and inspect AST/git history, but cannot modify files or run commands. Safe for codebase Q&A.
  - **Edit (Scoped):** Agent proposes targeted edits to open/mentioned files and waits for approval before writing.
  - **Agent (Autonomous):** Full tool-calling loop (search → read → edit → run tests → self-correct → report) with configurable approval policy.
- **Context Mentions (`@` autocomplete in Prompt Input):**
  - `@file:<path>` — attach a specific file.
  - `@symbol:<name>` — attach a function/class extracted via Tree-sitter.
  - `@diff` — attach current uncommitted git diff.
  - `@selection` — attach currently highlighted lines in Monaco.
  - `@issue` — (in Bug-Tracker Mode) attach issue description & `TechnicalSpec`.
- **Approval Policy Toggle:**
  - **Safe (Default):** Auto-runs read-only tools; pauses for user confirmation before file writes, deletes, or shell commands.
  - **Auto-Edit:** Auto-applies syntax-validated file edits (with instant rollback), pauses only for shell commands & git push.
  - **Full Auto (Sandboxed):** Auto-runs allowlisted verification commands too; stops on `RunBudget` limit.
- **Inline Diff Review & One-Click Rollback:**
  - Side-by-side or inline Monaco diff view for every modified file.
  - **Per-turn Checkpoint Restore:** Every user prompt creates a lightweight git snapshot/checkpoint so the user can click **"Restore to before this prompt"** to undo an entire agent turn cleanly.
- **Live Budget & Model HUD:**
  - Shows active LLM profile (`ARCHITECT` / `CODER` model), tokens used, estimated USD cost, and elapsed time from `RunBudget`.

---

## 4. Agent & Orchestration Design (`agent_service/agents/ide/`)

Instead of a fixed linear pipeline, the IDE agent is a **stateful, cyclic LangGraph ReAct graph** backed by `SqliteSaver` (`thread_id = "ide-{session_id}"`).

```text
[START]
   │
   ▼
[agent_llm] ────(no tool_calls)────▶ [END] (stream final response)
   │
   │ (has tool_calls)
   ▼
[policy_router]
   ├──(read-only OR auto-approved)──▶ [execute_tools] ──┐
   └──(requires approval)───────────▶ [approval_gate]    │
                                        (interrupt())    │
                                           │             │
                              ┌──(approved)┴──(rejected)─┤
                              ▼                          ▼
                       [execute_tools]         [tool_rejected_msg]
                              │                          │
                              └──────────┬───────────────┘
                                         ▼
                                   [agent_llm]
```

### Design Highlights
- **Role-Based Model Routing:** Reuses `LLMRouter` (`ARCHITECT` or `CODER` role from the selected Redis profile) and `RunBudget` per turn/session.
- **Context Window Management:** Tool outputs (large search results, file reads, test logs) are truncated/summarized with line ranges so the message history stays compact and cost-efficient.
- **Self-Correction Built In:** When `run_command` or `search_replace` returns an error (e.g., syntax error from Tree-sitter or failing test), the tool returns the structured error directly to `agent_llm`, allowing the model to fix its own mistake in the next iteration.
- **Optional Sub-Agent Delegation:** For large tasks, the IDE agent can invoke `Architect` (to produce a `TechnicalSpec` plan first) before executing edits.

---

## 5. Complete Toolset (`agent_service/tools/`)

### 5.1 Tool Classification & Safety Matrix

| Tool | Category | Approval Required (Safe Mode) | Implementation Notes |
| :--- | :--- | :--- | :--- |
| `list_files` | Read | No | Directory tree / glob; skips `.git`, `node_modules`, `.venv`, `__pycache__`. |
| `search_code` | Read | No | Wraps existing `tools/search.py` (`ripgrep`). |
| `read_file_lines` | Read | No | Wraps `tools/ast_reader.py` (`read_lines`) with line numbers & max-line cap. |
| `get_file_symbols` | Read | No | Wraps `tools/ast_reader.py` (`extract_symbols` / `file_summary`). |
| `git_diff` / `git_status` | Read | No | Wraps `tools/git_ops.py` (`get_diff`, `diff_summary`). |
| `search_replace` | Write | Yes (unless Auto-Edit) | Exact block replacement (fails if match is not unique) + Tree-sitter syntax validation. |
| `create_file` | Write | Yes (unless Auto-Edit) | Wraps `tools/editor.py` (`create_file`) + syntax check. |
| `delete_file` | Write | Yes | Wraps `tools/editor.py` (`delete_file`) + snapshot backup. |
| `run_command` | Exec | Yes (or allowlisted) | Runs command in workspace with timeout, stripped secrets, and streamed output. |
| `git_commit` / `git_push` | Git | Always | Blocks protected branches (`main`, `master`, `production`, `release/*`). |

---

## 6. Real-Time API & WebSocket Protocol (`agent_service/routes/ide.py`)

### 6.1 REST Endpoints

| Endpoint | Purpose |
| :--- | :--- |
| `POST /ide/sessions` | Create/open an IDE session from a `task_id` (existing bug-tracker fix), `repo_url`, or `local_path`. |
| `GET /ide/sessions/{id}` | Get session metadata, active branch, approval mode, and budget usage. |
| `DELETE /ide/sessions/{id}` | Close session and optionally clean up workspace & checkpoint. |
| `GET /ide/sessions/{id}/files` | Return filtered file tree + git status badges (`M`, `A`, `D`, `?`). |
| `GET /ide/sessions/{id}/file?path=...` | Read file content (UTF-8) for Monaco Editor. |
| `PUT /ide/sessions/{id}/file` | Save manual user edits from Monaco (with syntax check option & path guard). |
| `GET /ide/sessions/{id}/diff` | Return unified diff + per-file stats for the Diff Viewer. |
| `POST /ide/sessions/{id}/approve` | Resume an interrupted turn with `{"decision": "approve" | "reject", "feedback": "..."}`. |
| `POST /ide/sessions/{id}/rollback` | Restore workspace to a prior turn's git snapshot/stash. |
| `POST /ide/sessions/{id}/commit` | Commit & optionally push changes to the feature branch. |

### 6.2 WebSocket / SSE Stream (`WS /ide/sessions/{id}/ws`)

**Client → Server Events:**
- `{"type": "prompt", "content": "...", "mode": "agent", "mentions": [...], "approval_policy": "safe"}`
- `{"type": "cancel"}` — abort active generation/command.
- `{"type": "approve", "call_id": "...", "decision": "approve" | "reject", "feedback": "..."}`

**Server → Client Events:**
- `{"type": "token", "content": "..."}` — streamed assistant text.
- `{"type": "tool_call", "call_id": "...", "tool": "search_replace", "args": {...}}`
- `{"type": "approval_required", "call_id": "...", "tool": "...", "preview_diff": "..."}`
- `{"type": "tool_result", "call_id": "...", "ok": true, "output": "..."}`
- `{"type": "workspace_updated", "changed_files": [...]}` — tells Monaco / File Tree to refresh.
- `{"type": "budget_update", "tokens_used": 12400, "usd_spent": 0.03}`
- `{"type": "done"}` / `{"type": "error", "message": "..."}`

---

## 7. Security & Robustness Checklist

1. **Strict Path Containment:** Centralize `safe_repo_path(workspace, rel_path)` in `tools/` and enforce it in every file tool and `/ide/sessions/{id}/file` endpoint.
2. **Per-Session Locking:** Use an `asyncio.Lock` per `session_id` so concurrent editor saves and agent tool edits cannot corrupt files.
3. **Secret Redaction:** Strip `*_KEY`, `*_TOKEN`, `*_SECRET`, `*_PASSWORD` from `run_command` subprocess environments and redact secret patterns from streamed logs.
4. **CORS & Auth:** Add `CORSMiddleware` in `main.py` for the frontend origin and support `X-Admin-Key` / session token auth on `/ide/*` endpoints.
5. **Workspace Persistence for Bug-Tracker Review:** Update `Coder` cleanup policy (optional flag `keep_workspace: bool = False`) so bug-tracker issues configured for IDE review keep their workspace available for inspection.

---

## 8. Phased Implementation Roadmap

### Phase 1 — Core IDE Tools & Safety Layer
- [ ] Add `safe_repo_path` helper, `list_files`, `search_replace` (unique-match + Tree-sitter validation), and streaming `run_command`.
- [ ] Write unit tests for path traversal, unique-match failures, and secret stripping.

### Phase 2 — Interactive IDE LangGraph Agent
- [ ] Implement `agents/ide/state.py`, `agents/ide/nodes.py`, and `agents/ide/graph.py` with `SqliteSaver` and `interrupt()` approval gate.
- [ ] Integrate `LLMRouter` tool-calling (`litellm.acompletion(..., tools=...)`) and `RunBudget` enforcement.

### Phase 3 — FastAPI `/ide/*` Routes & WebSocket Streaming
- [ ] Add `routes/ide.py` (session CRUD, file tree/read/write, diff, rollback, WebSocket stream, approval resume).
- [ ] Enable `CORSMiddleware` in `main.py`.

### Phase 4 — Frontend IDE UI
- [ ] Scaffold React/Next.js + Tailwind + **Monaco Editor** app (or embeddable panel for the bug-tracker).
- [ ] Implement File Explorer, Monaco Editor + Inline Diff, Streaming Agent Chat with `@` mentions, Approval Cards, and Budget HUD.

### Phase 5 — End-to-End Verification
- [ ] Test full Bug-Tracker → Coder fix → Open in IDE → Manual tweak → Follow-up prompt → Re-verify → Push flow.
