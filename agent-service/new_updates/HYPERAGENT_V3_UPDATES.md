# Hyper Agent — New Version Updates (v3 Optimization Release)

Release documentation covering the **speed**, **robustness**, **token-efficiency**, and **edit-precision** improvements implemented in `agent-service/`.

---

## Highlights at a Glance

| Area | Improvement | Measured / Concrete Impact |
|---|---|---|
| **CLI Startup** | Lazy heavy imports + background prewarm | Cold `cli` import dropped from `6.807s` to `0.837s`; config prompt appears immediately |
| **Orchestration Runtime** | Persistent ADK event loop, reused `DatabaseSessionService`, cached `App`/`Runner`, single workspace scan | Eliminates per-turn SQLite engine init, duplicate `list_files` scans, and unused sub-agent instantiation |
| **Token Consumption** | Consolidated tools, compact sub-agent instructions, ADK `ContextCacheConfig`, expanded observation masking, 75% auto-compaction | Reduced orchestrator tool surface (`15` direct tools + `4` sub-agents = `19`, down from `23 + 4 = 27`), removed duplicate workspace trees, and stopped re-sending stale base64 images & oversized write payloads |
| **Streaming Cost & Retries** | Token cost calculation on streams, preserved `drop_params`, unified transient retry & cooldown | Real USD cost tracked during streaming (`/cost` & `RunBudget` enforcement), consistent retries across `complete()` and `complete_with_tools()` |
| **Subprocesses & Testing** | Detached `stdin`, POSIX process-group kill, target `.venv` pytest/ruff detection | Prevents interactive command hangs and ensures `verify_project` runs the target repo's own environment |
| **Code Editing & Syntax** | Indent-preserving Pass-4 `search_replace`, `N| ` prefix recovery, exact Tree-sitter `line:col` errors, `~/.hyperagent/snapshots` pruning | Safer Python/YAML refactoring and faster recovery on malformed edits |

---

## 1. Speed & Startup Improvements

- **Lazy Heavy Imports & Background Prewarm (`agent_service/cli.py`, `agent_service/llm/__init__.py`)**
  - Deferred importing `git`, `httpx`, `.agents.ide` (`google.adk`, `langgraph`), `.tools`, and `litellm` until needed via `_ensure_heavy_imports()` (guarded by `_HEAVY_LOCK`) and PEP 562 module `__getattr__`.
  - Prewarms heavy modules on a background daemon thread (`hyperagent-prewarm`) while the user sees/confirms the initial startup prompt, while `--help` exits without loading ADK/LiteLLM.
- **Persistent ADK Event Loop & Warm Session/App Reuse (`agent_service/agents/adk/runner.py`, `agent_service/agents/adk/agents.py`, `agent_service/agents/adk/compactor.py`)**
  - Added `_get_bg_loop()` so sync ADK entry points (`run_adk_turn`, `resume_adk_approval`, session management, compaction) execute on one shared asyncio loop.
  - Added `_acquire_session_service()` to reuse `DatabaseSessionService` connections on the persistent loop and `_get_runner()` / `_APP_CACHE` to cache built ADK `App` and `Runner` instances.
  - Added `atexit` shutdown cleanup (`_shutdown_adk_runtime`).
- **Single-Scan Workspace Detection & Lazy Sub-Agents (`agent_service/agents/adk/agents.py`, `callbacks.py`, `cli.py`)**
  - Unified workspace file listing and `small_ws` detection (`1 <= file_count <= 6`) into `_workspace_meta()` (30s TTL cache), invalidated via `invalidate_workspace_cache()` on file creation/deletion/move, `/init`, and `/undo`.
  - Skipped instantiating `explorer`, `architect`, `coder`, and `verifier` `LlmAgent` objects when `small_ws` is `True` or `mode` is `"ask"` / `"plan"`.
- **Non-Blocking Async Vision Bridge (`agent_service/llm/vision.py`)**
  - Added `detect_local_ollama_vision_models_async`, `resolve_vision_role_config_async`, and `describe_images_if_needed_async` using `httpx.AsyncClient` and `litellm.acompletion`, invoked from `_run_adk_turn_async`.
- **Web Search/Fetch Caching & Fast Fail (`agent_service/agents/ide/tools_registry.py`)**
  - Added a 300s TTL cache (`_WEB_CACHE`) for `web_search` / `web_fetch` and added early challenge detection (`anomaly.js`, `cf-chl-`, `g-recaptcha`) with tighter HTTP timeouts (`6.0s` / `5.0s` / `10.0s`).

---

## 2. Robustness & Execution Safety

- **Accurate Streaming Cost & Budget Enforcement (`agent_service/llm/router.py`)**
  - Computed streaming `cost_usd` in `LLMRouter.complete_with_tools` via `_compute_token_cost(...)` (`litellm.cost_per_token`) instead of hardcoding `0.0`.
- **Unified Retries, Cooldowns & Parameter Compatibility (`agent_service/llm/router.py`)**
  - Removed the `kwargs["drop_params"] = False` override for non-Ollama providers so `litellm.drop_params = True` protects endpoints that reject `stream_options` or other optional parameters (kept `drop_params=False` for Ollama `/v1` tool routing).
  - Expanded `_TRANSIENT_MARKERS` with network/timeout terms (`"timeout"`, `"timed out"`, `"connection"`, `"reset by peer"`, `"broken pipe"`, `"eof"`) and shared `_retry_delay_or_cooldown` / `_healthy_chain` across both `complete()` and `complete_with_tools()`.
- **Subprocess Hang Prevention & Process-Group Cleanup (`agent_service/tools/verifier.py`, `agent_service/tools/ide_tools.py`, `cli.py`)**
  - Shared `_run_isolated_subprocess` executes commands with `stdin=subprocess.DEVNULL` (preventing hangs on interactive prompts) and `start_new_session=True` on POSIX, killing the entire process group (`os.killpg`) on timeout.
  - Background processes (`start_background_command`, `stop_background_command`, `stop_all_background_commands`) also use process groups and are automatically stopped on CLI exit.
- **Target-Repository Environment Detection (`agent_service/tools/verifier.py`)**
  - `auto_detect_verifier_commands` checks the target workspace's `.venv` / `venv` (`bin/pytest`, `bin/ruff`) and `uv.lock` (`uv run pytest -q`) before falling back to `hyperagent`'s own Python interpreter.
- **Unconditional Search Loop Guard & Discovery Cache (`agent_service/agents/adk/callbacks.py`, `llm_adapter.py`, `tools.py`)**
  - Enforced `_MAX_SEARCHES_PER_TURN = 6` unconditionally on `search_code`, `search_symbol`, and `find_files` (no longer gated on non-empty `read_cache`).
  - Deduplicated `search_code`, `search_symbol`, `find_files`, `list_files`, and `get_file_symbols` calls per turn using `discovery_cache_key()`, clearing cached discovery results when any tool modifies files.

---

## 3. Token Consumption & Context Efficiency

- **Consolidated Tool Schemas (`agent_service/agents/adk/tools.py`, `agent_service/agents/ide/tools_registry.py`, `agents.py`)**
  - Extended `list_files` with an optional `pattern` filter (`glob`/substring), keeping `find_files` working in `execute_ide_tool` for compatibility while omitting redundant wrappers from default ADK toolbelts.
  - Added lean `ORCHESTRATOR_EDIT_TOOLS` / `ORCHESTRATOR_AGENT_TOOLS` (`15` direct tools + `4` sub-agent tools = `19` total in multi-agent repos, down from `27`), trimmed `CODER_TOOLS` to `9` and `VERIFIER_TOOLS` to `7`.
- **Compact Sub-Agent Instructions & ADK Context Caching (`agent_service/agents/adk/agents.py`)**
  - Sub-agents (`explorer`, `architect`, `coder`, `verifier`) receive environment + project rules (`compact_ctx`) without duplicating the 60-entry `Workspace Files` listing on every agent prompt.
  - Enabled `ContextCacheConfig(cache_intervals=10, ttl_seconds=1800, min_tokens=1024)` on `App`.
- **Expanded Observation Masking & Earlier Auto-Compaction (`agent_service/agents/adk/llm_adapter.py`, `runner.py`)**
  - `_mask_old_observations()` now compacts:
    1. Old `"role": "tool"` responses beyond the most recent 4.
    2. Oversized older `"role": "assistant"` write tool-call arguments (`create_file`, `search_replace`, etc.) via `_mask_old_tool_call()`, keeping tool name, `file_path`, and character count.
    3. Stale `"role": "user"` `image_url` base64 attachments (replaced with `[Earlier attached image omitted]`) and oversized older expanded `@file` context blocks (`> 2500` chars).
  - Lowered automatic session compaction threshold in `_run_adk_turn_async` from `90%` to `75%`, matching `_compute_context_info()["needs_compact"]`.
- **Compact Line-Numbered File Reads (`agent_service/agents/ide/tools_registry.py`)**
  - Extracted `_read_file_slice()` shared by `read_file_lines` and `read_files` to format output with `line| text` prefixes for accurate first-try edits.

---

## 4. Edit Precision & Diagnostics

- **Indentation-Preserving `search_replace` + `N| ` Prefix Recovery (`agent_service/tools/ide_tools.py`)**
  - `_reindent_replacement()` preserves relative nested indentation accurately when Pass-4 stripped matching bridges an indentation delta between `old_text` and the matched file slice.
  - `_strip_line_prefixes()` automatically strips `^\s*\d+\| ?` prefixes if the model copies line numbers from `read_files`/`read_file_lines` and exact matching misses.
- **Line/Column Tree-sitter Syntax Diagnostics & Snapshot Pruning (`agent_service/tools/editor.py`, `cli.py`)**
  - `_validate_syntax()` walks `tree.root_node` (`_first_syntax_error`) to report exact `at line <n>, col <c>: <snippet>` details on invalid edits.
  - Added `prune_snapshot_dir(max_age_seconds=7*86400, max_files=200)` to clean stale backups in `~/.hyperagent/snapshots/` automatically on CLI exit.
- **Multi-Line CLI Prompt Input (`Shift+Enter`, `Alt+Enter`, `Ctrl+J`) (`agent_service/cli.py`)**
  - Enabled `multiline=True` on `PromptSession` with `· ` continuation prompts, keeping `Enter` to submit while registering `_NEWLINE_ESCAPE_SEQUENCES` (CSI-u `\x1b[13;2u` and xterm `modifyOtherKeys` `\x1b[27;2;13~`) and `_modify_other_keys_mode()` so `Shift+Enter`, `Alt+Enter`, and `Ctrl+J` insert newlines across terminals.

---

## 5. Modified Files & Verification

**Updated application modules:**
- `agent-service/agent_service/llm/router.py`
- `agent-service/agent_service/llm/__init__.py`
- `agent-service/agent_service/llm/vision.py`
- `agent-service/agent_service/tools/verifier.py`
- `agent-service/agent_service/tools/ide_tools.py`
- `agent-service/agent_service/tools/editor.py`
- `agent-service/agent_service/tools/__init__.py`
- `agent-service/agent_service/agents/ide/tools_registry.py`
- `agent-service/agent_service/agents/adk/agents.py`
- `agent-service/agent_service/agents/adk/runner.py`
- `agent-service/agent_service/agents/adk/compactor.py`
- `agent-service/agent_service/agents/adk/llm_adapter.py`
- `agent-service/agent_service/agents/adk/callbacks.py`
- `agent-service/agent_service/agents/adk/tools.py`
- `agent-service/agent_service/cli.py`

**Verification suite (`agent-service/tests/test_v3_optimizations.py`, `tests/test_cli_ui.py` + full regression suite):**
- `.venv/bin/pytest tests/ -q` -> **58 passed** (`13.78s`)
- `.venv/bin/python -m agent_service.cli --help` -> exited cleanly (`0`), cold `cli` import latency reduced from `6.807s` to `0.837s`.
