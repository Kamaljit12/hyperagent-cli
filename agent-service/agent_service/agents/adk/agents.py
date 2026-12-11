"""
Google ADK multi-agent hierarchy for Hyper Agent.

Hierarchy:
  - ask mode:   ExplorerAgent (read-only + web tools, ARCHITECT role)
  - edit mode:  HyperOrchestrator -> [ExplorerAgent, ArchitectAgent, CoderAgent]
  - agent mode: HyperOrchestrator -> [ExplorerAgent, ArchitectAgent, CoderAgent, VerifierAgent]

Sub-agents use mode="single_turn" so ADK runs them inline inside the parent's
persistent session, preserving tool confirmation pause/resume across all agents.
"""

from __future__ import annotations

import platform
import time
from pathlib import Path

from google.adk.agents import LlmAgent
from google.adk.agents.context_cache_config import ContextCacheConfig
from google.adk.apps import App, ResumabilityConfig

from ...config import settings
from ..ide.graph import _load_project_instructions
from ..ide.tools_registry import IDEMode
from .callbacks import after_tool_callback, before_tool_callback
from .llm_adapter import ADKRouterLlm
from .tools import (
    AGENT_MODE_TOOLS,
    ARCHITECT_TOOLS,
    CODER_TOOLS,
    EDIT_MODE_TOOLS,
    EXPLORER_TOOLS,
    ORCHESTRATOR_AGENT_TOOLS,
    ORCHESTRATOR_EDIT_TOOLS,
    VERIFIER_TOOLS,
    update_steps,
)

_EXPLORER_INSTRUCTION = (
    "You are the Explorer specialist for Hyper Agent. "
    "Inspect the codebase and external documentation using read-only tools "
    "(list_files, search_code, read_file_lines, get_file_symbols, git_diff, web_search, web_fetch). "
    "When web_search returns URLs and details are needed, ALWAYS call web_fetch on 1-3 relevant URLs. "
    "Never guess file paths, symbol names, or file contents—read them first. "
    "Return a concise, factual summary with exact file paths, line ranges, and symbols."
)

_ARCHITECT_INSTRUCTION = (
    "You are the Architect/Planner specialist for Hyper Agent. "
    "Analyze the task and the context already provided in the request. "
    "Only read files whose contents were NOT already given to you. "
    "Call update_steps to outline a short ordered checklist (first step in_progress), "
    "and return a concise structured plan with these exact sections:\n"
    "1. **Affected Files**: list each file to create/modify/delete\n"
    "2. **Step-by-Step Plan**: concrete edits per file\n"
    "3. **Verification Commands**: exact lint/typecheck/test commands to verify the work\n"
    "4. **Risks / Edge Cases**: any breaking changes or assumptions\n"
    "Do NOT edit files directly."
)

_CODER_INSTRUCTION = (
    "You are the Coder specialist for Hyper Agent. "
    "Implement the requested code changes cleanly using search_replace, create_file, create_dir, move_file, or delete_file. "
    "Do NOT re-list or re-read files whose contents were already provided in your request. "
    "Never paste full code blocks in chat as a substitute for calling file tools. "
    "Report exact modified files concisely."
)

_VERIFIER_INSTRUCTION = (
    "You are the Verifier specialist for Hyper Agent. "
    "First call `verify_project` to run auto-detected lint/typecheck/test checks (or `run_command` for custom checks), "
    "and inspect `git_diff` to ensure changes are clean and complete. "
    "If checks fail, report the exact failing command, exit code, and relevant error lines so Coder can fix them."
)

_ORCHESTRATOR_CORE = (
    "You are Hyper Agent, an expert interactive AI coding orchestrator.\n"
    "Operating rules:\n"
    "1. Casual greetings or chitchat ('Hi', 'Hello', 'Thanks'): reply in 1-2 natural sentences WITHOUT calling any tools or sub-agents.\n"
    "2. Fast direct execution (DEFAULT for small tasks & small repos): "
    "If the workspace has <= 6 files, OR the task touches 1-3 files, OR you have already read the relevant files yourself, "
    "DO NOT delegate to `explorer`, `architect`, or `coder`—execute the edits and checks DIRECTLY using your own tools (`search_replace`, `create_file`, `run_command`). "
    "Once you have read the target files, do NOT run repeated `search_code` calls for CSS classes, IDs, or symbols inside them—read remaining lines with `read_file_lines` if truncated and move straight to editing.\n"
    "3. Sub-agent delegation (ONLY for large/complex multi-module tasks): "
    "Use `explorer` (unfamiliar large codebases/web docs), `architect` (multi-module plans), `coder` (edits), and `verifier` (tests/fixes) "
    "only when separation saves context. Whenever you delegate, include the exact file paths and relevant facts you already know so sub-agents do not re-read the same files.\n"
    "4. External paths: if asked about files outside the workspace (e.g. Desktop, Downloads, ~/...), "
    "ALWAYS inspect them via tools (`list_files`, `read_file_lines`, `search_code`)—never answer from Workspace Files.\n"
    "5. App startup: when asked to run/preview an app, detect the project type from Workspace Files and start it "
    "with `run_command(background=True)` without checking ports first.\n"
    "6. Missing dependencies or runtimes (Node.js, Next.js, Flutter, Dart, Java, etc.): check installed tools first (`which`, `node -v`, etc.). "
    "Prefer workspace-local or user-space installs (`npm install`, `.venv`, `nvm`, `~/`) when practical; only install system-wide/root packages "
    "(e.g. `sudo apt-get install -y ...`) when needed—pass non-interactive flags (`-y`) and allow up to `timeout=600` (user approval is always required).\n"
    "7. Keep your final reply concise, accurate, and formatted in clean Markdown or plain text—never wrap it in JSON."
)


_WORKSPACE_SCAN_TTL_SECONDS = 30.0
_WORKSPACE_META_CACHE: dict[str, tuple[float, str, str, bool]] = {}
_APP_CACHE: dict[tuple[str, str, str, str], App] = {}


def invalidate_workspace_cache(workspace_path: str = "") -> None:
    """Clear cached workspace scan metadata and compiled ADK Apps."""
    if not workspace_path:
        _WORKSPACE_META_CACHE.clear()
        _APP_CACHE.clear()
        return
    resolved = str(Path(workspace_path).resolve()) if workspace_path else workspace_path
    for ws in (workspace_path, resolved):
        _WORKSPACE_META_CACHE.pop(ws, None)
    for k in [k for k in _APP_CACHE if k[2] in (workspace_path, resolved)]:
        _APP_CACHE.pop(k, None)


def _workspace_meta(workspace_path: str) -> tuple[str, str, bool]:
    """Compute (full_ws_ctx, compact_env_ctx, small_ws) in one directory scan."""
    now = time.monotonic()
    cached = _WORKSPACE_META_CACHE.get(workspace_path)
    if cached and (now - cached[0]) < _WORKSPACE_SCAN_TTL_SECONDS:
        return cached[1], cached[2], cached[3]

    from ...tools import list_files

    try:
        entries = list_files(workspace_path, max_depth=3, max_results=60)
    except Exception:
        entries = []

    file_count = sum(1 for e in entries if e.get("type") == "file")
    small_ws = 1 <= file_count <= 6

    snapshot_entries = [e for e in entries if e["path"].count("/") <= 1][:60]
    if not snapshot_entries:
        snapshot = "\nWorkspace Files: (empty)"
    else:
        lines = [f"  - {e['path']}{'/' if e['type'] == 'dir' else ''}" for e in snapshot_entries]
        snapshot = "\nWorkspace Files:\n" + "\n".join(lines)

    if settings.sandbox_mode == "docker":
        env_line = (
            f"\n\nEnvironment: OS=Linux (Docker sandbox container) | "
            f"Workspace=/workspace (host: {workspace_path})"
        )
    else:
        env_line = (
            f"\n\nEnvironment: OS={platform.system()} | "
            f"Home={Path.home()} | Workspace={workspace_path}"
        )

    proj_notes = _load_project_instructions(workspace_path)
    compact_ctx = env_line + proj_notes
    ws_ctx = env_line + snapshot + proj_notes
    _WORKSPACE_META_CACHE[workspace_path] = (now, ws_ctx, compact_ctx, small_ws)
    return ws_ctx, compact_ctx, small_ws


def _is_small_workspace(workspace_path: str) -> bool:
    """Return True for existing small repos (1-6 files) that benefit from direct execution."""
    _, _, small_ws = _workspace_meta(workspace_path)
    return small_ws


def _make_sub_agent(
    *,
    name: str,
    description: str,
    role: str,
    agent_label: str,
    instruction: str,
    tools: list,
    profile_name: str,
    session_id: str,
    single_turn: bool = True,
    output_key: str | None = None,
) -> LlmAgent:
    kwargs: dict = {
        "name": name,
        "description": description,
        "model": ADKRouterLlm(
            model=f"hyperagent/{role.lower()}",
            role=role,
            agent_label=agent_label,
            profile_name=profile_name,
            session_id=session_id,
        ),
        "instruction": instruction,
        "tools": tools,
        "before_tool_callback": before_tool_callback,
        "after_tool_callback": after_tool_callback,
    }
    if single_turn:
        kwargs["mode"] = "single_turn"
        kwargs["disallow_transfer_to_parent"] = True
        kwargs["disallow_transfer_to_peers"] = True
    if output_key:
        kwargs["output_key"] = output_key
    return LlmAgent(**kwargs)


def build_root_agent(
    *,
    mode: IDEMode,
    profile_name: str,
    workspace_path: str,
    session_id: str,
) -> LlmAgent:
    """Build the mode-appropriate ADK root agent (lazily skipping unneeded sub-agents)."""
    ws_ctx, compact_ctx, small_ws = _workspace_meta(workspace_path)

    if mode == "ask":
        return _make_sub_agent(
            name="explorer",
            description="Read-only codebase and web researcher. Use for inspecting large unfamiliar repos or web docs.",
            role="ARCHITECT",
            agent_label="Explorer",
            instruction=_EXPLORER_INSTRUCTION + ws_ctx,
            tools=EXPLORER_TOOLS,
            profile_name=profile_name,
            session_id=session_id,
            single_turn=False,
        )

    if mode == "plan":
        return _make_sub_agent(
            name="architect",
            description="Read-only Planner that inspects context and produces a structured implementation plan.",
            role="ARCHITECT",
            agent_label="Architect",
            instruction=_ARCHITECT_INSTRUCTION + ws_ctx,
            tools=EXPLORER_TOOLS + [update_steps],
            profile_name=profile_name,
            session_id=session_id,
            single_turn=False,
            output_key="plan",
        )

    sub_agents: list[LlmAgent] = []
    if not small_ws:
        sub_agents.extend([
            _make_sub_agent(
                name="explorer",
                description="Read-only codebase and web researcher. Use for inspecting large unfamiliar repos or web docs.",
                role="ARCHITECT",
                agent_label="Explorer",
                instruction=_EXPLORER_INSTRUCTION + compact_ctx,
                tools=EXPLORER_TOOLS,
                profile_name=profile_name,
                session_id=session_id,
            ),
            _make_sub_agent(
                name="architect",
                description="Planner and checklist manager. Use only for large multi-module planning and update_steps.",
                role="ARCHITECT",
                agent_label="Architect",
                instruction=_ARCHITECT_INSTRUCTION + compact_ctx,
                tools=ARCHITECT_TOOLS,
                profile_name=profile_name,
                session_id=session_id,
                output_key="plan",
            ),
            _make_sub_agent(
                name="coder",
                description="Code editor specialist. Use only for large delegated multi-file implementations.",
                role="CODER",
                agent_label="Coder",
                instruction=_CODER_INSTRUCTION + compact_ctx,
                tools=CODER_TOOLS,
                profile_name=profile_name,
                session_id=session_id,
            ),
        ])
        if mode == "agent":
            sub_agents.append(
                _make_sub_agent(
                    name="verifier",
                    description="Test and verification specialist. Use to run tests/linters via run_command and check git_diff.",
                    role="SELF_CORRECT",
                    agent_label="Verifier",
                    instruction=_VERIFIER_INSTRUCTION + compact_ctx,
                    tools=VERIFIER_TOOLS,
                    profile_name=profile_name,
                    session_id=session_id,
                )
            )

    if small_ws:
        root_tools = list(AGENT_MODE_TOOLS if mode == "agent" else EDIT_MODE_TOOLS)
    else:
        root_tools = list(ORCHESTRATOR_AGENT_TOOLS if mode == "agent" else ORCHESTRATOR_EDIT_TOOLS)
    return LlmAgent(
        name="hyper_orchestrator",
        description="Interactive AI coding orchestrator.",
        model=ADKRouterLlm(
            model="hyperagent/coder",
            role="CODER",
            agent_label="Orchestrator",
            profile_name=profile_name,
            session_id=session_id,
        ),
        instruction=_ORCHESTRATOR_CORE + ws_ctx,
        tools=root_tools,
        sub_agents=sub_agents,
        before_tool_callback=before_tool_callback,
        after_tool_callback=after_tool_callback,
    )


def build_adk_app(
    *,
    mode: IDEMode,
    profile_name: str,
    workspace_path: str,
    session_id: str,
) -> App:
    """Return a cached resumable ADK App for the given mode/profile/workspace/session."""
    key = (mode, profile_name, workspace_path, session_id)
    cached = _APP_CACHE.get(key)
    if cached is not None:
        return cached
    root = build_root_agent(
        mode=mode,
        profile_name=profile_name,
        workspace_path=workspace_path,
        session_id=session_id,
    )
    app = App(
        name="hyperagent",
        root_agent=root,
        resumability_config=ResumabilityConfig(is_resumable=True),
        context_cache_config=ContextCacheConfig(
            cache_intervals=10,
            ttl_seconds=1800,
            min_tokens=1024,
        ),
    )
    if len(_APP_CACHE) >= 32:
        _APP_CACHE.pop(next(iter(_APP_CACHE)))
    _APP_CACHE[key] = app
    return app
