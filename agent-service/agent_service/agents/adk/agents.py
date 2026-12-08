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

from google.adk.agents import LlmAgent
from google.adk.apps import App, ResumabilityConfig

from ..ide.graph import _build_system_prompt
from ..ide.tools_registry import IDEMode
from .callbacks import after_tool_callback, before_tool_callback
from .llm_adapter import ADKRouterLlm
from .tools import (
    AGENT_MODE_TOOLS,
    ARCHITECT_TOOLS,
    CODER_TOOLS,
    EDIT_MODE_TOOLS,
    EXPLORER_TOOLS,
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
    "6. Keep your final reply concise, accurate, and formatted in clean Markdown or plain text—never wrap it in JSON."
)


def _workspace_context_block(workspace_path: str) -> str:
    # Reuse _build_system_prompt's environment, snapshot, and HYPERAGENT.md/CLAUDE.md loader
    full = _build_system_prompt(workspace_path)
    marker = "\n\nEnvironment:"
    idx = full.find(marker)
    return full[idx:] if idx != -1 else ""


def _is_small_workspace(workspace_path: str) -> bool:
    """Return True for existing small repos (1-6 files) that benefit from direct execution."""
    try:
        from ...tools import list_files

        entries = list_files(workspace_path, max_depth=3, max_results=20)
        file_count = sum(1 for e in entries if e.get("type") == "file")
        return 1 <= file_count <= 6
    except Exception:
        return False


def build_root_agent(
    *,
    mode: IDEMode,
    profile_name: str,
    workspace_path: str,
    session_id: str,
) -> LlmAgent:
    """Build the mode-appropriate ADK root agent (and specialist sub-agents)."""
    ws_ctx = _workspace_context_block(workspace_path)
    small_ws = _is_small_workspace(workspace_path)

    explorer = LlmAgent(
        name="explorer",
        description="Read-only codebase and web researcher. Use for inspecting large unfamiliar repos or web docs.",
        mode="single_turn" if mode != "ask" else None,
        disallow_transfer_to_parent=(mode != "ask"),
        disallow_transfer_to_peers=(mode != "ask"),
        model=ADKRouterLlm(
            model="hyperagent/architect",
            role="ARCHITECT",
            agent_label="Explorer",
            profile_name=profile_name,
            session_id=session_id,
        ),
        instruction=_EXPLORER_INSTRUCTION + ws_ctx,
        tools=EXPLORER_TOOLS,
        before_tool_callback=before_tool_callback,
        after_tool_callback=after_tool_callback,
    )

    if mode == "ask":
        return explorer

    if mode == "plan":
        return LlmAgent(
            name="architect",
            description="Read-only Planner that inspects context and produces a structured implementation plan.",
            model=ADKRouterLlm(
                model="hyperagent/architect",
                role="ARCHITECT",
                agent_label="Architect",
                profile_name=profile_name,
                session_id=session_id,
            ),
            instruction=_ARCHITECT_INSTRUCTION + ws_ctx,
            tools=EXPLORER_TOOLS + [update_steps],
            output_key="plan",
            before_tool_callback=before_tool_callback,
            after_tool_callback=after_tool_callback,
        )

    architect = LlmAgent(
        name="architect",
        description="Planner and checklist manager. Use only for large multi-module planning and update_steps.",
        mode="single_turn",
        disallow_transfer_to_parent=True,
        disallow_transfer_to_peers=True,
        model=ADKRouterLlm(
            model="hyperagent/architect",
            role="ARCHITECT",
            agent_label="Architect",
            profile_name=profile_name,
            session_id=session_id,
        ),
        instruction=_ARCHITECT_INSTRUCTION + ws_ctx,
        tools=ARCHITECT_TOOLS,
        output_key="plan",
        before_tool_callback=before_tool_callback,
        after_tool_callback=after_tool_callback,
    )

    coder = LlmAgent(
        name="coder",
        description="Code editor specialist. Use only for large delegated multi-file implementations.",
        mode="single_turn",
        disallow_transfer_to_parent=True,
        disallow_transfer_to_peers=True,
        model=ADKRouterLlm(
            model="hyperagent/coder",
            role="CODER",
            agent_label="Coder",
            profile_name=profile_name,
            session_id=session_id,
        ),
        instruction=_CODER_INSTRUCTION + ws_ctx,
        tools=CODER_TOOLS,
        before_tool_callback=before_tool_callback,
        after_tool_callback=after_tool_callback,
    )

    sub_agents: list[LlmAgent] = [] if small_ws else [explorer, architect, coder]
    root_tools = list(EDIT_MODE_TOOLS)

    if mode == "agent":
        verifier = LlmAgent(
            name="verifier",
            description="Test and verification specialist. Use to run tests/linters via run_command and check git_diff.",
            mode="single_turn",
            disallow_transfer_to_parent=True,
            disallow_transfer_to_peers=True,
            model=ADKRouterLlm(
                model="hyperagent/self_correct",
                role="SELF_CORRECT",
                agent_label="Verifier",
                profile_name=profile_name,
                session_id=session_id,
            ),
            instruction=_VERIFIER_INSTRUCTION + ws_ctx,
            tools=VERIFIER_TOOLS,
            before_tool_callback=before_tool_callback,
            after_tool_callback=after_tool_callback,
        )
        if not small_ws:
            sub_agents.append(verifier)
        root_tools = list(AGENT_MODE_TOOLS)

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
    """Wrap the root agent in a resumable ADK App for tool confirmation pause/resume."""
    root = build_root_agent(
        mode=mode,
        profile_name=profile_name,
        workspace_path=workspace_path,
        session_id=session_id,
    )
    return App(
        name="hyperagent",
        root_agent=root,
        resumability_config=ResumabilityConfig(is_resumable=True),
    )
