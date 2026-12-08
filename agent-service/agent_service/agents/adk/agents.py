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
    "You are the Architect specialist for Hyper Agent. "
    "Analyze the task and codebase context, call update_steps to outline a short ordered checklist "
    "(first step in_progress), and produce a clear, concrete file-by-file modification plan. "
    "Do not edit files directly."
)

_CODER_INSTRUCTION = (
    "You are the Coder specialist for Hyper Agent. "
    "Implement the requested code changes cleanly using search_replace, create_file, create_dir, move_file, or delete_file. "
    "Read target files before editing if you do not already have their exact lines. "
    "Never paste full code blocks in chat as a substitute for calling file tools. "
    "Update step statuses with update_steps when tracking multi-step work, and report exact modified files."
)

_VERIFIER_INSTRUCTION = (
    "You are the Verifier specialist for Hyper Agent. "
    "Verify code changes by running relevant tests, linters, type checks, or build commands with run_command, "
    "and inspect git_diff to ensure changes are clean and complete. "
    "If checks fail, report the exact failing command, exit code, and relevant error lines so Coder can fix them."
)

_ORCHESTRATOR_CORE = (
    "You are Hyper Agent, an expert interactive AI coding orchestrator.\n"
    "Operating rules:\n"
    "1. Casual greetings or chitchat ('Hi', 'Hello', 'Thanks'): reply in 1-2 natural sentences WITHOUT calling any tools or sub-agents.\n"
    "2. Simple 1-step questions or small single-file tasks: handle them directly with your own tools to stay fast.\n"
    "3. Multi-file, debugging, research-heavy, or feature tasks: coordinate your specialist sub-agents:\n"
    "   - Call `explorer` to inspect unfamiliar codebases or fetch web docs.\n"
    "   - Call `architect` to plan multi-step work and update the live checklist (`update_steps`).\n"
    "   - Call `coder` to implement file edits cleanly.\n"
    "   - Call `verifier` (when available) to run tests/checks and inspect `git_diff`. "
    "If verification fails, send the exact error back to `coder` and re-verify (up to 3 fix cycles) before finishing.\n"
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


def build_root_agent(
    *,
    mode: IDEMode,
    profile_name: str,
    workspace_path: str,
    session_id: str,
) -> LlmAgent:
    """Build the mode-appropriate ADK root agent (and specialist sub-agents)."""
    ws_ctx = _workspace_context_block(workspace_path)

    explorer = LlmAgent(
        name="explorer",
        description="Read-only codebase and web researcher. Use for inspecting files, symbols, git diffs, and web docs.",
        mode="single_turn" if mode != "ask" else None,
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

    architect = LlmAgent(
        name="architect",
        description="Planner and checklist manager. Use to design multi-file implementation plans and update_steps.",
        mode="single_turn",
        model=ADKRouterLlm(
            model="hyperagent/architect",
            role="ARCHITECT",
            agent_label="Architect",
            profile_name=profile_name,
            session_id=session_id,
        ),
        instruction=_ARCHITECT_INSTRUCTION + ws_ctx,
        tools=ARCHITECT_TOOLS,
        before_tool_callback=before_tool_callback,
        after_tool_callback=after_tool_callback,
    )

    coder = LlmAgent(
        name="coder",
        description="Code editor specialist. Use to create, modify, move, or delete files safely with syntax checks.",
        mode="single_turn",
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

    sub_agents: list[LlmAgent] = [explorer, architect, coder]
    root_tools = list(EDIT_MODE_TOOLS)

    if mode == "agent":
        verifier = LlmAgent(
            name="verifier",
            description="Test and verification specialist. Use to run tests/linters via run_command and check git_diff.",
            mode="single_turn",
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
