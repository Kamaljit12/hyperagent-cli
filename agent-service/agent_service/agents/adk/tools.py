"""
ADK tool wrappers around Hyper Agent's shared IDE tools.

All 15 tools from tools_registry.py are preserved and executed via execute_ide_tool,
using ADK's ToolContext.state for workspace_path, allow_external_paths, and session_id.
"""

from __future__ import annotations

import json
from typing import Any

from google.adk.tools.tool_context import ToolContext

from ..ide.tools_registry import execute_ide_tool
from .llm_adapter import get_runtime


def _exec_tool(name: str, args: dict[str, Any], tool_context: ToolContext) -> dict[str, Any]:
    state = tool_context.state
    workspace_path = str(state.get("workspace_path", ""))
    allow_external = bool(state.get("allow_external_paths", False))
    session_id = str(state.get("session_id", ""))

    if name == "update_steps":
        steps = args.get("steps", [])
        state["steps"] = steps
        rt = get_runtime(session_id)
        if rt:
            rt.emit({"type": "steps_update", "steps": steps})

    result_str, modified = execute_ide_tool(
        workspace_path,
        name,
        args,
        allow_external_paths=allow_external,
        session_id=session_id,
    )

    if modified:
        changed = list(state.get("changed_files", []))
        for path in modified:
            if path not in changed:
                changed.append(path)
        state["changed_files"] = changed

    rt = get_runtime(session_id)
    if rt and tool_context.function_call_id:
        rt.last_modified_by_call[tool_context.function_call_id] = list(modified)

    try:
        parsed = json.loads(result_str)
        return parsed if isinstance(parsed, dict) else {"result": parsed}
    except json.JSONDecodeError:
        return {"output": result_str}


def list_files(
    tool_context: ToolContext,
    sub_path: str = "",
    max_depth: int = 4,
) -> dict[str, Any]:
    """List files and directories in the workspace (or an allowed path)."""
    return _exec_tool(
        "list_files",
        {"sub_path": sub_path, "max_depth": max_depth},
        tool_context,
    )


def search_code(
    pattern: str,
    tool_context: ToolContext,
    glob: str = "",
    fixed_strings: bool = False,
) -> dict[str, Any]:
    """Search repository files using ripgrep."""
    args: dict[str, Any] = {"pattern": pattern, "fixed_strings": fixed_strings}
    if glob:
        args["glob"] = glob
    return _exec_tool("search_code", args, tool_context)


def read_file_lines(
    file_path: str,
    tool_context: ToolContext,
    start_line: int = 1,
    end_line: int = 200,
) -> dict[str, Any]:
    """Read a line range from a file (1-indexed, inclusive)."""
    return _exec_tool(
        "read_file_lines",
        {"file_path": file_path, "start_line": start_line, "end_line": end_line},
        tool_context,
    )


def get_file_symbols(file_path: str, tool_context: ToolContext) -> dict[str, Any]:
    """Extract functions, classes, and line ranges from a source file via Tree-sitter."""
    return _exec_tool("get_file_symbols", {"file_path": file_path}, tool_context)


def git_diff(tool_context: ToolContext) -> dict[str, Any]:
    """Inspect the current uncommitted git diff in the workspace."""
    return _exec_tool("git_diff", {}, tool_context)


def update_steps(steps: list[dict[str, str]], tool_context: ToolContext) -> dict[str, Any]:
    """Update the live task checklist shown to the user for multi-step tasks.

    Each step object must have 'title' (str) and 'status' ('pending'|'in_progress'|'done'|'failed').
    """
    return _exec_tool("update_steps", {"steps": steps}, tool_context)


def search_replace(
    file_path: str,
    old_text: str,
    new_text: str,
    tool_context: ToolContext,
) -> dict[str, Any]:
    """Replace a unique text block in an existing file. Validates syntax before writing."""
    return _exec_tool(
        "search_replace",
        {"file_path": file_path, "old_text": old_text, "new_text": new_text},
        tool_context,
    )


def create_file(file_path: str, content: str, tool_context: ToolContext) -> dict[str, Any]:
    """Create or overwrite a file with complete content. Validates syntax before writing."""
    return _exec_tool(
        "create_file",
        {"file_path": file_path, "content": content},
        tool_context,
    )


def create_dir(dir_path: str, tool_context: ToolContext) -> dict[str, Any]:
    """Create a new directory (and missing parent directories) in the workspace."""
    return _exec_tool("create_dir", {"dir_path": dir_path}, tool_context)


def move_file(source_path: str, dest_path: str, tool_context: ToolContext) -> dict[str, Any]:
    """Move or rename a file or directory within the workspace."""
    return _exec_tool(
        "move_file",
        {"source_path": source_path, "dest_path": dest_path},
        tool_context,
    )


def delete_file(file_path: str, tool_context: ToolContext) -> dict[str, Any]:
    """Delete a file from the workspace (saves a .snap backup first)."""
    return _exec_tool("delete_file", {"file_path": file_path}, tool_context)


def run_command(
    command: str,
    tool_context: ToolContext,
    background: bool = False,
) -> dict[str, Any]:
    """Run a shell command inside the workspace. Set background=True for dev servers."""
    return _exec_tool(
        "run_command",
        {"command": command, "background": background},
        tool_context,
    )


def stop_background_command(job_id: str, tool_context: ToolContext) -> dict[str, Any]:
    """Stop a previously started background server or command by its job_id."""
    return _exec_tool("stop_background_command", {"job_id": job_id}, tool_context)


def web_search(
    query: str,
    tool_context: ToolContext,
    max_results: int = 5,
) -> dict[str, Any]:
    """Search the web for documentation, library APIs, error fixes, or current info."""
    return _exec_tool(
        "web_search",
        {"query": query, "max_results": max_results},
        tool_context,
    )


def web_fetch(
    url: str,
    tool_context: ToolContext,
    max_chars: int = 8000,
) -> dict[str, Any]:
    """Fetch and extract readable text from a public http/https URL."""
    return _exec_tool(
        "web_fetch",
        {"url": url, "max_chars": max_chars},
        tool_context,
    )


EXPLORER_TOOLS = [
    list_files,
    search_code,
    read_file_lines,
    get_file_symbols,
    git_diff,
    web_search,
    web_fetch,
]

ARCHITECT_TOOLS = EXPLORER_TOOLS + [update_steps]

CODER_TOOLS = [
    list_files,
    search_code,
    read_file_lines,
    get_file_symbols,
    search_replace,
    create_file,
    create_dir,
    move_file,
    delete_file,
    update_steps,
]

VERIFIER_TOOLS = [
    run_command,
    stop_background_command,
    git_diff,
    read_file_lines,
    search_code,
    list_files,
    update_steps,
]

EDIT_MODE_TOOLS = [
    list_files,
    search_code,
    read_file_lines,
    get_file_symbols,
    git_diff,
    web_search,
    web_fetch,
    update_steps,
    search_replace,
    create_file,
    create_dir,
    move_file,
    delete_file,
]

AGENT_MODE_TOOLS = EDIT_MODE_TOOLS + [run_command, stop_background_command]
