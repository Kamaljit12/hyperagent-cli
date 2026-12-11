"""
Async ADK tool wrappers around Hyper Agent's shared IDE tools.

All tools execute via asyncio.to_thread(execute_ide_tool, ...) so parallel
reads, searches, and web fetches run concurrently without blocking ADK's loop.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

from google.adk.tools.tool_context import ToolContext

from ..ide.tools_registry import execute_ide_tool
from .llm_adapter import discovery_cache_key, get_runtime


async def _exec_tool(name: str, args: dict[str, Any], tool_context: ToolContext) -> dict[str, Any]:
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

    rt = get_runtime(session_id)
    if name == "read_file_lines" and rt is not None:
        cache_key = (
            workspace_path,
            str(args.get("file_path", "")),
            int(args.get("start_line", 1)),
            int(args.get("end_line", 400)),
        )
        cached = rt.read_cache.get(cache_key)
        if cached is not None:
            return dict(cached)

    result_str, modified = await asyncio.to_thread(
        execute_ide_tool,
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
        if rt is not None:
            for k in [k for k in rt.read_cache if k[1] in modified]:
                rt.read_cache.pop(k, None)
            rt.search_cache.clear()

    if rt and tool_context.function_call_id:
        rt.last_modified_by_call[tool_context.function_call_id] = list(modified)

    try:
        parsed = json.loads(result_str)
        out = parsed if isinstance(parsed, dict) else {"result": parsed}
    except json.JSONDecodeError:
        out = {"output": result_str}

    if rt is not None and "error" not in out:
        if name == "read_file_lines":
            cache_key = (
                workspace_path,
                str(args.get("file_path", "")),
                int(args.get("start_line", 1)),
                int(args.get("end_line", 400)),
            )
            rt.read_cache[cache_key] = dict(out)
        else:
            d_key = discovery_cache_key(name, args)
            if d_key is not None:
                rt.search_cache[d_key] = dict(out)
    return out


async def list_files(
    tool_context: ToolContext,
    sub_path: str = "",
    max_depth: int = 4,
    pattern: str = "",
) -> dict[str, Any]:
    """List files/dirs in workspace, or match files by glob/substring via `pattern`."""
    args: dict[str, Any] = {"sub_path": sub_path, "max_depth": max_depth}
    if pattern:
        args["pattern"] = pattern
    return await _exec_tool("list_files", args, tool_context)


async def find_files(
    pattern: str,
    tool_context: ToolContext,
    sub_path: str = "",
) -> dict[str, Any]:
    """Find files matching a glob or filename substring pattern (e.g. '*.py', '*auth*')."""
    return await _exec_tool(
        "find_files",
        {"pattern": pattern, "sub_path": sub_path},
        tool_context,
    )


async def search_code(
    pattern: str,
    tool_context: ToolContext,
    sub_path: str = "",
    glob: str = "",
    fixed_strings: bool = False,
) -> dict[str, Any]:
    """Search repository files using ripgrep (optionally scoped to sub_path)."""
    args: dict[str, Any] = {"pattern": pattern, "fixed_strings": fixed_strings}
    if sub_path:
        args["sub_path"] = sub_path
    if glob:
        args["glob"] = glob
    return await _exec_tool("search_code", args, tool_context)


async def search_symbol(
    symbol: str,
    tool_context: ToolContext,
    language: str = "",
) -> dict[str, Any]:
    """Find function, class, interface, or type definitions by symbol name."""
    return await _exec_tool(
        "search_symbol",
        {"symbol": symbol, "language": language},
        tool_context,
    )


async def read_file_lines(
    file_path: str,
    tool_context: ToolContext,
    start_line: int = 1,
    end_line: int = 400,
) -> dict[str, Any]:
    """Read a line range from a file (1-indexed, inclusive)."""
    return await _exec_tool(
        "read_file_lines",
        {"file_path": file_path, "start_line": start_line, "end_line": end_line},
        tool_context,
    )


async def read_files(
    file_paths: list[str],
    tool_context: ToolContext,
    start_line: int = 1,
    end_line: int = 400,
) -> dict[str, Any]:
    """Read multiple files in one call (up to 8 files) instead of multiple read_file_lines turns."""
    return await _exec_tool(
        "read_files",
        {"file_paths": file_paths, "start_line": start_line, "end_line": end_line},
        tool_context,
    )


async def get_file_symbols(file_path: str, tool_context: ToolContext) -> dict[str, Any]:
    """Extract functions, classes, and line ranges from a source file via Tree-sitter."""
    return await _exec_tool("get_file_symbols", {"file_path": file_path}, tool_context)


async def get_repo_outline(
    tool_context: ToolContext,
    sub_path: str = "",
    max_files: int = 25,
) -> dict[str, Any]:
    """Get an AST outline of top-level functions and classes across source files in the repo."""
    return await _exec_tool(
        "get_repo_outline",
        {"sub_path": sub_path, "max_files": max_files},
        tool_context,
    )


async def git_status(tool_context: ToolContext) -> dict[str, Any]:
    """Inspect current git branch, staged/modified files, and untracked files."""
    return await _exec_tool("git_status", {}, tool_context)


async def git_log(tool_context: ToolContext, limit: int = 10) -> dict[str, Any]:
    """Inspect recent git commit messages and SHAs."""
    return await _exec_tool("git_log", {"limit": limit}, tool_context)


async def git_diff(tool_context: ToolContext) -> dict[str, Any]:
    """Inspect the current uncommitted git diff in the workspace."""
    return await _exec_tool("git_diff", {}, tool_context)


async def update_steps(steps: list[dict[str, str]], tool_context: ToolContext) -> dict[str, Any]:
    """Update the live task checklist shown to the user for multi-step tasks.

    Each step object must have 'title' (str) and 'status' ('pending'|'in_progress'|'done'|'failed').
    """
    return await _exec_tool("update_steps", {"steps": steps}, tool_context)


async def search_replace(
    file_path: str,
    tool_context: ToolContext,
    old_text: str = "",
    new_text: str = "",
    edits: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Replace unique text block(s) in an existing file.

    Pass either (old_text, new_text) or edits=[{"old_text": ..., "new_text": ...}, ...]
    to apply multiple changes atomically in one call. Validates syntax before writing.
    """
    args: dict[str, Any] = {"file_path": file_path}
    if edits is not None:
        args["edits"] = edits
    else:
        args["old_text"] = old_text
        args["new_text"] = new_text
    return await _exec_tool("search_replace", args, tool_context)


async def replace_lines(
    file_path: str,
    start_line: int,
    end_line: int,
    new_content: str,
    tool_context: ToolContext,
) -> dict[str, Any]:
    """Replace lines [start_line, end_line] (1-indexed, inclusive) in a file. Validates syntax."""
    return await _exec_tool(
        "replace_lines",
        {
            "file_path": file_path,
            "start_line": start_line,
            "end_line": end_line,
            "new_content": new_content,
        },
        tool_context,
    )


async def create_file(file_path: str, content: str, tool_context: ToolContext) -> dict[str, Any]:
    """Create or overwrite a file with complete content. Validates syntax before writing."""
    return await _exec_tool(
        "create_file",
        {"file_path": file_path, "content": content},
        tool_context,
    )


async def create_dir(dir_path: str, tool_context: ToolContext) -> dict[str, Any]:
    """Create a new directory (and missing parent directories) in the workspace."""
    return await _exec_tool("create_dir", {"dir_path": dir_path}, tool_context)


async def move_file(source_path: str, dest_path: str, tool_context: ToolContext) -> dict[str, Any]:
    """Move or rename a file or directory within the workspace."""
    return await _exec_tool(
        "move_file",
        {"source_path": source_path, "dest_path": dest_path},
        tool_context,
    )


async def delete_file(file_path: str, tool_context: ToolContext) -> dict[str, Any]:
    """Delete a file from the workspace (saves a .snap backup first)."""
    return await _exec_tool("delete_file", {"file_path": file_path}, tool_context)


async def verify_project(
    tool_context: ToolContext,
    commands: list[str] | None = None,
) -> dict[str, Any]:
    """Auto-detect and run project lint, typecheck, and test commands (pytest, ruff, npm test, tsc)."""
    args: dict[str, Any] = {}
    if commands:
        args["commands"] = commands
    return await _exec_tool("verify_project", args, tool_context)


async def run_command(
    command: str,
    tool_context: ToolContext,
    background: bool = False,
    timeout: int = 120,
) -> dict[str, Any]:
    """Run a shell command inside the workspace (background=True for servers; timeout up to 600s for installs)."""
    return await _exec_tool(
        "run_command",
        {"command": command, "background": background, "timeout": timeout},
        tool_context,
    )


async def stop_background_command(job_id: str, tool_context: ToolContext) -> dict[str, Any]:
    """Stop a previously started background server or command by its job_id."""
    return await _exec_tool("stop_background_command", {"job_id": job_id}, tool_context)


async def web_search(
    query: str,
    tool_context: ToolContext,
    max_results: int = 5,
) -> dict[str, Any]:
    """Search the web for documentation, library APIs, error fixes, or current info."""
    return await _exec_tool(
        "web_search",
        {"query": query, "max_results": max_results},
        tool_context,
    )


async def web_fetch(
    url: str,
    tool_context: ToolContext,
    max_chars: int = 8000,
) -> dict[str, Any]:
    """Fetch and extract readable text from a public http/https URL."""
    return await _exec_tool(
        "web_fetch",
        {"url": url, "max_chars": max_chars},
        tool_context,
    )


EXPLORER_TOOLS = [
    list_files,
    search_code,
    read_file_lines,
    read_files,
    get_file_symbols,
    git_status,
    git_log,
    git_diff,
    web_search,
    web_fetch,
]

ARCHITECT_TOOLS = [
    read_files,
    get_file_symbols,
    git_status,
    git_diff,
    update_steps,
]

CODER_TOOLS = [
    list_files,
    search_code,
    read_files,
    search_replace,
    create_file,
    create_dir,
    move_file,
    delete_file,
    update_steps,
]

VERIFIER_TOOLS = [
    verify_project,
    run_command,
    stop_background_command,
    git_status,
    git_diff,
    read_files,
    update_steps,
]

EDIT_MODE_TOOLS = [
    list_files,
    search_code,
    read_file_lines,
    read_files,
    get_file_symbols,
    git_status,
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

AGENT_MODE_TOOLS = EDIT_MODE_TOOLS + [verify_project, run_command, stop_background_command]

# Lean direct-execution toolbelt for HyperOrchestrator when sub-agents are also attached
ORCHESTRATOR_EDIT_TOOLS = [
    list_files,
    search_code,
    read_files,
    update_steps,
    search_replace,
    create_file,
    create_dir,
    move_file,
    delete_file,
    git_diff,
    web_search,
    web_fetch,
]

ORCHESTRATOR_AGENT_TOOLS = ORCHESTRATOR_EDIT_TOOLS + [
    verify_project,
    run_command,
    stop_background_command,
]
