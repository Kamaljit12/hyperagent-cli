"""
ADK tool callbacks for approval gating, argument validation, and CLI/Web IDE events.
"""

from __future__ import annotations

from typing import Any, Optional

from google.adk.agents.context import Context
from google.adk.tools.base_tool import BaseTool

from ..ide.tools_registry import (
    ApprovalPolicy,
    is_outside_workspace,
    requires_approval,
    validate_write_tool_call,
)
from .llm_adapter import discovery_cache_key, get_runtime

_DELEGATION_TOOLS = {"transfer_to_agent", "explorer", "architect", "coder", "verifier"}
_MAX_SEARCHES_PER_TURN = 6
_SEARCH_COUNTED_TOOLS = {"search_code", "search_symbol", "find_files"}


def before_tool_callback(
    tool: BaseTool,
    args: dict[str, Any],
    tool_context: Context,
) -> Optional[dict[str, Any]]:
    """Enforce cancellation, strict JSON args, search-loop guard, approval policies, and emit tool_start."""
    state = tool_context.state
    session_id = str(state.get("session_id", ""))
    runtime = get_runtime(session_id)

    if runtime and runtime.cancel_event.is_set():
        runtime.error_status = "canceled"
        runtime.error_message = "Stopped by user."
        return {"error": "Stopped by user."}

    if "__parse_error__" in args:
        err = str(args.pop("__parse_error__"))
        return {"error": err}

    if tool.name in _DELEGATION_TOOLS:
        if runtime:
            runtime.emit({
                "type": "agent_delegate",
                "agent": tool.name,
                "request": str(args.get("request", ""))[:200],
            })
        return None

    if runtime is not None:
        cache_key = discovery_cache_key(tool.name, args)
        if cache_key is not None:
            if cache_key in runtime.search_cache:
                cached = dict(runtime.search_cache[cache_key])
                cached["note"] = (
                    f"Duplicate {tool.name} call in this turn; reuse earlier results or read/edit target files."
                )
                return cached
            if tool.name in _SEARCH_COUNTED_TOOLS:
                runtime.search_count += 1
                if runtime.search_count > _MAX_SEARCHES_PER_TURN:
                    empty_key = "files" if tool.name == "find_files" else "hits"
                    return {
                        empty_key: [],
                        "note": (
                            f"Search limit ({_MAX_SEARCHES_PER_TURN}) reached for this turn. "
                            "Proceed directly to reading target files with read_files/read_file_lines or editing."
                        ),
                    }

    workspace_path = str(state.get("workspace_path", ""))
    policy: ApprovalPolicy = state.get("approval_policy", "safe")  # type: ignore[assignment]
    allow_external = bool(state.get("allow_external_paths", False))

    # Dry-run write tools before pausing for approval so broken/no-op edits self-correct immediately
    if tool_context.tool_confirmation is None:
        write_err = validate_write_tool_call(
            workspace_path,
            tool.name,
            args,
            allow_external_paths=allow_external,
        )
        if write_err:
            return {"error": write_err}

    if requires_approval(
        tool.name,
        policy,
        workspace_path=workspace_path,
        args=args,
        allow_external_paths=allow_external,
    ):
        confirmation = tool_context.tool_confirmation
        if confirmation is None:
            outside = (
                is_outside_workspace(workspace_path, tool.name, args)
                if (allow_external or tool.name == "run_command") and workspace_path
                else None
            )
            item: dict[str, Any] = {
                "id": tool_context.function_call_id or "",
                "name": tool.name,
                "arguments": dict(args),
            }
            if outside:
                item["outside_workspace"] = outside
            if runtime:
                runtime.pending_tool_calls.append(item)
            tool_context.request_confirmation(
                hint=f"Approval required for {tool.name}",
                payload=item,
            )
            return {"pending_confirmation": True, "tool": tool.name}

        if not confirmation.confirmed:
            feedback = ""
            if isinstance(confirmation.payload, dict):
                feedback = str(confirmation.payload.get("feedback", "") or "")
            return {
                "rejected": True,
                "reason": feedback or "User rejected the proposed tool execution.",
            }

    if runtime:
        runtime.emit({
            "type": "tool_start",
            "name": tool.name,
            "args": dict(args),
            "agent": tool_context.agent_name,
        })
    return None


def after_tool_callback(
    tool: BaseTool,
    args: dict[str, Any],
    tool_context: Context,
    tool_response: dict[str, Any],
) -> Optional[dict[str, Any]]:
    """Emit tool_end events with modified file list for the CLI/Web IDE display."""
    if tool.name in _DELEGATION_TOOLS:
        return None
    if isinstance(tool_response, dict) and tool_response.get("pending_confirmation"):
        return None

    session_id = str(tool_context.state.get("session_id", ""))
    runtime = get_runtime(session_id)
    if runtime:
        fc_id = tool_context.function_call_id or ""
        modified = runtime.last_modified_by_call.pop(fc_id, [])
        if modified and tool.name in {"create_file", "create_dir", "move_file", "delete_file"}:
            from .agents import invalidate_workspace_cache

            invalidate_workspace_cache(str(tool_context.state.get("workspace_path", "")))
        err_msg = ""
        if isinstance(tool_response, dict) and tool_response.get("error"):
            err_msg = str(tool_response["error"]).splitlines()[0][:240]
        runtime.emit({
            "type": "tool_end",
            "name": tool.name,
            "args": dict(args),
            "modified": modified,
            "error": err_msg,
            "agent": tool_context.agent_name,
        })
    return None
