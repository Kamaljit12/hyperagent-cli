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
)
from .llm_adapter import get_runtime

_DELEGATION_TOOLS = {"transfer_to_agent", "explorer", "architect", "coder", "verifier"}
_MAX_SEARCHES_PER_TURN = 6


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

    if tool.name == "search_code" and runtime is not None:
        s_key = (
            str(args.get("pattern", "")),
            str(args.get("sub_path", "") or ""),
            str(args.get("glob", "") or ""),
            bool(args.get("fixed_strings", False)),
        )
        if s_key in runtime.search_cache:
            cached = dict(runtime.search_cache[s_key])
            cached["note"] = "Duplicate search in this turn; use existing results or read/edit the target files directly."
            return cached
        runtime.search_count += 1
        if runtime.search_count > _MAX_SEARCHES_PER_TURN and runtime.read_cache:
            return {
                "hits": [],
                "note": (
                    f"Search limit ({_MAX_SEARCHES_PER_TURN}) reached for this turn. "
                    "You already read target files—proceed directly to editing with search_replace/create_file "
                    "or read remaining lines with read_file_lines."
                ),
            }

    workspace_path = str(state.get("workspace_path", ""))
    policy: ApprovalPolicy = state.get("approval_policy", "safe")  # type: ignore[assignment]
    allow_external = bool(state.get("allow_external_paths", False))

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
                if allow_external and workspace_path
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
        runtime.emit({
            "type": "tool_end",
            "name": tool.name,
            "args": dict(args),
            "modified": modified,
            "agent": tool_context.agent_name,
        })
    return None
