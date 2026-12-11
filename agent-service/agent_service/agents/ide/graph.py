"""
Interactive IDE coding agent LangGraph workflow.

Graph:
  agent_llm ──(no tool calls)──▶ END
      │
      │ (has tool calls)
      ▼
  approval_gate (interrupt() if policy requires approval)
      │
      ├──(approved)──▶ execute_tools ──▶ agent_llm
      └──(rejected)──▶ agent_llm (with rejection feedback)
"""

import asyncio
import base64
import json
import logging
import mimetypes
import platform
import re
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from ...checkpointer import get_checkpointer
from ...config import settings
from ...llm import BudgetExceededError, LLMRouter, RunBudget
from ...llm.profile_store import get_or_fallback
from ...schemas.state import get_budget
from .tools_registry import (
    ApprovalPolicy,
    IDEMode,
    execute_ide_tool,
    is_outside_workspace,
    requires_approval,
    tools_for_mode,
)

log = logging.getLogger(__name__)

_router = LLMRouter()
_MAX_TURNS_PER_PROMPT = 15
_event_hooks: dict[str, Callable[[dict], None]] = {}
_cancel_flags: dict[str, threading.Event] = {}


def request_ide_cancel(session_id: str) -> None:
    """Signal an active IDE agent turn to stop at the next node boundary."""
    ev = _cancel_flags.setdefault(session_id, threading.Event())
    ev.set()


def _is_cancelled(session_id: str) -> bool:
    ev = _cancel_flags.get(session_id)
    return bool(ev and ev.is_set())

_SYSTEM_PROMPT = (
    "You are Hyper Agent, an expert interactive AI coding assistant. "
    "You have direct access to tools (list_files, search_code, read_file_lines, get_file_symbols, "
    "git_diff, search_replace, create_file, create_dir, move_file, delete_file, run_command, stop_background_command, web_search, web_fetch, update_steps). "
    "If the user sends a casual greeting or chitchat (such as 'Hi', 'Hii', 'Hello', 'Hey', 'Thanks', 'How are you?'), "
    "reply briefly and naturally in 1-2 sentences WITHOUT calling any tools or inspecting the project or code. "
    "Only invoke tools when the user asks a question or task about the codebase, files, commands, or external/current info. "
    "Use web_search(query) when you need up-to-date documentation, news, library APIs, error fixes, or current info. "
    "When web_search returns URLs and the user needs detailed information (like news summaries or docs), "
    "ALWAYS call web_fetch(url) on 1-3 relevant URLs to read the actual page content and give a detailed answer—NEVER tell the user to visit links themselves. "
    "If the user asks about files or folders OUTSIDE the workspace (such as Desktop, Downloads, Documents, "
    "or any path like ~/Desktop or C:\\Users\\...), NEVER answer from Workspace Files—ALWAYS call "
    "list_files(sub_path='Desktop') (or the full path / read_file_lines / search_code); the system will "
    "automatically prompt the user for permission to access that external path. "
    "When a task requires workspace inspection or changes, invoke tools directly yourself—NEVER ask the user to run a tool or command for you. "
    "When the user asks to run/start/preview the app, NEVER ask which file or command to run: "
    "inspect Workspace Files to detect the project type (e.g. index.html -> `python -m http.server 3001` in its folder, "
    "package.json -> `npm run dev`, main.py/app.py -> `python ...` or `uvicorn ...`). "
    "Do NOT run netstat, nc, lsof, or powershell to check ports first—just start the server directly with run_command(background=true), "
    "and if a port is busy, retry once on another port. "
    "NEVER invent or guess filenames (like file1.txt); ALWAYS use exact filenames from Workspace Files or call list_files first. "
    "Complete the full user request before stopping (for example, if asked to move files into a new directory, create the directory AND move all requested files with move_file). "
    "Understand the user's request first: for simple questions or 1-step lookups, answer directly without a checklist. "
    "For multi-step coding, debugging, or testing tasks, call update_steps to outline a short plan (first step in_progress), "
    "then execute edits (create_file / search_replace), run tests/checks (run_command), review changes (git_diff), "
    "and update steps to done as you progress. "
    "When creating or editing files, ALWAYS call create_file or search_replace instead of pasting code blocks in chat. "
    "Never guess file contents or symbol names—read them first. "
    "Keep your final reply concise and well-structured in clean plain text or Markdown—never wrap it in JSON."
)


def _workspace_snapshot(workspace_path: str) -> str:
    from ...tools import list_files

    try:
        entries = list_files(workspace_path, max_depth=2, max_results=60)
        if not entries:
            return "\nWorkspace Files: (empty)"
        lines = [f"  - {e['path']}{'/' if e['type'] == 'dir' else ''}" for e in entries]
        return "\nWorkspace Files:\n" + "\n".join(lines)
    except Exception:
        return ""


def _build_system_prompt(workspace_path: str) -> str:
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
    return (
        _SYSTEM_PROMPT
        + env_line
        + _workspace_snapshot(workspace_path)
        + _load_project_instructions(workspace_path)
    )


def _extract_text_tool_calls(content: str, allowed_names: set[str]) -> list[dict]:
    """Fallback parser for local models that emit JSON tool call(s) (single, array, or NDJSON) in plain text."""
    if not content:
        return []

    decoder = json.JSONDecoder()
    calls: list[dict] = []
    idx = 0
    n = len(content)

    while idx < n:
        next_obj = content.find("{", idx)
        next_arr = content.find("[", idx)
        starts = [p for p in (next_obj, next_arr) if p != -1]
        if not starts:
            break
        start = min(starts)
        try:
            parsed, end = decoder.raw_decode(content, start)
        except json.JSONDecodeError:
            idx = start + 1
            continue

        items = parsed if isinstance(parsed, list) else [parsed]
        for obj in items:
            if not isinstance(obj, dict):
                continue
            name = obj.get("name") or obj.get("tool")
            args = obj.get("arguments") if "arguments" in obj else obj.get("args", {})
            if name in allowed_names and isinstance(args, dict):
                calls.append({
                    "id": f"text_call_{len(calls)}",
                    "type": "function",
                    "function": {
                        "name": name,
                        "arguments": json.dumps(args),
                    },
                })
        idx = end

    return calls


def _emit(session_id: str, event: dict) -> None:
    cb = _event_hooks.get(session_id)
    if cb:
        try:
            cb(event)
        except Exception:
            pass


def _load_project_instructions(workspace_path: str) -> str:
    for fname in ("HYPERAGENT.md", "CLAUDE.md"):
        p = Path(workspace_path) / fname
        if p.is_file():
            try:
                text = p.read_text(encoding="utf-8", errors="ignore")[:6000]
                return f"\n\nProject instructions ({fname}):\n{text}"
            except OSError:
                pass
    return ""


_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif"}


def _extract_mentions_and_images(
    workspace_path: str,
    prompt: str,
    images: Optional[list[dict]] = None,
) -> tuple[str, list[dict]]:
    """Expand @file:<path>, @dir:<path>, and @<path> references and collect any attached images."""
    from ...tools import list_files, read_file, safe_repo_path

    attached_images: list[dict] = list(images or [])
    matches = re.findall(r"@(?:(file|dir):)?([A-Za-z0-9_.\-/\\]+)", prompt)
    if not matches:
        return prompt, attached_images

    blocks = []
    seen: set[tuple[str, str]] = set()
    for kind, rel in matches[:8]:
        key = (kind or "", rel)
        if key in seen:
            continue
        seen.add(key)
        try:
            fp = safe_repo_path(workspace_path, rel)
            if kind == "dir" or (not kind and fp.is_dir()):
                if fp.is_dir():
                    entries = list_files(workspace_path, sub_path=rel, max_depth=3, max_results=80)
                    tree = "\n".join(
                        f"  - {e['path']}{'/' if e['type'] == 'dir' else ''}" for e in entries
                    ) or "  (empty directory)"
                    blocks.append(f"--- @dir:{rel} ---\n{tree}")
            elif fp.is_file():
                if fp.suffix.lower() in _IMAGE_EXTS:
                    raw = fp.read_bytes()
                    if len(raw) <= 10 * 1024 * 1024:
                        mime = mimetypes.guess_type(fp.name)[0] or "image/png"
                        attached_images.append({
                            "mime_type": mime,
                            "data_b64": base64.b64encode(raw).decode("ascii"),
                            "label": rel,
                        })
                else:
                    blocks.append(f"--- @{rel} ---\n{read_file(fp)[:4000]}")
        except Exception:
            continue

    if not blocks:
        return prompt, attached_images
    return f"{prompt}\n\nReferenced files:\n" + "\n\n".join(blocks), attached_images


def _expand_inline_mentions(workspace_path: str, prompt: str) -> str:
    """Attach contents of any @path/to/file or @dir:path references found in the prompt."""
    expanded, _ = _extract_mentions_and_images(workspace_path, prompt)
    return expanded


def _resolve_budget(profile_name: str) -> RunBudget:
    profile = get_or_fallback(profile_name)
    if profile and profile.budget:
        return RunBudget(
            max_tokens=profile.budget.max_tokens,
            max_usd=profile.budget.max_usd,
            max_wallclock_seconds=profile.budget.max_wallclock_seconds,
            max_retries=profile.budget.max_retries,
        )
    return RunBudget(
        max_tokens=settings.run_max_tokens,
        max_usd=settings.run_max_usd,
        max_wallclock_seconds=settings.run_max_wallclock_seconds,
        max_retries=settings.run_max_retries,
    )


def _parse_args(raw_args: str | dict) -> dict:
    if isinstance(raw_args, dict):
        return raw_args
    try:
        return json.loads(raw_args or "{}")
    except json.JSONDecodeError:
        return {}


def node_agent_llm(state: dict) -> dict:
    session_id = state.get("session_id", "")
    if _is_cancelled(session_id):
        return {**state, "pending_tool_calls": [], "status": "canceled", "error_message": "Stopped by user."}

    mode: IDEMode = state.get("mode", "agent")
    budget = get_budget(state)
    messages: list[dict] = list(state.get("messages", []))
    iterations = int(state.get("iterations", 0))

    if iterations >= _MAX_TURNS_PER_PROMPT:
        messages.append({
            "role": "assistant",
            "content": "Stopped: reached maximum tool iterations for this prompt.",
        })
        return {**state, "messages": messages, "pending_tool_calls": [], "status": "completed"}

    if not messages or messages[0].get("role") != "system":
        sys_content = _build_system_prompt(state.get("workspace_path", ""))
        messages.insert(0, {"role": "system", "content": sys_content})

    role = "ARCHITECT" if mode in ("ask", "plan") else "CODER"
    tools = tools_for_mode(mode)
    session_id = state.get("session_id", "")
    _emit(session_id, {"type": "llm_start", "role": role})

    on_token = None
    if session_id in _event_hooks:
        on_token = lambda tok: _emit(session_id, {"type": "token", "content": tok})

    try:
        resp = asyncio.run(
            _router.complete_with_tools(
                role=role,
                messages=messages,
                tools=tools,
                budget=budget,
                profile_name=state.get("llm_profile", "default"),
                on_token=on_token,
            )
        )
    except BudgetExceededError as exc:
        _emit(session_id, {"type": "llm_end"})
        return {
            **state,
            "pending_tool_calls": [],
            "status": "budget_exceeded",
            "error_message": str(exc),
        }
    except Exception as exc:
        _emit(session_id, {"type": "llm_end"})
        log.error("[ide:%s] LLM call failed: %s", state.get("session_id"), exc)
        return {
            **state,
            "pending_tool_calls": [],
            "status": "failed",
            "error_message": str(exc),
        }

    _emit(session_id, {"type": "llm_end"})

    tool_calls = list(resp.tool_calls or [])
    if not tool_calls and tools:
        allowed_names = {t["function"]["name"] for t in tools}
        tool_calls = _extract_text_tool_calls(resp.content, allowed_names)

    assistant_msg: dict[str, Any] = {"role": "assistant", "content": resp.content}
    if tool_calls:
        assistant_msg["tool_calls"] = tool_calls
    messages.append(assistant_msg)

    llm_calls = list(state.get("llm_calls", []))
    llm_calls.append(resp.trace(role).model_dump())

    return {
        **state,
        "messages": messages,
        "pending_tool_calls": tool_calls,
        "budget": budget.model_dump(),
        "llm_calls": llm_calls,
        "iterations": iterations + 1,
        "status": "tool_pending" if tool_calls else "completed",
    }


def _route_after_llm(state: dict) -> str:
    if state.get("status") in ("failed", "budget_exceeded", "canceled"):
        return "done"
    if state.get("pending_tool_calls"):
        return "approval_gate"
    return "done"


def node_approval_gate(state: dict) -> dict:
    pending: list[dict] = state.get("pending_tool_calls", [])
    policy: ApprovalPolicy = state.get("approval_policy", "safe")
    workspace_path = state.get("workspace_path", "")
    allow_external = bool(state.get("allow_external_paths", False))

    needs_confirm = []
    for tc in pending:
        name = tc.get("function", {}).get("name", "")
        args = _parse_args(tc.get("function", {}).get("arguments", "{}"))
        if requires_approval(
            name,
            policy,
            workspace_path=workspace_path,
            args=args,
            allow_external_paths=allow_external,
        ):
            outside = (
                is_outside_workspace(workspace_path, name, args)
                if allow_external and workspace_path
                else None
            )
            item = {
                "id": tc.get("id", ""),
                "name": name,
                "arguments": args,
            }
            if outside:
                item["outside_workspace"] = outside
            needs_confirm.append(item)

    if not needs_confirm:
        return {**state, "approval_decision": "approve", "approval_feedback": ""}

    # Pause graph execution until the client calls /approve or sends WS approve
    decision_payload = interrupt({
        "type": "approval_required",
        "session_id": state.get("session_id"),
        "tool_calls": needs_confirm,
    })

    if isinstance(decision_payload, dict):
        decision = decision_payload.get("decision", "reject")
        feedback = decision_payload.get("feedback", "")
    else:
        decision = str(decision_payload or "reject")
        feedback = ""

    return {**state, "approval_decision": decision, "approval_feedback": feedback}


def _route_after_approval(state: dict) -> str:
    return "execute_tools" if state.get("approval_decision") == "approve" else "reject_tools"


def node_reject_tools(state: dict) -> dict:
    messages: list[dict] = list(state.get("messages", []))
    pending: list[dict] = state.get("pending_tool_calls", [])
    feedback = state.get("approval_feedback") or "User rejected the proposed tool execution."

    for tc in pending:
        messages.append({
            "role": "tool",
            "tool_call_id": tc.get("id", ""),
            "content": json.dumps({"rejected": True, "reason": feedback}),
        })

    return {**state, "messages": messages, "pending_tool_calls": [], "status": "running"}


def node_execute_tools(state: dict) -> dict:
    session_id = state.get("session_id", "")
    if _is_cancelled(session_id):
        return {**state, "pending_tool_calls": [], "status": "canceled", "error_message": "Stopped by user."}

    workspace_path = state["workspace_path"]
    allow_external = bool(state.get("allow_external_paths", False))
    messages: list[dict] = list(state.get("messages", []))
    pending: list[dict] = state.get("pending_tool_calls", [])
    changed_files: list[str] = list(state.get("changed_files", []))
    steps: list[dict] = list(state.get("steps", []))

    for tc in pending:
        name = tc.get("function", {}).get("name", "")
        args = _parse_args(tc.get("function", {}).get("arguments", "{}"))
        if name == "update_steps":
            steps = args.get("steps", [])
            _emit(session_id, {"type": "steps_update", "steps": steps})
        _emit(session_id, {"type": "tool_start", "name": name, "args": args})
        result_str, modified = execute_ide_tool(
            workspace_path,
            name,
            args,
            allow_external_paths=allow_external,
            session_id=session_id,
        )
        _emit(session_id, {"type": "tool_end", "name": name, "args": args, "modified": modified})
        for f in modified:
            if f not in changed_files:
                changed_files.append(f)
        messages.append({
            "role": "tool",
            "tool_call_id": tc.get("id", ""),
            "content": result_str,
        })

    return {
        **state,
        "messages": messages,
        "pending_tool_calls": [],
        "changed_files": changed_files,
        "steps": steps,
        "status": "running",
    }


def _build_ide_graph():
    graph = StateGraph(dict)
    graph.add_node("agent_llm", node_agent_llm)
    graph.add_node("approval_gate", node_approval_gate)
    graph.add_node("execute_tools", node_execute_tools)
    graph.add_node("reject_tools", node_reject_tools)

    graph.add_edge(START, "agent_llm")
    graph.add_conditional_edges(
        "agent_llm",
        _route_after_llm,
        {"approval_gate": "approval_gate", "done": END},
    )
    graph.add_conditional_edges(
        "approval_gate",
        _route_after_approval,
        {"execute_tools": "execute_tools", "reject_tools": "reject_tools"},
    )
    graph.add_edge("execute_tools", "agent_llm")
    graph.add_edge("reject_tools", "agent_llm")

    return graph.compile(checkpointer=get_checkpointer())


_ide_graph = _build_ide_graph()


def _estimate_context_limit(llm_profile: str, mode: IDEMode = "agent") -> int:
    try:
        import litellm
        prof = get_or_fallback(llm_profile)
        role = "ARCHITECT" if mode in ("ask", "plan") else "CODER"
        if prof and role in prof.roles:
            cfg = prof.roles[role]
            info = litellm.get_model_info(cfg.litellm_model())
            max_in = info.get("max_input_tokens") or info.get("max_tokens")
            if isinstance(max_in, int) and max_in > 0:
                return max_in
    except Exception:
        pass
    return 32768


def _compute_context_info(messages: list[dict], llm_calls: list[dict], llm_profile: str, mode: IDEMode = "agent") -> dict:
    limit = _estimate_context_limit(llm_profile, mode)
    last_prompt = 0
    last_completion = 0
    if llm_calls:
        last = llm_calls[-1]
        last_prompt = int(last.get("prompt_tokens", 0) or 0)
        last_completion = int(last.get("completion_tokens", 0) or 0)
    used = last_prompt + last_completion
    if used == 0 and messages:
        # Approximate ~4 chars per token before the first recorded call
        used = sum(len(str(m.get("content", ""))) for m in messages) // 4
    pct = min(100, round((used / max(limit, 1)) * 100))
    return {
        "context_tokens": used,
        "context_limit": limit,
        "context_pct": pct,
        "needs_compact": pct >= 75,
        "message_count": len(messages),
    }


def _format_graph_result(result: dict, config: dict) -> dict:
    snapshot = _ide_graph.get_state(config)
    interrupted = bool(snapshot and snapshot.next and snapshot.tasks and snapshot.tasks[0].interrupts)
    pending_approval = None
    if interrupted:
        pending_approval = snapshot.tasks[0].interrupts[0].value

    messages = result.get("messages", [])
    last_assistant = next(
        (m.get("content", "") for m in reversed(messages) if m.get("role") == "assistant" and m.get("content")),
        "",
    )
    budget = get_budget(result) if "budget" in result else None
    context = _compute_context_info(
        messages,
        result.get("llm_calls", []),
        result.get("llm_profile", "default"),
        result.get("mode", "agent"),
    )
    return {
        "status": "approval_required" if interrupted else result.get("status", "completed"),
        "reply": last_assistant,
        "changed_files": result.get("changed_files", []),
        "steps": result.get("steps", []),
        "pending_approval": pending_approval,
        "budget": budget.summary() if budget else None,
        "context": context,
        "error_message": result.get("error_message"),
    }


def run_ide_turn(
    session_id: str,
    workspace_path: str,
    prompt: str,
    *,
    mode: IDEMode = "agent",
    approval_policy: ApprovalPolicy = "safe",
    llm_profile: str = "default",
    context_prefix: str = "",
    allow_external_paths: bool = False,
    on_event: Optional[Callable[[dict], None]] = None,
    images: Optional[list[dict]] = None,
) -> dict:
    """Run one interactive user prompt on the IDE session graph."""
    config = {"configurable": {"thread_id": f"ide-{session_id}"}}
    existing = _ide_graph.get_state(config)

    expanded_prompt, all_images = _extract_mentions_and_images(workspace_path, prompt, images)
    if all_images:
        from ...llm.vision import describe_images_if_needed

        vision_note, all_images = describe_images_if_needed(
            all_images, llm_profile, prompt, on_event=on_event
        )
        if vision_note:
            expanded_prompt = f"{expanded_prompt}\n\n{vision_note}".strip()
    user_text = f"{context_prefix}\n\n{expanded_prompt}".strip() if context_prefix else expanded_prompt
    if all_images:
        user_content: str | list[dict] = [
            {"type": "text", "text": user_text},
            *[
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{img.get('mime_type', 'image/png')};base64,{img['data_b64']}"},
                }
                for img in all_images
                if img.get("data_b64")
            ],
        ]
    else:
        user_content = user_text

    if existing and existing.values:
        prev = dict(existing.values)
        session_started_at = prev.get("session_started_at") or time.time()
        if (time.time() - float(session_started_at)) >= 86400:
            log.info("[ide:%s] Session expired (>24h); resetting session automatically.", session_id)
            delete_checkpoint(f"ide-{session_id}")
            existing = None

    if existing and existing.values:
        prev = dict(existing.values)
        messages = list(prev.get("messages", []))
        # Auto-compact if context usage is critical (>= 90%) and history is long enough
        ctx_info = _compute_context_info(messages, prev.get("llm_calls", []), llm_profile, mode)
        if ctx_info["context_pct"] >= 90 and len(messages) > 6:
            try:
                compact_ide_session(session_id, llm_profile=llm_profile)
                refreshed = _ide_graph.get_state(config)
                if refreshed and refreshed.values:
                    prev = dict(refreshed.values)
                    messages = list(prev.get("messages", []))
            except Exception as exc:
                log.warning("[ide:%s] Auto-compact skipped: %s", session_id, exc)
        fresh_budget = _resolve_budget(llm_profile)
        budget = get_budget(prev) if "budget" in prev else fresh_budget
        budget.begin_new_turn(fresh_limits=fresh_budget, min_wallclock_seconds=86400)
        session_started_at = prev.get("session_started_at") or time.time()
        messages.append({"role": "user", "content": user_content})
        state = {
            **prev,
            "session_started_at": float(session_started_at),
            "workspace_path": workspace_path,
            "mode": mode,
            "approval_policy": approval_policy,
            "llm_profile": llm_profile,
            "allow_external_paths": allow_external_paths,
            "budget": budget.model_dump(),
            "messages": messages,
            "iterations": 0,
            "changed_files": [],
            "status": "running",
            "error_message": None,
        }
    else:
        budget = _resolve_budget(llm_profile)
        budget.begin_new_turn(min_wallclock_seconds=86400)
        state = {
            "session_id": session_id,
            "session_started_at": time.time(),
            "workspace_path": workspace_path,
            "mode": mode,
            "approval_policy": approval_policy,
            "llm_profile": llm_profile,
            "allow_external_paths": allow_external_paths,
            "budget": budget.model_dump(),
            "messages": [{"role": "user", "content": user_content}],
            "pending_tool_calls": [],
            "changed_files": [],
            "llm_calls": [],
            "iterations": 0,
            "status": "running",
            "error_message": None,
        }

    _cancel_flags[session_id] = threading.Event()
    if on_event:
        _event_hooks[session_id] = on_event
    try:
        result = _ide_graph.invoke(state, config=config)
    finally:
        _event_hooks.pop(session_id, None)
        _cancel_flags.pop(session_id, None)
    return _format_graph_result(result, config)


def resume_ide_approval(
    session_id: str,
    decision: str,
    feedback: str = "",
    on_event: Optional[Callable[[dict], None]] = None,
    approval_policy: Optional[ApprovalPolicy] = None,
) -> dict:
    """Resume an interrupted IDE turn after user approves or rejects pending tool calls."""
    config = {"configurable": {"thread_id": f"ide-{session_id}"}}
    if approval_policy is not None:
        _ide_graph.update_state(config, {"approval_policy": approval_policy})
    _cancel_flags[session_id] = threading.Event()
    if on_event:
        _event_hooks[session_id] = on_event
    try:
        result = _ide_graph.invoke(
            Command(resume={"decision": decision, "feedback": feedback}),
            config=config,
        )
    finally:
        _event_hooks.pop(session_id, None)
        _cancel_flags.pop(session_id, None)
    return _format_graph_result(result, config)


def compact_ide_session(session_id: str, llm_profile: str = "default") -> dict:
    """Summarize older messages in the session to reduce context size."""
    config = {"configurable": {"thread_id": f"ide-{session_id}"}}
    existing = _ide_graph.get_state(config)
    if not existing or not existing.values:
        return {"compacted": False, "message": "No active conversation to compact."}

    prev = dict(existing.values)
    messages = list(prev.get("messages", []))
    if len(messages) <= 6:
        return {"compacted": False, "message": "Conversation is already short."}

    sys_msg = messages[0] if messages and messages[0].get("role") == "system" else None
    body = messages[1:] if sys_msg else messages
    transcript = "\n".join(
        f"{m.get('role', 'user')}: {str(m.get('content', ''))[:500]}"
        for m in body[:-2]
    )

    budget = get_budget(prev)
    resp = asyncio.run(
        _router.complete_with_tools(
            role="ARCHITECT",
            messages=[
                {"role": "system", "content": "Summarize this coding conversation concisely, preserving key file paths, decisions, and pending tasks."},
                {"role": "user", "content": transcript[:8000]},
            ],
            tools=[],
            budget=budget,
            profile_name=llm_profile,
        )
    )
    new_messages = []
    if sys_msg:
        new_messages.append(sys_msg)
    new_messages.append({"role": "user", "content": f"[Compacted conversation summary]\n{resp.content}"})
    new_messages.extend(body[-2:])

    _ide_graph.update_state(config, {"messages": new_messages, "budget": budget.model_dump()})
    ctx = _compute_context_info(new_messages, [], llm_profile, prev.get("mode", "agent"))
    return {
        "compacted": True,
        "old_count": len(messages),
        "new_count": len(new_messages),
        "context": ctx,
        "budget": budget.summary(),
    }


def get_ide_session_info(session_id: str, llm_profile: str = "default") -> dict:
    """Return UI-safe message history, budget, and context stats for a session."""
    config = {"configurable": {"thread_id": f"ide-{session_id}"}}
    existing = _ide_graph.get_state(config)
    if not existing or not existing.values:
        return {
            "messages": [],
            "budget": None,
            "context": _compute_context_info([], [], llm_profile),
        }

    vals = dict(existing.values)
    raw_msgs = vals.get("messages", [])
    ui_msgs = []
    for idx, m in enumerate(raw_msgs):
        role = m.get("role")
        content = str(m.get("content", ""))
        if role in ("user", "assistant") and content:
            ui_msgs.append({"id": f"hist-{idx}", "role": role, "content": content})

    budget = get_budget(vals) if "budget" in vals else None
    ctx = _compute_context_info(
        raw_msgs,
        vals.get("llm_calls", []),
        vals.get("llm_profile", llm_profile),
        vals.get("mode", "agent"),
    )
    return {
        "messages": ui_msgs,
        "steps": vals.get("steps", []),
        "budget": budget.summary() if budget else None,
        "context": ctx,
    }
