"""
Google ADK Runner, SQLite session persistence, approval pause/resume, and event translation.
"""

from __future__ import annotations

import asyncio
import base64
import concurrent.futures
import logging
import time
from pathlib import Path
from typing import Any, Callable, Optional

from google.adk.agents import RunConfig
from google.adk.agents.invocation_context import LlmCallsLimitExceededError
from google.adk.events import Event, EventActions
from google.adk.runners import Runner
from google.adk.sessions import DatabaseSessionService
from google.genai import types

from ...checkpointer import _resolve_db_path
from ...llm import RunBudget
from ..ide import graph as _ide_graph
from ..ide.graph import (
    _compute_context_info,
    _expand_inline_mentions,
)
from ..ide.tools_registry import ApprovalPolicy, IDEMode
from .agents import build_adk_app
from .llm_adapter import (
    AdkTurnRuntime,
    clear_runtime,
    register_runtime,
    request_adk_cancel,
)

log = logging.getLogger(__name__)

_APP_NAME = "hyperagent"
_USER_ID = "cli"
_MAX_LLM_CALLS_PER_TURN = 40


def _adk_db_url() -> str:
    db_path = _resolve_db_path().parent / "adk_sessions.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    return f"sqlite+aiosqlite:///{db_path.as_posix()}"


def _run_coro(coro):
    """Run an async coroutine from sync code safely (even if a loop exists on this thread)."""
    try:
        asyncio.get_running_loop()
        has_loop = True
    except RuntimeError:
        has_loop = False
    if not has_loop:
        return asyncio.run(coro)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def _derive_session_title(prompt: str, workspace_path: str) -> str:
    """Create a short human-readable title from the user's first prompt."""
    clean = " ".join((prompt or "").split()).strip()
    if clean:
        return (clean[:41] + "...") if len(clean) > 44 else clean
    return Path(workspace_path).name or "New session"


def _create_session_service() -> DatabaseSessionService:
    return DatabaseSessionService(db_url=_adk_db_url())


def _extract_event_text(event: Event) -> str:
    if not event.content or not event.content.parts:
        return ""
    texts = [p.text for p in event.content.parts if getattr(p, "text", None)]
    return "".join(texts).strip()


def _extract_pending_confirmations(event: Event) -> list[dict[str, Any]]:
    pending: list[dict[str, Any]] = []
    for fc in event.get_function_calls():
        if fc.name != "adk_request_confirmation" or not fc.id:
            continue
        args = fc.args or {}
        orig_fc = args.get("originalFunctionCall") or {}
        tool_conf = args.get("toolConfirmation") or {}
        payload = tool_conf.get("payload")
        if not isinstance(payload, dict):
            payload = {
                "id": orig_fc.get("id", ""),
                "name": orig_fc.get("name", ""),
                "arguments": orig_fc.get("args", {}),
            }
        pending.append({"confirmation_id": fc.id, "tool_call": payload})
    return pending


def _session_messages_for_context(session) -> list[dict[str, Any]]:
    msgs: list[dict[str, Any]] = []
    for ev in getattr(session, "events", []) or []:
        text = _extract_event_text(ev)
        if not text:
            continue
        role = "user" if ev.author == "user" else "assistant"
        msgs.append({"role": role, "content": text})
    return msgs


async def _drive_runner(
    *,
    session_service: DatabaseSessionService,
    session_id: str,
    workspace_path: str,
    mode: IDEMode,
    approval_policy: ApprovalPolicy,
    llm_profile: str,
    allow_external_paths: bool,
    new_message: types.Content,
    invocation_id: Optional[str],
    state_delta: Optional[dict[str, Any]],
    runtime: AdkTurnRuntime,
) -> dict[str, Any]:
    app = build_adk_app(
        mode=mode,
        profile_name=llm_profile,
        workspace_path=workspace_path,
        session_id=session_id,
    )
    runner = Runner(app=app, session_service=session_service)

    pending_confirmations: list[dict[str, Any]] = []
    last_invocation_id: str = invocation_id or ""
    root_name = app.root_agent.name
    root_reply = ""
    fallback_reply = ""

    try:
        async for ev in runner.run_async(
            user_id=_USER_ID,
            session_id=session_id,
            invocation_id=invocation_id,
            new_message=new_message,
            state_delta=state_delta,
            run_config=RunConfig(max_llm_calls=_MAX_LLM_CALLS_PER_TURN),
        ):
            if ev.invocation_id:
                last_invocation_id = ev.invocation_id
            confs = _extract_pending_confirmations(ev)
            if confs:
                pending_confirmations.extend(confs)
            if ev.error_message and not runtime.error_message:
                runtime.error_message = ev.error_message
                if not runtime.error_status:
                    runtime.error_status = "failed"
            txt = _extract_event_text(ev)
            if txt and ev.author != "user":
                fallback_reply = txt
                if ev.author == root_name:
                    root_reply = txt
    except LlmCallsLimitExceededError:
        runtime.emit({"type": "llm_end"})
        runtime.error_status = "completed"
        runtime.error_message = None
        if not root_reply and not fallback_reply:
            fallback_reply = (
                f"Stopped after reaching the maximum {_MAX_LLM_CALLS_PER_TURN} model steps for this turn. "
                "Try narrowing the request or breaking it into smaller steps."
            )
    except Exception as exc:
        runtime.emit({"type": "llm_end"})
        log.exception("[adk:%s] Runner execution error: %s", session_id, exc)
        if not runtime.error_status:
            runtime.error_status = "failed"
        if not runtime.error_message:
            runtime.error_message = str(exc)
    finally:
        await runner.close()

    session = await session_service.get_session(
        app_name=_APP_NAME,
        user_id=_USER_ID,
        session_id=session_id,
    )
    state = dict(session.state) if session else {}

    # Persist budget & llm_calls in session state across turns
    updated_delta: dict[str, Any] = {
        "budget": runtime.budget.model_dump(),
        "llm_calls": runtime.llm_calls,
    }
    if pending_confirmations:
        updated_delta["_adk_pending_approval"] = {
            "invocation_id": last_invocation_id,
            "confirmations": pending_confirmations,
            "mode": mode,
            "llm_profile": llm_profile,
            "workspace_path": workspace_path,
            "approval_policy": approval_policy,
            "allow_external_paths": allow_external_paths,
        }
    else:
        updated_delta["_adk_pending_approval"] = None

    if session is not None:
        await session_service.append_event(
            session,
            Event(
                invocation_id=last_invocation_id or Event.new_id(),
                author="system",
                actions=EventActions(state_delta=updated_delta),
            ),
        )
        session = await session_service.get_session(
            app_name=_APP_NAME,
            user_id=_USER_ID,
            session_id=session_id,
        )
        state = dict(session.state) if session else state

    ui_msgs = _session_messages_for_context(session) if session else []
    ctx_info = _compute_context_info(ui_msgs, runtime.llm_calls, llm_profile, mode)

    if pending_confirmations:
        return {
            "status": "approval_required",
            "reply": "",
            "changed_files": list(state.get("changed_files", [])),
            "steps": list(state.get("steps", [])),
            "pending_approval": {
                "type": "approval_required",
                "session_id": session_id,
                "tool_calls": [c["tool_call"] for c in pending_confirmations],
            },
            "budget": runtime.budget.summary(),
            "context": ctx_info,
            "error_message": None,
        }

    status = runtime.error_status or "completed"
    reply = root_reply or fallback_reply
    return {
        "status": status,
        "reply": reply,
        "changed_files": list(state.get("changed_files", [])),
        "steps": list(state.get("steps", [])),
        "pending_approval": None,
        "budget": runtime.budget.summary(),
        "context": ctx_info,
        "error_message": runtime.error_message,
    }


async def _run_adk_turn_async(
    session_id: str,
    workspace_path: str,
    prompt: str,
    *,
    mode: IDEMode,
    approval_policy: ApprovalPolicy,
    llm_profile: str,
    context_prefix: str,
    allow_external_paths: bool,
    on_event: Optional[Callable[[dict], None]],
    images: Optional[list[dict]] = None,
) -> dict[str, Any]:
    session_service = _create_session_service()
    try:
        session = await session_service.get_session(
            app_name=_APP_NAME,
            user_id=_USER_ID,
            session_id=session_id,
        )
        expanded, all_images = _ide_graph._extract_mentions_and_images(workspace_path, prompt, images)
        if all_images:
            from ...llm.vision import describe_images_if_needed

            vision_note, all_images = describe_images_if_needed(
                all_images, llm_profile, prompt, on_event=on_event
            )
            if vision_note:
                expanded = f"{expanded}\n\n{vision_note}".strip()
        user_content = f"{context_prefix}\n\n{expanded}".strip() if context_prefix else expanded

        if session is not None:
            prev_state = dict(session.state)
            session_started_at = prev_state.get("session_started_at") or getattr(session, "last_update_time", None) or time.time()
            if (time.time() - float(session_started_at)) >= 86400:
                log.info("[adk:%s] Session expired (>24h); resetting session automatically.", session_id)
                await session_service.delete_session(
                    app_name=_APP_NAME,
                    user_id=_USER_ID,
                    session_id=session_id,
                )
                session = None

        if session is None:
            budget = _ide_graph._resolve_budget(llm_profile)
            budget.refresh_turn_timer(min_wallclock_seconds=86400)
            initial_state: dict[str, Any] = {
                "session_id": session_id,
                "title": _derive_session_title(prompt, workspace_path),
                "session_started_at": time.time(),
                "workspace_path": workspace_path,
                "mode": mode,
                "approval_policy": approval_policy,
                "llm_profile": llm_profile,
                "allow_external_paths": allow_external_paths,
                "budget": budget.model_dump(),
                "llm_calls": [],
                "changed_files": [],
                "steps": [],
            }
            await session_service.create_session(
                app_name=_APP_NAME,
                user_id=_USER_ID,
                session_id=session_id,
                state=initial_state,
            )
            llm_calls: list[dict] = []
            state_delta = None
        else:
            prev_state = dict(session.state)
            raw_msgs = _session_messages_for_context(session)
            llm_calls = list(prev_state.get("llm_calls", []))
            ctx_info = _compute_context_info(raw_msgs, llm_calls, llm_profile, mode)
            if ctx_info["context_pct"] >= 90 and len(raw_msgs) > 6:
                try:
                    from .compactor import _compact_adk_session_async
                    await _compact_adk_session_async(session_id, llm_profile=llm_profile)
                    refreshed = await session_service.get_session(
                        app_name=_APP_NAME,
                        user_id=_USER_ID,
                        session_id=session_id,
                    )
                    if refreshed is not None:
                        prev_state = dict(refreshed.state)
                        llm_calls = list(prev_state.get("llm_calls", []))
                except Exception as exc:
                    log.warning("[adk:%s] Auto-compact skipped: %s", session_id, exc)
            raw_budget = prev_state.get("budget")
            budget = RunBudget.model_validate(raw_budget) if isinstance(raw_budget, dict) else _ide_graph._resolve_budget(llm_profile)
            budget.refresh_turn_timer(min_wallclock_seconds=86400)
            session_started_at = prev_state.get("session_started_at") or getattr(session, "last_update_time", None) or time.time()
            existing_title = str(prev_state.get("title") or "").strip()
            ws_name = Path(workspace_path).name
            derived_title = (
                existing_title
                if existing_title and existing_title != ws_name
                else _derive_session_title(prompt, workspace_path)
            )
            state_delta = {
                "title": derived_title,
                "session_started_at": float(session_started_at),
                "workspace_path": workspace_path,
                "mode": mode,
                "approval_policy": approval_policy,
                "llm_profile": llm_profile,
                "allow_external_paths": allow_external_paths,
                "budget": budget.model_dump(),
                "changed_files": [],
                "_adk_pending_approval": None,
            }

        runtime = AdkTurnRuntime(
            session_id=session_id,
            budget=budget,
            llm_calls=llm_calls,
            on_event=on_event,
        )
        register_runtime(runtime)
        try:
            user_parts: list[types.Part] = [types.Part(text=user_content)]
            for img in all_images:
                if img.get("data_b64"):
                    user_parts.append(
                        types.Part.from_bytes(
                            data=base64.b64decode(img["data_b64"]),
                            mime_type=img.get("mime_type", "image/png"),
                        )
                    )
            return await _drive_runner(
                session_service=session_service,
                session_id=session_id,
                workspace_path=workspace_path,
                mode=mode,
                approval_policy=approval_policy,
                llm_profile=llm_profile,
                allow_external_paths=allow_external_paths,
                new_message=types.Content(role="user", parts=user_parts),
                invocation_id=None,
                state_delta=state_delta,
                runtime=runtime,
            )
        finally:
            clear_runtime(session_id)
    finally:
        await session_service.close()


async def _resume_adk_approval_async(
    session_id: str,
    decision: str,
    feedback: str,
    on_event: Optional[Callable[[dict], None]],
    approval_policy: Optional[ApprovalPolicy] = None,
) -> dict[str, Any]:
    session_service = _create_session_service()
    try:
        session = await session_service.get_session(
            app_name=_APP_NAME,
            user_id=_USER_ID,
            session_id=session_id,
        )
        if session is None:
            return {"status": "failed", "reply": "", "error_message": f"Session '{session_id}' not found."}

        state = dict(session.state)
        pending = state.get("_adk_pending_approval")
        if not pending or not pending.get("confirmations"):
            return {"status": "failed", "reply": "", "error_message": "No pending tool approval for this session."}

        raw_budget = state.get("budget")
        llm_profile = str(pending.get("llm_profile") or state.get("llm_profile") or "default")
        budget = RunBudget.model_validate(raw_budget) if isinstance(raw_budget, dict) else _ide_graph._resolve_budget(llm_profile)
        runtime = AdkTurnRuntime(
            session_id=session_id,
            budget=budget,
            llm_calls=list(state.get("llm_calls", [])),
            on_event=on_event,
        )
        confirmed = decision == "approve"
        resp_parts = [
            types.Part(
                function_response=types.FunctionResponse(
                    id=conf["confirmation_id"],
                    name="adk_request_confirmation",
                    response={
                        "confirmed": confirmed,
                        "payload": {"decision": decision, "feedback": feedback},
                    },
                )
            )
            for conf in pending["confirmations"]
        ]

        effective_policy = approval_policy or pending.get("approval_policy", state.get("approval_policy", "safe"))
        resume_delta: dict[str, Any] = {"_adk_pending_approval": None}
        if approval_policy is not None:
            resume_delta["approval_policy"] = effective_policy

        register_runtime(runtime)
        try:
            return await _drive_runner(
                session_service=session_service,
                session_id=session_id,
                workspace_path=str(pending.get("workspace_path") or state.get("workspace_path", "")),
                mode=pending.get("mode", state.get("mode", "agent")),
                approval_policy=effective_policy,
                llm_profile=llm_profile,
                allow_external_paths=bool(pending.get("allow_external_paths", state.get("allow_external_paths", False))),
                new_message=types.Content(role="user", parts=resp_parts),
                invocation_id=pending.get("invocation_id"),
                state_delta=resume_delta,
                runtime=runtime,
            )
        finally:
            clear_runtime(session_id)
    finally:
        await session_service.close()


async def _get_adk_session_info_async(session_id: str, llm_profile: str) -> dict[str, Any]:
    session_service = _create_session_service()
    try:
        session = await session_service.get_session(
            app_name=_APP_NAME,
            user_id=_USER_ID,
            session_id=session_id,
        )
        if session is None:
            return {
                "messages": [],
                "steps": [],
                "budget": None,
                "context": _compute_context_info([], [], llm_profile),
            }
        state = dict(session.state)
        raw_msgs = _session_messages_for_context(session)
        ui_msgs = [
            {"id": f"hist-{idx}", "role": m["role"], "content": m["content"]}
            for idx, m in enumerate(raw_msgs)
        ]
        raw_budget = state.get("budget")
        budget = RunBudget.model_validate(raw_budget) if isinstance(raw_budget, dict) else None
        ctx = _compute_context_info(
            raw_msgs,
            state.get("llm_calls", []),
            str(state.get("llm_profile", llm_profile)),
            state.get("mode", "agent"),
        )
        return {
            "messages": ui_msgs,
            "steps": list(state.get("steps", [])),
            "budget": budget.summary() if budget else None,
            "context": ctx,
        }
    finally:
        await session_service.close()


async def _delete_adk_session_async(session_id: str) -> None:
    session_service = _create_session_service()
    try:
        await session_service.delete_session(
            app_name=_APP_NAME,
            user_id=_USER_ID,
            session_id=session_id,
        )
    except Exception:
        pass
    finally:
        await session_service.close()


def run_adk_turn(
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
) -> dict[str, Any]:
    """Run one interactive user turn using the Google ADK orchestrator."""
    return _run_coro(
        _run_adk_turn_async(
            session_id,
            workspace_path,
            prompt,
            mode=mode,
            approval_policy=approval_policy,
            llm_profile=llm_profile,
            context_prefix=context_prefix,
            allow_external_paths=allow_external_paths,
            on_event=on_event,
            images=images,
        )
    )


def resume_adk_approval(
    session_id: str,
    decision: str,
    feedback: str = "",
    on_event: Optional[Callable[[dict], None]] = None,
    approval_policy: Optional[ApprovalPolicy] = None,
) -> dict[str, Any]:
    """Resume a paused ADK turn after user approves or rejects pending tool calls."""
    return _run_coro(_resume_adk_approval_async(session_id, decision, feedback, on_event, approval_policy=approval_policy))


def get_adk_session_info(session_id: str, llm_profile: str = "default") -> dict[str, Any]:
    """Return UI-safe message history, steps, budget, and context stats for an ADK session."""
    return _run_coro(_get_adk_session_info_async(session_id, llm_profile))


async def _list_adk_sessions_async(limit: int = 15) -> list[dict[str, Any]]:
    session_service = _create_session_service()
    try:
        resp = await session_service.list_sessions(app_name=_APP_NAME, user_id=_USER_ID)
        sessions = getattr(resp, "sessions", []) or []
        sessions_sorted = sorted(
            sessions,
            key=lambda s: float(getattr(s, "last_update_time", 0.0) or 0.0),
            reverse=True,
        )
        out: list[dict[str, Any]] = []
        for s in sessions_sorted[:limit]:
            st = dict(getattr(s, "state", {}) or {})
            ws = str(st.get("workspace_path", ""))
            title = str(st.get("title") or "").strip() or Path(ws).name or s.id
            out.append({
                "session_id": s.id,
                "title": title,
                "workspace_path": ws,
                "mode": str(st.get("mode", "agent")),
                "last_update_time": float(getattr(s, "last_update_time", 0.0) or 0.0),
            })
        return out
    finally:
        await session_service.close()


def list_adk_sessions(limit: int = 15) -> list[dict[str, Any]]:
    """List recent persisted ADK sessions sorted newest first."""
    return _run_coro(_list_adk_sessions_async(limit=limit))


def delete_adk_session(session_id: str) -> None:
    """Delete persisted ADK session state for a cleared conversation."""
    _run_coro(_delete_adk_session_async(session_id))


async def _rename_adk_session_async(session_id: str, title: str) -> None:
    session_service = _create_session_service()
    try:
        session = await session_service.get_session(
            app_name=_APP_NAME,
            user_id=_USER_ID,
            session_id=session_id,
        )
        if session is not None:
            await session_service.append_event(
                session,
                Event(
                    invocation_id=Event.new_id(),
                    author="system",
                    actions=EventActions(state_delta={"title": title[:64]}),
                ),
            )
    finally:
        await session_service.close()


def rename_adk_session(session_id: str, title: str) -> None:
    """Persist a custom title for an ADK session."""
    _run_coro(_rename_adk_session_async(session_id, title))
