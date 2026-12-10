"""
Session history compaction for the Google ADK orchestrator.
"""

from __future__ import annotations

from google.adk.events import Event, EventActions
from google.genai import types

from ...llm import RunBudget
from ..ide import graph as _ide_graph
from ..ide.graph import _compute_context_info
from .runner import (
    _APP_NAME,
    _USER_ID,
    _acquire_session_service,
    _run_coro,
    _session_messages_for_context,
)


async def _compact_adk_session_async(session_id: str, llm_profile: str = "default") -> dict:
    session_service, should_close = _acquire_session_service()
    try:
        session = await session_service.get_session(
            app_name=_APP_NAME,
            user_id=_USER_ID,
            session_id=session_id,
        )
        if session is None:
            return {"compacted": False, "message": "No active conversation to compact."}

        messages = _session_messages_for_context(session)
        if len(messages) <= 6:
            return {"compacted": False, "message": "Conversation is already short."}

        state = dict(session.state)
        raw_budget = state.get("budget")
        budget = RunBudget.model_validate(raw_budget) if isinstance(raw_budget, dict) else _ide_graph._resolve_budget(llm_profile)

        transcript = "\n".join(
            f"{m.get('role', 'user')}: {str(m.get('content', ''))[:500]}"
            for m in messages[:-2]
        )

        resp = await _ide_graph._router.complete_with_tools(
            role="ARCHITECT",
            messages=[
                {
                    "role": "system",
                    "content": "Summarize this coding conversation concisely, preserving key file paths, decisions, and pending tasks.",
                },
                {"role": "user", "content": transcript[:8000]},
            ],
            tools=[],
            budget=budget,
            profile_name=llm_profile,
        )

        kept_tail = messages[-2:]
        new_state = {**state, "budget": budget.model_dump(), "llm_calls": []}

        await session_service.delete_session(
            app_name=_APP_NAME,
            user_id=_USER_ID,
            session_id=session_id,
        )
        fresh = await session_service.create_session(
            app_name=_APP_NAME,
            user_id=_USER_ID,
            session_id=session_id,
            state=new_state,
        )

        summary_text = f"[Compacted conversation summary]\n{resp.content}"
        await session_service.append_event(
            fresh,
            Event(
                invocation_id=Event.new_id(),
                author="user",
                content=types.Content(role="user", parts=[types.Part(text=summary_text)]),
            ),
        )
        for m in kept_tail:
            author = "user" if m["role"] == "user" else "hyper_orchestrator"
            role = "user" if m["role"] == "user" else "model"
            await session_service.append_event(
                fresh,
                Event(
                    invocation_id=Event.new_id(),
                    author=author,
                    content=types.Content(role=role, parts=[types.Part(text=m["content"])]),
                ),
            )

        reloaded = await session_service.get_session(
            app_name=_APP_NAME,
            user_id=_USER_ID,
            session_id=session_id,
        )
        new_msgs = _session_messages_for_context(reloaded) if reloaded else []
        ctx = _compute_context_info(new_msgs, [], llm_profile, state.get("mode", "agent"))
        return {
            "compacted": True,
            "old_count": len(messages),
            "new_count": len(new_msgs),
            "context": ctx,
            "budget": budget.summary(),
        }
    finally:
        if should_close:
            await session_service.close()


def compact_adk_session(session_id: str, llm_profile: str = "default") -> dict:
    """Summarize older messages in an ADK session to reduce context size."""
    return _run_coro(_compact_adk_session_async(session_id, llm_profile))
