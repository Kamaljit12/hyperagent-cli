from typing import Callable, Optional

from ...checkpointer import delete_checkpoint
from ...config import settings
from .graph import (
    compact_ide_session as _lg_compact_ide_session,
    get_ide_session_info as _lg_get_ide_session_info,
    request_ide_cancel as _lg_request_ide_cancel,
    resume_ide_approval as _lg_resume_ide_approval,
    run_ide_turn as _lg_run_ide_turn,
)
from .tools_registry import ApprovalPolicy, IDEMode

_session_engines: dict[str, str] = {}


def _adk():
    from .. import adk

    return adk


def _resolve_engine(session_id: str, engine: Optional[str] = None, *, remember: bool = True) -> str:
    chosen = (engine or _session_engines.get(session_id) or settings.ide_engine or "adk").lower()
    if chosen not in ("adk", "langgraph"):
        chosen = "adk"
    if remember or engine is not None:
        _session_engines[session_id] = chosen
    return chosen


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
    engine: Optional[str] = None,
    images: Optional[list[dict]] = None,
) -> dict:
    chosen = _resolve_engine(session_id, engine)
    if chosen == "adk":
        return _adk().run_adk_turn(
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
    return _lg_run_ide_turn(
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


def resume_ide_approval(
    session_id: str,
    decision: str,
    feedback: str = "",
    on_event: Optional[Callable[[dict], None]] = None,
    engine: Optional[str] = None,
    approval_policy: Optional[ApprovalPolicy] = None,
) -> dict:
    chosen = _resolve_engine(session_id, engine)
    if chosen == "adk":
        return _adk().resume_adk_approval(
            session_id,
            decision,
            feedback,
            on_event=on_event,
            approval_policy=approval_policy,
        )
    return _lg_resume_ide_approval(
        session_id,
        decision,
        feedback,
        on_event=on_event,
        approval_policy=approval_policy,
    )


def compact_ide_session(
    session_id: str,
    llm_profile: str = "default",
    engine: Optional[str] = None,
) -> dict:
    chosen = _resolve_engine(session_id, engine, remember=False)
    if chosen == "adk":
        res = _adk().compact_adk_session(session_id, llm_profile=llm_profile)
        if not res.get("compacted") and session_id not in _session_engines:
            lg_res = _lg_compact_ide_session(session_id, llm_profile=llm_profile)
            if lg_res.get("compacted"):
                return lg_res
        return res
    return _lg_compact_ide_session(session_id, llm_profile=llm_profile)


def get_ide_session_info(
    session_id: str,
    llm_profile: str = "default",
    engine: Optional[str] = None,
) -> dict:
    chosen = _resolve_engine(session_id, engine, remember=False)
    if chosen == "adk":
        info = _adk().get_adk_session_info(session_id, llm_profile=llm_profile)
        if not info.get("messages") and not info.get("steps") and session_id not in _session_engines:
            lg_info = _lg_get_ide_session_info(session_id, llm_profile=llm_profile)
            if lg_info.get("messages") or lg_info.get("steps"):
                return lg_info
        return info
    return _lg_get_ide_session_info(session_id, llm_profile=llm_profile)


def request_ide_cancel(session_id: str, engine: Optional[str] = None) -> None:
    chosen = _resolve_engine(session_id, engine, remember=False)
    if chosen == "adk":
        _adk().request_adk_cancel(session_id)
    else:
        _lg_request_ide_cancel(session_id)


def list_ide_sessions(limit: int = 15) -> list[dict]:
    return _adk().list_adk_sessions(limit=limit)


def delete_ide_session(session_id: str) -> None:
    _session_engines.pop(session_id, None)
    delete_checkpoint(f"ide-{session_id}")
    _adk().delete_adk_session(session_id)


def rename_ide_session(session_id: str, title: str, engine: Optional[str] = None) -> None:
    chosen = _resolve_engine(session_id, engine, remember=False)
    if chosen == "adk":
        _adk().rename_adk_session(session_id, title)


__all__ = [
    "run_ide_turn",
    "resume_ide_approval",
    "compact_ide_session",
    "get_ide_session_info",
    "list_ide_sessions",
    "request_ide_cancel",
    "delete_ide_session",
    "rename_ide_session",
]
