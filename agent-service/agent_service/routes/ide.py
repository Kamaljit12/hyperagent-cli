"""
Interactive IDE endpoints (/ide/*).

Keeps bug-tracker endpoints (/agent/*) completely separate while enabling
a Web IDE or VS Code extension to open workspaces, browse/edit files,
inspect diffs, stream interactive coding agent turns, approve tool calls,
rollback, and commit/push.
"""

import asyncio
import json
import logging
import os
import shutil
import sqlite3
import subprocess
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Optional

import git
from fastapi import APIRouter, HTTPException, Query, WebSocket, WebSocketDisconnect
from pydantic import BaseModel

from ..agents.ide import (
    compact_ide_session,
    get_ide_session_info,
    request_ide_cancel,
    resume_ide_approval,
    run_ide_turn,
)
from ..checkpointer import _resolve_db_path, delete_checkpoint
from ..config import settings
from ..sandbox import (
    ensure_container,
    exec_command as sandbox_exec_command,
    spawn_shell as sandbox_spawn_shell,
    start_container,
    stop_container,
)
from ..tools import (
    cleanup_snapshots,
    commit_all,
    create_file,
    diff_summary,
    get_diff,
    list_files,
    push_branch,
    read_file,
    run_command,
    safe_repo_path,
)
from ..tools.verifier import _safe_env
from ..workspace import WorkspaceManager

log = logging.getLogger(__name__)
router = APIRouter(prefix="/ide", tags=["ide"])

_workspace = WorkspaceManager()

# SQLite-backed session registry + per-session locks
_SESSIONS_DB = _resolve_db_path().parent / "ide_sessions.db"
_sessions: dict[str, dict] = {}
_locks: dict[str, asyncio.Lock] = {}


def _db_conn() -> sqlite3.Connection:
    _SESSIONS_DB.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(_SESSIONS_DB))
    conn.row_factory = sqlite3.Row
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS ide_sessions (
            session_id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            workspace_path TEXT NOT NULL,
            repo_url TEXT NOT NULL,
            base_branch TEXT NOT NULL,
            task_id TEXT,
            llm_profile TEXT NOT NULL,
            managed_workspace INTEGER NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )
    conn.commit()
    return conn


def _save_session_record(sess: dict) -> None:
    try:
        conn = _db_conn()
        conn.execute(
            """
            INSERT INTO ide_sessions (
                session_id, title, workspace_path, repo_url, base_branch,
                task_id, llm_profile, managed_workspace, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(session_id) DO UPDATE SET
                title=excluded.title,
                updated_at=excluded.updated_at
            """,
            (
                sess["session_id"],
                sess.get("title") or Path(sess["workspace_path"]).name,
                sess["workspace_path"],
                sess.get("repo_url", ""),
                sess.get("base_branch", "main"),
                sess.get("task_id"),
                sess.get("llm_profile", "default"),
                1 if sess.get("managed_workspace") else 0,
                sess["created_at"],
                sess["updated_at"],
            ),
        )
        conn.commit()
        conn.close()
    except Exception as exc:
        log.warning("Failed to persist IDE session '%s': %s", sess.get("session_id"), exc)


def _list_session_records() -> list[dict]:
    try:
        conn = _db_conn()
        rows = conn.execute(
            "SELECT * FROM ide_sessions ORDER BY updated_at DESC LIMIT 50"
        ).fetchall()
        conn.close()
        return [
            {
                "session_id": r["session_id"],
                "title": r["title"],
                "workspace_path": r["workspace_path"],
                "repo_url": r["repo_url"],
                "base_branch": r["base_branch"],
                "task_id": r["task_id"],
                "llm_profile": r["llm_profile"],
                "managed_workspace": bool(r["managed_workspace"]),
                "created_at": r["created_at"],
                "updated_at": r["updated_at"],
            }
            for r in rows
        ]
    except Exception as exc:
        log.warning("Failed to list IDE sessions: %s", exc)
        return list(_sessions.values())


def _load_session_record(session_id: str) -> Optional[dict]:
    if session_id in _sessions:
        return _sessions[session_id]
    try:
        conn = _db_conn()
        row = conn.execute(
            "SELECT * FROM ide_sessions WHERE session_id = ?", (session_id,)
        ).fetchone()
        conn.close()
        if row:
            rec = {
                "session_id": row["session_id"],
                "title": row["title"],
                "workspace_path": row["workspace_path"],
                "repo_url": row["repo_url"],
                "base_branch": row["base_branch"],
                "task_id": row["task_id"],
                "llm_profile": row["llm_profile"],
                "managed_workspace": bool(row["managed_workspace"]),
                "created_at": row["created_at"],
                "updated_at": row["updated_at"],
            }
            _sessions[session_id] = rec
            return rec
    except Exception:
        pass
    return None


def _delete_session_record(session_id: str) -> None:
    try:
        conn = _db_conn()
        conn.execute("DELETE FROM ide_sessions WHERE session_id = ?", (session_id,))
        conn.commit()
        conn.close()
    except Exception:
        pass


def _touch_session(sess: dict, prompt_hint: str = "") -> None:
    now = datetime.now(timezone.utc).isoformat()
    sess["updated_at"] = now
    if prompt_hint and (not sess.get("title") or sess["title"] == Path(sess["workspace_path"]).name):
        clean = " ".join(prompt_hint.split())[:48]
        if clean:
            sess["title"] = clean
    _save_session_record(sess)


def _get_lock(session_id: str) -> asyncio.Lock:
    if session_id not in _locks:
        _locks[session_id] = asyncio.Lock()
    return _locks[session_id]


def _get_session(session_id: str) -> dict:
    sess = _load_session_record(session_id)
    if not sess:
        raise HTTPException(status_code=404, detail=f"IDE session '{session_id}' not found")
    return sess


# ── Request / Response Models ─────────────────────────────────────────────────

class CreateSessionRequest(BaseModel):
    local_path: Optional[str] = None
    repo_url: Optional[str] = None
    base_branch: str = "main"
    task_id: Optional[str] = None
    llm_profile: str = "default"


class SaveFileRequest(BaseModel):
    path: str
    content: str
    validate_syntax: bool = True


class CreateDirRequest(BaseModel):
    path: str


class RenamePathRequest(BaseModel):
    old_path: str
    new_path: str


class TerminalRequest(BaseModel):
    command: str


class ChatRequest(BaseModel):
    prompt: str
    mode: Literal["ask", "plan", "edit", "agent"] = "agent"
    approval_policy: Literal["safe", "auto_edit", "full_auto"] = "safe"
    llm_profile: Optional[str] = None
    mentions: list[str] = []


class ApproveRequest(BaseModel):
    decision: Literal["approve", "reject"]
    feedback: str = ""


class CommitRequest(BaseModel):
    message: str
    push: bool = False
    branch: Optional[str] = None


# ── Directory Browser (for Web IDE folder picker) ──────────────────────────────

@router.get("/capabilities")
async def get_ide_capabilities():
    """Expose IDE deployment capabilities (used by frontend to toggle Local Folder tab)."""
    return {
        "allow_local_browse": settings.allow_local_browse,
        "sandbox_mode": settings.sandbox_mode,
        "sandbox_runtime": settings.sandbox_runtime,
    }


@router.get("/browse")
async def browse_directories(path: str = Query(default="")):
    """List subdirectories on the host for the IDE folder picker."""
    if not settings.allow_local_browse:
        raise HTTPException(
            status_code=403,
            detail="Local directory browsing is disabled on this server.",
        )
    target = Path(path).expanduser().resolve() if path.strip() else Path.home().resolve()
    if not target.exists() or not target.is_dir():
        raise HTTPException(status_code=400, detail=f"Directory does not exist: {path}")

    dirs = []
    try:
        for child in sorted(target.iterdir(), key=lambda p: p.name.lower()):
            if child.is_dir() and not child.name.startswith("."):
                dirs.append({"name": child.name, "path": str(child)})
    except PermissionError:
        pass

    home = Path.home().resolve()
    roots = [
        {"label": "Home", "path": str(home)},
        {"label": "CWD", "path": str(Path.cwd().resolve())},
    ]
    desktop = home / "Desktop"
    if desktop.is_dir():
        roots.insert(1, {"label": "Desktop", "path": str(desktop)})

    parent = str(target.parent) if target.parent != target else None
    return {"current": str(target), "parent": parent, "dirs": dirs, "roots": roots}


# ── Session Lifecycle ─────────────────────────────────────────────────────────

@router.post("/sessions", status_code=201)
async def create_session(req: CreateSessionRequest):
    """Open an IDE session for a local directory, GitHub repo, or existing task_id."""
    if not any([req.local_path, req.repo_url, req.task_id]):
        raise HTTPException(
            status_code=400,
            detail="Provide one of: local_path, repo_url, or task_id",
        )

    session_id = uuid.uuid4().hex[:12]
    managed_workspace = False

    if req.local_path:
        if not settings.allow_local_browse:
            raise HTTPException(
                status_code=403,
                detail="Local folder workspaces are disabled on this server. Use GitHub Repo or Issue Task.",
            )
        ws_path = Path(req.local_path).resolve()
        if not ws_path.exists() or not ws_path.is_dir():
            raise HTTPException(status_code=400, detail=f"local_path does not exist: {req.local_path}")
    elif req.task_id:
        existing_repo = _workspace.repo_path(req.task_id)
        if existing_repo.exists():
            ws_path = existing_repo.resolve()
        elif req.repo_url:
            ws_path = (await asyncio.to_thread(
                _workspace.setup, f"ide-{session_id}", req.repo_url, req.base_branch
            )).resolve()
            managed_workspace = True
        else:
            raise HTTPException(
                status_code=404,
                detail=f"Workspace for task_id '{req.task_id}' not found; provide repo_url to clone",
            )
    else:
        ws_path = (await asyncio.to_thread(
            _workspace.setup, f"ide-{session_id}", req.repo_url, req.base_branch
        )).resolve()
        managed_workspace = True

    now = datetime.now(timezone.utc).isoformat()
    session = {
        "session_id": session_id,
        "title": ws_path.name or session_id,
        "workspace_path": str(ws_path),
        "repo_url": req.repo_url or "",
        "base_branch": req.base_branch,
        "task_id": req.task_id,
        "llm_profile": req.llm_profile,
        "managed_workspace": managed_workspace,
        "created_at": now,
        "updated_at": now,
    }
    _sessions[session_id] = session
    _save_session_record(session)
    _locks[session_id] = asyncio.Lock()

    if settings.sandbox_mode == "docker":
        try:
            await asyncio.to_thread(start_container, session_id, str(ws_path))
        except Exception as exc:
            _sessions.pop(session_id, None)
            _delete_session_record(session_id)
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    return session


@router.get("/sessions")
async def list_sessions():
    """List saved IDE sessions ordered by most recently updated."""
    return {"sessions": _list_session_records()}


@router.get("/sessions/{session_id}")
async def get_session(session_id: str):
    sess = _get_session(session_id)
    if settings.sandbox_mode == "docker":
        await asyncio.to_thread(ensure_container, session_id, sess["workspace_path"])
    return sess


@router.get("/sessions/{session_id}/messages")
async def get_session_messages(session_id: str):
    sess = _get_session(session_id)
    info = await asyncio.to_thread(
        get_ide_session_info, session_id, sess.get("llm_profile", "default")
    )
    return info


@router.post("/sessions/{session_id}/compact")
async def compact_session(session_id: str):
    sess = _get_session(session_id)
    async with _get_lock(session_id):
        res = await asyncio.to_thread(
            compact_ide_session, session_id, sess.get("llm_profile", "default")
        )
        return res


@router.delete("/sessions/{session_id}")
async def delete_session(session_id: str):
    sess = _get_session(session_id)
    if settings.sandbox_mode == "docker":
        await asyncio.to_thread(stop_container, session_id)
    delete_checkpoint(f"ide-{session_id}")
    if sess.get("managed_workspace") and sess.get("repo_url"):
        await asyncio.to_thread(_workspace.cleanup, f"ide-{session_id}", sess["repo_url"])
    _sessions.pop(session_id, None)
    _delete_session_record(session_id)
    _locks.pop(session_id, None)
    return {"deleted": session_id}


# ── Files & Diff ──────────────────────────────────────────────────────────────

@router.get("/sessions/{session_id}/files")
async def list_session_files(
    session_id: str,
    sub_path: str = Query(default=""),
    max_depth: int = Query(default=4, ge=1, le=10),
):
    sess = _get_session(session_id)
    try:
        entries = list_files(sess["workspace_path"], sub_path=sub_path, max_depth=max_depth)
        return {"entries": entries}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/sessions/{session_id}/file")
async def read_session_file(session_id: str, path: str = Query(...)):
    sess = _get_session(session_id)
    try:
        fp = safe_repo_path(sess["workspace_path"], path)
        content = read_file(fp)
        return {"path": path, "content": content}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.put("/sessions/{session_id}/file")
async def save_session_file(session_id: str, req: SaveFileRequest):
    sess = _get_session(session_id)
    async with _get_lock(session_id):
        try:
            fp = safe_repo_path(sess["workspace_path"], req.path)
            if req.validate_syntax:
                create_file(fp, req.content)
            else:
                fp.parent.mkdir(parents=True, exist_ok=True)
                fp.write_text(req.content, encoding="utf-8")
            return {"ok": True, "path": req.path, "bytes": len(req.content)}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/sessions/{session_id}/mkdir")
async def create_session_dir(session_id: str, req: CreateDirRequest):
    sess = _get_session(session_id)
    async with _get_lock(session_id):
        try:
            dp = safe_repo_path(sess["workspace_path"], req.path)
            dp.mkdir(parents=True, exist_ok=True)
            return {"ok": True, "path": req.path}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/sessions/{session_id}/rename")
async def rename_session_path(session_id: str, req: RenamePathRequest):
    sess = _get_session(session_id)
    async with _get_lock(session_id):
        try:
            old_fp = safe_repo_path(sess["workspace_path"], req.old_path)
            new_fp = safe_repo_path(sess["workspace_path"], req.new_path)
            ws_root = Path(sess["workspace_path"]).resolve()
            if old_fp == ws_root or new_fp == ws_root:
                raise HTTPException(status_code=400, detail="Cannot rename workspace root")
            if not old_fp.exists():
                raise HTTPException(status_code=404, detail=f"Path not found: {req.old_path}")
            if new_fp.exists():
                raise HTTPException(status_code=409, detail=f"Target already exists: {req.new_path}")
            new_fp.parent.mkdir(parents=True, exist_ok=True)
            old_fp.rename(new_fp)
            return {"ok": True, "old_path": req.old_path, "new_path": req.new_path}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.delete("/sessions/{session_id}/file")
async def delete_session_path(session_id: str, path: str = Query(...)):
    sess = _get_session(session_id)
    async with _get_lock(session_id):
        try:
            fp = safe_repo_path(sess["workspace_path"], path)
            ws_root = Path(sess["workspace_path"]).resolve()
            if fp == ws_root:
                raise HTTPException(status_code=400, detail="Cannot delete workspace root")
            if not fp.exists():
                raise HTTPException(status_code=404, detail=f"Path not found: {path}")
            if fp.is_dir():
                shutil.rmtree(fp)
            else:
                fp.unlink()
            return {"ok": True, "path": path}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/sessions/{session_id}/terminal")
async def run_session_terminal(session_id: str, req: TerminalRequest):
    """Execute a shell command in the session workspace and return stdout/stderr/exit_code."""
    sess = _get_session(session_id)
    async with _get_lock(session_id):
        try:
            if settings.sandbox_mode == "docker":
                await asyncio.to_thread(ensure_container, session_id, sess["workspace_path"])
                res = await asyncio.to_thread(sandbox_exec_command, session_id, req.command)
            else:
                res = await asyncio.to_thread(run_command, sess["workspace_path"], req.command)
            return res.to_dict()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/sessions/{session_id}/diff")
async def get_session_diff(session_id: str):
    sess = _get_session(session_id)
    ws = sess["workspace_path"]
    try:
        return {
            "diff": get_diff(ws),
            "summary": diff_summary(ws),
            "is_git_repo": True,
        }
    except git.InvalidGitRepositoryError:
        return {"diff": "", "summary": "", "is_git_repo": False}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Git diff unavailable: {exc}") from exc


# ── Interactive Agent Chat & Approval ─────────────────────────────────────────

def _build_context_prefix(workspace_path: str, mentions: list[str]) -> str:
    if not mentions:
        return ""
    parts = []
    for m in mentions[:10]:
        try:
            fp = safe_repo_path(workspace_path, m)
            if fp.is_file():
                parts.append(f"--- Mentioned file: {m} ---\n{read_file(fp)[:4000]}")
        except Exception:
            continue
    return "\n\n".join(parts)


@router.post("/sessions/{session_id}/chat")
async def chat_turn(session_id: str, req: ChatRequest):
    sess = _get_session(session_id)
    async with _get_lock(session_id):
        _touch_session(sess, req.prompt)
        if settings.sandbox_mode == "docker":
            await asyncio.to_thread(ensure_container, session_id, sess["workspace_path"])
        ctx = _build_context_prefix(sess["workspace_path"], req.mentions)
        result = await asyncio.to_thread(
            run_ide_turn,
            session_id,
            sess["workspace_path"],
            req.prompt,
            mode=req.mode,
            approval_policy=req.approval_policy,
            llm_profile=req.llm_profile or sess.get("llm_profile", "default"),
            context_prefix=ctx,
        )
        return result


@router.post("/sessions/{session_id}/approve")
async def approve_turn(session_id: str, req: ApproveRequest):
    _get_session(session_id)
    async with _get_lock(session_id):
        result = await asyncio.to_thread(
            resume_ide_approval,
            session_id,
            req.decision,
            req.feedback,
        )
        return result


@router.post("/sessions/{session_id}/cancel")
async def cancel_turn(session_id: str):
    """Signal an active IDE agent turn to stop at the next node boundary."""
    _get_session(session_id)
    request_ide_cancel(session_id)
    return {"ok": True, "session_id": session_id, "status": "canceling"}


@router.post("/sessions/{session_id}/rollback")
async def rollback_workspace(session_id: str):
    """Discard uncommitted workspace changes and clean up .snap backups."""
    sess = _get_session(session_id)
    ws = sess["workspace_path"]
    async with _get_lock(session_id):
        cleanup_snapshots(ws)
        try:
            repo = git.Repo(ws)
            repo.git.checkout("--", ".")
            repo.git.clean("-fd")
            return {"ok": True, "message": "Workspace restored to HEAD"}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Rollback failed: {exc}") from exc


@router.post("/sessions/{session_id}/commit")
async def commit_workspace(session_id: str, req: CommitRequest):
    sess = _get_session(session_id)
    ws = sess["workspace_path"]
    async with _get_lock(session_id):
        try:
            sha = commit_all(ws, req.message)
            pushed = False
            if req.push:
                repo = git.Repo(ws)
                branch = req.branch or repo.active_branch.name
                repo_url = sess.get("repo_url") or repo.remotes["origin"].url
                push_branch(ws, branch, settings.github_token, repo_url)
                pushed = True
            return {"ok": True, "commit_sha": sha, "pushed": pushed}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Commit/push failed: {exc}") from exc


# ── WebSocket Streaming ───────────────────────────────────────────────────────

@router.websocket("/sessions/{session_id}/ws")
async def ide_websocket(websocket: WebSocket, session_id: str):
    await websocket.accept()
    if not _load_session_record(session_id):
        await websocket.send_json({"type": "error", "message": f"Session '{session_id}' not found"})
        await websocket.close(code=1008)
        return

    try:
        while True:
            raw = await websocket.receive_text()
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                await websocket.send_json({"type": "error", "message": "Invalid JSON payload"})
                continue

            msg_type = msg.get("type")
            sess = _load_session_record(session_id)
            if not sess:
                await websocket.send_json({"type": "error", "message": "Session closed"})
                break

            async with _get_lock(session_id):
                loop = asyncio.get_running_loop()
                event_queue: asyncio.Queue[dict | None] = asyncio.Queue()

                def _on_event(ev: dict) -> None:
                    loop.call_soon_threadsafe(event_queue.put_nowait, ev)

                if msg_type == "prompt":
                    _touch_session(sess, msg.get("content", ""))
                    if settings.sandbox_mode == "docker":
                        await asyncio.to_thread(ensure_container, session_id, sess["workspace_path"])
                    await websocket.send_json({"type": "status", "status": "Thinking"})
                    ctx = _build_context_prefix(sess["workspace_path"], msg.get("mentions", []))
                    worker_task = asyncio.create_task(
                        asyncio.to_thread(
                            run_ide_turn,
                            session_id,
                            sess["workspace_path"],
                            msg.get("content", ""),
                            mode=msg.get("mode", "agent"),
                            approval_policy=msg.get("approval_policy", "safe"),
                            llm_profile=msg.get("llm_profile") or sess.get("llm_profile", "default"),
                            context_prefix=ctx,
                            on_event=_on_event,
                        )
                    )
                elif msg_type == "approve":
                    await websocket.send_json({"type": "status", "status": "Resuming"})
                    worker_task = asyncio.create_task(
                        asyncio.to_thread(
                            resume_ide_approval,
                            session_id,
                            msg.get("decision", "reject"),
                            msg.get("feedback", ""),
                            on_event=_on_event,
                        )
                    )
                else:
                    await websocket.send_json({"type": "error", "message": f"Unsupported event type: {msg_type}"})
                    continue

                worker_task.add_done_callback(lambda _: loop.call_soon_threadsafe(event_queue.put_nowait, None))

                streamed_tokens = False
                while True:
                    ev = await event_queue.get()
                    if ev is None:
                        break
                    if ev.get("type") == "token":
                        streamed_tokens = True
                    await websocket.send_json(ev)

                res = await worker_task

            if res.get("changed_files"):
                await websocket.send_json({"type": "workspace_updated", "changed_files": res["changed_files"]})
            if res.get("budget"):
                await websocket.send_json({"type": "budget_update", **res["budget"]})
            if res.get("context"):
                await websocket.send_json({"type": "context_update", **res["context"]})
            if res.get("status") == "approval_required":
                await websocket.send_json({"type": "approval_required", **(res.get("pending_approval") or {})})
            elif res.get("error_message"):
                await websocket.send_json({"type": "error", "message": res["error_message"]})
            else:
                if not streamed_tokens and res.get("reply"):
                    await websocket.send_json({"type": "token", "content": res["reply"]})
                await websocket.send_json({"type": "done", "status": res.get("status")})

    except WebSocketDisconnect:
        log.info("IDE WebSocket disconnected for session %s", session_id)


@router.websocket("/sessions/{session_id}/terminal/ws")
async def ide_terminal_websocket(websocket: WebSocket, session_id: str):
    """Persistent interactive shell WebSocket for the IDE xterm.js terminal."""
    await websocket.accept()
    sess = _load_session_record(session_id)
    if not sess:
        await websocket.send_json({"type": "output", "data": "\r\nSession not found.\r\n"})
        await websocket.close(code=1008)
        return

    ws_path = sess["workspace_path"]
    if settings.sandbox_mode == "docker":
        try:
            await asyncio.to_thread(ensure_container, session_id, ws_path)
        except Exception as exc:
            await websocket.send_json({"type": "output", "data": f"\r\nSandbox error: {exc}\r\n"})
            await websocket.close(code=1011)
            return

    loop = asyncio.get_running_loop()
    out_queue: asyncio.Queue[str | None] = asyncio.Queue()
    is_pty = settings.sandbox_mode == "docker" or os.name != "nt"

    def _spawn_shell() -> subprocess.Popen:
        if settings.sandbox_mode == "docker":
            return sandbox_spawn_shell(session_id)
        if os.name == "nt":
            cmd = ["powershell.exe", "-NoLogo", "-NoExit", "-Command", "-"]
        else:
            cmd = ["script", "-qfc", "/bin/bash -i", "/dev/null"] if Path("/usr/bin/script").exists() else ["/bin/bash", "-i"]
        return subprocess.Popen(
            cmd,
            cwd=ws_path,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=_safe_env(),
            bufsize=0,
        )

    proc = _spawn_shell()

    def _reader(p: subprocess.Popen) -> None:
        try:
            assert p.stdout is not None
            while True:
                chunk = p.stdout.read(1024)
                if not chunk:
                    break
                text = chunk.decode("utf-8", errors="replace")
                if not is_pty:
                    text = text.replace("\r\n", "\n").replace("\n", "\r\n")
                loop.call_soon_threadsafe(out_queue.put_nowait, text)
        except Exception:
            pass
        finally:
            loop.call_soon_threadsafe(out_queue.put_nowait, None)

    reader_task = asyncio.create_task(asyncio.to_thread(_reader, proc))

    async def _sender() -> None:
        try:
            while True:
                chunk = await out_queue.get()
                if chunk is None:
                    break
                await websocket.send_json({"type": "output", "data": chunk})
        except Exception:
            pass

    sender_task = asyncio.create_task(_sender())

    try:
        await websocket.send_json({"type": "ready", "cwd": ws_path, "pty": is_pty})
        while True:
            raw = await websocket.receive_text()
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                continue

            mtype = msg.get("type")
            if mtype == "input" and proc.stdin and proc.poll() is None:
                data = str(msg.get("data", ""))
                try:
                    proc.stdin.write(data.encode("utf-8"))
                    proc.stdin.flush()
                except Exception:
                    pass
            elif mtype == "interrupt":
                try:
                    proc.terminate()
                except Exception:
                    pass
                proc = _spawn_shell()
                reader_task = asyncio.create_task(asyncio.to_thread(_reader, proc))
                await websocket.send_json({"type": "output", "data": "\r\n^C (shell restarted)\r\n"})
    except WebSocketDisconnect:
        log.info("IDE Terminal WebSocket disconnected for session %s", session_id)
    finally:
        try:
            proc.terminate()
        except Exception:
            pass
        sender_task.cancel()
