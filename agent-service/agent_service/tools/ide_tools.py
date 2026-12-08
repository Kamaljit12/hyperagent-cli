"""
Interactive IDE tools: safe_repo_path, list_files, search_replace, and run_command.
"""

import difflib
import logging
import os
import shlex
import shutil
import socket
import subprocess
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from .editor import _snapshot_path, _validate_syntax
from .verifier import _safe_env

log = logging.getLogger(__name__)

_SKIP_DIRS = {
    ".git",
    "node_modules",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    "dist",
    "build",
    ".next",
}


def safe_repo_path(repo_path: str | Path, rel_path: str = "") -> Path:
    """Resolve rel_path inside repo_path and block path traversal."""
    root = Path(repo_path).resolve()
    if not rel_path:
        return root
    target = (root / rel_path).resolve()
    if not target.is_relative_to(root):
        raise ValueError(f"Unsafe file path outside repository: {rel_path}")
    return target


def list_files(
    repo_path: str | Path,
    sub_path: str = "",
    *,
    max_depth: int = 4,
    max_results: int = 500,
    allow_outside: bool = False,
) -> list[dict]:
    """
    List files and directories under repo_path (or sub_path), skipping noisy dirs.
    Returns [{ "path": "src/app.py", "type": "file" | "dir", "size": int }].
    """
    root = Path(repo_path).resolve()
    if allow_outside and sub_path:
        p = Path(sub_path).expanduser()
        start = p.resolve() if p.is_absolute() else (root / p).resolve()
        rel_base = start
    else:
        start = safe_repo_path(root, sub_path)
        rel_base = root
    if not start.exists():
        raise FileNotFoundError(f"Path not found: {sub_path or '.'}")

    entries: list[dict] = []

    def _walk(current: Path, depth: int) -> None:
        if len(entries) >= max_results or depth > max_depth:
            return
        try:
            children = sorted(current.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
        except OSError:
            return

        for child in children:
            if len(entries) >= max_results:
                break
            if child.name in _SKIP_DIRS:
                continue
            rel = child.relative_to(rel_base).as_posix()
            if child.is_dir():
                entries.append({"path": rel, "type": "dir", "size": 0})
                _walk(child, depth + 1)
            else:
                try:
                    size = child.stat().st_size
                except OSError:
                    size = 0
                entries.append({"path": rel, "type": "file", "size": size})

    _walk(start, 1)
    return entries


def _nearest_match_hint(original: str, old_text: str) -> str:
    """Return a concise hint showing the closest matching line(s) when old_text is missing."""
    target_lines = [ln.strip() for ln in old_text.splitlines() if ln.strip()]
    if not target_lines:
        return ""
    file_lines = original.splitlines()
    if not file_lines:
        return ""
    anchor = target_lines[0]
    matches = difflib.get_close_matches(anchor, [ln.strip() for ln in file_lines], n=1, cutoff=0.55)
    if not matches:
        return ""
    best = matches[0]
    for idx, ln in enumerate(file_lines, 1):
        if ln.strip() == best:
            lo = max(0, idx - 2)
            hi = min(len(file_lines), idx + 3)
            snippet = "\n".join(f"{i + 1}: {file_lines[i]}" for i in range(lo, hi))
            return f"Closest match near line {idx}:\n{snippet}"
    return ""


def search_replace(
    repo_path: str | Path,
    file_path: str,
    old_text: str,
    new_text: str,
    *,
    allow_outside: bool = False,
) -> dict:
    """
    Replace a unique occurrence of old_text with new_text in file_path.
    Validates syntax with tree-sitter before writing and saves a .snap backup.
    """
    if not old_text:
        raise ValueError("old_text must not be empty")

    if allow_outside:
        p = Path(file_path).expanduser()
        target = p.resolve() if p.is_absolute() else (Path(repo_path).resolve() / p).resolve()
    else:
        target = safe_repo_path(repo_path, file_path)
    if not target.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    original = target.read_text(encoding="utf-8")
    count = original.count(old_text)
    if count == 0:
        hint = _nearest_match_hint(original, old_text)
        msg = f"old_text not found in {file_path}"
        if hint:
            msg = f"{msg}. {hint}"
        raise ValueError(msg)
    if count > 1:
        raise ValueError(
            f"old_text matched {count} times in {file_path}; provide more surrounding context for a unique match"
        )

    new_source = original.replace(old_text, new_text, 1)
    ok, err = _validate_syntax(target, new_source)
    if not ok:
        raise ValueError(err)

    snap = _snapshot_path(target)
    shutil.copy2(target, snap)
    target.write_text(new_source, encoding="utf-8")
    log.info("search_replace applied to %s", target)
    return {"file": file_path, "bytes_written": len(new_source)}


@dataclass
class CommandResult:
    command: str
    exit_code: int
    stdout: str
    stderr: str

    def to_dict(self) -> dict:
        return {
            "command": self.command,
            "exit_code": self.exit_code,
            "stdout": self.stdout[-6000:],
            "stderr": self.stderr[-6000:],
        }


def run_command(
    repo_path: str | Path,
    command: str,
    timeout: int = 120,
) -> CommandResult:
    """
    Execute a command inside repo_path with stripped secrets and a strict timeout.
    """
    root = Path(repo_path).resolve()
    if not command.strip():
        raise ValueError("Command must not be empty")

    has_shell_ops = any(op in command for op in ("|", "&&", "||", ";", ">", "<"))
    if has_shell_ops:
        args = (
            ["powershell.exe", "-NoLogo", "-Command", command]
            if os.name == "nt"
            else ["/bin/bash", "-lc", command]
        )
    elif os.name == "nt":
        raw_args = shlex.split(command, posix=False)
        args = [
            a[1:-1] if len(a) >= 2 and a[0] == a[-1] and a[0] in ('"', "'") else a
            for a in raw_args
        ]
    else:
        args = shlex.split(command)
    try:
        proc = subprocess.run(
            args,
            cwd=root,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=_safe_env(),
        )
        return CommandResult(
            command=command,
            exit_code=proc.returncode,
            stdout=proc.stdout,
            stderr=proc.stderr,
        )
    except subprocess.TimeoutExpired:
        return CommandResult(
            command=command,
            exit_code=-1,
            stdout="",
            stderr=f"TIMEOUT: command exceeded {timeout}s",
        )
    except FileNotFoundError as exc:
        return CommandResult(
            command=command,
            exit_code=127,
            stdout="",
            stderr=f"Command not found: {exc}",
        )


_BG_PROCS: dict[str, subprocess.Popen] = {}


def find_free_port(start_port: int = 3001) -> int:
    """Find an available TCP port on localhost starting at start_port."""
    for port in range(start_port, start_port + 100):
        if port in (5173, 8000):
            continue
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    return start_port


def start_background_command(repo_path: str | Path, command: str) -> dict:
    """Start a long-running command (e.g. dev server) in the background without blocking."""
    root = Path(repo_path).resolve()
    if not command.strip():
        raise ValueError("Command must not be empty")

    has_shell_ops = any(op in command for op in ("|", "&&", "||", ";", ">", "<"))
    if has_shell_ops:
        args = (
            ["powershell.exe", "-NoLogo", "-Command", command]
            if os.name == "nt"
            else ["/bin/bash", "-lc", command]
        )
    elif os.name == "nt":
        raw_args = shlex.split(command, posix=False)
        args = [
            a[1:-1] if len(a) >= 2 and a[0] == a[-1] and a[0] in ('"', "'") else a
            for a in raw_args
        ]
    else:
        args = shlex.split(command)

    proc = subprocess.Popen(
        args,
        cwd=root,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=_safe_env(),
    )
    time.sleep(0.6)
    rc = proc.poll()
    if rc is not None:
        out = proc.stdout.read() if proc.stdout else ""
        res = {
            "job_id": "",
            "pid": proc.pid,
            "status": "exited",
            "exit_code": rc,
            "output": out[-2000:],
        }
        if any(err in out.lower() for err in ("address already in use", "eaddrinuse", "10048")):
            res["suggested_free_port"] = find_free_port(3001)
        return res

    job_id = uuid.uuid4().hex[:8]
    _BG_PROCS[job_id] = proc
    return {
        "job_id": job_id,
        "pid": proc.pid,
        "status": "running",
        "command": command,
    }


def stop_background_command(job_id: str) -> dict:
    """Stop a previously started local background command."""
    proc = _BG_PROCS.pop(job_id, None)
    if proc is None:
        return {"ok": False, "error": f"Background job '{job_id}' not found"}
    try:
        proc.terminate()
        proc.wait(timeout=5)
    except Exception:
        proc.kill()
    return {"ok": True, "job_id": job_id, "stopped": True}
