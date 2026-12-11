"""
Interactive IDE tools: safe_repo_path, list_files, search_replace, and run_command.
"""

import atexit
import difflib
import logging
import os
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from .editor import _snapshot_path, _validate_syntax
from .verifier import _kill_process_tree, _run_isolated_subprocess, _safe_env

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


def _locate_unique_block(original: str, old_text: str) -> tuple[str, str]:
    """
    Locate a unique match for old_text in original.
    Tries: (1) exact, (2) CRLF->LF normalized, (3) trailing-whitespace-trimmed lines,
    (4) indentation-trimmed lines. Returns (matched_slice, effective_newline_style).
    """
    if not old_text:
        raise ValueError("old_text must not be empty")

    count = original.count(old_text)
    if count == 1:
        return old_text, ""
    if count > 1:
        raise ValueError(
            f"old_text matched {count} times; provide more surrounding context for a unique match"
        )

    # Pass 2: CRLF normalization
    if "\r\n" in original or "\r\n" in old_text:
        norm_orig = original.replace("\r\n", "\n")
        norm_old = old_text.replace("\r\n", "\n")
        if norm_orig.count(norm_old) == 1:
            return norm_old, "\r\n" if "\r\n" in original else "\n"

    # Pass 3 & 4: line-based trimmed fallback
    orig_lines = original.splitlines(keepends=True)
    old_lines = old_text.splitlines()
    if not old_lines or len(old_lines) > len(orig_lines):
        hint = _nearest_match_hint(original, old_text)
        msg = "old_text not found"
        if hint:
            msg = f"{msg}. {hint}"
        raise ValueError(msg)

    for mode in ("rstrip", "strip"):
        norm_target = [ln.rstrip() if mode == "rstrip" else ln.strip() for ln in old_lines]
        if mode == "strip" and not any(norm_target):
            continue
        matches: list[int] = []
        limit = len(orig_lines) - len(old_lines) + 1
        for i in range(limit):
            window = [
                orig_lines[i + j].rstrip("\r\n").rstrip()
                if mode == "rstrip"
                else orig_lines[i + j].strip()
                for j in range(len(old_lines))
            ]
            if window == norm_target:
                matches.append(i)
        if len(matches) == 1:
            idx = matches[0]
            matched_slice = "".join(orig_lines[idx : idx + len(old_lines)])
            # Preserve trailing newline consistency if old_text did not end with newline
            if not old_text.endswith(("\n", "\r\n")) and matched_slice.endswith(("\r\n", "\n")):
                matched_slice = matched_slice.rstrip("\r\n")
            return matched_slice, ""
        if len(matches) > 1:
            raise ValueError(
                f"old_text matched {len(matches)} times; provide more surrounding context for a unique match"
            )

    hint = _nearest_match_hint(original, old_text)
    msg = "old_text not found"
    if hint:
        msg = f"{msg}. {hint}"
    raise ValueError(msg)


_LINE_NUM_PREFIX_RE = re.compile(r"^\s*\d+\| ?")


def _strip_line_prefixes(text: str) -> tuple[str, bool]:
    """Strip '12| ' read_files prefixes if every non-empty line carries one."""
    lines = text.splitlines(keepends=True)
    non_empty = [ln for ln in lines if ln.strip()]
    if not non_empty or not all(_LINE_NUM_PREFIX_RE.match(ln) for ln in non_empty):
        return text, False
    cleaned = "".join(
        _LINE_NUM_PREFIX_RE.sub("", ln, count=1) if ln.strip() else ln for ln in lines
    )
    return cleaned, True


def _first_nonempty_indent(text: str) -> str:
    for line in text.splitlines():
        if line.strip():
            return line[: len(line) - len(line.lstrip(" \t"))]
    return ""


def _reindent_replacement(matched: str, old_text: str, new_text: str) -> str:
    """Adjust new_text base indentation when Pass-4 stripped match bridged an indent delta."""
    m_indent = _first_nonempty_indent(matched)
    o_indent = _first_nonempty_indent(old_text)
    if m_indent == o_indent:
        return new_text
    n_indent = _first_nonempty_indent(new_text)
    if n_indent and len(n_indent) > len(o_indent) and n_indent.startswith(m_indent):
        return new_text

    out_lines: list[str] = []
    for line in new_text.splitlines(keepends=True):
        if not line.strip():
            out_lines.append(line)
            continue
        if o_indent and line.startswith(o_indent):
            line = line[len(o_indent) :]
        out_lines.append(m_indent + line)
    return "".join(out_lines)


def apply_search_replace_edits(original: str, edits: list[dict]) -> str:
    """Apply one or more {old_text, new_text} edits sequentially in memory."""
    if not edits:
        raise ValueError("edits must be a non-empty list of {old_text, new_text} objects")
    working = original
    for idx, item in enumerate(edits):
        old_t = str(item.get("old_text", ""))
        new_t = str(item.get("new_text", ""))
        try:
            matched, eol = _locate_unique_block(working, old_t)
        except ValueError as exc:
            stripped_old, did_strip = _strip_line_prefixes(old_t)
            if did_strip and stripped_old.strip() and "not found" in str(exc):
                try:
                    matched, eol = _locate_unique_block(working, stripped_old)
                    old_t = stripped_old
                    stripped_new, new_had_prefix = _strip_line_prefixes(new_t)
                    if new_had_prefix:
                        new_t = stripped_new
                except ValueError as retry_exc:
                    raise ValueError(
                        f"Edit #{idx + 1}: {retry_exc}" if len(edits) > 1 else str(retry_exc)
                    ) from retry_exc
            else:
                raise ValueError(f"Edit #{idx + 1}: {exc}" if len(edits) > 1 else str(exc)) from exc
        adjusted_new = _reindent_replacement(matched, old_t, new_t)
        if eol == "\r\n":
            working = (
                working.replace("\r\n", "\n")
                .replace(matched, adjusted_new.replace("\r\n", "\n"), 1)
                .replace("\n", "\r\n")
            )
        elif eol == "\n":
            working = working.replace("\r\n", "\n").replace(matched, adjusted_new.replace("\r\n", "\n"), 1)
        else:
            working = working.replace(matched, adjusted_new, 1)
    return working


def search_replace(
    repo_path: str | Path,
    file_path: str,
    old_text: str = "",
    new_text: str = "",
    *,
    edits: list[dict] | None = None,
    allow_outside: bool = False,
) -> dict:
    """
    Replace unique text block(s) in file_path.
    Supports either single (old_text, new_text) or a batch list of edits=[{old_text, new_text}, ...].
    Validates syntax with tree-sitter before writing and saves a .snap backup.
    """
    edit_list = edits if edits is not None else [{"old_text": old_text, "new_text": new_text}]

    if allow_outside:
        p = Path(file_path).expanduser()
        target = p.resolve() if p.is_absolute() else (Path(repo_path).resolve() / p).resolve()
    else:
        target = safe_repo_path(repo_path, file_path)
    if not target.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    original = target.read_text(encoding="utf-8")
    try:
        new_source = apply_search_replace_edits(original, edit_list)
    except ValueError as exc:
        msg = str(exc)
        if "in " not in msg:
            msg = msg.replace("old_text not found", f"old_text not found in {file_path}").replace(
                "provide more surrounding context",
                f"in {file_path}; provide more surrounding context",
            )
        raise ValueError(msg) from exc

    ok, err = _validate_syntax(target, new_source)
    if not ok:
        raise ValueError(err)

    snap = _snapshot_path(target)
    snap.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(target, snap)
    target.write_text(new_source, encoding="utf-8")
    log.info("search_replace applied to %s (%d edit(s))", target, len(edit_list))
    return {"file": file_path, "edits_applied": len(edit_list), "bytes_written": len(new_source)}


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


def _parse_command_args(command: str) -> list[str]:
    has_shell_ops = any(op in command for op in ("|", "&&", "||", ";", ">", "<"))
    if has_shell_ops:
        return (
            ["powershell.exe", "-NoLogo", "-Command", command]
            if os.name == "nt"
            else ["/bin/bash", "-lc", command]
        )
    if os.name == "nt":
        raw_args = shlex.split(command, posix=False)
        return [
            a[1:-1] if len(a) >= 2 and a[0] == a[-1] and a[0] in ('"', "'") else a
            for a in raw_args
        ]
    return shlex.split(command)


_SUDO_CMD_RE = re.compile(r"(?:^|[;&|]\s*)(?:sudo|doas)\b")


def _needs_interactive_sudo(command: str) -> bool:
    if os.name == "nt":
        return False
    if not _SUDO_CMD_RE.search(command):
        return False
    return "sudo -n" not in command


def _authorize_sudo_on_tty() -> bool:
    """Warm sudo timestamp on the user's live TTY so approved sudo commands can run captured."""
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        return False
    try:
        cached = subprocess.run(
            ["sudo", "-n", "true"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=3,
        )
        if cached.returncode == 0:
            return True
    except Exception:
        pass
    try:
        print("  System install requires sudo authentication:", flush=True)
        res = subprocess.run(["sudo", "-v"], timeout=90)
        return res.returncode == 0
    except Exception:
        return False


def run_command(
    repo_path: str | Path,
    command: str,
    timeout: int = 120,
) -> CommandResult:
    """
    Execute a command inside repo_path with stripped secrets, detached stdin, and a strict timeout.
    """
    root = Path(repo_path).resolve()
    if not command.strip():
        raise ValueError("Command must not be empty")

    effective_timeout = max(5, min(int(timeout or 120), 600))
    args = _parse_command_args(command)
    use_tty_sudo = _needs_interactive_sudo(command)
    if use_tty_sudo:
        _authorize_sudo_on_tty()
    exit_code, stdout, stderr = _run_isolated_subprocess(
        args,
        root,
        effective_timeout,
        _safe_env(),
        new_session=not use_tty_sudo,
    )
    return CommandResult(
        command=command,
        exit_code=exit_code,
        stdout=stdout,
        stderr=stderr,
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

    args = _parse_command_args(command)
    proc = subprocess.Popen(
        args,
        cwd=root,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=_safe_env(),
        start_new_session=(os.name != "nt"),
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
    """Stop a previously started local background command and its process group."""
    proc = _BG_PROCS.pop(job_id, None)
    if proc is None:
        return {"ok": False, "error": f"Background job '{job_id}' not found"}
    if os.name != "nt":
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            proc.wait(timeout=5)
            return {"ok": True, "job_id": job_id, "stopped": True}
        except Exception:
            _kill_process_tree(proc)
            return {"ok": True, "job_id": job_id, "stopped": True}
    try:
        proc.terminate()
        proc.wait(timeout=5)
    except Exception:
        proc.kill()
    return {"ok": True, "job_id": job_id, "stopped": True}


def stop_all_background_commands() -> None:
    """Terminate all tracked background commands on process shutdown."""
    for job_id in list(_BG_PROCS):
        stop_background_command(job_id)


atexit.register(stop_all_background_commands)
