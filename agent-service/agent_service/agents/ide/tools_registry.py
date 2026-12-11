"""
Tool schemas, approval policy checks, and safe execution for the interactive IDE agent.
"""

import fnmatch
import html
import ipaddress
import json
import logging
import re
import shutil
import time
import urllib.parse
from pathlib import Path
from typing import Literal

import httpx

from ...tools import (
    create_file,
    delete_file,
    file_summary,
    get_diff,
    git_log_summary,
    git_status_summary,
    list_files,
    read_lines,
    replace_lines,
    run_command,
    safe_repo_path,
    search,
    search_replace,
    search_symbol,
    start_background_command,
    stop_background_command,
    verify_project,
)
from ...tools.editor import _validate_syntax
from ...tools.ide_tools import apply_search_replace_edits

log = logging.getLogger(__name__)

IDEMode = Literal["ask", "plan", "edit", "agent"]
ApprovalPolicy = Literal["safe", "auto_edit", "full_auto"]

READ_ONLY_TOOLS = {
    "list_files",
    "find_files",
    "search_code",
    "search_symbol",
    "read_file_lines",
    "read_files",
    "get_file_symbols",
    "get_repo_outline",
    "git_status",
    "git_log",
    "git_diff",
    "web_search",
    "web_fetch",
    "update_steps",
}
WRITE_TOOLS = {"search_replace", "replace_lines", "create_file", "create_dir", "move_file", "delete_file"}
EXEC_TOOLS = {"run_command", "stop_background_command", "verify_project"}

IDE_TOOL_SCHEMAS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List files and directories in the repository.",
            "parameters": {
                "type": "object",
                "properties": {
                    "sub_path": {"type": "string", "description": "Optional relative subdirectory."},
                    "max_depth": {"type": "integer", "default": 4},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "find_files",
            "description": "Find files matching a glob pattern (e.g. '*.py', '*auth*', 'src/**/*.tsx').",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Glob or substring pattern."},
                    "sub_path": {"type": "string", "description": "Optional relative subdirectory."},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_code",
            "description": "Search repository files using ripgrep (supports optional sub_path scoping).",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Regex or literal search pattern."},
                    "sub_path": {"type": "string", "description": "Optional relative subdirectory to search inside."},
                    "glob": {"type": "string", "description": "Optional glob filter (e.g. '*.py')."},
                    "fixed_strings": {"type": "boolean", "default": False},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file_lines",
            "description": "Read a line range from a file (1-indexed, inclusive).",
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {"type": "string"},
                    "start_line": {"type": "integer", "default": 1},
                    "end_line": {"type": "integer", "default": 400},
                },
                "required": ["file_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_files",
            "description": "Read multiple workspace files in a single call (max 8 files) to avoid extra turns.",
            "parameters": {
                "type": "object",
                "properties": {
                    "file_paths": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of file paths to read.",
                    },
                    "start_line": {"type": "integer", "default": 1},
                    "end_line": {"type": "integer", "default": 400},
                },
                "required": ["file_paths"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_file_symbols",
            "description": "Extract functions, classes, and line ranges from a source file via Tree-sitter.",
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {"type": "string"},
                },
                "required": ["file_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_repo_outline",
            "description": "Get an AST outline of top-level functions and classes across source files in the repo.",
            "parameters": {
                "type": "object",
                "properties": {
                    "sub_path": {"type": "string", "description": "Optional relative subdirectory."},
                    "max_files": {"type": "integer", "default": 25},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "git_status",
            "description": "Inspect current git branch, staged/modified files, and untracked files.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "git_log",
            "description": "Inspect recent git commit messages and SHAs.",
            "parameters": {
                "type": "object",
                "properties": {"limit": {"type": "integer", "default": 10}},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "git_diff",
            "description": "Inspect the current uncommitted git diff in the workspace.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_steps",
            "description": (
                "Update the live task checklist shown to the user. Use ONLY for multi-step tasks "
                "(e.g. building features, fixing bugs, running tests, reviewing diffs). "
                "Skip for simple questions or 1-step lookups."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "steps": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "title": {"type": "string"},
                                "status": {
                                    "type": "string",
                                    "enum": ["pending", "in_progress", "done", "failed"],
                                },
                            },
                            "required": ["title", "status"],
                        },
                    }
                },
                "required": ["steps"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_symbol",
            "description": "Find function, class, interface, or type definitions by symbol name.",
            "parameters": {
                "type": "object",
                "properties": {
                    "symbol": {"type": "string", "description": "Symbol name to locate."},
                    "language": {"type": "string", "description": "Optional language: python, typescript, javascript."},
                },
                "required": ["symbol"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_replace",
            "description": (
                "Replace unique text block(s) in an existing file. Pass either (old_text, new_text) "
                "or edits=[{old_text, new_text}, ...] for multiple changes in one call. Validates syntax before writing."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {"type": "string"},
                    "old_text": {"type": "string"},
                    "new_text": {"type": "string"},
                    "edits": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "old_text": {"type": "string"},
                                "new_text": {"type": "string"},
                            },
                            "required": ["old_text", "new_text"],
                        },
                    },
                },
                "required": ["file_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "replace_lines",
            "description": "Replace a line range [start_line, end_line] (1-indexed, inclusive) in a file. Validates syntax.",
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {"type": "string"},
                    "start_line": {"type": "integer"},
                    "end_line": {"type": "integer"},
                    "new_content": {"type": "string"},
                },
                "required": ["file_path", "start_line", "end_line", "new_content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_file",
            "description": "Create or overwrite a file with complete content. Validates syntax before writing.",
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["file_path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_dir",
            "description": "Create a new directory (and any missing parent directories) in the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "dir_path": {"type": "string"},
                },
                "required": ["dir_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "move_file",
            "description": "Move or rename a file or directory within the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "source_path": {"type": "string"},
                    "dest_path": {"type": "string"},
                },
                "required": ["source_path", "dest_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delete_file",
            "description": "Delete a file from the workspace (saves a .snap backup first).",
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {"type": "string"},
                },
                "required": ["file_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "verify_project",
            "description": (
                "Auto-detect and run project lint, typecheck, and test commands "
                "(pytest, ruff, npm test, tsc, or project.verifier.json) and return structured pass/fail output."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "commands": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional explicit commands to run instead of auto-detection.",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": (
                "Run a shell command inside the workspace. Set background=true for long-running "
                "dev servers (e.g. python -m http.server, npm run dev) so it does not block."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "background": {"type": "boolean", "default": False},
                    "timeout": {"type": "integer", "default": 120, "description": "Optional timeout in seconds (5-600)."},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "stop_background_command",
            "description": "Stop a previously started background server/command by its job_id.",
            "parameters": {
                "type": "object",
                "properties": {
                    "job_id": {"type": "string"},
                },
                "required": ["job_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": (
                "Search the web for free (via DuckDuckGo) when you need up-to-date documentation, "
                "library APIs, error fixes, or current information."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query"},
                    "max_results": {"type": "integer", "default": 5},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_fetch",
            "description": (
                "Fetch and extract readable text from a public http/https URL (such as a link "
                "returned by web_search) to read full articles, documentation, or news details."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "Public http/https URL to fetch"},
                    "max_chars": {"type": "integer", "default": 8000},
                },
                "required": ["url"],
            },
        },
    },
]


def tools_for_mode(mode: IDEMode) -> list[dict]:
    """Return tool schemas allowed in the requested IDE mode."""
    if mode in ("ask", "plan"):
        return [t for t in IDE_TOOL_SCHEMAS if t["function"]["name"] in READ_ONLY_TOOLS]
    if mode == "edit":
        allowed = READ_ONLY_TOOLS | WRITE_TOOLS
        return [t for t in IDE_TOOL_SCHEMAS if t["function"]["name"] in allowed]
    return IDE_TOOL_SCHEMAS


def _resolve_target_path(workspace_path: str, raw_path: str, allow_outside: bool) -> Path:
    root = Path(workspace_path).resolve()
    p = Path(raw_path).expanduser()
    resolved = p.resolve() if p.is_absolute() else (root / p).resolve()
    if allow_outside:
        # If relative path doesn't exist inside workspace, check ~/raw_path (e.g. "Desktop" -> ~/Desktop)
        if not p.is_absolute() and not resolved.exists():
            home_candidate = (Path.home() / raw_path).resolve()
            if home_candidate.exists():
                return home_candidate
        return resolved
    return safe_repo_path(workspace_path, raw_path)


_EXTERNAL_CMD_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?:^|[;&|]\s*)(?:sudo|doas|pkexec)\b"), "system command (privileged)"),
    (re.compile(r"(?:^|[;&|]\s*)(?:apt|apt-get|aptitude|dpkg|snap|flatpak|dnf|yum|zypper|pacman|apk|brew)\s+(?:install|remove|purge|upgrade|update|add)\b"), "system package install"),
    (re.compile(r"\b(?:npm|pnpm)\s+(?:install|i|add|uninstall|remove)\b[^;&|\n]*\s(?:-g|--global)\b|\byarn\s+global\b"), "global Node package install"),
    (re.compile(r"\b(?:pip|pip3)\s+install\b[^;&|\n]*--(?:break-system-packages|user)\b|\b(?:pipx|uv\s+tool)\s+install\b"), "global/user Python package install"),
    (re.compile(r"\b(?:rustup|sdk|nvm|fnm)\s+install\b|(?:curl|wget)\b[^|\n]*\|\s*(?:ba|z)?sh\b"), "system/user toolchain installer"),
    (re.compile(r"(?:>|>>|\b(?:mkdir|cp|mv|rm|tar|unzip|tee|ln|chmod|chown)\b)[^;&|\n]*\s(?:~\/|\/(?:usr|opt|etc|var\/lib|var\/cache|snap|bin|sbin)(?:\/|\b))"), "modifies paths outside workspace"),
)


def detect_external_command_scope(command: str) -> str | None:
    """Return a short scope description if command installs globally or touches system/external paths."""
    cmd = (command or "").strip()
    if not cmd:
        return None
    for pattern, label in _EXTERNAL_CMD_PATTERNS:
        if pattern.search(cmd):
            return label
    return None


def is_outside_workspace(workspace_path: str, tool_name: str, args: dict) -> str | None:
    """Return external scope/path if tool_name accesses outside workspace_path or runs a system install."""
    if tool_name == "run_command" and args:
        return detect_external_command_scope(str(args.get("command", "")))

    root = Path(workspace_path).resolve()
    candidates: list[str] = []
    for key in ("file_path", "sub_path", "dir_path", "source_path", "dest_path"):
        raw = args.get(key)
        if raw and isinstance(raw, str):
            candidates.append(raw)
    raw_list = args.get("file_paths")
    if isinstance(raw_list, list):
        candidates.extend(x for x in raw_list if isinstance(x, str) and x)

    for raw in candidates:
        p = Path(raw).expanduser()
        resolved = p.resolve() if p.is_absolute() else (root / p).resolve()
        if not p.is_absolute() and not resolved.exists():
            home_candidate = (Path.home() / raw).resolve()
            if home_candidate.exists():
                resolved = home_candidate
        if not resolved.is_relative_to(root):
            return str(resolved)
    return None


def validate_write_tool_call(
    workspace_path: str,
    tool_name: str,
    args: dict,
    *,
    allow_external_paths: bool = False,
) -> str | None:
    """
    Dry-run validation for write tools before requesting user approval.
    Returns an actionable error string if the edit would fail or make zero changes, else None.
    """
    if not workspace_path or tool_name not in WRITE_TOOLS:
        return None
    try:
        if tool_name == "search_replace":
            rel = str(args.get("file_path", ""))
            fp = _resolve_target_path(workspace_path, rel, allow_external_paths)
            if not fp.is_file():
                return f"File not found: {rel}. Call list_files or read_files first."
            original = fp.read_text(encoding="utf-8")
            edits = args.get("edits")
            edit_list = (
                edits
                if isinstance(edits, list) and edits
                else [{"old_text": args.get("old_text", ""), "new_text": args.get("new_text", "")}]
            )
            new_source = apply_search_replace_edits(original, edit_list)
            if new_source == original:
                return f"No changes made: '{rel}' already matches the proposed edit."
            ok, err = _validate_syntax(fp, new_source)
            if not ok:
                return err
            return None

        if tool_name == "replace_lines":
            rel = str(args.get("file_path", ""))
            fp = _resolve_target_path(workspace_path, rel, allow_external_paths)
            if not fp.is_file():
                return f"File not found: {rel}"
            start_line = int(args["start_line"])
            end_line = int(args["end_line"])
            if start_line < 1 or end_line < start_line:
                return f"Invalid line range [{start_line}, {end_line}] for {rel}."
            original = fp.read_text(encoding="utf-8")
            lines = original.splitlines(keepends=True)
            if start_line > len(lines):
                return f"start_line ({start_line}) exceeds file length ({len(lines)}) in {rel}."
            new_content = str(args["new_content"])
            rep = new_content if new_content.endswith("\n") else new_content + "\n"
            new_source = "".join(lines[: start_line - 1]) + rep + "".join(lines[end_line:])
            if new_source == original:
                return f"No changes made: '{rel}' lines {start_line}-{end_line} already match."
            ok, err = _validate_syntax(fp, new_source)
            if not ok:
                return err
            return None

        if tool_name == "create_file":
            rel = str(args.get("file_path", ""))
            fp = _resolve_target_path(workspace_path, rel, allow_external_paths)
            content = str(args.get("content", ""))
            if fp.is_file() and fp.read_text(encoding="utf-8", errors="ignore") == content:
                return f"No changes made: '{rel}' already has identical content."
            ok, err = _validate_syntax(fp, content)
            if not ok:
                return err
            return None

        if tool_name == "delete_file":
            rel = str(args.get("file_path", ""))
            fp = _resolve_target_path(workspace_path, rel, allow_external_paths)
            if not fp.exists():
                return f"File not found: {rel}"
            return None

        if tool_name == "move_file":
            src_rel = str(args.get("source_path", ""))
            src = _resolve_target_path(workspace_path, src_rel, allow_external_paths)
            _resolve_target_path(workspace_path, str(args.get("dest_path", "")), allow_external_paths)
            if not src.exists():
                return f"Source not found: {src_rel}"
            return None
    except Exception as exc:
        return str(exc)
    return None


def requires_approval(
    tool_name: str,
    policy: ApprovalPolicy,
    *,
    workspace_path: str = "",
    args: dict | None = None,
    allow_external_paths: bool = False,
) -> bool:
    """Return True if executing tool_name requires user confirmation under policy."""
    if tool_name == "run_command" and args:
        if detect_external_command_scope(str(args.get("command", ""))) is not None:
            return True
    if allow_external_paths and workspace_path and args:
        if is_outside_workspace(workspace_path, tool_name, args) is not None:
            return True
    if tool_name in READ_ONLY_TOOLS:
        return False
    if policy == "full_auto":
        return False
    if policy == "auto_edit":
        return tool_name in EXEC_TOOLS
    # safe: all writes and execs require approval
    return True


_WEB_CACHE_TTL_SECONDS = 300.0
_WEB_CACHE: dict[tuple[str, str, int], tuple[float, object]] = {}


def _exec_web_search(query: str, max_results: int = 5) -> list[dict]:
    """Free DuckDuckGo web search (HTML results with Instant Answer JSON fallback + TTL cache)."""
    q = query.strip()
    if not q:
        return []
    limit = max(1, min(int(max_results or 5), 10))
    cache_key = ("search", q.lower(), limit)
    cached = _WEB_CACHE.get(cache_key)
    if cached and (time.monotonic() - cached[0]) < _WEB_CACHE_TTL_SECONDS:
        return list(cached[1])  # type: ignore[arg-type]

    headers = {"User-Agent": "Mozilla/5.0 (compatible; HyperAgent/1.0)"}
    results: list[dict] = []

    try:
        resp = httpx.post(
            "https://html.duckduckgo.com/html/",
            data={"q": q},
            headers=headers,
            timeout=6.0,
            follow_redirects=True,
        )
        body_low = resp.text.lower() if resp.status_code == 200 else ""
        challenged = any(m in body_low for m in ("anomaly.js", "cf-chl-", "g-recaptcha"))
        if resp.status_code == 200 and not challenged:
            blocks = re.findall(
                r'<a[^>]*class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>.*?'
                r'(?:<a[^>]*class="result__snippet"[^>]*>(.*?)</a>|<div[^>]*class="result__snippet"[^>]*>(.*?)</div>)',
                resp.text,
                flags=re.S,
            )
            for href, raw_title, s1, s2 in blocks[:limit]:
                parsed = urllib.parse.urlparse(href)
                qs = urllib.parse.parse_qs(parsed.query)
                url = urllib.parse.unquote(qs["uddg"][0]) if "uddg" in qs else html.unescape(href)
                title = html.unescape(re.sub(r"<[^>]+>", "", raw_title)).strip()
                snippet = html.unescape(re.sub(r"<[^>]+>", "", s1 or s2 or "")).strip()
                if title or url:
                    results.append({"title": title, "url": url, "snippet": snippet})
    except Exception as exc:
        log.debug("DuckDuckGo HTML search failed: %s", exc)

    if not results:
        try:
            ia = httpx.get(
                "https://api.duckduckgo.com/",
                params={"q": q, "format": "json", "no_html": "1", "skip_disambig": "1"},
                headers=headers,
                timeout=5.0,
            ).json()
            if ia.get("AbstractText"):
                results.append({
                    "title": ia.get("Heading") or q,
                    "url": ia.get("AbstractURL") or "",
                    "snippet": ia["AbstractText"],
                })
            for topic in ia.get("RelatedTopics", [])[:limit]:
                if isinstance(topic, dict) and topic.get("Text"):
                    results.append({
                        "title": topic["Text"].split(" - ")[0][:80],
                        "url": topic.get("FirstURL", ""),
                        "snippet": topic["Text"],
                    })
        except Exception as exc:
            log.debug("DuckDuckGo Instant Answer fallback failed: %s", exc)

    out = results[:limit]
    if out:
        if len(_WEB_CACHE) >= 64:
            _WEB_CACHE.pop(next(iter(_WEB_CACHE)))
        _WEB_CACHE[cache_key] = (time.monotonic(), out)
    return out


def _is_blocked_host(hostname: str) -> bool:
    host = hostname.strip().lower()
    if not host or host in ("localhost", "localhost.localdomain"):
        return True
    try:
        ip = ipaddress.ip_address(host)
        return ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved
    except ValueError:
        return False


def _exec_web_fetch(url: str, max_chars: int = 8000) -> dict:
    """Fetch a public http/https URL and return cleaned readable text (with TTL cache)."""
    clean_url = url.strip()
    parsed = urllib.parse.urlparse(clean_url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError(f"Invalid URL: {url}")
    if _is_blocked_host(parsed.hostname):
        raise ValueError(f"Blocked private/local host: {parsed.hostname}")

    limit = max(500, min(int(max_chars or 8000), 20000))
    cache_key = ("fetch", clean_url, limit)
    cached = _WEB_CACHE.get(cache_key)
    if cached and (time.monotonic() - cached[0]) < _WEB_CACHE_TTL_SECONDS:
        return dict(cached[1])  # type: ignore[arg-type]

    headers = {"User-Agent": "Mozilla/5.0 (compatible; HyperAgent/1.0)"}
    resp = httpx.get(clean_url, headers=headers, timeout=10.0, follow_redirects=True)
    resp.raise_for_status()

    raw = resp.text
    title_m = re.search(r"<title[^>]*>(.*?)</title>", raw, flags=re.I | re.S)
    title = html.unescape(re.sub(r"\s+", " ", title_m.group(1))).strip() if title_m else ""

    cleaned = re.sub(
        r"<(script|style|noscript|svg|nav|footer|header)[^>]*>.*?</\1>",
        " ",
        raw,
        flags=re.I | re.S,
    )
    cleaned = re.sub(r"<[^>]+>", " ", cleaned)
    cleaned = html.unescape(re.sub(r"\s+", " ", cleaned)).strip()
    out = {
        "url": str(resp.url),
        "status_code": resp.status_code,
        "title": title,
        "content": cleaned[:limit],
    }
    if len(_WEB_CACHE) >= 64:
        _WEB_CACHE.pop(next(iter(_WEB_CACHE)))
    _WEB_CACHE[cache_key] = (time.monotonic(), out)
    return out


def _read_file_slice(fp: Path, display_path: str, start: int, end: int) -> dict:
    """Read an inclusive 1-indexed line slice with compact line-number prefixes."""
    all_lines = fp.read_text(encoding="utf-8", errors="ignore").splitlines()
    total_lines = len(all_lines)
    slice_lines = all_lines[start - 1 : end]
    numbered = "\n".join(f"{idx}| {line}" for idx, line in enumerate(slice_lines, start=start))
    payload: dict = {
        "file": display_path,
        "start_line": start,
        "end_line": min(end, total_lines),
        "total_lines": total_lines,
        "truncated": total_lines > end,
        "content": numbered,
    }
    if total_lines > end:
        payload["next_hint"] = (
            f"Truncated at line {end} of {total_lines}. "
            f"Call read_file_lines(file_path='{display_path}', start_line={end + 1}, end_line={min(total_lines, end + 400)}) to read the rest."
        )
    return payload


def execute_ide_tool(
    workspace_path: str,
    tool_name: str,
    args: dict,
    *,
    allow_external_paths: bool = False,
    session_id: str = "",
) -> tuple[str, list[str]]:
    """
    Execute an IDE tool safely inside workspace_path (or externally if approved).
    Returns (json_result_str, changed_files).
    """
    changed_files: list[str] = []
    try:
        if tool_name == "list_files":
            sub = str(args.get("sub_path", "") or "")
            pat = str(args.get("pattern", "") or "").strip()
            resolved_sub = str(_resolve_target_path(workspace_path, sub, allow_external_paths)) if sub else ""
            entries = list_files(
                workspace_path,
                sub_path=resolved_sub,
                max_depth=int(args.get("max_depth", 8 if pat else 4)),
                max_results=500 if pat else 500,
                allow_outside=allow_external_paths,
            )
            if pat:
                matched = []
                for e in entries:
                    if e.get("type") != "file":
                        continue
                    rel = e["path"]
                    name = rel.rsplit("/", 1)[-1]
                    if fnmatch.fnmatch(rel, pat) or fnmatch.fnmatch(name, pat) or (pat.lower() in rel.lower()):
                        matched.append(rel)
                        if len(matched) >= 100:
                            break
                return json.dumps({"files": matched, "count": len(matched)}), changed_files
            return json.dumps({"entries": entries[:200]}), changed_files

        if tool_name == "find_files":
            pat = str(args["pattern"]).strip()
            sub = str(args.get("sub_path", ""))
            entries = list_files(
                workspace_path,
                sub_path=sub,
                max_depth=8,
                max_results=500,
                allow_outside=allow_external_paths,
            )
            matched = []
            for e in entries:
                if e.get("type") != "file":
                    continue
                rel = e["path"]
                name = rel.rsplit("/", 1)[-1]
                if fnmatch.fnmatch(rel, pat) or fnmatch.fnmatch(name, pat) or (pat.lower() in rel.lower()):
                    matched.append(rel)
                    if len(matched) >= 100:
                        break
            return json.dumps({"files": matched, "count": len(matched)}), changed_files

        if tool_name == "search_code":
            sub = str(args.get("sub_path", ""))
            search_root = (
                _resolve_target_path(workspace_path, sub, allow_external_paths)
                if sub
                else Path(workspace_path).resolve()
            )
            hits = search(
                search_root,
                args["pattern"],
                glob=args.get("glob"),
                fixed_strings=bool(args.get("fixed_strings", False)),
                context_lines=1,
                max_results=40,
            )
            ws_root = Path(workspace_path).resolve()
            compact_hits = []
            for h in hits[:40]:
                fp = Path(h["file"])
                try:
                    rel = fp.resolve().relative_to(ws_root).as_posix()
                except Exception:
                    rel = h["file"]
                compact_hits.append({
                    "file": rel,
                    "line": h["line_number"],
                    "text": h["text"][:220],
                })
            return json.dumps({"hits": compact_hits, "count": len(compact_hits)}), changed_files

        if tool_name == "read_file_lines":
            fp = _resolve_target_path(workspace_path, args["file_path"], allow_external_paths)
            if not fp.exists():
                raise FileNotFoundError(f"File not found: {args['file_path']}")
            start = max(1, int(args.get("start_line", 1)))
            end = min(int(args.get("end_line", 400)), start + 600)
            payload = _read_file_slice(fp, args["file_path"], start, end)
            return json.dumps(payload), changed_files

        if tool_name == "read_files":
            paths = args.get("file_paths") or []
            if isinstance(paths, str):
                paths = [paths]
            if not isinstance(paths, list) or not paths:
                raise ValueError("file_paths must be a non-empty list of file paths")
            start = max(1, int(args.get("start_line", 1)))
            end = min(int(args.get("end_line", 400)), start + 600)
            results: list[dict] = []
            for rel in paths[:8]:
                try:
                    fp = _resolve_target_path(workspace_path, str(rel), allow_external_paths)
                    if not fp.is_file():
                        results.append({"file": str(rel), "error": f"File not found: {rel}"})
                        continue
                    results.append(_read_file_slice(fp, str(rel), start, end))
                except Exception as exc:
                    results.append({"file": str(rel), "error": str(exc)})
            return json.dumps({"files": results}), changed_files

        if tool_name == "get_file_symbols":
            fp = _resolve_target_path(workspace_path, args["file_path"], allow_external_paths)
            summary = file_summary(fp)
            return json.dumps({"summary": summary}), changed_files

        if tool_name == "get_repo_outline":
            sub = str(args.get("sub_path", ""))
            max_files = max(1, min(int(args.get("max_files", 25)), 50))
            entries = list_files(workspace_path, sub_path=sub, max_depth=5, max_results=300)
            ws_root = Path(workspace_path).resolve()
            outlines: list[str] = []
            for e in entries:
                if e.get("type") != "file":
                    continue
                if not e["path"].endswith((".py", ".ts", ".tsx", ".js", ".jsx")):
                    continue
                fp = ws_root / e["path"]
                outlines.append(file_summary(fp))
                if len(outlines) >= max_files:
                    break
            return json.dumps({"outline": "\n".join(outlines)}), changed_files

        if tool_name == "git_status":
            try:
                return json.dumps(git_status_summary(workspace_path)), changed_files
            except Exception:
                return json.dumps({"error": "Workspace is not a git repository"}), changed_files

        if tool_name == "git_log":
            try:
                commits = git_log_summary(workspace_path, limit=int(args.get("limit", 10)))
                return json.dumps({"commits": commits}), changed_files
            except Exception:
                return json.dumps({"commits": [], "note": "Workspace is not a git repository"}), changed_files

        if tool_name == "git_diff":
            try:
                diff = get_diff(workspace_path)
                return json.dumps({"diff": diff[:8000]}), changed_files
            except Exception:
                return json.dumps({"diff": "", "note": "Workspace is not a git repository"}), changed_files

        if tool_name == "update_steps":
            steps = args.get("steps", [])
            return json.dumps({"ok": True, "count": len(steps)}), changed_files

        if tool_name == "search_symbol":
            hits = search_symbol(
                workspace_path,
                args["symbol"],
                language=str(args.get("language", "")),
            )
            return json.dumps({"hits": hits[:30]}), changed_files

        if tool_name == "search_replace":
            edits = args.get("edits")
            res = search_replace(
                workspace_path,
                args["file_path"],
                args.get("old_text", ""),
                args.get("new_text", ""),
                edits=edits,
                allow_outside=allow_external_paths,
            )
            changed_files.append(args["file_path"])
            return json.dumps({"ok": True, **res}), changed_files

        if tool_name == "replace_lines":
            fp = _resolve_target_path(workspace_path, args["file_path"], allow_external_paths)
            if not fp.is_file():
                raise FileNotFoundError(f"File not found: {args['file_path']}")
            new_src = replace_lines(
                fp,
                int(args["start_line"]),
                int(args["end_line"]),
                str(args["new_content"]),
            )
            changed_files.append(args["file_path"])
            return json.dumps({"ok": True, "file": args["file_path"], "bytes_written": len(new_src)}), changed_files

        if tool_name == "create_file":
            fp = _resolve_target_path(workspace_path, args["file_path"], allow_external_paths)
            create_file(fp, args["content"])
            changed_files.append(args["file_path"])
            return json.dumps({"ok": True, "file": args["file_path"]}), changed_files

        if tool_name == "create_dir":
            dp = _resolve_target_path(workspace_path, args["dir_path"], allow_external_paths)
            dp.mkdir(parents=True, exist_ok=True)
            changed_files.append(args["dir_path"])
            return json.dumps({"ok": True, "dir": args["dir_path"]}), changed_files

        if tool_name == "move_file":
            src = _resolve_target_path(workspace_path, args["source_path"], allow_external_paths)
            dst = _resolve_target_path(workspace_path, args["dest_path"], allow_external_paths)
            if not src.exists():
                raise FileNotFoundError(f"Source not found: {args['source_path']}")
            if dst.is_dir():
                dst = dst / src.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dst))
            changed_files.extend([args["source_path"], args["dest_path"]])
            return json.dumps({"ok": True, "from": args["source_path"], "to": args["dest_path"]}), changed_files

        if tool_name == "delete_file":
            fp = _resolve_target_path(workspace_path, args["file_path"], allow_external_paths)
            delete_file(fp)
            changed_files.append(args["file_path"])
            return json.dumps({"ok": True, "deleted": args["file_path"]}), changed_files

        if tool_name == "verify_project":
            from ...config import settings

            cmds = args.get("commands")
            if settings.sandbox_mode == "docker" and session_id:
                from ...sandbox import exec_command
                from ...tools import auto_detect_verifier_commands

                run_cmds = cmds or auto_detect_verifier_commands(workspace_path)
                results_out = []
                all_passed = True
                for cmd in run_cmds:
                    r = exec_command(session_id, cmd)
                    ok = r.exit_code == 0
                    results_out.append({
                        "command": cmd,
                        "exit_code": r.exit_code,
                        "passed": ok,
                        "output_tail": ((r.stdout or "") + "\n" + (r.stderr or "")).strip()[-2500:],
                    })
                    if not ok:
                        all_passed = False
                        break
                return json.dumps({"passed": all_passed, "skipped": not run_cmds, "results": results_out}), changed_files

            res = verify_project(workspace_path, commands=cmds)
            return json.dumps(res), changed_files

        if tool_name == "run_command":
            from ...config import settings
            is_bg = bool(args.get("background", False))
            if is_bg:
                if settings.sandbox_mode == "docker" and session_id:
                    from ...sandbox import exec_background_command
                    return json.dumps(exec_background_command(session_id, args["command"])), changed_files
                return json.dumps(start_background_command(workspace_path, args["command"])), changed_files

            if settings.sandbox_mode == "docker" and session_id:
                from ...sandbox import exec_command
                res = exec_command(session_id, args["command"])
            else:
                res = run_command(
                    workspace_path,
                    args["command"],
                    timeout=int(args.get("timeout", 120) or 120),
                )
            return json.dumps(res.to_dict()), changed_files

        if tool_name == "stop_background_command":
            job_id = str(args.get("job_id", ""))
            if ":" in job_id:
                from ...sandbox import stop_background_command as sandbox_stop_bg
                return json.dumps(sandbox_stop_bg(job_id)), changed_files
            return json.dumps(stop_background_command(job_id)), changed_files

        if tool_name == "web_search":
            hits = _exec_web_search(str(args.get("query", "")), int(args.get("max_results", 5)))
            return json.dumps({"query": args.get("query", ""), "results": hits}), changed_files

        if tool_name == "web_fetch":
            data = _exec_web_fetch(str(args.get("url", "")), int(args.get("max_chars", 8000)))
            return json.dumps(data), changed_files

        return json.dumps({"error": f"Unknown tool: {tool_name}"}), changed_files

    except Exception as exc:
        log.warning("IDE tool '%s' failed: %s", tool_name, exc)
        return json.dumps({"error": str(exc)}), changed_files
