"""
Tool schemas, approval policy checks, and safe execution for the interactive IDE agent.
"""

import html
import ipaddress
import json
import logging
import re
import shutil
import urllib.parse
from pathlib import Path
from typing import Literal

import httpx

from ...tools import (
    create_file,
    delete_file,
    file_summary,
    get_diff,
    list_files,
    read_lines,
    run_command,
    safe_repo_path,
    search,
    search_replace,
    start_background_command,
    stop_background_command,
)

log = logging.getLogger(__name__)

IDEMode = Literal["ask", "edit", "agent"]
ApprovalPolicy = Literal["safe", "auto_edit", "full_auto"]

READ_ONLY_TOOLS = {
    "list_files",
    "search_code",
    "read_file_lines",
    "get_file_symbols",
    "git_diff",
    "web_search",
    "web_fetch",
    "update_steps",
}
WRITE_TOOLS = {"search_replace", "create_file", "create_dir", "move_file", "delete_file"}
EXEC_TOOLS = {"run_command", "stop_background_command"}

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
            "name": "search_code",
            "description": "Search repository files using ripgrep.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Regex or literal search pattern."},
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
                    "end_line": {"type": "integer", "default": 200},
                },
                "required": ["file_path"],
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
            "name": "search_replace",
            "description": "Replace a unique text block in an existing file. Validates syntax before writing.",
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {"type": "string"},
                    "old_text": {"type": "string"},
                    "new_text": {"type": "string"},
                },
                "required": ["file_path", "old_text", "new_text"],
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
    if mode == "ask":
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


def is_outside_workspace(workspace_path: str, tool_name: str, args: dict) -> str | None:
    """Return the first resolved path outside workspace_path across tool path args, else None."""
    root = Path(workspace_path).resolve()
    for key in ("file_path", "sub_path", "dir_path", "source_path", "dest_path"):
        raw = args.get(key)
        if not raw or not isinstance(raw, str):
            continue
        p = Path(raw).expanduser()
        resolved = p.resolve() if p.is_absolute() else (root / p).resolve()
        if not p.is_absolute() and not resolved.exists():
            home_candidate = (Path.home() / raw).resolve()
            if home_candidate.exists():
                resolved = home_candidate
        if not resolved.is_relative_to(root):
            return str(resolved)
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


def _exec_web_search(query: str, max_results: int = 5) -> list[dict]:
    """Free DuckDuckGo web search (HTML results with Instant Answer JSON fallback)."""
    q = query.strip()
    if not q:
        return []
    limit = max(1, min(int(max_results or 5), 10))
    headers = {"User-Agent": "Mozilla/5.0 (compatible; HyperAgent/1.0)"}
    results: list[dict] = []

    try:
        resp = httpx.post(
            "https://html.duckduckgo.com/html/",
            data={"q": q},
            headers=headers,
            timeout=10.0,
            follow_redirects=True,
        )
        if resp.status_code == 200:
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
                timeout=8.0,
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

    return results[:limit]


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
    """Fetch a public http/https URL and return cleaned readable text."""
    parsed = urllib.parse.urlparse(url.strip())
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError(f"Invalid URL: {url}")
    if _is_blocked_host(parsed.hostname):
        raise ValueError(f"Blocked private/local host: {parsed.hostname}")

    limit = max(500, min(int(max_chars or 8000), 20000))
    headers = {"User-Agent": "Mozilla/5.0 (compatible; HyperAgent/1.0)"}
    resp = httpx.get(url.strip(), headers=headers, timeout=12.0, follow_redirects=True)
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
    return {
        "url": str(resp.url),
        "status_code": resp.status_code,
        "title": title,
        "content": cleaned[:limit],
    }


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
            sub = args.get("sub_path", "")
            resolved_sub = str(_resolve_target_path(workspace_path, sub, allow_external_paths)) if sub else ""
            entries = list_files(
                workspace_path,
                sub_path=resolved_sub,
                max_depth=int(args.get("max_depth", 4)),
                allow_outside=allow_external_paths,
            )
            return json.dumps({"entries": entries[:200]}), changed_files

        if tool_name == "search_code":
            hits = search(
                workspace_path,
                args["pattern"],
                glob=args.get("glob"),
                fixed_strings=bool(args.get("fixed_strings", False)),
                max_results=50,
            )
            return json.dumps({"hits": hits[:50]}), changed_files

        if tool_name == "read_file_lines":
            fp = _resolve_target_path(workspace_path, args["file_path"], allow_external_paths)
            if not fp.exists():
                raise FileNotFoundError(f"File not found: {args['file_path']}")
            start = max(1, int(args.get("start_line", 1)))
            end = min(int(args.get("end_line", 200)), start + 300)
            all_lines = fp.read_text(encoding="utf-8", errors="ignore").splitlines()
            total_lines = len(all_lines)
            slice_lines = all_lines[start - 1 : end]
            content = "\n".join(slice_lines)
            return json.dumps({
                "file": args["file_path"],
                "start_line": start,
                "end_line": min(end, total_lines),
                "total_lines": total_lines,
                "truncated": total_lines > end,
                "content": content,
            }), changed_files

        if tool_name == "get_file_symbols":
            fp = _resolve_target_path(workspace_path, args["file_path"], allow_external_paths)
            summary = file_summary(fp)
            return json.dumps({"summary": summary}), changed_files

        if tool_name == "git_diff":
            try:
                diff = get_diff(workspace_path)
                return json.dumps({"diff": diff[:8000]}), changed_files
            except Exception:
                return json.dumps({"diff": "", "note": "Workspace is not a git repository"}), changed_files

        if tool_name == "update_steps":
            steps = args.get("steps", [])
            return json.dumps({"ok": True, "count": len(steps)}), changed_files

        if tool_name == "search_replace":
            res = search_replace(
                workspace_path,
                args["file_path"],
                args["old_text"],
                args["new_text"],
                allow_outside=allow_external_paths,
            )
            changed_files.append(args["file_path"])
            return json.dumps({"ok": True, **res}), changed_files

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
                res = run_command(workspace_path, args["command"])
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
