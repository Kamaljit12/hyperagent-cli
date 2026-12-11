"""
Hyper Agent — Claude Code-style interactive terminal coding agent.

Usage:
  hyperagent
  hyperagent --path /path/to/repo
  hyperagent --provider ollama_chat --model qwen2.5-coder:latest --base-url http://localhost:11434
"""

import argparse
import base64
from contextlib import contextmanager
import difflib
import getpass
import html
import json
import logging
import mimetypes
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Optional

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")


def _quiet_interrupt_hook(exc_type, exc_value, exc_tb) -> None:
    if issubclass(exc_type, (KeyboardInterrupt, EOFError)):
        try:
            print("\nCancelled. Bye!", flush=True)
        except BaseException:
            pass
        return
    sys.__excepthook__(exc_type, exc_value, exc_tb)


sys.excepthook = _quiet_interrupt_hook

_HEAVY_LOADED = False
_HEAVY_LOCK = threading.Lock()
_LAZY_EXPORTS = {
    "git",
    "httpx",
    "compact_ide_session",
    "delete_ide_session",
    "get_ide_session_info",
    "list_ide_sessions",
    "rename_ide_session",
    "request_ide_cancel",
    "resume_ide_approval",
    "run_ide_turn",
    "EXEC_TOOLS",
    "WRITE_TOOLS",
    "cleanup_snapshots",
    "get_diff",
    "list_files",
    "rollback",
    "safe_repo_path",
    "apply_search_replace_edits",
    "auto_detect_verifier_commands",
}


def _ensure_heavy_imports() -> None:
    """Lazily load ADK/LangGraph/Git/HTTPX modules after fast CLI arg parsing/startup."""
    global _HEAVY_LOADED
    if _HEAVY_LOADED:
        return
    with _HEAVY_LOCK:
        if _HEAVY_LOADED:
            return
        import git as _git
        import httpx as _httpx
        from .agents.ide import (
            compact_ide_session as _compact_ide_session,
            delete_ide_session as _delete_ide_session,
            get_ide_session_info as _get_ide_session_info,
            list_ide_sessions as _list_ide_sessions,
            rename_ide_session as _rename_ide_session,
            request_ide_cancel as _request_ide_cancel,
            resume_ide_approval as _resume_ide_approval,
            run_ide_turn as _run_ide_turn,
        )
        from .agents.ide.tools_registry import EXEC_TOOLS as _EXEC_TOOLS, WRITE_TOOLS as _WRITE_TOOLS
        from .tools import (
            cleanup_snapshots as _cleanup_snapshots,
            get_diff as _get_diff,
            list_files as _list_files,
            rollback as _rollback,
            safe_repo_path as _safe_repo_path,
        )
        from .tools.ide_tools import apply_search_replace_edits as _apply_search_replace_edits
        from .tools.verifier import auto_detect_verifier_commands as _auto_detect_verifier_commands

        globals().update({
            "git": _git,
            "httpx": _httpx,
            "compact_ide_session": _compact_ide_session,
            "delete_ide_session": _delete_ide_session,
            "get_ide_session_info": _get_ide_session_info,
            "list_ide_sessions": _list_ide_sessions,
            "rename_ide_session": _rename_ide_session,
            "request_ide_cancel": _request_ide_cancel,
            "resume_ide_approval": _resume_ide_approval,
            "run_ide_turn": _run_ide_turn,
            "EXEC_TOOLS": _EXEC_TOOLS,
            "WRITE_TOOLS": _WRITE_TOOLS,
            "cleanup_snapshots": _cleanup_snapshots,
            "get_diff": _get_diff,
            "list_files": _list_files,
            "rollback": _rollback,
            "safe_repo_path": _safe_repo_path,
            "apply_search_replace_edits": _apply_search_replace_edits,
            "auto_detect_verifier_commands": _auto_detect_verifier_commands,
        })
        _HEAVY_LOADED = True


def __getattr__(name: str):
    if name in _LAZY_EXPORTS:
        _ensure_heavy_imports()
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


from . import __version__
from .config import settings
from .llm.profile_store import (
    BudgetConfig,
    LLMProfile,
    RoleConfig,
    get as get_profile,
    save as save_profile,
)

try:
    from rich import box
    from rich.console import Console
    from rich.live import Live
    from rich.markdown import Markdown
    from rich.panel import Panel
    from rich.rule import Rule
    from rich.syntax import Syntax
    from rich.table import Table
    from rich.text import Text
    _HAS_RICH = True
except ImportError:
    _HAS_RICH = False

try:
    from prompt_toolkit import PromptSession
    from prompt_toolkit.application import Application
    from prompt_toolkit.completion import Completer, Completion
    from prompt_toolkit.formatted_text import HTML
    from prompt_toolkit.history import FileHistory
    from prompt_toolkit.key_binding import KeyBindings
    from prompt_toolkit.layout import HSplit, Layout, Window
    from prompt_toolkit.layout.controls import FormattedTextControl
    from prompt_toolkit.mouse_events import MouseEvent, MouseEventType
    from prompt_toolkit.styles import Style as PTKStyle
    from prompt_toolkit.widgets import Frame
    _HAS_PTK = True
except ImportError:
    _HAS_PTK = False


_PROVIDERS = ["ollama_chat", "ollama_cloud", "gemini", "openai", "anthropic", "groq", "mistral"]
_SLASH_COMMANDS = [
    "/init",
    "/model",
    "/vision",
    "/mode",
    "/policy",
    "/session",
    "/sessions",
    "/status",
    "/rename",
    "/usage",
    "/context",
    "/cost",
    "/compact",
    "/files",
    "/diff",
    "/undo",
    "/copy",
    "/paste",
    "/doctor",
    "/version",
    "/clear",
    "/help",
    "/exit",
]

console = Console() if _HAS_RICH else None


def _print(msg: str, style: str = "") -> None:
    if console:
        console.print(msg, style=style or None)
    else:
        print(msg)


def _print_md(text: str) -> None:
    if console:
        console.print(Markdown(text))
    else:
        print(text)


def _print_diff(diff_text: str) -> None:
    if not diff_text.strip():
        _print("(no uncommitted changes)", style="dim")
        return
    if console:
        console.print(Syntax(diff_text, "diff", theme="monokai", word_wrap=True))
    else:
        print(diff_text)


def _fetch_ollama_models(base_url: str) -> list[str]:
    _ensure_heavy_imports()
    url = base_url.rstrip("/") + "/api/tags"
    try:
        resp = httpx.get(url, timeout=3.0)
        resp.raise_for_status()
        data = resp.json()
        return [m["name"] for m in data.get("models", []) if m.get("name")]
    except Exception:
        return []


_PROVIDER_ENV_VARS = {
    "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    "openai": ("OPENAI_API_KEY",),
    "anthropic": ("ANTHROPIC_API_KEY",),
    "groq": ("GROQ_API_KEY",),
    "mistral": ("MISTRAL_API_KEY",),
    "ollama_cloud": ("OLLAMA_API_KEY",),
}


def _resolve_saved_api_key(existing: Optional[LLMProfile], provider: str, api_base: str = "") -> str:
    if existing is not None:
        key = existing.saved_api_key(provider, api_base)
        if key:
            return key
    return ""


def _matching_env_key(provider: str, api_base: str = "") -> tuple[str, str]:
    key_bucket = "ollama_cloud" if "ollama.com" in (api_base or "").lower() else provider
    for env_name in _PROVIDER_ENV_VARS.get(key_bucket, ()):
        val = os.environ.get(env_name, "").strip()
        if val:
            return env_name, val
    return "", ""


def _prompt_optional_api_key(label: str, saved_key: str, env_name: str) -> str:
    """Prompt for an API key, reusing saved_key or env var when user presses Enter."""
    if saved_key:
        hint = f"****{saved_key[-4:]}" if len(saved_key) >= 4 else "****"
        entered = getpass.getpass(f"API Key for {label} (hidden, Enter to keep {hint}): ").strip()
        return entered or saved_key
    if env_name:
        entered = getpass.getpass(f"API Key for {label} (hidden, Enter to use ${env_name}): ").strip()
        return entered
    entered = getpass.getpass(f"API Key for {label} (hidden): ").strip()
    if entered:
        return entered
    _print(f"  ! API key is required for {label} (no previously saved key found).", style="yellow")
    return getpass.getpass(f"API Key for {label} (hidden): ").strip()


def configure_model_interactive(profile_name: str = "default") -> LLMProfile:
    """Interactive wizard to set provider, model ID, API key (optional if already saved), or Ollama URL."""
    existing = get_profile(profile_name)
    existing_coder = existing.roles.get("CODER") if existing else None

    default_prov_idx = 1
    if existing_coder:
        if existing_coder.provider in ("ollama", "ollama_chat") and "ollama.com" in (existing_coder.api_base or "").lower():
            default_prov_idx = _PROVIDERS.index("ollama_cloud") + 1
        elif existing_coder.provider in _PROVIDERS:
            default_prov_idx = _PROVIDERS.index(existing_coder.provider) + 1

    _print("\n=== Hyper Agent — Configure LLM Provider ===", style="bold cyan")
    for i, p in enumerate(_PROVIDERS, 1):
        if p == "ollama_chat":
            label = f"{p} (local Ollama)"
        elif p == "ollama_cloud":
            label = f"{p} (Ollama Cloud)"
        else:
            label = p
        print(f"  {i}. {label}")

    choice = input(f"Select provider [1-{len(_PROVIDERS)}, default={default_prov_idx}]: ").strip() or str(default_prov_idx)
    if choice.isdigit() and 1 <= int(choice) <= len(_PROVIDERS):
        provider = _PROVIDERS[int(choice) - 1]
    else:
        provider = choice

    api_base = ""
    api_key = ""
    model = ""
    models: list[str] = []
    same_provider_coder = ""
    if existing_coder:
        if provider == "ollama_cloud" and "ollama.com" in (existing_coder.api_base or "").lower():
            same_provider_coder = existing_coder.model
        elif provider == existing_coder.provider and "ollama.com" not in (existing_coder.api_base or "").lower():
            same_provider_coder = existing_coder.model

    if provider in ("ollama", "ollama_chat"):
        provider = "ollama_chat"
        default_base = (
            existing_coder.api_base
            if existing_coder and existing_coder.provider in ("ollama", "ollama_chat") and existing_coder.api_base and "ollama.com" not in existing_coder.api_base.lower()
            else "http://localhost:11434"
        )
        api_base = input(f"Ollama Base URL [{default_base}]: ").strip() or default_base
        models = _fetch_ollama_models(api_base)
        if models:
            _print("\nInstalled Ollama models:", style="bold")
            for i, m in enumerate(models, 1):
                print(f"  {i}. {m}")
            default_m = str(models.index(same_provider_coder) + 1) if same_provider_coder in models else "1"
            m_choice = input(f"Select Coding (CODER) model [number or name, default={default_m}]: ").strip() or default_m
            if m_choice.isdigit() and 1 <= int(m_choice) <= len(models):
                model = models[int(m_choice) - 1]
            else:
                model = m_choice
        else:
            _print(f"(Could not list models from {api_base}; enter model name manually)", style="yellow")
            hint = f" [Enter={same_provider_coder}]" if same_provider_coder else " (e.g. qwen2.5-coder:latest)"
            model = input(f"Coding (CODER) Model ID{hint}: ").strip() or same_provider_coder
    elif provider == "ollama_cloud":
        provider = "ollama_chat"
        api_base = "https://ollama.com"
        hint = f" [Enter={same_provider_coder}]" if same_provider_coder else " (e.g. qwen3-coder:480b-cloud)"
        model = input(f"Coding (CODER) Model ID for ollama_cloud{hint}: ").strip() or same_provider_coder
        saved_key = _resolve_saved_api_key(existing, provider, api_base)
        env_name, _ = _matching_env_key(provider, api_base)
        api_key = _prompt_optional_api_key("ollama_cloud", saved_key, env_name)
    else:
        hint = f" [Enter={same_provider_coder}]" if same_provider_coder else " (e.g. gpt-4.1, gemini-2.5-pro)"
        model = input(f"Coding (CODER) Model ID for {provider}{hint}: ").strip() or same_provider_coder
        saved_key = _resolve_saved_api_key(existing, provider, api_base)
        env_name, _ = _matching_env_key(provider, api_base)
        api_key = _prompt_optional_api_key(provider, saved_key, env_name)

    role_cfg = RoleConfig(provider=provider, model=model, api_key=api_key, api_base=api_base)
    roles: dict[str, RoleConfig] = {"ARCHITECT": role_cfg, "CODER": role_cfg, "SELF_CORRECT": role_cfg}

    def _resolve_pick(raw: str, default_val: str) -> str:
        val = raw.strip() or default_val
        if models and val.isdigit() and 1 <= int(val) <= len(models):
            return models[int(val) - 1]
        return val

    arch_raw = input(f"Planner (ARCHITECT) model [number or ID, Enter={model}]: ")
    ver_raw = input(f"Verifier (SELF_CORRECT) model [number or ID, Enter={model}]: ")
    arch_model = _resolve_pick(arch_raw, model)
    ver_model = _resolve_pick(ver_raw, model)
    roles["ARCHITECT"] = RoleConfig(provider=provider, model=arch_model, api_key=api_key, api_base=api_base)
    roles["SELF_CORRECT"] = RoleConfig(provider=provider, model=ver_model, api_key=api_key, api_base=api_base)

    existing_vis = existing.roles.get("VISION") if existing else None
    vis_prompt_default = existing_vis.model if existing_vis else "auto"
    vis_raw = input(f"Vision (VISION) model [number, ID, 'auto', Enter={vis_prompt_default}]: ").strip()
    if not vis_raw and existing_vis is not None:
        roles["VISION"] = existing_vis
    elif vis_raw and vis_raw.lower() != "auto":
        vis_model = _resolve_pick(vis_raw, "")
        if vis_model:
            roles["VISION"] = RoleConfig(provider=provider, model=vis_model, api_key=api_key, api_base=api_base)

    merged_keys = dict(existing.provider_keys) if existing else {}
    profile = LLMProfile(
        profile=profile_name,
        roles=roles,
        provider_keys=merged_keys,
        budget=existing.budget if existing else BudgetConfig(),
        created_at=existing.created_at if existing else "",
    )
    saved = save_profile(profile)
    vis_summary = roles["VISION"].litellm_model() if "VISION" in roles else "auto"
    _print(
        f"Saved profile '{profile_name}' — "
        f"Coder: {roles['CODER'].litellm_model()} · "
        f"Planner: {roles['ARCHITECT'].litellm_model()} · "
        f"Verifier: {roles['SELF_CORRECT'].litellm_model()} · "
        f"Vision: {vis_summary}\n",
        style="green",
    )
    return saved


_LOGO_LINES = [
    ("█ █ █▄█ █▀█ █▀▀ █▀█   ▄▀█ █▀▀ █▀▀ █▄ █ ▀█▀", "bold bright_cyan"),
    ("█▀█  █  █▀▀ █▀▀ █▀▄   █▀█ █ █ █▀▀ █ ▀█  █ ", "bold cyan"),
    ("▀ ▀  ▀  ▀   ▀▀▀ ▀ ▀   ▀ ▀ ▀▀▀ ▀▀▀ ▀  ▀  ▀ ", "bold bright_blue"),
]


def _print_banner(
    workspace_path: str,
    active_model: str,
    mode: str,
    policy: str,
    engine: str = "adk",
    roles: Optional[dict] = None,
) -> None:
    branch = "detached"
    try:
        _ensure_heavy_imports()
        branch = git.Repo(workspace_path).active_branch.name
    except Exception:
        pass

    coder_m = roles["CODER"].litellm_model() if roles and "CODER" in roles else active_model
    arch_m = roles["ARCHITECT"].litellm_model() if roles and "ARCHITECT" in roles else coder_m
    ver_m = roles["SELF_CORRECT"].litellm_model() if roles and "SELF_CORRECT" in roles else coder_m
    vis_m = roles["VISION"].litellm_model() if roles and "VISION" in roles else "auto"

    if console:
        from rich.console import Group

        ws_name = Path(workspace_path).name or workspace_path
        grid = Table.grid(padding=(0, 2))
        grid.add_column(style="dim white", no_wrap=True)
        grid.add_column()
        grid.add_row("Version", f"[bold green]v{__version__}[/bold green]")
        grid.add_row("Workspace", f"[bold white]{workspace_path}[/bold white] [white]({branch})[/white]")
        grid.add_row("Coder", f"[bold cyan]{coder_m}[/bold cyan]")
        if arch_m != coder_m or ver_m != coder_m:
            grid.add_row("Planner", f"[bold cyan]{arch_m}[/bold cyan]  [white]·  Verifier:[/white] [bold cyan]{ver_m}[/bold cyan]")
        else:
            grid.add_row("Planner / Verifier", f"[white]same ({coder_m})[/white]")
        grid.add_row("Vision", f"[bright_blue]{vis_m}[/bright_blue]")
        grid.add_row("Mode", f"[bold yellow]{mode}[/bold yellow] · policy: [bold yellow]{policy}[/bold yellow] · engine: [bold cyan]{engine}[/bold cyan]")

        def _make_panel(revealed_rows: int, show_details: bool) -> Panel:
            logo_txt = Text()
            for idx, (ln, st) in enumerate(_LOGO_LINES):
                if idx > 0:
                    logo_txt.append("\n")
                logo_txt.append(ln if idx < revealed_rows else " " * len(ln), style=st)
            parts: list[object] = [logo_txt]
            if show_details:
                parts.append(Text.from_markup(f"\n[bold green]● ready[/bold green]  [bold white on #1f6feb] v{__version__} [/bold white on #1f6feb]\n"))
                parts.append(grid)
                parts.append(Text.from_markup("\n[dim white]Tips: Shift+Enter / Alt+Enter / \\+Enter newline · @file: attach · Alt+V / Ctrl+V paste · /help[/dim white]"))
            return Panel(
                Group(*parts),
                title=f"[bold cyan]Hyper Agent[/bold cyan] [bold green]v{__version__}[/bold green] [white]· {ws_name}[/white]",
                border_style="cyan",
                box=box.ROUNDED,
                padding=(1, 2),
                expand=False,
            )

        if console.is_terminal:
            with Live(_make_panel(1, False), console=console, refresh_per_second=20) as live:
                for step in (1, 2, 3):
                    live.update(_make_panel(step, False))
                    time.sleep(0.06)
                live.update(_make_panel(3, True))
        else:
            console.print(_make_panel(3, True))
        console.print()
    else:
        print(
            f"\nHYPER AGENT v{__version__} ({workspace_path} | {branch})\n"
            f"Coder: {coder_m} | Planner: {arch_m} | Verifier: {ver_m} | Vision: {vis_m}\n"
            f"Mode: {mode} | Policy: {policy} | Engine: {engine}\n"
            f"@file: / @dir: attach | /paste screenshot | /model switch | /help commands\n"
        )


def _print_help() -> None:
    if console:
        table = Table(box=None, show_header=False, padding=(0, 2))
        table.add_column("Command", style="cyan", no_wrap=True)
        table.add_column("Description", style="dim")
        cmds = [
            ("/init", "Generate HYPERAGENT.md project context file"),
            ("/model [model_id]", "Configure provider/model, or quick-switch model keeping API key"),
            ("/vision", "Configure optional vision helper model for images (default: auto)"),
            ("/mode [ask|plan|edit|agent]", "Show or switch agent mode"),
            ("/policy [safe|auto_edit|full_auto]", "Show or switch approval policy"),
            ("/session, /status", "Show current session, model, and context status"),
            ("/sessions", "List and resume recent saved sessions"),
            ("/rename <name>", "Rename the current session"),
            ("/usage, /cost", "Show token, context, and USD usage"),
            ("/context", "Show context window meter"),
            ("/compact", "Summarize older chat history to save context"),
            ("/files", "List workspace files (top 2 levels)"),
            ("/diff [compact|file]", "Show per-file diff summary and colored hunks"),
            ("/undo [last]", "Discard all uncommitted changes, or revert last turn"),
            ("/copy", "Copy the last assistant reply to clipboard"),
            ("/paste", "Attach copied screenshot/image from clipboard (or press Alt+V)"),
            ("Shift+Enter / \\+Enter", "Insert a new line (also Alt+Enter or Ctrl+J)"),
            ("/doctor", "Check Git, ripgrep, Docker, and LLM profile health"),
            ("/version", "Show current Hyper Agent version"),
            ("/clear", "Start a fresh conversation session"),
            ("/help", "Show this help"),
            ("/exit", "Quit"),
        ]
        for cmd, desc in cmds:
            table.add_row(cmd, desc)
        console.print(Panel(table, title="[bold]Commands[/bold]", border_style="bright_black", box=box.ROUNDED, expand=False))
    else:
        _print(
            "\nCommands:\n"
            "  /init | /model | /mode <ask|edit|agent> | /policy <safe|auto_edit|full_auto>\n"
            "  /diff | /undo | /compact | /cost | /clear | /help | /exit\n"
        )


def _configure_cli_logging() -> None:
    """Route internal framework/LLM logs to ~/.hyperagent/hyperagent.log instead of the terminal."""
    log_path = Path.home() / ".hyperagent" / "hyperagent.log"
    handler: logging.Handler
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(log_path, encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s [%(name)s] %(message)s"))
    except OSError:
        handler = logging.NullHandler()

    root = logging.getLogger()
    for h in list(root.handlers):
        root.removeHandler(h)
    root.addHandler(handler)
    root.setLevel(logging.WARNING)

    for name in ("agent_service", "google_adk", "LiteLLM", "litellm", "httpx", "httpcore"):
        lg = logging.getLogger(name)
        for h in list(lg.handlers):
            lg.removeHandler(h)
        lg.propagate = True
        lg.setLevel(logging.WARNING)


def _format_cli_error(raw: str) -> str:
    """Summarize noisy provider/HTTP error blobs into a concise 1-line CLI message."""
    txt = str(raw or "").strip()
    if not txt:
        return "Unknown error"
    lower = txt.lower()
    if "503" in txt or "unavailable" in lower or "high demand" in lower:
        return "Model temporarily unavailable (503 high demand). Please retry or switch model with /model."
    if "429" in txt or "resource_exhausted" in lower or "rate limit" in lower:
        return "Rate limit reached (429). Wait a moment or switch model with /model."
    if "401" in txt or "403" in txt or "api key" in lower or "unauthorized" in lower:
        return "Authentication failed. Check your API key with /model."
    first_line = txt.splitlines()[0].strip()
    return first_line[:220] + ("..." if len(first_line) > 220 else "")


def _preview_tool_diff(workspace_path: str, name: str, args: dict) -> str:
    """Build a unified diff preview for search_replace, replace_lines, and create_file."""
    _ensure_heavy_imports()
    if name == "search_replace":
        try:
            fp = safe_repo_path(workspace_path, args.get("file_path", ""))
            if not fp.is_file():
                return ""
            old = fp.read_text(encoding="utf-8")
            edits = args.get("edits")
            edit_list = edits if isinstance(edits, list) and edits else [
                {"old_text": args.get("old_text", ""), "new_text": args.get("new_text", "")}
            ]
            new = apply_search_replace_edits(old, edit_list)
            diff = difflib.unified_diff(
                old.splitlines(),
                new.splitlines(),
                fromfile=f"a/{args.get('file_path')}",
                tofile=f"b/{args.get('file_path')}",
                lineterm="",
                n=2,
            )
            return "\n".join(diff)
        except Exception:
            return ""

    if name == "replace_lines":
        try:
            fp = safe_repo_path(workspace_path, args.get("file_path", ""))
            if not fp.is_file():
                return ""
            old = fp.read_text(encoding="utf-8")
            lines = old.splitlines(keepends=True)
            start = max(1, int(args.get("start_line", 1)))
            end = int(args.get("end_line", start))
            rep = str(args.get("new_content", ""))
            if rep and not rep.endswith("\n"):
                rep += "\n"
            new = "".join(lines[: start - 1]) + rep + "".join(lines[end:])
            diff = difflib.unified_diff(
                old.splitlines(),
                new.splitlines(),
                fromfile=f"a/{args.get('file_path')}",
                tofile=f"b/{args.get('file_path')}",
                lineterm="",
                n=2,
            )
            return "\n".join(diff)
        except Exception:
            return ""

    if name == "create_file":
        try:
            rel = args.get("file_path", "")
            new_text = str(args.get("content", ""))
            fp = safe_repo_path(workspace_path, rel)
            old_lines = fp.read_text(encoding="utf-8", errors="ignore").splitlines() if fp.is_file() else []
            new_lines = new_text.splitlines()
            from_lbl = f"a/{rel}" if fp.is_file() else "/dev/null"
            diff = difflib.unified_diff(
                old_lines,
                new_lines,
                fromfile=from_lbl,
                tofile=f"b/{rel}",
                lineterm="",
                n=2,
            )
            return "\n".join(diff)
        except Exception:
            return ""

    return ""


def _diff_stats(diff_text: str) -> tuple[int, int]:
    added = 0
    removed = 0
    for line in diff_text.splitlines():
        if line.startswith(("+++", "---", "@@")):
            continue
        if line.startswith("+"):
            added += 1
        elif line.startswith("-"):
            removed += 1
    return added, removed


def _extract_diff_hunks_data(diff_text: str) -> list[tuple[str, str, str]]:
    """Parse unified diff into (kind, gutter, line_text) tuples where kind in {hunk, add, del, ctx}."""
    body_lines: list[tuple[str, str, str]] = []
    old_ln = 0
    new_ln = 0
    hunk_re = re.compile(r"^@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@")

    for line in diff_text.splitlines():
        if line.startswith(("diff ", "index ", "--- ", "+++ ", "new file ", "deleted file ")):
            continue
        m = hunk_re.match(line)
        if m:
            old_ln = int(m.group(1))
            new_ln = int(m.group(2))
            body_lines.append(("hunk", "    ", line))
            continue
        if line.startswith("+"):
            body_lines.append(("add", f"{new_ln:>4}", f"+ {line[1:]}"))
            new_ln += 1
        elif line.startswith("-"):
            body_lines.append(("del", f"{old_ln:>4}", f"- {line[1:]}"))
            old_ln += 1
        elif line.startswith(" "):
            body_lines.append(("ctx", f"{new_ln:>4}", f"  {line[1:]}"))
            old_ln += 1
            new_ln += 1
    return body_lines


def _render_diff_hunks(diff_text: str, *, max_lines: int = 24) -> tuple[object, bool]:
    """Render a unified diff with line numbers and colors (returns renderable, truncated)."""
    body_lines = _extract_diff_hunks_data(diff_text)
    style_map = {"hunk": "dim cyan", "add": "green", "del": "red", "ctx": "dim"}

    truncated = len(body_lines) > max_lines
    shown = body_lines[:max_lines] if truncated else body_lines

    if console and _HAS_RICH:
        txt = Text()
        for idx, (kind, gutter, content) in enumerate(shown):
            if idx > 0:
                txt.append("\n")
            txt.append(f"{gutter} │ ", style="dim")
            txt.append(content, style=style_map.get(kind, "white"))
        if truncated:
            hidden = len(body_lines) - max_lines
            txt.append(f"\n     … +{hidden} more lines (press [v] to toggle/expand)", style="dim italic yellow")
        return txt, truncated

    plain_lines = [f"{gutter} | {content}" for _, gutter, content in shown]
    if truncated:
        plain_lines.append(f"     ... +{len(body_lines) - max_lines} more lines (press [v] to toggle/expand)")
    return "\n".join(plain_lines), truncated


def _prepare_approval_entry(workspace_path: str, tc: dict) -> dict:
    """Build structured preview metadata for a pending tool call."""
    name = tc.get("name", "")
    args = tc.get("arguments", {}) or {}
    outside = tc.get("outside_workspace")
    label = _TOOL_LABELS.get(name, name)

    if name in ("search_replace", "replace_lines", "create_file"):
        file_path = str(args.get("file_path", ""))
        diff_text = _preview_tool_diff(workspace_path, name, args)
        if not diff_text and name == "create_file":
            lines = str(args.get("content", "")).splitlines()
            diff_text = "\n".join(
                ["--- /dev/null", f"+++ b/{file_path}", f"@@ -0,0 +1,{len(lines)} @@"]
                + [f"+{ln}" for ln in lines]
            )
        if diff_text:
            added, removed = _diff_stats(diff_text)
            stat_badge = f"+{added}" + (f" -{removed}" if removed else "")
            return {
                "name": name,
                "label": label,
                "target": file_path,
                "summary": f"({stat_badge} lines)",
                "outside": outside,
                "has_code": True,
                "diff_text": diff_text,
                "diff_lines": _extract_diff_hunks_data(diff_text),
                "plain_body": "",
            }
        return {
            "name": name,
            "label": label,
            "target": file_path,
            "summary": "",
            "outside": outside,
            "has_code": False,
            "diff_text": "",
            "diff_lines": [],
            "plain_body": f"Update {file_path}",
        }

    if name == "run_command":
        cmd_str = str(args.get("command", ""))
        bg = " (background)" if args.get("background") else ""
        return {
            "name": name,
            "label": "Bash",
            "target": cmd_str,
            "summary": bg.strip(),
            "outside": outside,
            "has_code": True,
            "diff_text": "",
            "diff_lines": [("hunk", "   $", cmd_str)],
            "plain_body": f"$ {cmd_str}",
        }

    if name == "verify_project":
        cmds = args.get("commands") or []
        cmd_desc = ", ".join(cmds) if cmds else "auto-detected checks"
        return {
            "name": name,
            "label": "Verify",
            "target": cmd_desc,
            "summary": "",
            "outside": outside,
            "has_code": False,
            "diff_text": "",
            "diff_lines": [],
            "plain_body": f"Run verification: {cmd_desc}",
        }

    if name == "delete_file":
        fp = str(args.get("file_path", ""))
        return {
            "name": name,
            "label": "Delete",
            "target": fp,
            "summary": "",
            "outside": outside,
            "has_code": False,
            "diff_text": "",
            "diff_lines": [],
            "plain_body": f"Remove {fp} (a .snap backup will be saved)",
        }

    if name == "move_file":
        src = str(args.get("source_path", ""))
        dst = str(args.get("dest_path", ""))
        return {
            "name": name,
            "label": "Move",
            "target": f"{src} → {dst}",
            "summary": "",
            "outside": outside,
            "has_code": False,
            "diff_text": "",
            "diff_lines": [],
            "plain_body": f"{src}  →  {dst}",
        }

    if name == "create_dir":
        dp = str(args.get("dir_path", ""))
        return {
            "name": name,
            "label": "Mkdir",
            "target": dp,
            "summary": "",
            "outside": outside,
            "has_code": False,
            "diff_text": "",
            "diff_lines": [],
            "plain_body": f"Create directory: {dp}",
        }

    return {
        "name": name,
        "label": label,
        "target": "",
        "summary": "",
        "outside": outside,
        "has_code": True,
        "diff_text": "",
        "diff_lines": [("ctx", "    ", ln) for ln in json.dumps(args, indent=2).splitlines()],
        "plain_body": json.dumps(args, indent=2),
    }


def _render_approval_card(
    workspace_path: str,
    tc: dict,
    *,
    full: bool = False,
    collapsed: bool = False,
) -> bool:
    """Render a clean Claude Code-style approval card. Returns True if expandable/truncated."""
    info = _prepare_approval_entry(workspace_path, tc)
    label = info["label"]
    target = info["target"]
    summary = info["summary"]
    outside = info["outside"]
    max_lines = 10000 if full else 22
    truncated = False

    arrow = "▸" if collapsed else "▾"
    stat_part = f" [green]{summary}[/green]" if summary else ""
    title = f"[bold yellow]{arrow} {label}[/bold yellow] [bold white]{target}[/bold white]{stat_part}".strip()

    if collapsed and info["has_code"]:
        truncated = True
        line_cnt = len(info["diff_lines"])
        hint = f"Code hidden ({line_cnt} lines) — press [v] to view"
        body = Text(hint, style="dim") if console else hint
    elif info["diff_text"]:
        body, truncated = _render_diff_hunks(info["diff_text"], max_lines=max_lines)
    else:
        body_txt = info["plain_body"] or f"{label} {target}".strip()
        body = Text(body_txt, style="bold white" if info["name"] == "run_command" else "white") if console else body_txt

    if outside:
        warn = f"⚠ Outside workspace: {outside}\n\n"
        if console and isinstance(body, Text):
            combined = Text(warn, style="bold red")
            combined.append_text(body)
            body = combined
        else:
            body = warn + str(body)

    if console and _HAS_RICH:
        console.print(
            Panel(
                body,
                title=title,
                title_align="left",
                border_style="red" if outside else "yellow",
                box=box.ROUNDED,
                padding=(0, 1),
            )
        )
    else:
        print(f"\n{arrow} [{label}] {target} {summary}".strip())
        print(body)

    return truncated


def _collect_workspace_file_diffs(workspace_path: str, file_filter: str = "") -> list[dict]:
    """Collect per-file unified diffs from git (tracked + untracked) or .snap backups."""
    _ensure_heavy_imports()
    items: list[dict] = []
    root = Path(workspace_path).resolve()

    try:
        repo = git.Repo(workspace_path)
        seen: set[str] = set()
        # Tracked modified files (staged + unstaged)
        for diff_text in (repo.git.diff("--cached"), repo.git.diff()):
            if not diff_text.strip():
                continue
            chunks = re.split(r"(?=^diff --git )", diff_text, flags=re.M)
            for chunk in chunks:
                chunk = chunk.strip()
                if not chunk:
                    continue
                m = re.match(r"^diff --git a/(.+?) b/(.+)", chunk)
                rel = m.group(2) if m else "unknown"
                if rel.endswith(".snap"):
                    continue
                if file_filter and file_filter not in rel:
                    continue
                added, removed = _diff_stats(chunk)
                items.append({"file": rel, "status": "modified", "added": added, "removed": removed, "diff": chunk})
                seen.add(rel)

        # Untracked new files
        for rel in repo.untracked_files:
            if rel.endswith(".snap") or rel in seen:
                continue
            if file_filter and file_filter not in rel:
                continue
            fp = root / rel
            if not fp.is_file():
                continue
            try:
                lines = fp.read_text(encoding="utf-8", errors="ignore").splitlines()
            except OSError:
                continue
            diff = "\n".join(
                ["--- /dev/null", f"+++ b/{rel}", f"@@ -0,0 +1,{len(lines)} @@"]
                + [f"+{ln}" for ln in lines]
            )
            items.append({"file": rel, "status": "created", "added": len(lines), "removed": 0, "diff": diff})
        return items
    except Exception:
        pass

    # Fallback for non-git workspaces: compare *.snap backups
    for snap in root.rglob("*.snap"):
        if ".git" in snap.parts:
            continue
        orig = snap.with_suffix("")
        rel = orig.relative_to(root).as_posix()
        if file_filter and file_filter not in rel:
            continue
        old_lines = snap.read_text(encoding="utf-8", errors="ignore").splitlines()
        new_lines = orig.read_text(encoding="utf-8", errors="ignore").splitlines() if orig.is_file() else []
        diff = "\n".join(
            difflib.unified_diff(old_lines, new_lines, fromfile=f"a/{rel}", tofile=f"b/{rel}", lineterm="", n=2)
        )
        added, removed = _diff_stats(diff)
        items.append({"file": rel, "status": "modified" if orig.is_file() else "deleted", "added": added, "removed": removed, "diff": diff})
    return items


def _render_change_summary(workspace_path: str, changed_files: list[str]) -> None:
    """Render a clean Claude Code-style per-file diff summary after edits."""
    if not changed_files:
        return
    all_diffs = _collect_workspace_file_diffs(workspace_path)
    by_file = {d["file"]: d for d in all_diffs}

    unique_files = list(dict.fromkeys(changed_files))
    total_add = 0
    total_rem = 0
    rows: list[tuple[str, str, int, int]] = []
    for f in unique_files:
        info = by_file.get(f)
        if info:
            total_add += info["added"]
            total_rem += info["removed"]
            rows.append((f, info["status"], info["added"], info["removed"]))
        else:
            fp = Path(workspace_path) / f
            ln_cnt = len(fp.read_text(encoding="utf-8", errors="ignore").splitlines()) if fp.is_file() else 0
            total_add += ln_cnt
            rows.append((f, "updated", ln_cnt, 0))

    if console and _HAS_RICH:
        tbl = Table(box=None, show_header=False, padding=(0, 2))
        tbl.add_column("Badge", no_wrap=True)
        tbl.add_column("File", style="bold white")
        tbl.add_column("Stats", no_wrap=True)
        for f, status, add, rem in rows:
            badge = "[green]+[/green]" if status == "created" else "[yellow]~[/yellow]"
            stat = f"[green]+{add}[/green]" + (f" [red]-{rem}[/red]" if rem else "")
            tbl.add_row(badge, f, stat)
        title = f"[bold]Changes[/bold] [dim]({len(rows)} file{'s' if len(rows) != 1 else ''} · +{total_add} -{total_rem})[/dim]"
        console.print(Panel(tbl, title=title, title_align="left", border_style="green", box=box.ROUNDED, expand=False, padding=(0, 1)))
        console.print("  [dim]Tip: /diff to inspect changes · /diff compact for summary · /undo to revert[/dim]")
    else:
        print(f"  Changes ({len(rows)} files · +{total_add} -{total_rem}):")
        for f, _, add, rem in rows:
            print(f"    ~ {f} (+{add} -{rem})")


_TOOL_LABELS = {
    "list_files": "List",
    "find_files": "Find",
    "search_code": "Search",
    "search_symbol": "Symbol",
    "read_file_lines": "Read",
    "read_files": "ReadBatch",
    "get_file_symbols": "Symbols",
    "get_repo_outline": "Outline",
    "grep_search": "Search",
    "search_replace": "Update",
    "replace_lines": "ReplaceLines",
    "write_file": "Write",
    "create_file": "Write",
    "create_dir": "Mkdir",
    "move_file": "Move",
    "delete_file": "Delete",
    "run_command": "Bash",
    "stop_background_command": "StopBg",
    "git_status": "GitStatus",
    "git_log": "GitLog",
    "git_diff": "GitDiff",
    "web_search": "WebSearch",
    "web_fetch": "WebFetch",
    "vision": "Vision",
    "update_steps": "Plan",
}


_TOOL_COLORS = {
    "list_files": "cyan",
    "find_files": "cyan",
    "read_file_lines": "cyan",
    "read_files": "cyan",
    "grep_search": "cyan",
    "search_code": "cyan",
    "search_symbol": "cyan",
    "get_file_symbols": "cyan",
    "get_repo_outline": "cyan",
    "web_search": "blue",
    "web_fetch": "blue",
    "vision": "blue",
    "search_replace": "yellow",
    "replace_lines": "yellow",
    "write_file": "yellow",
    "create_file": "yellow",
    "create_dir": "yellow",
    "move_file": "yellow",
    "delete_file": "red",
    "run_command": "magenta",
    "git_status": "blue",
    "git_log": "blue",
    "git_diff": "blue",
}


class _StreamDisplay:
    """Claude Code-style live spinner, tool trace, and streaming Markdown renderer."""

    def __init__(self):
        self._status = None
        self._live = None
        self._buffer: list[str] = []

    def _stop_status(self) -> None:
        if self._status is not None:
            self._status.stop()
            self._status = None

    def _stop_live(self) -> None:
        if self._live is not None:
            text = "".join(self._buffer).strip()
            if text and console:
                self._live.update(Markdown(text, code_theme="monokai"))
            self._live.stop()
            self._live = None
            self._buffer.clear()
            if console:
                console.print()
        elif self._buffer:
            print("\n")
            self._buffer.clear()

    def _start_status(self, label: str) -> None:
        self._stop_status()
        if console:
            self._status = console.status(f"[dim cyan]{label}[/dim cyan]", spinner="dots")
            self._status.start()

    def on_event(self, ev: dict) -> None:
        etype = ev.get("type")
        if etype == "llm_start":
            self._stop_live()
            self._start_status("Thinking...")
        elif etype == "token":
            self._stop_status()
            chunk = ev.get("content", "")
            if not chunk:
                return
            self._buffer.append(chunk)
            if console:
                if self._live is None:
                    console.print()
                    self._live = Live(
                        Markdown("".join(self._buffer), code_theme="monokai"),
                        console=console,
                        refresh_per_second=12,
                        vertical_overflow="visible",
                    )
                    self._live.start()
                else:
                    self._live.update(Markdown("".join(self._buffer), code_theme="monokai"))
            else:
                print(chunk, end="", flush=True)
        elif etype == "llm_end":
            self._stop_status()
            self._stop_live()
        elif etype == "steps_update":
            self._stop_status()
            self._stop_live()
            steps = ev.get("steps") or []
            if steps:
                icons = {"done": "[green]✓[/green]", "in_progress": "[cyan]▸[/cyan]", "failed": "[red]✗[/red]", "pending": "[dim]○[/dim]"}
                if console and _HAS_RICH:
                    tbl = Table(box=None, show_header=False, padding=(0, 1))
                    tbl.add_column("Icon", no_wrap=True)
                    tbl.add_column("Step")
                    for st in steps:
                        status_k = str(st.get("status", "pending"))
                        title = str(st.get("title", ""))
                        style = "dim" if status_k == "done" else ("bold white" if status_k == "in_progress" else "white")
                        tbl.add_row(icons.get(status_k, "[dim]○[/dim]"), f"[{style}]{title}[/{style}]")
                    console.print(Panel(tbl, title="[bold]Plan[/bold]", title_align="left", border_style="cyan", box=box.ROUNDED, expand=False, padding=(0, 1)))
                else:
                    print("  Plan:")
                    for st in steps:
                        print(f"    [{st.get('status', 'pending')}] {st.get('title', '')}")
        elif etype == "agent_delegate":
            self._stop_status()
            self._stop_live()
            target_agent = str(ev.get("agent", "")).capitalize()
            if console:
                console.print(f"  [magenta]▸[/magenta] [dim]Delegating to[/dim] [bold magenta]{target_agent}[/bold magenta]")
            else:
                print(f"  ▸ Delegating to {target_agent}")
            self._start_status(f"{target_agent} working...")
        elif etype == "tool_start":
            self._stop_status()
            self._stop_live()
            name = ev.get("name", "")
            args = ev.get("args", {})
            if name == "update_steps":
                return
            label = _TOOL_LABELS.get(name, name)
            color = _TOOL_COLORS.get(name, "cyan")
            agent_name = ev.get("agent", "")
            agent_prefix = (
                f"[dim][{agent_name}][/dim] "
                if agent_name and agent_name not in ("hyper_orchestrator",)
                else ""
            )
            file_paths_arg = args.get("file_paths")
            summary = (
                args.get("query")
                or args.get("url")
                or args.get("model")
                or args.get("file_path")
                or (", ".join(str(p) for p in file_paths_arg[:3]) + (f" (+{len(file_paths_arg)-3})" if len(file_paths_arg) > 3 else "") if isinstance(file_paths_arg, list) and file_paths_arg else "")
                or args.get("dir_path")
                or args.get("source_path")
                or args.get("pattern")
                or args.get("command")
                or args.get("sub_path")
                or args.get("path")
                or ""
            )
            if console:
                console.print(f"  {agent_prefix}[{color}]●[/{color}] [bold white]{label}[/bold white][dim]({summary})[/dim]")
            else:
                plain_prefix = f"[{agent_name}] " if agent_prefix else ""
                print(f"  {plain_prefix}● {label}({summary})")
            # Do not spin Rich live status over sudo commands that may prompt for TTY password
            raw_cmd = str(args.get("command", "")) if name == "run_command" else ""
            if not (name == "run_command" and any(k in raw_cmd for k in ("sudo", "doas", "pkexec"))):
                self._start_status(f"Running {label}...")
        elif etype == "tool_end":
            self._stop_status()
            if ev.get("modified"):
                files = ", ".join(ev["modified"])
                if console:
                    console.print(f"    [dim]⎿[/dim]  [green]Updated {files}[/green]")
                else:
                    print(f"    ↳ Updated {files}")
            elif ev.get("error"):
                err = str(ev["error"]).splitlines()[0][:180]
                if console:
                    console.print(f"    [dim]⎿[/dim]  [red]{err}[/red]")
                else:
                    print(f"    ↳ Error: {err}")

    def finish(self) -> None:
        self._stop_status()
        self._stop_live()


def _ptk_approval_prompt(
    workspace_path: str,
    tool_calls: list[dict],
    *,
    has_outside: bool,
    allow_label: str,
) -> str:
    """Interactive inline prompt_toolkit approval card with clickable arrows & buttons."""
    entries = [_prepare_approval_entry(workspace_path, tc) for tc in tool_calls]
    state = {"expanded": False, "scroll": 0}
    max_visible = 18

    def _total_diff_lines() -> int:
        return sum(len(e["diff_lines"]) for e in entries)

    def _clamp_scroll() -> None:
        max_scroll = max(0, _total_diff_lines() - max_visible)
        state["scroll"] = max(0, min(state["scroll"], max_scroll))

    def _toggle_expand(mouse_event: MouseEvent):
        if mouse_event.event_type == MouseEventType.MOUSE_UP:
            state["expanded"] = not state["expanded"]
            state["scroll"] = 0
            return None
        return NotImplemented

    def _on_diff_mouse(mouse_event: MouseEvent):
        if mouse_event.event_type == MouseEventType.SCROLL_DOWN:
            state["scroll"] += 3
            _clamp_scroll()
            return None
        if mouse_event.event_type == MouseEventType.SCROLL_UP:
            state["scroll"] -= 3
            _clamp_scroll()
            return None
        return NotImplemented

    app_ref: dict[str, Application] = {}

    def _exit_with(choice: str):
        def _handler(mouse_event: MouseEvent):
            if mouse_event.event_type == MouseEventType.MOUSE_UP and "app" in app_ref:
                app_ref["app"].exit(result=choice)
                return None
            return NotImplemented
        return _handler

    def _build_body_fragments():
        frags: list = []
        has_expandable = any(e["has_code"] for e in entries)
        arrow = "▾" if state["expanded"] else "▸"

        for idx, e in enumerate(entries):
            if idx > 0:
                frags.append(("", "\n"))
            if e["outside"]:
                frags.append(("class:warn", f"⚠ Outside workspace: {e['outside']}\n"))
            if e["has_code"]:
                frags.append(("class:arrow", f"{arrow} ", _toggle_expand))
                frags.append(("class:label", f"{e['label']} ", _toggle_expand))
                frags.append(("class:target", f"{e['target']} ", _toggle_expand))
                if e["summary"]:
                    frags.append(("class:stat", f"{e['summary']} ", _toggle_expand))
                toggle_txt = "[Hide code ↑]" if state["expanded"] else "[View code ↓]"
                frags.append(("class:toggle", f" {toggle_txt}", _toggle_expand))
            else:
                frags.append(("class:label", f"● {e['label']} "))
                frags.append(("class:target", f"{e['target'] or e['plain_body']}"))

        if state["expanded"] and has_expandable:
            all_lines: list[tuple[str, str, str]] = []
            for e in entries:
                if e["diff_lines"]:
                    if len(entries) > 1:
                        all_lines.append(("hunk", "    ", f"── {e['label']} {e['target']} ──"))
                    all_lines.extend(e["diff_lines"])
            start = state["scroll"]
            end = start + max_visible
            visible = all_lines[start:end]
            style_map = {
                "hunk": "class:diff.hunk",
                "add": "class:diff.add",
                "del": "class:diff.del",
                "ctx": "class:diff.ctx",
            }
            frags.append(("", "\n"))
            for kind, gutter, txt in visible:
                frags.append(("class:gutter", f"{gutter} │ ", _on_diff_mouse))
                frags.append((style_map.get(kind, ""), f"{txt}\n", _on_diff_mouse))
            if len(all_lines) > max_visible:
                frags.append((
                    "class:dim",
                    f"  Lines {start + 1}-{min(end, len(all_lines))} of {len(all_lines)} (↑/↓ or mouse wheel to scroll)",
                    _on_diff_mouse,
                ))
        elif has_expandable:
            frags.append(("class:dim", "\n  Click [View code ↓] or press ↓ / v to inspect changes"))

        return frags

    def _build_actions_fragments():
        frags: list = [("class:dim", "  ")]
        frags.append(("class:btn.yes", " [y] Yes ", _exit_with("y")))
        frags.append(("class:dim", "  "))
        if not has_outside:
            frags.append(("class:btn.allow", f" [a] {allow_label} ", _exit_with("a")))
            frags.append(("class:dim", "  "))
        if any(e["has_code"] for e in entries):
            lbl = " [v] Hide code " if state["expanded"] else " [v] View code "
            frags.append(("class:btn.view", lbl, _toggle_expand))
            frags.append(("class:dim", "  "))
        frags.append(("class:btn.no", " [n] No ", _exit_with("n")))
        frags.append(("class:dim", "  "))
        frags.append(("class:btn.fb", " [f] Feedback ", _exit_with("f")))
        return frags

    kb = KeyBindings()

    @kb.add("y")
    @kb.add("Y")
    def _(event):
        event.app.exit(result="y")

    @kb.add("a")
    @kb.add("A")
    def _(event):
        if not has_outside:
            event.app.exit(result="a")

    @kb.add("n")
    @kb.add("N")
    @kb.add("escape")
    @kb.add("c-c")
    def _(event):
        event.app.exit(result="n")

    @kb.add("f")
    @kb.add("F")
    def _(event):
        event.app.exit(result="f")

    @kb.add("v")
    @kb.add("V")
    @kb.add(" ")
    def _(event):
        state["expanded"] = not state["expanded"]
        state["scroll"] = 0

    @kb.add("down")
    def _(event):
        if not state["expanded"]:
            state["expanded"] = True
            state["scroll"] = 0
        else:
            state["scroll"] += 2
            _clamp_scroll()

    @kb.add("up")
    def _(event):
        if state["expanded"]:
            if state["scroll"] > 0:
                state["scroll"] = max(0, state["scroll"] - 2)
            else:
                state["expanded"] = False

    @kb.add("pagedown")
    def _(event):
        if state["expanded"]:
            state["scroll"] += max_visible
            _clamp_scroll()

    @kb.add("pageup")
    def _(event):
        if state["expanded"]:
            state["scroll"] = max(0, state["scroll"] - max_visible)

    ptk_style = PTKStyle.from_dict({
        "frame.border": "#eab308",
        "frame.label": "bold #eab308",
        "arrow": "bold #facc15",
        "label": "bold #eab308",
        "target": "bold #ffffff",
        "stat": "#4ade80",
        "toggle": "bold underline #38bdf8",
        "warn": "bold #f87171",
        "gutter": "#71717a",
        "diff.hunk": "#22d3ee",
        "diff.add": "#4ade80",
        "diff.del": "#f87171",
        "diff.ctx": "#a1a1aa",
        "dim": "#71717a",
        "btn.yes": "bold #18181b bg:#4ade80",
        "btn.allow": "bold #18181b bg:#38bdf8",
        "btn.view": "bold #18181b bg:#facc15",
        "btn.no": "bold #ffffff bg:#ef4444",
        "btn.fb": "bold #18181b bg:#e879f9",
    })

    layout = Layout(
        HSplit([
            Frame(
                Window(content=FormattedTextControl(_build_body_fragments), wrap_lines=True, dont_extend_height=True),
                title="Approval Required",
            ),
            Window(content=FormattedTextControl(_build_actions_fragments), height=1),
        ])
    )
    app = Application(
        layout=layout,
        key_bindings=kb,
        style=ptk_style,
        full_screen=False,
        mouse_support=True,
        erase_when_done=True,
    )
    app_ref["app"] = app
    choice = app.run() or "n"

    summary_items = ", ".join(f"{e['label']} {e['target']} {e['summary']}".strip() for e in entries)
    if choice in ("y", "a"):
        _print(f"  ✓ Approved: {summary_items}", style="green")
    elif choice == "n":
        _print(f"  ✗ Rejected: {summary_items}", style="red")
    return choice


def _handle_approval(
    session_id: str,
    workspace_path: str,
    result: dict,
    display: _StreamDisplay,
    *,
    policy: str = "safe",
    engine: Optional[str] = None,
) -> tuple[dict, str]:
    _ensure_heavy_imports()
    current_policy = policy
    use_interactive_ptk = _HAS_PTK and sys.stdin.isatty() and sys.stdout.isatty()

    while result.get("status") == "approval_required":
        display.finish()
        pending = result.get("pending_approval") or {}
        tool_calls = pending.get("tool_calls", [])
        has_exec = any(tc.get("name") in EXEC_TOOLS for tc in tool_calls)
        has_outside = any(tc.get("outside_workspace") for tc in tool_calls)
        allow_session_policy = "full_auto" if has_exec else "auto_edit"
        allow_label = "Allow all commands & edits this session" if has_exec else "Allow all file edits this session"

        if use_interactive_ptk:
            choice = _ptk_approval_prompt(
                workspace_path,
                tool_calls,
                has_outside=has_outside,
                allow_label=allow_label,
            )
            if choice == "y":
                result = resume_ide_approval(session_id, "approve", on_event=display.on_event, engine=engine)
                continue
            if choice == "a" and not has_outside:
                current_policy = allow_session_policy
                _print(f"  ✓ Session policy updated to '{current_policy}'.", style="cyan")
                result = resume_ide_approval(
                    session_id,
                    "approve",
                    on_event=display.on_event,
                    engine=engine,
                    approval_policy=current_policy,  # type: ignore[arg-type]
                )
                continue
            if choice == "f":
                fb = input("  Feedback for Hyper Agent: ").strip()
                if not fb:
                    continue
                result = resume_ide_approval(session_id, "reject", fb, on_event=display.on_event, engine=engine)
                continue
            result = resume_ide_approval(session_id, "reject", "User rejected.", on_event=display.on_event, engine=engine)
            continue

        # Fallback non-TTY / test mode: collapsed by default, [v] toggles code visibility
        show_code = False
        while True:
            any_expandable = False
            if console:
                console.print()
            else:
                print()
            for tc in tool_calls:
                if _render_approval_card(workspace_path, tc, full=show_code, collapsed=not show_code):
                    any_expandable = True

            if console and _HAS_RICH:
                bar = Text("  ")
                bar.append("[y]", style="bold green")
                bar.append(" Yes  ·  ")
                if not has_outside:
                    bar.append("[a]", style="bold cyan")
                    bar.append(f" {allow_label}  ·  ")
                if any_expandable:
                    bar.append("[v]", style="bold yellow")
                    bar.append(" Hide code  ·  " if show_code else " View code  ·  ")
                bar.append("[n]", style="bold red")
                bar.append(" No  ·  ")
                bar.append("[f]", style="bold magenta")
                bar.append(" Feedback")
                console.print(bar)
            else:
                extra = ""
                if any_expandable:
                    extra = " · [v] Hide code" if show_code else " · [v] View code"
                sess_opt = "" if has_outside else " · [a] Allow session"
                print(f"  [y] Yes{sess_opt}{extra} · [n] No · [f] Feedback")

            ans = input("  ❯ ").strip()
            low = ans.lower()

            if low in ("v", "view") and any_expandable:
                show_code = not show_code
                continue
            if low in ("y", "yes"):
                result = resume_ide_approval(
                    session_id,
                    "approve",
                    on_event=display.on_event,
                    engine=engine,
                )
                break
            if low in ("a", "all", "allow") and not has_outside:
                current_policy = allow_session_policy
                _print(f"  ✓ Session policy updated to '{current_policy}'.", style="cyan")
                result = resume_ide_approval(
                    session_id,
                    "approve",
                    on_event=display.on_event,
                    engine=engine,
                    approval_policy=current_policy,  # type: ignore[arg-type]
                )
                break
            if low in ("n", "no"):
                result = resume_ide_approval(
                    session_id,
                    "reject",
                    "User rejected.",
                    on_event=display.on_event,
                    engine=engine,
                )
                break
            if low in ("f", "feedback"):
                fb = input("  Feedback for Hyper Agent: ").strip()
                if not fb:
                    continue
                result = resume_ide_approval(
                    session_id,
                    "reject",
                    fb,
                    on_event=display.on_event,
                    engine=engine,
                )
                break
            if low.startswith(("f:", "f ")):
                fb = ans[2:].strip()
                if not fb:
                    continue
                result = resume_ide_approval(
                    session_id,
                    "reject",
                    fb,
                    on_event=display.on_event,
                    engine=engine,
                )
                break
            if not ans:
                _print("  Please choose [y]es, [a]llow session, [v]iew, [n]o, or [f]eedback.", style="dim yellow")
                continue
            _print(f"  Unrecognized option '{ans}'. Choose [y], [a], [v], [n], or [f] to enter feedback.", style="yellow")
            continue

    display.finish()
    return result, current_policy


def _init_project_doc(workspace_path: str) -> None:
    _ensure_heavy_imports()
    target = Path(workspace_path) / "HYPERAGENT.md"
    if target.exists():
        _print("HYPERAGENT.md already exists.", style="yellow")
        return
    root = Path(workspace_path)
    entries = list_files(workspace_path, max_depth=2, max_results=60)
    tree = "\n".join(f"- {e['path']}{'/' if e['type'] == 'dir' else ''}" for e in entries)

    detected_stack: list[str] = []
    if (root / "pyproject.toml").is_file():
        detected_stack.append("Python (`pyproject.toml`)")
    elif (root / "requirements.txt").is_file():
        detected_stack.append("Python (`requirements.txt`)")
    if (root / "package.json").is_file():
        detected_stack.append("Node.js (`package.json`)")
    if (root / "tsconfig.json").is_file():
        detected_stack.append("TypeScript (`tsconfig.json`)")
    if (root / "index.html").is_file():
        detected_stack.append("Static Web (`index.html`)")

    verify_cmds = auto_detect_verifier_commands(workspace_path)
    cmd_lines = "\n".join(f"- `{c}`" for c in verify_cmds) if verify_cmds else "- Add test/lint commands here."
    stack_line = ", ".join(detected_stack) if detected_stack else "General"

    content = (
        "# HYPERAGENT.md\n\n"
        "Project context automatically loaded by Hyper Agent.\n\n"
        f"**Detected Stack:** {stack_line}\n\n"
        "## Verification & Test Commands\n"
        f"{cmd_lines}\n\n"
        "## Repository Structure (Top 2 Levels)\n"
        f"{tree}\n\n"
        "## Notes & Conventions\n"
        "- Keep changes minimal, tested, and consistent with existing patterns.\n"
    )
    target.write_text(content, encoding="utf-8")
    try:
        from .agents.adk.agents import invalidate_workspace_cache

        invalidate_workspace_cache(workspace_path)
    except Exception:
        pass
    _print(f"Created {target}", style="green")


_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}
_IMAGE_MIME_TYPES = ("image/png", "image/jpeg", "image/jpg", "image/webp", "image/bmp", "image/gif")


def _image_dict_from_bytes(raw: bytes, mime_type: str = "image/png") -> Optional[dict]:
    if not raw or len(raw) > 10 * 1024 * 1024:
        return None
    clean_mime = "image/jpeg" if mime_type == "image/jpg" else mime_type
    return {
        "mime_type": clean_mime,
        "data_b64": base64.b64encode(raw).decode("ascii"),
        "size_kb": max(1, len(raw) // 1024),
    }


def _parse_file_refs(raw_ref: str) -> list[Path]:
    """Extract existing local Path objects from clipboard text, paths, or file:// URIs."""
    from urllib.parse import unquote, urlparse

    found: list[Path] = []
    for raw_line in (raw_ref or "").splitlines():
        line = raw_line.strip().strip("'\"")
        if not line or line.startswith("#") or line in ("copy", "cut"):
            continue
        if line.startswith("file://"):
            line = unquote(urlparse(line).path or "")
        # Avoid interpreting arbitrary multi-word prose sentences as file paths
        if not line or ("\n" in line) or (len(line) > 512):
            continue
        if not (line.startswith(("/", "~", "./", "../")) or (len(line) > 2 and line[1] == ":") or "\\" in line or "/" in line):
            continue
        try:
            fp = Path(line).expanduser()
            if fp.exists():
                found.append(fp)
        except OSError:
            continue
    return found


def _image_dict_from_file_ref(raw_ref: str) -> Optional[dict]:
    """Decode a clipboard file path or file:// URI into an image attachment dict if valid."""
    for fp in _parse_file_refs(raw_ref):
        if fp.is_file() and fp.suffix.lower() in _IMAGE_EXTS:
            try:
                raw = fp.read_bytes()
                mime = mimetypes.guess_type(fp.name)[0] or "image/png"
                img = _image_dict_from_bytes(raw, mime)
                if img:
                    return img
            except OSError:
                continue
    return None


def _format_attached_file_tokens(paths: list[Path], workspace_path: str) -> str:
    """Format non-image file/dir paths into @relpath tokens (or clean paths if outside repo)."""
    ws_root = Path(workspace_path).resolve() if workspace_path else None
    tokens: list[str] = []
    for p in paths[:8]:
        try:
            res = p.resolve()
            if ws_root and res.is_relative_to(ws_root):
                rel = res.relative_to(ws_root).as_posix()
                tokens.append(f"@dir:{rel}" if p.is_dir() else f"@{rel}")
            else:
                tokens.append(str(res))
        except OSError:
            tokens.append(str(p))
    return " ".join(tokens)


def _grab_linux_cli_clipboard_payload() -> tuple[Optional[dict], list[Path], str, bool]:
    """Try wl-paste / xclip / pngpaste / KDE qdbus6. Returns (img, files, text, tool_found)."""
    tool_found = False

    if shutil.which("wl-paste"):
        tool_found = True
        try:
            types_proc = subprocess.run(
                ["wl-paste", "--list-types"],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=2,
            )
            offered = [t.strip() for t in (types_proc.stdout or "").splitlines() if t.strip()]
            for mime in _IMAGE_MIME_TYPES:
                if mime in offered:
                    img_proc = subprocess.run(
                        ["wl-paste", "--type", mime],
                        stdin=subprocess.DEVNULL,
                        capture_output=True,
                        timeout=4,
                    )
                    img = _image_dict_from_bytes(img_proc.stdout, mime) if img_proc.returncode == 0 else None
                    if img:
                        return img, [], "", True
            for mime in offered:
                if mime.startswith("image/"):
                    img_proc = subprocess.run(
                        ["wl-paste", "--type", mime],
                        stdin=subprocess.DEVNULL,
                        capture_output=True,
                        timeout=4,
                    )
                    img = _image_dict_from_bytes(img_proc.stdout, mime) if img_proc.returncode == 0 else None
                    if img:
                        return img, [], "", True
            for text_type in ("text/uri-list", "x-special/gnome-copied-files", "text/plain;charset=utf-8", "text/plain"):
                if text_type in offered or not offered:
                    txt_proc = subprocess.run(
                        ["wl-paste", "--no-newline", "--type", text_type] if offered else ["wl-paste", "--no-newline"],
                        stdin=subprocess.DEVNULL,
                        capture_output=True,
                        text=True,
                        timeout=2,
                    )
                    if txt_proc.returncode == 0 and txt_proc.stdout:
                        img = _image_dict_from_file_ref(txt_proc.stdout)
                        if img:
                            return img, [], "", True
                        files = _parse_file_refs(txt_proc.stdout)
                        if files:
                            return None, files, "", True
                        return None, [], txt_proc.stdout, True
                    if not offered:
                        break
        except Exception:
            pass

    if shutil.which("xclip"):
        tool_found = True
        try:
            tgt_proc = subprocess.run(
                ["xclip", "-selection", "clipboard", "-t", "TARGETS", "-o"],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=2,
            )
            offered = [t.strip() for t in (tgt_proc.stdout or "").splitlines() if t.strip()]
            for mime in _IMAGE_MIME_TYPES:
                if mime in offered or not offered:
                    img_proc = subprocess.run(
                        ["xclip", "-selection", "clipboard", "-t", mime, "-o"],
                        stdin=subprocess.DEVNULL,
                        capture_output=True,
                        timeout=4,
                    )
                    img = _image_dict_from_bytes(img_proc.stdout, mime) if img_proc.returncode == 0 else None
                    if img:
                        return img, [], "", True
            for uri_tgt in ("text/uri-list", "x-special/gnome-copied-files", "UTF8_STRING"):
                if uri_tgt in offered or not offered:
                    txt_proc = subprocess.run(
                        ["xclip", "-selection", "clipboard", "-t", uri_tgt, "-o"],
                        stdin=subprocess.DEVNULL,
                        capture_output=True,
                        text=True,
                        timeout=2,
                    )
                    if txt_proc.returncode == 0 and txt_proc.stdout:
                        img = _image_dict_from_file_ref(txt_proc.stdout)
                        if img:
                            return img, [], "", True
                        files = _parse_file_refs(txt_proc.stdout)
                        if files:
                            return None, files, "", True
                        return None, [], txt_proc.stdout, True
                    if not offered:
                        break
        except Exception:
            pass

    if shutil.which("pngpaste"):
        tool_found = True
        try:
            proc = subprocess.run(["pngpaste", "-"], stdin=subprocess.DEVNULL, capture_output=True, timeout=4)
            img = _image_dict_from_bytes(proc.stdout, "image/png") if proc.returncode == 0 else None
            if img:
                return img, [], "", True
        except Exception:
            pass

    if shutil.which("qdbus6"):
        try:
            proc = subprocess.run(
                ["qdbus6", "org.kde.klipper", "/klipper", "org.kde.klipper.klipper.getClipboardContents"],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=2,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                txt = proc.stdout.rstrip("\n")
                img = _image_dict_from_file_ref(txt)
                if img:
                    return img, [], "", True
                files = _parse_file_refs(txt)
                if files:
                    return None, files, "", True
                return None, [], txt, True
        except Exception:
            pass

    return None, [], "", tool_found


_LINUX_TOOLKIT_CLIPBOARD_SCRIPT = """
import base64, sys
try:
    import gi
    gi.require_version('Gtk', '3.0')
    from gi.repository import Gtk, Gdk
    if Gtk.init_check([])[0]:
        cb = Gtk.Clipboard.get(Gdk.SELECTION_CLIPBOARD)
        pix = cb.wait_for_image()
        if pix is not None:
            ok, buf = pix.save_to_bufferv('png', [], [])
            if ok and buf:
                sys.stdout.write('PNG:' + base64.b64encode(buf).decode('ascii'))
                sys.exit(0)
        uris = cb.wait_for_uris() or []
        if uris:
            sys.stdout.write('TXT:' + '\\n'.join(uris))
            sys.exit(0)
        txt = cb.wait_for_text()
        if txt:
            sys.stdout.write('TXT:' + txt)
            sys.exit(0)
        sys.exit(0)
except Exception:
    pass
try:
    from PyQt6.QtGui import QGuiApplication
    from PyQt6.QtCore import QBuffer, QIODevice
    app = QGuiApplication.instance() or QGuiApplication([])
    md = app.clipboard().mimeData()
    if md is not None:
        if md.hasImage():
            qimg = app.clipboard().image()
            if not qimg.isNull():
                qb = QBuffer()
                qb.open(QIODevice.OpenModeFlag.WriteOnly)
                qimg.save(qb, 'PNG')
                sys.stdout.write('PNG:' + base64.b64encode(bytes(qb.data())).decode('ascii'))
                sys.exit(0)
        if md.hasUrls():
            sys.stdout.write('TXT:' + '\\n'.join(u.toLocalFile() or u.toString() for u in md.urls()))
            sys.exit(0)
        if md.hasText():
            sys.stdout.write('TXT:' + md.text())
            sys.exit(0)
except Exception:
    pass
"""


def _grab_linux_toolkit_clipboard_payload() -> tuple[Optional[dict], list[Path], str, bool]:
    """Fallback using system python3 GTK3/PyQt6 clipboard (preferring XWayland when DISPLAY is set)."""
    candidates: list[str] = []
    for exe in ("/usr/bin/python3", shutil.which("python3") or "", sys.executable):
        if exe and exe not in candidates and Path(exe).is_file():
            candidates.append(exe)

    env_variants: list[dict[str, str]] = []
    base_env = dict(os.environ)
    if base_env.get("DISPLAY"):
        # On Wayland + XWayland, X11 clients can read CLIPBOARD without a focused window
        x_env = dict(base_env)
        x_env["GDK_BACKEND"] = "x11"
        x_env["QT_QPA_PLATFORM"] = "xcb"
        env_variants.append(x_env)
    env_variants.append(base_env)

    any_ok = False
    for env in env_variants:
        for py_exe in candidates:
            try:
                proc = subprocess.run(
                    [py_exe, "-c", _LINUX_TOOLKIT_CLIPBOARD_SCRIPT],
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    timeout=3,
                    env=env,
                )
                out = (proc.stdout or "").strip()
                if out.startswith("PNG:"):
                    raw = base64.b64decode(out[4:])
                    img = _image_dict_from_bytes(raw, "image/png")
                    if img:
                        return img, [], "", True
                elif out.startswith("TXT:"):
                    payload_txt = out[4:]
                    img = _image_dict_from_file_ref(payload_txt)
                    if img:
                        return img, [], "", True
                    files = _parse_file_refs(payload_txt)
                    if files:
                        return None, files, "", True
                    return None, [], payload_txt, True
                if proc.returncode == 0:
                    any_ok = True
            except Exception:
                continue
    return None, [], "", any_ok


def _grab_clipboard_payload() -> tuple[Optional[dict], list[Path], str, str]:
    """Read image, copied files, or plain text from clipboard. Returns (img, files, text, reason)."""
    cli_tool_found = False
    if os.name == "nt":
        tmp_path = ""
        try:
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
                tmp_path = tf.name
            ps_script = (
                "Add-Type -AssemblyName System.Windows.Forms; "
                "if ([System.Windows.Forms.Clipboard]::ContainsImage()) { "
                "  $img = [System.Windows.Forms.Clipboard]::GetImage(); "
                f"  $img.Save('{tmp_path}', [System.Drawing.Imaging.ImageFormat]::Png); "
                "  Write-Output 'IMAGE'; "
                "} elseif ([System.Windows.Forms.Clipboard]::ContainsFileDropList()) { "
                "  $files = [System.Windows.Forms.Clipboard]::GetFileDropList(); "
                "  if ($files.Count -gt 0) { Write-Output ('FILE:' + ($files -join \"`n\")) } "
                "} elseif ([System.Windows.Forms.Clipboard]::ContainsText()) { "
                "  Write-Output ('TEXT:' + [System.Windows.Forms.Clipboard]::GetText()) "
                "}"
            )
            proc = subprocess.run(
                ["powershell", "-NoProfile", "-STA", "-Command", ps_script],
                capture_output=True,
                text=True,
                timeout=5,
            )
            out = (proc.stdout or "").strip()
            if out == "IMAGE" and Path(tmp_path).exists() and Path(tmp_path).stat().st_size > 0:
                img = _image_dict_from_bytes(Path(tmp_path).read_bytes(), "image/png")
                if img:
                    return img, [], "", ""
            if out.startswith("FILE:"):
                raw_files = out[5:].strip()
                img = _image_dict_from_file_ref(raw_files)
                if img:
                    return img, [], "", ""
                files = _parse_file_refs(raw_files)
                if files:
                    return None, files, "", ""
            if out.startswith("TEXT:"):
                txt = out[5:]
                img = _image_dict_from_file_ref(txt)
                if img:
                    return img, [], "", ""
                files = _parse_file_refs(txt)
                if files:
                    return None, files, "", ""
                return None, [], txt, ""
        except Exception:
            pass
        finally:
            if tmp_path:
                try:
                    Path(tmp_path).unlink(missing_ok=True)
                except Exception:
                    pass
    else:
        img, files, txt, cli_tool_found = _grab_linux_cli_clipboard_payload()
        if img or files:
            return img, files, "", ""
        if txt:
            return None, [], txt, ""

    try:
        import io
        from PIL import ImageGrab  # type: ignore

        clip = ImageGrab.grabclipboard()
        if clip is not None:
            if isinstance(clip, list) and clip:
                joined = "\n".join(str(x) for x in clip)
                img = _image_dict_from_file_ref(joined)
                if img:
                    return img, [], "", ""
                files = _parse_file_refs(joined)
                if files:
                    return None, files, "", ""
            elif hasattr(clip, "save"):
                buf = io.BytesIO()
                clip.save(buf, format="PNG")
                img = _image_dict_from_bytes(buf.getvalue(), "image/png")
                if img:
                    return img, [], "", ""
    except Exception:
        pass

    if os.name != "nt":
        img, files, txt, tk_ok = _grab_linux_toolkit_clipboard_payload()
        if img or files:
            return img, files, "", ""
        if txt:
            return None, [], txt, ""
        if not cli_tool_found and not tk_ok:
            if os.environ.get("WAYLAND_DISPLAY"):
                return None, [], "", "Install wl-clipboard (`sudo apt install wl-clipboard`) to paste images on Wayland"
            return None, [], "", "Install xclip (`sudo apt install xclip`) to paste images"

    return None, [], "", "No image or file found in clipboard."


def _grab_clipboard_image_with_status() -> tuple[Optional[dict], str]:
    """Read an image or copied image file from clipboard, returning (image_dict, diagnostic_reason)."""
    img, files, txt, reason = _grab_clipboard_payload()
    if img:
        return img, ""
    if files:
        return None, "Clipboard has non-image file(s); paste via Alt+V or Ctrl+V to attach."
    if txt:
        return None, "Clipboard contains text only (press Ctrl+V to paste text)."
    return None, reason or "No image found in clipboard. Copy a screenshot or image file first."


def _grab_clipboard_image() -> Optional[dict]:
    """Read an image or copied image file from the system clipboard, returning {mime_type, data_b64, size_kb}."""
    img, _ = _grab_clipboard_image_with_status()
    return img


if _HAS_PTK:
    class _HyperCompleter(Completer):
        def __init__(self, workspace_path: str):
            self.workspace_path = workspace_path

        def get_completions(self, document, complete_event):
            text = document.text_before_cursor
            if text.startswith("/"):
                for cmd in _SLASH_COMMANDS:
                    if cmd.startswith(text):
                        yield Completion(cmd, start_position=-len(text))
                return

            last_tok = text.split()[-1] if text.split() else ""
            if not last_tok.startswith("@"):
                return

            if last_tok.startswith("@file:"):
                prefix = last_tok[len("@file:"):]
                kind_filter = "file"
                out_prefix = "@file:"
            elif last_tok.startswith("@dir:"):
                prefix = last_tok[len("@dir:"):]
                kind_filter = "dir"
                out_prefix = "@dir:"
            else:
                prefix = last_tok[1:]
                kind_filter = None
                out_prefix = "@"

            try:
                _ensure_heavy_imports()
                for e in list_files(self.workspace_path, max_depth=3, max_results=200):
                    etype = e["type"]
                    epath = e["path"]
                    if kind_filter and etype != kind_filter:
                        continue
                    if prefix in epath:
                        if out_prefix == "@" and etype == "dir":
                            yield Completion(f"@dir:{epath}", start_position=-len(last_tok))
                        else:
                            yield Completion(f"{out_prefix}{epath}", start_position=-len(last_tok))
            except Exception:
                pass


def _format_time_ago(ts: float) -> str:
    """Format a Unix timestamp as relative age (e.g. 'just now', '10m ago', '2h ago')."""
    if not ts or ts <= 0:
        return "unknown"
    diff = max(0, int(time.time() - ts))
    if diff < 60:
        return "just now"
    if diff < 3600:
        return f"{diff // 60}m ago"
    if diff < 86400:
        return f"{diff // 3600}h ago"
    return f"{diff // 86400}d ago"


def _render_sessions_list(sessions: list[dict], current_session_id: str = "") -> None:
    if console and _HAS_RICH:
        tbl = Table(box=None, show_header=True, header_style="dim", padding=(0, 2))
        tbl.add_column("#", style="dim", no_wrap=True)
        tbl.add_column("Session", style="bold white")
        tbl.add_column("Used", style="cyan", no_wrap=True)
        tbl.add_column("Mode", style="yellow", no_wrap=True)
        tbl.add_column("Workspace", style="dim")
        for i, s in enumerate(sessions, 1):
            mark = "●" if s["session_id"] == current_session_id else " "
            title = s.get("title") or Path(s.get("workspace_path") or "").name or s["session_id"]
            ago = _format_time_ago(float(s.get("last_update_time", 0.0) or 0.0))
            tbl.add_row(f"{mark} {i}", title, ago, s.get("mode", "agent"), s.get("workspace_path", ""))
        console.print(Panel(tbl, title="[bold]Recent Sessions[/bold]", border_style="bright_black", box=box.ROUNDED, expand=False))
    else:
        for i, s in enumerate(sessions, 1):
            mark = "*" if s["session_id"] == current_session_id else " "
            title = s.get("title") or s["session_id"]
            ago = _format_time_ago(float(s.get("last_update_time", 0.0) or 0.0))
            print(f"  {mark} {i}. {title}  ({ago})  [{s.get('mode', 'agent')}]  {s.get('workspace_path', '')}")


_NEWLINE_ESCAPE_SEQUENCES = (
    "\x1b[27;2;13~",    # xterm modifyOtherKeys: Shift+Enter
    "\x1b[27;3;13~",    # xterm modifyOtherKeys: Alt+Enter
    "\x1b[27;5;13~",    # xterm modifyOtherKeys: Ctrl+Enter
    "\x1b[27;6;13~",    # xterm modifyOtherKeys: Ctrl+Shift+Enter
    "\x1b[13;2u",       # CSI-u / Kitty / WezTerm / Alacritty / VS Code: Shift+Enter
    "\x1b[13;3u",       # CSI-u: Alt+Enter
    "\x1b[13;4u",       # CSI-u: Shift+Alt+Enter
    "\x1b[13;5u",       # CSI-u: Ctrl+Enter
    "\x1b[13;6u",       # CSI-u: Ctrl+Shift+Enter
    "\x1b[13;7u",       # CSI-u: Ctrl+Alt+Enter
    "\x1b[13;8u",       # CSI-u: Ctrl+Shift+Alt+Enter
    "\x1b[57414;2u",    # CSI-u Keypad Shift+Enter
    "\x1b[57414;3u",    # CSI-u Keypad Alt+Enter
    "\x1b[57414;5u",    # CSI-u Keypad Ctrl+Enter
)


_ALT_V_ESCAPE_SEQUENCES = (
    "\x1b[27;3;118~",  # xterm modifyOtherKeys: Alt+v
    "\x1b[27;3;86~",   # xterm modifyOtherKeys: Alt+Shift+V
    "\x1b[118;3u",     # CSI-u: Alt+v
    "\x1b[86;3u",      # CSI-u: Alt+Shift+V
)


def _register_multiline_newline_keys() -> None:
    """Teach prompt_toolkit's VT100 parser to decode CSI-u (Kitty) and modifyOtherKeys sequences."""
    try:
        from prompt_toolkit.input import ansi_escape_sequences as _aes
        from prompt_toolkit.input import vt100_parser as _vp
        from prompt_toolkit.keys import Keys

        for seq in _NEWLINE_ESCAPE_SEQUENCES:
            _aes.ANSI_SEQUENCES[seq] = Keys.ControlJ
        for seq in _ALT_V_ESCAPE_SEQUENCES:
            _aes.ANSI_SEQUENCES[seq] = Keys.F20

        # Map standard CSI-u control/navigation keys so Kitty protocol (\x1b[>1u) never breaks editing
        _aes.ANSI_SEQUENCES["\x1b[27u"] = Keys.Escape
        _aes.ANSI_SEQUENCES["\x1b[13u"] = Keys.ControlM
        _aes.ANSI_SEQUENCES["\x1b[57414u"] = Keys.ControlM
        _aes.ANSI_SEQUENCES["\x1b[9u"] = Keys.ControlI
        _aes.ANSI_SEQUENCES["\x1b[9;2u"] = Keys.BackTab
        _aes.ANSI_SEQUENCES["\x1b[127u"] = Keys.ControlH
        _aes.ANSI_SEQUENCES["\x1b[127;5u"] = (Keys.Escape, Keys.ControlH)

        for code in range(97, 123):  # 'a'..'z'
            ch = chr(code)
            ctrl_key = getattr(Keys, f"Control{ch.upper()}", None)
            if ctrl_key is not None:
                _aes.ANSI_SEQUENCES[f"\x1b[{code};5u"] = ctrl_key
            if code != 118:  # Alt+v is handled above via Keys.F20
                _aes.ANSI_SEQUENCES[f"\x1b[{code};3u"] = (Keys.Escape, ch)

        if hasattr(_vp, "_IS_PREFIX_OF_LONGER_MATCH_CACHE"):
            _vp._IS_PREFIX_OF_LONGER_MATCH_CACHE.clear()
    except Exception:
        pass


def _build_prompt_key_bindings(on_paste_image=None, on_paste_text=None, on_paste_fallback=None):
    """Build REPL prompt KeyBindings where Enter submits and Shift+Enter/Alt+Enter/Ctrl+J/\\+Enter insert newlines."""
    from prompt_toolkit.filters import in_paste_mode
    from prompt_toolkit.keys import Keys

    kb = KeyBindings()

    @kb.add("c-m")
    def _on_enter(event) -> None:
        buf = event.current_buffer
        if in_paste_mode():
            buf.insert_text("\n")
            return
        before = buf.document.text_before_cursor
        if before.endswith("\\") and not before.endswith("\\\\"):
            buf.delete_before_cursor(1)
            buf.newline(copy_margin=False)
            return
        buf.validate_and_handle()

    @kb.add("c-j")
    @kb.add("escape", "c-m")
    @kb.add("escape", "c-j")
    def _on_newline(event) -> None:
        event.current_buffer.newline(copy_margin=False)

    if on_paste_image is not None:
        @kb.add("escape", "v")
        @kb.add("escape", "V")
        @kb.add("f20")
        def _on_alt_v(event) -> None:
            if not on_paste_image(event.current_buffer):
                event.app.invalidate()

        @kb.add("c-v")
        def _on_ctrl_v(event) -> None:
            if on_paste_image(event.current_buffer):
                return
            if on_paste_fallback is not None and on_paste_fallback(event.current_buffer):
                return
            try:
                data = event.app.clipboard.get_data()
                if data and data.text:
                    event.current_buffer.paste_clipboard_data(data)
                else:
                    event.app.invalidate()
            except Exception:
                event.app.invalidate()

    if on_paste_text is not None:
        @kb.add(Keys.BracketedPaste)
        def _on_bracketed_paste(event) -> None:
            data = (event.data or "").replace("\r\n", "\n").replace("\r", "\n")
            if not on_paste_text(event.current_buffer, data):
                event.current_buffer.insert_text(data)

    return kb


@contextmanager
def _modify_other_keys_mode():
    """Enable modifyOtherKeys=2 and Kitty keyboard protocol level 1 while prompting on TTY."""
    enabled = False
    try:
        if sys.stdin.isatty() and sys.stdout.isatty():
            sys.stdout.write("\x1b[>4;2m\x1b[>1u")
            sys.stdout.flush()
            enabled = True
    except Exception:
        enabled = False
    try:
        yield
    finally:
        if enabled:
            try:
                sys.stdout.write("\x1b[<u\x1b[>4;0m")
                sys.stdout.flush()
            except Exception:
                pass


def _run_cli() -> None:
    _configure_cli_logging()
    parser = argparse.ArgumentParser(description="Hyper Agent — interactive terminal coding agent")
    parser.add_argument("--path", default=".", help="Workspace directory (default: current directory)")
    parser.add_argument("--profile", default="default", help="LLM profile name (default: default)")
    parser.add_argument("--provider", default="", help="Override provider (e.g. ollama_chat, gemini, openai)")
    parser.add_argument("--model", default="", help="Override model ID (e.g. qwen2.5-coder:latest)")
    parser.add_argument("--base-url", default="", help="Override API base URL (e.g. http://localhost:11434)")
    parser.add_argument("--api-key", default="", help="Override API key")
    parser.add_argument("--mode", default="agent", choices=["ask", "plan", "edit", "agent"])
    parser.add_argument("--policy", default="safe", choices=["safe", "auto_edit", "full_auto"])
    parser.add_argument("--engine", default=None, choices=["adk", "langgraph"], help="Orchestrator engine (default: adk)")
    parser.add_argument("--sandbox", default=None, choices=["local", "docker"], help="Command execution sandbox mode")
    parser.add_argument("--resume", nargs="?", const="__pick__", default=None, help="Resume a previous ADK session (optional ID)")
    parser.add_argument("--setup", action="store_true", help="Run interactive provider/model setup on startup")
    parser.add_argument("-V", "--version", action="version", version=f"hyperagent {__version__}")
    args = parser.parse_args()

    workspace_path = str(Path(args.path).resolve())
    profile_name = args.profile
    # Prewarm heavy imports in the background while the user reads/confirms startup prompt
    threading.Thread(target=_ensure_heavy_imports, name="hyperagent-prewarm", daemon=True).start()

    try:
        if args.provider and args.model:
            provider = "ollama_chat" if args.provider == "ollama" else args.provider
            existing_cli = get_profile(profile_name)
            resolved_key = args.api_key or _resolve_saved_api_key(existing_cli, provider, args.base_url)
            role_cfg = RoleConfig(
                provider=provider,
                model=args.model,
                api_key=resolved_key,
                api_base=args.base_url,
            )
            save_profile(
                LLMProfile(
                    profile=profile_name,
                    roles={"ARCHITECT": role_cfg, "CODER": role_cfg, "SELF_CORRECT": role_cfg},
                    provider_keys=dict(existing_cli.provider_keys) if existing_cli else {},
                    budget=existing_cli.budget if existing_cli else BudgetConfig(),
                    created_at=existing_cli.created_at if existing_cli else "",
                )
            )
        elif args.setup:
            configure_model_interactive(profile_name)
        else:
            existing_prof = get_profile(profile_name)
            if existing_prof is None:
                configure_model_interactive(profile_name)
            else:
                saved_model = (
                    existing_prof.roles["CODER"].litellm_model()
                    if "CODER" in existing_prof.roles
                    else "unknown"
                )
                _print(f"Saved config ({profile_name}): {saved_model}", style="cyan")
                ans = input("Press [Enter] to continue, or type [c] to configure provider/model: ").strip().lower()
                if ans in ("c", "config", "configure"):
                    configure_model_interactive(profile_name)
    except (KeyboardInterrupt, EOFError):
        try:
            print("\nBye!", flush=True)
        except BaseException:
            pass
        return

    _ensure_heavy_imports()
    session_id = uuid.uuid4().hex[:10]
    session_title = Path(workspace_path).name or session_id
    mode = args.mode
    policy = args.policy
    engine = args.engine or settings.ide_engine or "adk"
    if args.sandbox:
        settings.sandbox_mode = args.sandbox
    if args.resume:
        sessions = list_ide_sessions()
        if args.resume != "__pick__":
            session_id = args.resume
            matched = next((s for s in sessions if s["session_id"] == session_id), None)
            if matched:
                if matched.get("workspace_path") and Path(matched["workspace_path"]).is_dir():
                    workspace_path = matched["workspace_path"]
                session_title = matched.get("title") or Path(workspace_path).name or session_id
        elif sessions:
            _render_sessions_list(sessions)
            pick = input("Select session [1-N, Enter for new]: ").strip()
            if pick.isdigit() and 1 <= int(pick) <= len(sessions):
                chosen = sessions[int(pick) - 1]
                session_id = chosen["session_id"]
                if chosen.get("workspace_path") and Path(chosen["workspace_path"]).is_dir():
                    workspace_path = chosen["workspace_path"]
                session_title = chosen.get("title") or Path(workspace_path).name or session_id
        else:
            _print("No previous sessions found; starting a new session.", style="dim")
    if settings.sandbox_mode == "docker":
        from .sandbox import ensure_container

        ensure_container(session_id, workspace_path)
    last_budget: dict | None = None
    last_reply: str = ""
    last_turn_changed_files: list[str] = []
    pending_images: list[dict] = []
    clipboard_note: list[str] = [""]
    prof = get_profile(profile_name)
    active_model = prof.roles["CODER"].litellm_model() if prof and "CODER" in prof.roles else "unknown"

    _print_banner(workspace_path, active_model, mode, policy, engine=engine, roles=prof.roles if prof else None)

    ptk_session = None
    if _HAS_PTK:
        hist_path = Path.home() / ".hyperagent" / "history"
        hist_path.parent.mkdir(parents=True, exist_ok=True)
        ptk_style = PTKStyle.from_dict({
            "bottom-toolbar": "bg:#19191b #a1a1a6",
            "bottom-toolbar.text": "bg:#19191b #a1a1a6",
        })

        _register_multiline_newline_keys()

        def _attach_clipboard_image_to_buffer(buf) -> bool:
            img, files, txt, reason = _grab_clipboard_payload()
            if img:
                clipboard_note[0] = ""
                idx = len(pending_images) + 1
                img["label"] = f"Image #{idx}"
                pending_images.append(img)
                buf.insert_text(f"[Image #{idx}] ")
                return True
            if files:
                clipboard_note[0] = ""
                buf.insert_text(_format_attached_file_tokens(files, workspace_path) + " ")
                return True
            if txt:
                clipboard_note[0] = "Clipboard has text (press Ctrl+V to paste)"
                return False
            clipboard_note[0] = reason
            return False

        def _paste_clipboard_text_fallback(buf) -> bool:
            _, _, txt, _ = _grab_clipboard_payload()
            if txt:
                clipboard_note[0] = ""
                buf.insert_text(txt)
                return True
            return False

        def _attach_pasted_image_path(buf, pasted_text: str) -> bool:
            # Handle Ctrl+Shift+V / file drag-drop when pasting image or file path(s)/URIs
            img = _image_dict_from_file_ref(pasted_text)
            if img:
                clipboard_note[0] = ""
                idx = len(pending_images) + 1
                img["label"] = f"Image #{idx}"
                pending_images.append(img)
                buf.insert_text(f"[Image #{idx}] ")
                return True
            files = _parse_file_refs(pasted_text)
            if files:
                clipboard_note[0] = ""
                buf.insert_text(_format_attached_file_tokens(files, workspace_path) + " ")
                return True
            return False

        kb = _build_prompt_key_bindings(
            on_paste_image=_attach_clipboard_image_to_buffer,
            on_paste_text=_attach_pasted_image_path,
            on_paste_fallback=_paste_clipboard_text_fallback,
        )

        def _bottom_toolbar():
            tok = last_budget.get("tokens_used", 0) if last_budget else 0
            usd = last_budget.get("usd_spent", 0.0) if last_budget else 0.0
            img_part = f"  │  <ansiyellow>{len(pending_images)} image(s) attached</ansiyellow>" if pending_images else ""
            note_part = f"  │  <ansired>{html.escape(clipboard_note[0])}</ansired>" if clipboard_note[0] else ""
            return HTML(
                f" <ansigreen>●</ansigreen> <b>{html.escape(session_title)}</b>  │  "
                f"<ansicyan>{html.escape(active_model)}</ansicyan>  │  "
                f"{mode} · {policy}  │  {tok:,} tok · ${usd:.4f}{img_part}{note_part}  │  "
                f"<ansigray>Enter send · Shift+Enter newline</ansigray> "
            )

        ptk_session = PromptSession(
            history=FileHistory(str(hist_path)),
            completer=_HyperCompleter(workspace_path),
            bottom_toolbar=_bottom_toolbar,
            style=ptk_style,
            key_bindings=kb,
            multiline=True,
            prompt_continuation=HTML("<ansibrightcyan><b>·</b></ansibrightcyan> "),
        )

    while True:
        try:
            if ptk_session:
                with _modify_other_keys_mode():
                    prompt = ptk_session.prompt(HTML("<ansibrightcyan><b>❯</b></ansibrightcyan> ")).strip()
                clipboard_note[0] = ""
            else:
                prompt = input("❯ ").strip()
        except (EOFError, KeyboardInterrupt):
            _print("\nBye!", style="dim")
            break

        if not prompt:
            continue
        if prompt.startswith("/"):
            parts = prompt.split(maxsplit=1)
            cmd = parts[0].lower()
            cmd_arg = parts[1].strip() if len(parts) > 1 else ""

            if cmd in ("/exit", "/quit"):
                _print("Bye!", style="dim")
                break
            if cmd == "/help":
                _print_help()
                continue
            if cmd == "/init":
                _init_project_doc(workspace_path)
                continue
            if cmd == "/model":
                try:
                    if cmd_arg:
                        cur_prof = get_profile(profile_name)
                        if cur_prof and "CODER" in cur_prof.roles:
                            updated_roles = {
                                r_name: rc.model_copy(update={"model": cmd_arg})
                                if r_name in ("ARCHITECT", "CODER", "SELF_CORRECT")
                                else rc
                                for r_name, rc in cur_prof.roles.items()
                            }
                            prof = save_profile(cur_prof.model_copy(update={"roles": updated_roles}))
                            active_model = prof.roles["CODER"].litellm_model()
                            _print(f"Switched model (kept saved key): {active_model}\n", style="green")
                            continue
                    prof = configure_model_interactive(profile_name)
                    active_model = prof.roles["CODER"].litellm_model()
                    _print(f"Active model: {active_model}\n", style="green")
                except (KeyboardInterrupt, EOFError):
                    print("\nCancelled.")
                continue
            if cmd == "/vision":
                try:
                    from .llm.vision import detect_local_ollama_vision_models, resolve_vision_role_config

                    cur_prof = get_profile(profile_name)
                    explicit_v = cur_prof.roles.get("VISION") if cur_prof else None
                    resolved_v = resolve_vision_role_config(profile_name)
                    if explicit_v:
                        _print(f"Current VISION override: {explicit_v.litellm_model()}", style="cyan")
                    elif resolved_v:
                        _print(f"Current VISION mode: auto (detected {resolved_v.litellm_model()})", style="cyan")
                    else:
                        _print("Current VISION mode: auto (no local Ollama vision model detected)", style="yellow")

                    local_v = detect_local_ollama_vision_models()
                    if local_v:
                        _print("\nLocal Ollama vision models:", style="bold")
                        for i, vm in enumerate(local_v, 1):
                            print(f"  {i}. ollama_chat/{vm}")
                    print("  a. auto (auto-detect local Ollama vision model)")
                    print("  c. custom (enter provider, model ID, API key)")
                    v_pick = input("Select vision option [number, a, c, or Enter to cancel]: ").strip()
                    if not v_pick:
                        continue
                    if cur_prof is None:
                        _print("Configure a main profile with /model first.\n", style="yellow")
                        continue
                    if v_pick.lower() == "a":
                        cur_prof.roles.pop("VISION", None)
                        save_profile(cur_prof)
                        _print("VISION set to auto.\n", style="green")
                    elif v_pick.isdigit() and 1 <= int(v_pick) <= len(local_v):
                        chosen_vm = local_v[int(v_pick) - 1]
                        cur_prof.roles["VISION"] = RoleConfig(
                            provider="ollama_chat", model=chosen_vm, api_base="http://localhost:11434"
                        )
                        save_profile(cur_prof)
                        _print(f"Saved VISION helper: ollama_chat/{chosen_vm}\n", style="green")
                    elif v_pick.lower() == "c":
                        v_prov = input("Vision provider (e.g. gemini, openai, ollama_chat): ").strip() or "ollama_chat"
                        v_mod = input("Vision model ID: ").strip()
                        v_base = input("Base URL (optional, Enter to skip): ").strip()
                        v_saved_key = _resolve_saved_api_key(cur_prof, "ollama_chat" if v_prov == "ollama" else v_prov, v_base)
                        v_env_name, _ = _matching_env_key(v_prov, v_base)
                        v_key = (
                            ""
                            if v_prov in ("ollama", "ollama_chat") and "ollama.com" not in v_base.lower()
                            else _prompt_optional_api_key(v_prov, v_saved_key, v_env_name)
                        )
                        if v_mod:
                            cur_prof.roles["VISION"] = RoleConfig(
                                provider="ollama_chat" if v_prov == "ollama" else v_prov,
                                model=v_mod,
                                api_key=v_key,
                                api_base=v_base,
                            )
                            save_profile(cur_prof)
                            _print(f"Saved VISION helper: {v_prov}/{v_mod}\n", style="green")
                except (KeyboardInterrupt, EOFError):
                    print("\nCancelled.")
                continue
            if cmd == "/mode":
                modes = ["ask", "plan", "edit", "agent"]
                if not cmd_arg:
                    _print(f"Current mode: {mode}", style="cyan")
                    for i, m in enumerate(modes, 1):
                        mark = "*" if m == mode else " "
                        print(f"  {mark} {i}. {m}")
                    pick = input("Select mode [1-4, Enter to keep]: ").strip().lower()
                    if not pick:
                        continue
                    cmd_arg = modes[int(pick) - 1] if pick.isdigit() and 1 <= int(pick) <= len(modes) else pick
                if cmd_arg in modes:
                    mode = cmd_arg
                    _print(f"Mode set to: {mode}\n", style="cyan")
                else:
                    _print("Valid modes: ask, plan, edit, agent\n", style="yellow")
                continue
            if cmd == "/policy":
                policies = ["safe", "auto_edit", "full_auto"]
                if not cmd_arg:
                    _print(f"Current policy: {policy}", style="cyan")
                    for i, p in enumerate(policies, 1):
                        mark = "*" if p == policy else " "
                        print(f"  {mark} {i}. {p}")
                    pick = input("Select policy [1-3, Enter to keep]: ").strip().lower()
                    if not pick:
                        continue
                    cmd_arg = policies[int(pick) - 1] if pick.isdigit() and 1 <= int(pick) <= len(policies) else pick
                if cmd_arg in policies:
                    policy = cmd_arg
                    _print(f"Approval policy set to: {policy}\n", style="cyan")
                else:
                    _print("Valid policies: safe, auto_edit, full_auto\n", style="yellow")
                continue
            if cmd == "/diff":
                compact_only = cmd_arg.lower() == "compact"
                file_filter = "" if compact_only else cmd_arg
                items = _collect_workspace_file_diffs(workspace_path, file_filter=file_filter)
                if not items:
                    _print("(no uncommitted changes)\n", style="dim")
                else:
                    if console and _HAS_RICH:
                        tbl = Table(box=None, show_header=False, padding=(0, 2))
                        tbl.add_column("Status", no_wrap=True)
                        tbl.add_column("File", style="bold white")
                        tbl.add_column("Stats", no_wrap=True)
                        for it in items:
                            badge = "[green]+[/green]" if it["status"] == "created" else "[yellow]~[/yellow]"
                            stat = f"[green]+{it['added']}[/green]" + (f" [red]-{it['removed']}[/red]" if it["removed"] else "")
                            tbl.add_row(badge, it["file"], stat)
                        console.print(Panel(tbl, title=f"[bold]Diff Summary[/bold] [dim]({len(items)} file{'s' if len(items) != 1 else ''})[/dim]", title_align="left", border_style="cyan", box=box.ROUNDED, expand=False, padding=(0, 1)))
                        if not compact_only:
                            for it in items:
                                renderable, _ = _render_diff_hunks(it["diff"], max_lines=120)
                                stat = f"+{it['added']}" + (f" -{it['removed']}" if it["removed"] else "")
                                console.print(Panel(renderable, title=f"[bold white]{it['file']}[/bold white] [dim]({stat})[/dim]", title_align="left", border_style="bright_black", box=box.ROUNDED, padding=(0, 1)))
                    else:
                        for it in items:
                            print(f"  {it['status']}: {it['file']} (+{it['added']} -{it['removed']})")
                            if not compact_only:
                                print(it["diff"])
                continue
            if cmd == "/undo":
                if cmd_arg.lower() == "last":
                    if not last_turn_changed_files:
                        _print("No tracked changes from the last turn to revert.\n", style="dim")
                        continue
                    reverted: list[str] = []
                    for rel in last_turn_changed_files:
                        try:
                            fp = safe_repo_path(workspace_path, rel)
                            if rollback(fp):
                                reverted.append(rel)
                                continue
                            try:
                                repo = git.Repo(workspace_path)
                                tracked = {item.path for item in repo.head.commit.tree.traverse()} if repo.head.is_valid() else set()
                                if rel in tracked:
                                    repo.git.checkout("--", rel)
                                    reverted.append(rel)
                                    continue
                            except Exception:
                                pass
                            if fp.is_file():
                                fp.unlink()
                                reverted.append(rel)
                        except Exception as exc:
                            _print(f"  Could not revert {rel}: {exc}", style="yellow")
                    last_turn_changed_files = []
                    _print(f"Reverted last turn ({', '.join(reverted)}).\n" if reverted else "Nothing reverted.\n", style="green")
                    continue

                cleanup_snapshots(workspace_path)
                last_turn_changed_files = []
                try:
                    repo = git.Repo(workspace_path)
                    repo.git.checkout("--", ".")
                    repo.git.clean("-fd")
                    try:
                        from .agents.adk.agents import invalidate_workspace_cache

                        invalidate_workspace_cache(workspace_path)
                    except Exception:
                        pass
                    _print("Workspace restored to HEAD.\n", style="green")
                except Exception as exc:
                    _print(f"Undo failed: {exc}\n", style="red")
                continue
            if cmd == "/compact":
                res = compact_ide_session(session_id, llm_profile=profile_name)
                if res.get("compacted"):
                    _print(f"Compacted conversation ({res.get('old_count')} -> {res.get('new_count')} messages).\n", style="green")
                else:
                    _print(f"{res.get('message', 'Conversation is already compact.')}\n", style="cyan")
                continue
            if cmd == "/sessions":
                sessions = list_ide_sessions()
                if not sessions:
                    _print("No saved sessions found.\n", style="dim")
                    continue
                _render_sessions_list(sessions, session_id)
                pick = input("Switch to session [1-N, Enter to keep]: ").strip()
                if pick.isdigit() and 1 <= int(pick) <= len(sessions):
                    chosen = sessions[int(pick) - 1]
                    session_id = chosen["session_id"]
                    if chosen.get("workspace_path") and Path(chosen["workspace_path"]).is_dir():
                        workspace_path = chosen["workspace_path"]
                    session_title = chosen.get("title") or Path(workspace_path).name or session_id
                    ago = _format_time_ago(float(chosen.get("last_update_time", 0.0) or 0.0))
                    _print(f"Resumed '{session_title}' ({ago}, {workspace_path}).\n", style="green")
                continue
            if cmd in ("/session", "/status"):
                info = get_ide_session_info(session_id, profile_name)
                ctx = info.get("context") or {}
                if console:
                    tbl = Table(box=None, show_header=False, padding=(0, 2))
                    tbl.add_column("Key", style="dim")
                    tbl.add_column("Value", style="white")
                    tbl.add_row("Session", f"{session_title} ({session_id})")
                    tbl.add_row("Version", f"v{__version__}")
                    tbl.add_row("Version", f"v{__version__}")
                    tbl.add_row("Workspace", workspace_path)
                    tbl.add_row("Model", f"[cyan]{active_model}[/cyan]")
                    tbl.add_row("Mode / Policy", f"{mode} · {policy}")
                    tbl.add_row(
                        "Context",
                        f"{ctx.get('context_tokens', 0):,} / {ctx.get('context_limit', 32768):,} ({ctx.get('context_pct', 0)}%)",
                    )
                    console.print(Panel(tbl, title="[bold]Session[/bold]", border_style="bright_black", box=box.ROUNDED, expand=False))
                else:
                    print(f"Hyper Agent v{__version__} | Session: {session_title} ({session_id}) | Model: {active_model} | Mode: {mode} · {policy}")
                continue
            if cmd == "/rename":
                new_title = cmd_arg or input(f"New session name [{session_title}]: ").strip()
                if new_title:
                    session_title = new_title[:64]
                    rename_ide_session(session_id, session_title, engine=engine)
                    _print(f"Session renamed to: {session_title}\n", style="green")
                continue
            if cmd in ("/usage", "/cost"):
                info = get_ide_session_info(session_id, profile_name)
                ctx = info.get("context") or {}
                tok = last_budget.get("tokens_used", 0) if last_budget else 0
                usd = last_budget.get("usd_spent", 0.0) if last_budget else 0.0
                elapsed = last_budget.get("elapsed_seconds", 0.0) if last_budget else 0.0
                _print(
                    f"  Tokens: {tok:,}  ·  Cost: ${usd:.4f}  ·  Elapsed: {elapsed:.1f}s  ·  "
                    f"Context: {ctx.get('context_tokens', 0):,} / {ctx.get('context_limit', 32768):,} ({ctx.get('context_pct', 0)}%)\n",
                    style="cyan",
                )
                continue
            if cmd == "/context":
                info = get_ide_session_info(session_id, profile_name)
                ctx = info.get("context") or {}
                pct = ctx.get("context_pct", 0)
                filled = int(round(min(100, pct) / 5))
                bar = "█" * filled + "░" * (20 - filled)
                _print(
                    f"  Context [{bar}] {pct}%  "
                    f"({ctx.get('context_tokens', 0):,} / {ctx.get('context_limit', 32768):,} tok · {ctx.get('message_count', 0)} msgs)\n",
                    style="yellow" if pct >= 75 else "cyan",
                )
                continue
            if cmd == "/files":
                entries = list_files(workspace_path, max_depth=2, max_results=80)
                if not entries:
                    _print("  (workspace is empty)\n", style="dim")
                else:
                    for e in entries:
                        indent = "  " * e["path"].count("/")
                        name = e["path"].split("/")[-1]
                        suffix = "/" if e["type"] == "dir" else ""
                        _print(f"  {indent}{name}{suffix}", style="cyan" if e["type"] == "dir" else "white")
                    print()
                continue
            if cmd == "/copy":
                if not last_reply:
                    _print("No assistant reply to copy yet.\n", style="dim")
                else:
                    copied = False
                    if os.name == "nt":
                        proc = subprocess.run(["clip"], input=last_reply, text=True, capture_output=True)
                        copied = proc.returncode == 0
                    elif shutil.which("pbcopy"):
                        proc = subprocess.run(["pbcopy"], input=last_reply, text=True, capture_output=True)
                        copied = proc.returncode == 0
                    elif shutil.which("xclip"):
                        proc = subprocess.run(["xclip", "-selection", "clipboard"], input=last_reply, text=True, capture_output=True)
                        copied = proc.returncode == 0
                    _print("Copied last reply to clipboard.\n" if copied else "Clipboard utility not available.\n", style="green" if copied else "yellow")
                continue
            if cmd == "/doctor":
                has_git = Path(workspace_path, ".git").exists()
                has_rg = bool(shutil.which("rg"))
                has_docker = bool(shutil.which("docker"))
                if console:
                    tbl = Table(box=None, show_header=False, padding=(0, 2))
                    tbl.add_column("Check", style="dim")
                    tbl.add_column("Status")
                    tbl.add_row("Version", f"v{__version__}")
                    tbl.add_row("Workspace", workspace_path)
                    tbl.add_row("Git repo", "[green]✓ ok[/green]" if has_git else "[yellow]! not initialized[/yellow]")
                    tbl.add_row("ripgrep", "[green]✓ installed[/green]" if has_rg else "[yellow]! missing (Python fallback active)[/yellow]")
                    tbl.add_row("Docker", "[green]✓ installed[/green]" if has_docker else "[yellow]! missing[/yellow]")
                    tbl.add_row("Model", f"[cyan]{active_model}[/cyan]")
                    console.print(Panel(tbl, title="[bold]Environment Doctor[/bold]", border_style="bright_black", box=box.ROUNDED, expand=False))
                else:
                    _print(
                        f"  Version   : v{__version__}\n"
                        f"  Workspace : {workspace_path}\n"
                        f"  Git repo  : {'ok' if has_git else 'not initialized'}\n"
                        f"  ripgrep   : {'installed' if has_rg else 'missing (Python fallback)'}\n"
                        f"  Docker    : {'installed' if has_docker else 'missing'}\n"
                        f"  Model     : {active_model}\n",
                    )
                continue
            if cmd == "/paste":
                img, files, txt, clip_msg = _grab_clipboard_payload()
                if img:
                    idx = len(pending_images) + 1
                    img["label"] = f"Image #{idx}"
                    pending_images.append(img)
                    _print(
                        f"  Attached [Image #{idx}] ({img['size_kb']} KB, {img['mime_type']}). "
                        "Type your prompt to send it.\n",
                        style="green",
                    )
                elif files:
                    toks = _format_attached_file_tokens(files, workspace_path)
                    _print(f"  Copied file(s) detected: {toks}\n  Include that @path in your prompt to attach.\n", style="cyan")
                else:
                    _print(f"  {clip_msg or 'No image or file found in clipboard.'}\n", style="yellow")
                continue
            if cmd == "/version":
                _print(f"  Hyper Agent v{__version__}\n", style="cyan")
                continue
            if cmd == "/clear":
                delete_ide_session(session_id)
                session_id = uuid.uuid4().hex[:10]
                last_budget = None
                last_reply = ""
                pending_images.clear()
                _print("Started a fresh conversation session.\n", style="green")
                continue

            _print(f"Unknown command: {cmd}. Type /help for available commands.\n", style="yellow")
            continue

        turn_images = list(pending_images)
        pending_images.clear()
        display = _StreamDisplay()
        try:
            result = run_ide_turn(
                session_id=session_id,
                workspace_path=workspace_path,
                prompt=prompt,
                mode=mode,
                approval_policy=policy,
                llm_profile=profile_name,
                allow_external_paths=True,
                on_event=display.on_event,
                engine=engine,
                images=turn_images or None,
            )
            result, policy = _handle_approval(
                session_id,
                workspace_path,
                result,
                display,
                policy=policy,
                engine=engine,
            )
        except KeyboardInterrupt:
            request_ide_cancel(session_id, engine=engine)
            display.finish()
            _print("\n  Interrupted. Returned to prompt.\n", style="yellow")
            continue
        except Exception as exc:
            display.finish()
            logging.getLogger(__name__).exception("CLI turn error: %s", exc)
            _print(f"\n[error] {_format_cli_error(str(exc))}\n", style="bold red")
            continue

        if result.get("budget"):
            last_budget = result["budget"]
        if result.get("reply"):
            last_reply = result["reply"]

        if result.get("error_message"):
            _print(f"\n[error] {_format_cli_error(result['error_message'])}\n", style="bold red")
        else:
            if result.get("changed_files"):
                last_turn_changed_files = list(dict.fromkeys(result["changed_files"]))
                _render_change_summary(workspace_path, result["changed_files"])
            if last_budget:
                _print(
                    f"  ✓ {last_budget['tokens_used']:,} tok · ${last_budget['usd_spent']:.4f} · {last_budget.get('elapsed_seconds', 0):.1f}s\n",
                    style="dim",
                )
            if mode == "plan" and result.get("status") == "completed" and result.get("reply"):
                exec_ans = input("  Execute this plan in agent mode? [e] Execute / [Enter] Stay in plan: ").strip().lower()
                if exec_ans in ("e", "exec", "execute", "y", "yes"):
                    mode = "agent"
                    _print("  Switched to 'agent' mode. Executing plan...\n", style="cyan")
                    exec_display = _StreamDisplay()
                    try:
                        exec_res = run_ide_turn(
                            session_id=session_id,
                            workspace_path=workspace_path,
                            prompt="Execute the approved plan from the previous turn step by step, then verify your changes.",
                            mode=mode,
                            approval_policy=policy,
                            llm_profile=profile_name,
                            allow_external_paths=True,
                            on_event=exec_display.on_event,
                            engine=engine,
                        )
                        exec_res, policy = _handle_approval(
                            session_id,
                            workspace_path,
                            exec_res,
                            exec_display,
                            policy=policy,
                            engine=engine,
                        )
                        if exec_res.get("budget"):
                            last_budget = exec_res["budget"]
                        if exec_res.get("reply"):
                            last_reply = exec_res["reply"]
                        if exec_res.get("changed_files"):
                            last_turn_changed_files = list(dict.fromkeys(exec_res["changed_files"]))
                            _render_change_summary(workspace_path, exec_res["changed_files"])
                        if exec_res.get("error_message"):
                            _print(f"\n[error] {_format_cli_error(exec_res['error_message'])}\n", style="bold red")
                    except Exception as exc:
                        exec_display.finish()
                        _print(f"\n[error] {_format_cli_error(str(exc))}\n", style="bold red")


def main() -> None:
    try:
        _run_cli()
    except (KeyboardInterrupt, EOFError):
        try:
            print("\nBye!", flush=True)
        except BaseException:
            pass
    finally:
        try:
            from .tools.editor import prune_snapshot_dir
            from .tools.ide_tools import stop_all_background_commands

            stop_all_background_commands()
            prune_snapshot_dir()
        except Exception:
            pass


if __name__ == "__main__":
    main()
