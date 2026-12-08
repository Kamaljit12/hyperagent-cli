"""
Hyper Agent — Claude Code-style interactive terminal coding agent.

Usage:
  hyperagent
  hyperagent --path /path/to/repo
  hyperagent --provider ollama_chat --model qwen2.5-coder:latest --base-url http://localhost:11434
"""

import argparse
import difflib
import getpass
import html
import json
import os
import shutil
import subprocess
import uuid
from pathlib import Path

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

import git
import httpx

from .agents.ide import (
    compact_ide_session,
    delete_ide_session,
    get_ide_session_info,
    resume_ide_approval,
    run_ide_turn,
)
from .config import settings
from .llm.profile_store import (
    BudgetConfig,
    LLMProfile,
    RoleConfig,
    get as get_profile,
    save as save_profile,
)
from .tools import cleanup_snapshots, get_diff, list_files, safe_repo_path

try:
    from rich import box
    from rich.console import Console
    from rich.live import Live
    from rich.markdown import Markdown
    from rich.panel import Panel
    from rich.rule import Rule
    from rich.syntax import Syntax
    from rich.table import Table
    _HAS_RICH = True
except ImportError:
    _HAS_RICH = False

try:
    from prompt_toolkit import PromptSession
    from prompt_toolkit.completion import Completer, Completion
    from prompt_toolkit.formatted_text import HTML
    from prompt_toolkit.history import FileHistory
    from prompt_toolkit.styles import Style as PTKStyle
    _HAS_PTK = True
except ImportError:
    _HAS_PTK = False


_PROVIDERS = ["ollama_chat", "ollama_cloud", "gemini", "openai", "anthropic", "groq", "mistral"]
_SLASH_COMMANDS = [
    "/init",
    "/model",
    "/mode",
    "/policy",
    "/session",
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
    "/doctor",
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
    url = base_url.rstrip("/") + "/api/tags"
    try:
        resp = httpx.get(url, timeout=3.0)
        resp.raise_for_status()
        data = resp.json()
        return [m["name"] for m in data.get("models", []) if m.get("name")]
    except Exception:
        return []


def configure_model_interactive(profile_name: str = "default") -> LLMProfile:
    """Interactive wizard to set provider, model ID, API key, or Ollama base URL."""
    _print("\n=== Hyper Agent — Configure LLM Provider ===", style="bold cyan")
    for i, p in enumerate(_PROVIDERS, 1):
        if p == "ollama_chat":
            label = f"{p} (local Ollama)"
        elif p == "ollama_cloud":
            label = f"{p} (Ollama Cloud)"
        else:
            label = p
        print(f"  {i}. {label}")

    choice = input(f"Select provider [1-{len(_PROVIDERS)}, default=1]: ").strip() or "1"
    if choice.isdigit() and 1 <= int(choice) <= len(_PROVIDERS):
        provider = _PROVIDERS[int(choice) - 1]
    else:
        provider = choice

    api_base = ""
    api_key = ""
    model = ""

    if provider in ("ollama", "ollama_chat"):
        provider = "ollama_chat"
        api_base = input("Ollama Base URL [http://localhost:11434]: ").strip() or "http://localhost:11434"
        models = _fetch_ollama_models(api_base)
        if models:
            _print("\nInstalled Ollama models:", style="bold")
            for i, m in enumerate(models, 1):
                print(f"  {i}. {m}")
            m_choice = input("Select model [number or name, default=1]: ").strip() or "1"
            if m_choice.isdigit() and 1 <= int(m_choice) <= len(models):
                model = models[int(m_choice) - 1]
            else:
                model = m_choice
        else:
            _print(f"(Could not list models from {api_base}; enter model name manually)", style="yellow")
            model = input("Model ID (e.g. qwen2.5-coder:latest): ").strip()
    elif provider == "ollama_cloud":
        provider = "ollama_chat"
        api_base = "https://ollama.com"
        model = input("Model ID for ollama_cloud (e.g. qwen3-coder:480b-cloud): ").strip()
        api_key = getpass.getpass("API Key for ollama_cloud (hidden): ").strip()
    else:
        model = input(f"Model ID for {provider} (e.g. gpt-4.1, gemini-2.5-pro): ").strip()
        api_key = getpass.getpass(f"API Key for {provider} (hidden): ").strip()

    role_cfg = RoleConfig(provider=provider, model=model, api_key=api_key, api_base=api_base)
    profile = LLMProfile(
        profile=profile_name,
        roles={"ARCHITECT": role_cfg, "CODER": role_cfg, "SELF_CORRECT": role_cfg},
        budget=BudgetConfig(),
    )
    saved = save_profile(profile)
    _print(f"Saved profile '{profile_name}' ({provider}/{model}).\n", style="green")
    return saved


def _print_banner(workspace_path: str, active_model: str, mode: str, policy: str, engine: str = "adk") -> None:
    branch = "detached"
    try:
        branch = git.Repo(workspace_path).active_branch.name
    except Exception:
        pass

    if console:
        ws_name = Path(workspace_path).name or workspace_path
        grid = Table.grid(padding=(0, 2))
        grid.add_column(style="dim", no_wrap=True)
        grid.add_column()
        grid.add_row("Workspace", f"[bold white]{workspace_path}[/bold white] [dim]({branch})[/dim]")
        grid.add_row("Model", f"[cyan]{active_model}[/cyan]")
        grid.add_row("Mode", f"[yellow]{mode}[/yellow] [dim]·[/dim] [dim]policy:[/dim] [yellow]{policy}[/yellow] [dim]·[/dim] [dim]engine:[/dim] [cyan]{engine}[/cyan]")

        from rich.console import Group

        content = Group(
            f"[bold white]✻ Welcome to Hyper Agent[/bold white]  [green]● ready[/green]\n",
            grid,
            "\n[dim]Tips: @file to attach · /files tree · /model switch · /help commands[/dim]",
        )
        console.print(
            Panel(
                content,
                title=f"[bold cyan]Hyper Agent[/bold cyan] [dim]· {ws_name}[/dim]",
                border_style="bright_black",
                box=box.ROUNDED,
                padding=(1, 2),
                expand=False,
            )
        )
        console.print()
    else:
        print(
            f"\nHyper Agent ({workspace_path} | {branch})\n"
            f"Model: {active_model} | Mode: {mode} | Policy: {policy} | Engine: {engine}\n"
            f"@file attach | /model switch | /help commands\n"
        )


def _print_help() -> None:
    if console:
        table = Table(box=None, show_header=False, padding=(0, 2))
        table.add_column("Command", style="cyan", no_wrap=True)
        table.add_column("Description", style="dim")
        cmds = [
            ("/init", "Generate HYPERAGENT.md project context file"),
            ("/model", "Configure provider, model, API key, or Ollama base URL"),
            ("/mode [ask|edit|agent]", "Show or switch agent mode"),
            ("/policy [safe|auto_edit|full_auto]", "Show or switch approval policy"),
            ("/session, /status", "Show current session, model, and context status"),
            ("/rename <name>", "Rename the current session"),
            ("/usage, /cost", "Show token, context, and USD usage"),
            ("/context", "Show context window meter"),
            ("/compact", "Summarize older chat history to save context"),
            ("/files", "List workspace files (top 2 levels)"),
            ("/diff", "Show current git diff"),
            ("/undo", "Discard uncommitted workspace changes"),
            ("/copy", "Copy the last assistant reply to clipboard"),
            ("/doctor", "Check Git, ripgrep, Docker, and LLM profile health"),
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


def _preview_tool_diff(workspace_path: str, name: str, args: dict) -> str:
    if name != "search_replace":
        return ""
    try:
        fp = safe_repo_path(workspace_path, args.get("file_path", ""))
        if not fp.is_file():
            return ""
        old = fp.read_text(encoding="utf-8")
        old_t = args.get("old_text", "")
        new_t = args.get("new_text", "")
        if old_t not in old:
            return ""
        new = old.replace(old_t, new_t, 1)
        diff = difflib.unified_diff(
            old.splitlines(),
            new.splitlines(),
            fromfile=f"a/{args.get('file_path')}",
            tofile=f"b/{args.get('file_path')}",
            lineterm="",
        )
        return "\n".join(diff)
    except Exception:
        return ""


_TOOL_LABELS = {
    "list_files": "List",
    "read_file_lines": "Read",
    "grep_search": "Search",
    "search_replace": "Update",
    "write_file": "Write",
    "create_dir": "Mkdir",
    "move_file": "Move",
    "run_command": "Bash",
    "git_status": "GitStatus",
    "git_diff": "GitDiff",
    "web_search": "WebSearch",
    "web_fetch": "WebFetch",
    "update_steps": "Plan",
}


_TOOL_COLORS = {
    "list_files": "cyan",
    "read_file_lines": "cyan",
    "grep_search": "cyan",
    "search_code": "cyan",
    "get_file_symbols": "cyan",
    "web_search": "blue",
    "web_fetch": "blue",
    "search_replace": "yellow",
    "write_file": "yellow",
    "create_file": "yellow",
    "create_dir": "yellow",
    "move_file": "yellow",
    "delete_file": "red",
    "run_command": "magenta",
    "git_status": "blue",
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
            summary = (
                args.get("query")
                or args.get("url")
                or args.get("file_path")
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
            self._start_status(f"Running {label}...")
        elif etype == "tool_end":
            self._stop_status()
            if ev.get("modified"):
                files = ", ".join(ev["modified"])
                if console:
                    console.print(f"    [dim]⎿[/dim]  [green]Updated {files}[/green]")
                else:
                    print(f"    ↳ Updated {files}")

    def finish(self) -> None:
        self._stop_status()
        self._stop_live()


def _handle_approval(session_id: str, workspace_path: str, result: dict, display: _StreamDisplay) -> dict:
    while result.get("status") == "approval_required":
        display.finish()
        pending = result.get("pending_approval") or {}
        tool_calls = pending.get("tool_calls", [])
        _print("\n[Approval Required]", style="bold yellow")
        for tc in tool_calls:
            name = tc.get("name", "")
            args = tc.get("arguments", {})
            if tc.get("outside_workspace"):
                _print(
                    f"  ⚠ Outside workspace path: {tc['outside_workspace']}",
                    style="bold red",
                )
            _print(f"  Tool: {name}", style="yellow")
            diff_preview = _preview_tool_diff(workspace_path, name, args)
            if diff_preview:
                _print_diff(diff_preview)
            else:
                print(f"  Args: {json.dumps(args, indent=2)}")

        ans = input("Approve? [y]es / [n]o / or type feedback: ").strip()
        if ans.lower() in ("y", "yes"):
            result = resume_ide_approval(session_id, "approve", on_event=display.on_event)
        elif ans.lower() in ("n", "no", ""):
            result = resume_ide_approval(session_id, "reject", "User rejected.", on_event=display.on_event)
        else:
            result = resume_ide_approval(session_id, "reject", ans, on_event=display.on_event)
    display.finish()
    return result


def _init_project_doc(workspace_path: str) -> None:
    target = Path(workspace_path) / "HYPERAGENT.md"
    if target.exists():
        _print("HYPERAGENT.md already exists.", style="yellow")
        return
    entries = list_files(workspace_path, max_depth=2, max_results=60)
    tree = "\n".join(f"- {e['path']}{'/' if e['type'] == 'dir' else ''}" for e in entries)
    content = (
        "# HYPERAGENT.md\n\n"
        "Project context automatically loaded by Hyper Agent.\n\n"
        "## Repository Structure (Top 2 Levels)\n"
        f"{tree}\n\n"
        "## Notes & Conventions\n"
        "- Add build/test commands and coding conventions here.\n"
    )
    target.write_text(content, encoding="utf-8")
    _print(f"Created {target}", style="green")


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
            elif "@" in text.split()[-1] if text.split() else False:
                token = text.split()[-1]
                prefix = token.lstrip("@")
                try:
                    for e in list_files(self.workspace_path, max_depth=3, max_results=200):
                        if e["type"] == "file" and prefix in e["path"]:
                            yield Completion(f"@{e['path']}", start_position=-len(token))
                except Exception:
                    pass


def main() -> None:
    parser = argparse.ArgumentParser(description="Hyper Agent — interactive terminal coding agent")
    parser.add_argument("--path", default=".", help="Workspace directory (default: current directory)")
    parser.add_argument("--profile", default="default", help="LLM profile name (default: default)")
    parser.add_argument("--provider", default="", help="Override provider (e.g. ollama_chat, gemini, openai)")
    parser.add_argument("--model", default="", help="Override model ID (e.g. qwen2.5-coder:latest)")
    parser.add_argument("--base-url", default="", help="Override API base URL (e.g. http://localhost:11434)")
    parser.add_argument("--api-key", default="", help="Override API key")
    parser.add_argument("--mode", default="agent", choices=["ask", "edit", "agent"])
    parser.add_argument("--policy", default="safe", choices=["safe", "auto_edit", "full_auto"])
    parser.add_argument("--engine", default=None, choices=["adk", "langgraph"], help="Orchestrator engine (default: adk)")
    parser.add_argument("--setup", action="store_true", help="Run interactive provider/model setup on startup")
    args = parser.parse_args()

    workspace_path = str(Path(args.path).resolve())
    profile_name = args.profile

    if args.provider and args.model:
        provider = "ollama_chat" if args.provider == "ollama" else args.provider
        role_cfg = RoleConfig(
            provider=provider,
            model=args.model,
            api_key=args.api_key,
            api_base=args.base_url,
        )
        save_profile(
            LLMProfile(
                profile=profile_name,
                roles={"ARCHITECT": role_cfg, "CODER": role_cfg, "SELF_CORRECT": role_cfg},
                budget=BudgetConfig(),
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

    session_id = uuid.uuid4().hex[:10]
    session_title = Path(workspace_path).name or session_id
    mode = args.mode
    policy = args.policy
    engine = args.engine or settings.ide_engine or "adk"
    last_budget: dict | None = None
    last_reply: str = ""
    prof = get_profile(profile_name)
    active_model = prof.roles["CODER"].litellm_model() if prof and "CODER" in prof.roles else "unknown"

    _print_banner(workspace_path, active_model, mode, policy, engine=engine)

    ptk_session = None
    if _HAS_PTK:
        hist_path = Path.home() / ".hyperagent" / "history"
        hist_path.parent.mkdir(parents=True, exist_ok=True)
        ptk_style = PTKStyle.from_dict({
            "bottom-toolbar": "bg:#19191b #a1a1a6",
            "bottom-toolbar.text": "bg:#19191b #a1a1a6",
        })

        def _bottom_toolbar():
            tok = last_budget.get("tokens_used", 0) if last_budget else 0
            usd = last_budget.get("usd_spent", 0.0) if last_budget else 0.0
            return HTML(
                f" <ansigreen>●</ansigreen> <b>{html.escape(session_title)}</b>  │  "
                f"<ansicyan>{html.escape(active_model)}</ansicyan>  │  "
                f"{mode} · {policy}  │  {tok:,} tok · ${usd:.4f} "
            )

        ptk_session = PromptSession(
            history=FileHistory(str(hist_path)),
            completer=_HyperCompleter(workspace_path),
            bottom_toolbar=_bottom_toolbar,
            style=ptk_style,
        )

    while True:
        try:
            prompt = (
                ptk_session.prompt(HTML("<ansibrightcyan><b>❯</b></ansibrightcyan> "))
                if ptk_session
                else input("❯ ")
            ).strip()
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
                prof = configure_model_interactive(profile_name)
                active_model = prof.roles["CODER"].litellm_model()
                _print(f"Active model: {active_model}\n", style="green")
                continue
            if cmd == "/mode":
                modes = ["ask", "edit", "agent"]
                if not cmd_arg:
                    _print(f"Current mode: {mode}", style="cyan")
                    for i, m in enumerate(modes, 1):
                        mark = "*" if m == mode else " "
                        print(f"  {mark} {i}. {m}")
                    pick = input("Select mode [1-3, Enter to keep]: ").strip().lower()
                    if not pick:
                        continue
                    cmd_arg = modes[int(pick) - 1] if pick.isdigit() and 1 <= int(pick) <= len(modes) else pick
                if cmd_arg in modes:
                    mode = cmd_arg
                    _print(f"Mode set to: {mode}\n", style="cyan")
                else:
                    _print("Valid modes: ask, edit, agent\n", style="yellow")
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
                try:
                    _print_diff(get_diff(workspace_path))
                except Exception as exc:
                    _print(f"(diff unavailable: {exc})\n", style="yellow")
                continue
            if cmd == "/undo":
                cleanup_snapshots(workspace_path)
                try:
                    repo = git.Repo(workspace_path)
                    repo.git.checkout("--", ".")
                    repo.git.clean("-fd")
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
            if cmd in ("/session", "/status"):
                info = get_ide_session_info(session_id, profile_name)
                ctx = info.get("context") or {}
                if console:
                    tbl = Table(box=None, show_header=False, padding=(0, 2))
                    tbl.add_column("Key", style="dim")
                    tbl.add_column("Value", style="white")
                    tbl.add_row("Session", f"{session_title} ({session_id})")
                    tbl.add_row("Workspace", workspace_path)
                    tbl.add_row("Model", f"[cyan]{active_model}[/cyan]")
                    tbl.add_row("Mode / Policy", f"{mode} · {policy}")
                    tbl.add_row(
                        "Context",
                        f"{ctx.get('context_tokens', 0):,} / {ctx.get('context_limit', 32768):,} ({ctx.get('context_pct', 0)}%)",
                    )
                    console.print(Panel(tbl, title="[bold]Session[/bold]", border_style="bright_black", box=box.ROUNDED, expand=False))
                else:
                    print(f"Session: {session_title} ({session_id}) | Model: {active_model} | Mode: {mode} · {policy}")
                continue
            if cmd == "/rename":
                new_title = cmd_arg or input(f"New session name [{session_title}]: ").strip()
                if new_title:
                    session_title = new_title[:64]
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
                    tbl.add_row("Workspace", workspace_path)
                    tbl.add_row("Git repo", "[green]✓ ok[/green]" if has_git else "[yellow]! not initialized[/yellow]")
                    tbl.add_row("ripgrep", "[green]✓ installed[/green]" if has_rg else "[yellow]! missing (Python fallback active)[/yellow]")
                    tbl.add_row("Docker", "[green]✓ installed[/green]" if has_docker else "[yellow]! missing[/yellow]")
                    tbl.add_row("Model", f"[cyan]{active_model}[/cyan]")
                    console.print(Panel(tbl, title="[bold]Environment Doctor[/bold]", border_style="bright_black", box=box.ROUNDED, expand=False))
                else:
                    _print(
                        f"  Workspace : {workspace_path}\n"
                        f"  Git repo  : {'ok' if has_git else 'not initialized'}\n"
                        f"  ripgrep   : {'installed' if has_rg else 'missing (Python fallback)'}\n"
                        f"  Docker    : {'installed' if has_docker else 'missing'}\n"
                        f"  Model     : {active_model}\n",
                    )
                continue
            if cmd == "/clear":
                delete_ide_session(session_id)
                session_id = uuid.uuid4().hex[:10]
                last_budget = None
                last_reply = ""
                _print("Started a fresh conversation session.\n", style="green")
                continue

            _print(f"Unknown command: {cmd}. Type /help for available commands.\n", style="yellow")
            continue

        display = _StreamDisplay()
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
        )
        result = _handle_approval(session_id, workspace_path, result, display)

        if result.get("budget"):
            last_budget = result["budget"]
        if result.get("reply"):
            last_reply = result["reply"]

        if result.get("error_message"):
            _print(f"\n[error] {result['error_message']}\n", style="bold red")
        else:
            if result.get("changed_files"):
                _print(f"  ✓ modified: {', '.join(result['changed_files'])}", style="green")
            if last_budget:
                _print(
                    f"  ✓ {last_budget['tokens_used']:,} tok · ${last_budget['usd_spent']:.4f} · {last_budget.get('elapsed_seconds', 0):.1f}s\n",
                    style="dim",
                )


if __name__ == "__main__":
    main()
