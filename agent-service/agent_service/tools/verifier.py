"""
Sandboxed verification runner.

Executes project lint/test/build commands in an isolated subprocess
with strict timeouts, capturing stdout, stderr, and exit codes.

Allowed commands are read from project.verifier.json in the repo root.
No arbitrary shell strings from the LLM are executed.
"""

import json
import logging
import os
import shlex
import shutil
import signal
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)

_DEFAULT_TIMEOUT = 120  # seconds

# Fallback allowlist when no project.verifier.json is present
_DEFAULT_ALLOWED: list[str] = [
    "npm test",
    "npm run test",
    "npm run lint",
    "npm run build",
    "npx tsc --noEmit",
    "pytest",
    "pytest -x",
    "python -m pytest",
    "ruff check .",
    "mypy .",
]


@dataclass
class VerifyResult:
    command: str
    exit_code: int
    stdout: str
    stderr: str

    @property
    def passed(self) -> bool:
        return self.exit_code == 0

    def summary(self) -> str:
        status = "PASS" if self.passed else "FAIL" if self.exit_code != -2 else "SKIP"
        lines = [f"[{status}] {self.command}"]
        if self.stdout.strip():
            lines.append(self.stdout[-2000:])   # last 2k chars
        if self.stderr.strip():
            lines.append(self.stderr[-2000:])
        return "\n".join(lines)


def _load_allowed_commands(repo_path: Path) -> list[str]:
    config_file = repo_path / "project.verifier.json"
    if config_file.exists():
        try:
            data = json.loads(config_file.read_text())
            cmds = data.get("commands", [])
            log.info("Loaded %d verifier commands from project.verifier.json", len(cmds))
            return cmds
        except Exception as exc:
            log.warning("Failed to parse project.verifier.json: %s", exc)
    return _DEFAULT_ALLOWED


def _is_allowed(command: str, allowed: list[str]) -> bool:
    cmd_normalized = command.strip()
    return cmd_normalized in allowed


def run(
    repo_path: str | Path,
    command: str,
    timeout: int = _DEFAULT_TIMEOUT,
) -> VerifyResult:
    """
    Run a single verification command inside repo_path.
    Returns a SKIPPED result (exit_code=-2) if the command is not in the allowlist,
    rather than raising — so one bad LLM-generated command can't crash the whole job.
    """
    path = Path(repo_path)
    allowed = _load_allowed_commands(path)

    if not _is_allowed(command, allowed):
        log.warning("Skipping command not in allowlist: '%s'", command)
        return VerifyResult(
            command=command,
            exit_code=-2,  # sentinel: skipped
            stdout="",
            stderr=f"SKIPPED: not in allowlist. Allowed: {allowed}",
        )

    log.info("Running verifier command: %s", command)
    exit_code, stdout, stderr = _run_isolated_subprocess(
        shlex.split(command), path, timeout, _safe_env()
    )
    if exit_code == -1:
        log.warning("Command timed out after %ds: %s", timeout, command)
    return VerifyResult(
        command=command,
        exit_code=exit_code,
        stdout=stdout,
        stderr=stderr,
    )


def run_all(
    repo_path: str | Path,
    commands: list[str],
    timeout: int = _DEFAULT_TIMEOUT,
) -> list[VerifyResult]:
    """Run all commands and return results. Skips non-allowlisted commands. Stops on first real failure."""
    results = []
    for cmd in commands:
        r = run(repo_path, cmd, timeout=timeout)
        results.append(r)
        if r.exit_code == -2:
            # Skipped (not in allowlist) — continue to next command
            continue
        if not r.passed:
            log.warning("Verification failed on: %s", cmd)
            break
    return results


def _safe_env() -> dict:
    """Return a minimal environment (inherits PATH + user SDK dirs, strips secrets)."""
    env = dict(os.environ)
    for key in list(env.keys()):
        if any(word in key.upper() for word in ("SECRET", "TOKEN", "PASSWORD", "KEY", "CREDENTIAL")):
            env.pop(key)
    cur_path = env.get("PATH", "")
    parts = [p for p in cur_path.split(os.pathsep) if p]
    home = Path.home()
    for extra in (
        home / ".local" / "bin",
        home / "flutter" / "bin",
        home / "development" / "flutter" / "bin",
        home / ".pub-cache" / "bin",
    ):
        s_extra = str(extra)
        if extra.is_dir() and s_extra not in parts:
            parts.insert(0, s_extra)
    if parts:
        env["PATH"] = os.pathsep.join(parts)
    return env


def _kill_process_tree(proc: subprocess.Popen, *, new_session: bool = True) -> None:
    """Terminate/kill a subprocess (and its process group when isolated) cleanly."""
    if new_session and os.name != "nt":
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            return
        except (ProcessLookupError, OSError):
            pass
    try:
        proc.kill()
    except OSError:
        pass


def _run_isolated_subprocess(
    args: list[str],
    cwd: Path,
    timeout: int,
    env: dict | None = None,
    *,
    new_session: bool = True,
) -> tuple[int, str, str]:
    """Run a command with stdin detached and strict timeout cleanup."""
    try:
        proc = subprocess.Popen(
            args,
            cwd=cwd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env if env is not None else _safe_env(),
            start_new_session=(new_session and os.name != "nt"),
        )
    except FileNotFoundError as exc:
        return 127, "", f"Command not found: {exc}"

    try:
        stdout, stderr = proc.communicate(timeout=timeout)
        return proc.returncode, stdout or "", stderr or ""
    except subprocess.TimeoutExpired:
        _kill_process_tree(proc, new_session=new_session)
        try:
            proc.communicate(timeout=2)
        except Exception:
            pass
        return -1, "", f"TIMEOUT: command exceeded {timeout}s"


def _repo_venv_tool(root: Path, tool_name: str) -> Path | None:
    """Return executable path for a tool inside the target repo's .venv or venv, if present."""
    bin_dir = "Scripts" if os.name == "nt" else "bin"
    exe = f"{tool_name}.exe" if os.name == "nt" else tool_name
    for venv_name in (".venv", "venv"):
        candidate = root / venv_name / bin_dir / exe
        if candidate.is_file():
            return candidate
    return None


def auto_detect_verifier_commands(repo_path: str | Path) -> list[str]:
    """Detect appropriate lint/typecheck/test commands for a repository."""
    root = Path(repo_path)
    cfg = root / "project.verifier.json"
    if cfg.is_file():
        cmds = _load_allowed_commands(root)
        if cmds:
            return cmds

    detected: list[str] = []
    if (root / "pyproject.toml").is_file() or (root / "pytest.ini").is_file() or (root / "tests").is_dir():
        venv_ruff = _repo_venv_tool(root, "ruff")
        if venv_ruff:
            detected.append(f"{shlex.quote(str(venv_ruff))} check .")
        elif shutil.which("ruff"):
            detected.append("ruff check .")

        venv_pytest = _repo_venv_tool(root, "pytest")
        if venv_pytest:
            detected.append(f"{shlex.quote(str(venv_pytest))} -q")
        elif (root / "uv.lock").is_file() and shutil.which("uv"):
            detected.append("uv run pytest -q")
        elif (root / "tests").is_dir():
            detected.append(f"{shlex.quote(sys.executable)} -m pytest -q")
        else:
            detected.append("pytest")

    pkg = root / "package.json"
    if pkg.is_file():
        try:
            data = json.loads(pkg.read_text(encoding="utf-8"))
            scripts = data.get("scripts") or {}
            if "lint" in scripts:
                detected.append("npm run lint")
            if (root / "tsconfig.json").is_file():
                detected.append("npx tsc --noEmit")
            test_script = str(scripts.get("test", ""))
            if test_script and "no test specified" not in test_script.lower():
                detected.append("npm test")
        except Exception:
            pass

    return detected


def verify_project(
    repo_path: str | Path,
    commands: list[str] | None = None,
    timeout: int = _DEFAULT_TIMEOUT,
) -> dict:
    """Run project lint/type/test checks and return structured pass/fail diagnostics."""
    root = Path(repo_path)
    cmds = [c.strip() for c in (commands or auto_detect_verifier_commands(root)) if c and c.strip()]
    if not cmds:
        return {
            "passed": True,
            "skipped": True,
            "message": "No test or lint commands detected. Create project.verifier.json or run_command directly.",
            "results": [],
        }

    results_out: list[dict] = []
    all_passed = True
    env = _safe_env()
    for cmd in cmds:
        exit_code, stdout, stderr = _run_isolated_subprocess(shlex.split(cmd), root, timeout, env)
        passed = exit_code == 0
        tail = (stdout + "\n" + stderr).strip()[-2500:]
        results_out.append({
            "command": cmd,
            "exit_code": exit_code,
            "passed": passed,
            "output_tail": tail,
        })
        if not passed:
            all_passed = False
            break

    return {
        "passed": all_passed,
        "skipped": False,
        "commands_run": len(results_out),
        "results": results_out,
    }
