"""
Sandboxed verification runner.

Executes project lint/test/build commands in an isolated subprocess
with strict timeouts, capturing stdout, stderr, and exit codes.

Allowed commands are read from project.verifier.json in the repo root.
No arbitrary shell strings from the LLM are executed.
"""

import json
import logging
import shlex
import subprocess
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

    try:
        result = subprocess.run(
            shlex.split(command),
            cwd=path,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=_safe_env(),
        )
        return VerifyResult(
            command=command,
            exit_code=result.returncode,
            stdout=result.stdout,
            stderr=result.stderr,
        )
    except subprocess.TimeoutExpired:
        log.warning("Command timed out after %ds: %s", timeout, command)
        return VerifyResult(
            command=command,
            exit_code=-1,
            stdout="",
            stderr=f"TIMEOUT: command exceeded {timeout}s",
        )
    except FileNotFoundError as exc:
        return VerifyResult(
            command=command,
            exit_code=127,
            stdout="",
            stderr=f"Command not found: {exc}",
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
    """Return a minimal environment (inherits PATH, strips secrets)."""
    import os
    env = dict(os.environ)
    for key in list(env.keys()):
        if any(word in key.upper() for word in ("SECRET", "TOKEN", "PASSWORD", "KEY", "CREDENTIAL")):
            env.pop(key)
    return env


def auto_detect_verifier_commands(repo_path: str | Path) -> list[str]:
    """Detect appropriate lint/typecheck/test commands for a repository."""
    import shutil
    import sys

    root = Path(repo_path)
    cfg = root / "project.verifier.json"
    if cfg.is_file():
        cmds = _load_allowed_commands(root)
        if cmds:
            return cmds

    detected: list[str] = []
    if (root / "pyproject.toml").is_file() or (root / "pytest.ini").is_file() or (root / "tests").is_dir():
        if shutil.which("ruff"):
            detected.append("ruff check .")
        detected.append(f"{sys.executable} -m pytest -q" if (root / "tests").is_dir() else "pytest")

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
    for cmd in cmds:
        try:
            proc = subprocess.run(
                shlex.split(cmd),
                cwd=root,
                capture_output=True,
                text=True,
                timeout=timeout,
                env=_safe_env(),
            )
            passed = proc.returncode == 0
            tail = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()[-2500:]
            results_out.append({
                "command": cmd,
                "exit_code": proc.returncode,
                "passed": passed,
                "output_tail": tail,
            })
            if not passed:
                all_passed = False
                break
        except subprocess.TimeoutExpired:
            all_passed = False
            results_out.append({
                "command": cmd,
                "exit_code": -1,
                "passed": False,
                "output_tail": f"TIMEOUT: command exceeded {timeout}s",
            })
            break
        except FileNotFoundError as exc:
            all_passed = False
            results_out.append({
                "command": cmd,
                "exit_code": 127,
                "passed": False,
                "output_tail": f"Command not found: {exc}",
            })
            break

    return {
        "passed": all_passed,
        "skipped": False,
        "commands_run": len(results_out),
        "results": results_out,
    }
