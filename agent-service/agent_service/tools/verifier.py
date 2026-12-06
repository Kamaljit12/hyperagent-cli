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
