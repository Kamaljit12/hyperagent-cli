"""
Per-session Docker / gVisor sandbox manager for the IDE.

When SANDBOX_MODE=docker:
  - Each IDE session gets an isolated container (`ide-{session_id}`) mounting
    its workspace at `/workspace`, with memory/CPU/PID limits and optional
    gVisor runtime (`SANDBOX_RUNTIME=runsc`).
  - Terminal and agent commands execute inside the container via `docker exec`.
"""

import logging
import subprocess
import threading

from .config import settings
from .tools.ide_tools import CommandResult

log = logging.getLogger(__name__)
_container_locks: dict[str, threading.Lock] = {}
_locks_guard = threading.Lock()


def _get_container_lock(session_id: str) -> threading.Lock:
    with _locks_guard:
        if session_id not in _container_locks:
            _container_locks[session_id] = threading.Lock()
        return _container_locks[session_id]


def container_name(session_id: str) -> str:
    return f"ide-{session_id}"


def build_run_args(session_id: str, workspace_path: str) -> list[str]:
    name = container_name(session_id)
    cmd = [
        "docker",
        "run",
        "-d",
        "--name",
        name,
        "--memory",
        settings.sandbox_memory,
        "--cpus",
        settings.sandbox_cpus,
        "--pids-limit",
        str(settings.sandbox_pids_limit),
    ]
    if settings.sandbox_runtime:
        cmd += ["--runtime", settings.sandbox_runtime]
    cmd += [
        "-v",
        f"{workspace_path}:/workspace",
        "-w",
        "/workspace",
        settings.sandbox_image,
    ]
    return cmd


def _start_container_unlocked(session_id: str, workspace_path: str) -> str:
    name = container_name(session_id)
    # Remove any stale container with the same name
    subprocess.run(["docker", "rm", "-f", name], capture_output=True, text=True)
    cmd = build_run_args(session_id, workspace_path)
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Failed to start sandbox container '{name}': {proc.stderr.strip()}")
    log.info("Started sandbox container %s (runtime=%s)", name, settings.sandbox_runtime or "default")
    return name


def start_container(session_id: str, workspace_path: str) -> str:
    with _get_container_lock(session_id):
        return _start_container_unlocked(session_id, workspace_path)


def stop_container(session_id: str) -> None:
    name = container_name(session_id)
    with _get_container_lock(session_id):
        proc = subprocess.run(["docker", "rm", "-f", name], capture_output=True, text=True)
        if proc.returncode == 0:
            log.info("Stopped sandbox container %s", name)


def ensure_container(session_id: str, workspace_path: str) -> str:
    """Ensure the session's sandbox container exists and is running (serialized per session)."""
    name = container_name(session_id)
    with _get_container_lock(session_id):
        inspect = subprocess.run(
            ["docker", "inspect", "-f", "{{.State.Running}}", name],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if inspect.returncode == 0:
            if inspect.stdout.strip().lower() == "true":
                return name
            started = subprocess.run(["docker", "start", name], capture_output=True, text=True, timeout=15)
            if started.returncode == 0:
                log.info("Restarted stopped sandbox container %s", name)
                return name
        return _start_container_unlocked(session_id, workspace_path)


def exec_command(session_id: str, command: str, timeout: int = 120) -> CommandResult:
    name = container_name(session_id)
    cmd = ["docker", "exec", "-i", "-e", "TERM=xterm-256color", name, "/bin/bash", "-lc", command]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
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
            stderr=f"Docker CLI not found: {exc}",
        )


_PTY_RELAY_SCRIPT = (
    "import fcntl,os,pty,select,signal,struct,termios;"
    "m,s=pty.openpty();"
    "fcntl.ioctl(m,termios.TIOCSWINSZ,struct.pack('HHHH',30,120,0,0));"
    "p=os.fork();"
    "\nif p==0:\n"
    " signal.signal(signal.SIGINT,signal.SIG_DFL);"
    "os.close(m);os.setsid();fcntl.ioctl(s,termios.TIOCSCTTY,0);"
    "os.dup2(s,0);os.dup2(s,1);os.dup2(s,2)\n"
    " if s>2: os.close(s)\n"
    " os.execv('/bin/bash',['/bin/bash','-i'])\n"
    "signal.signal(signal.SIGINT,signal.SIG_IGN)\n"
    "os.close(s)\n"
    "while True:\n"
    " r,_,_=select.select([0,m],[],[])\n"
    " if 0 in r:\n"
    "  d=os.read(0,4096)\n"
    "  if not d: break\n"
    "  os.write(m,d)\n"
    " if m in r:\n"
    "  try: d=os.read(m,4096)\n"
    "  except OSError: break\n"
    "  if not d: break\n"
    "  os.write(1,d)\n"
)


def spawn_shell(session_id: str) -> subprocess.Popen:
    name = container_name(session_id)
    # Allocate a real Linux PTY with SIGINT ignored on the relay process so Ctrl+C
    # signals only the foreground job inside bash without disconnecting the shell.
    return subprocess.Popen(
        [
            "docker",
            "exec",
            "-i",
            "-e",
            "TERM=xterm-256color",
            name,
            "python3",
            "-u",
            "-c",
            _PTY_RELAY_SCRIPT,
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        bufsize=0,
    )


def exec_background_command(session_id: str, command: str) -> dict:
    """Start a background command inside the session's Docker container."""
    name = container_name(session_id)
    # Launch detached and echo PID so it can be stopped later
    wrapped = f"nohup {command} > /tmp/hyperagent_bg.log 2>&1 & echo $!"
    proc = subprocess.run(
        ["docker", "exec", "-i", name, "/bin/bash", "-lc", wrapped],
        capture_output=True,
        text=True,
        timeout=10,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Failed to start background command in sandbox: {proc.stderr.strip()}")
    pid = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ""
    return {
        "job_id": f"{session_id}:{pid}",
        "pid": pid,
        "status": "running",
        "command": command,
        "sandbox": name,
    }


def stop_background_command(job_id: str) -> dict:
    """Stop a background command inside a sandbox container (job_id = '<session_id>:<pid>')."""
    if ":" not in job_id:
        return {"ok": False, "error": f"Invalid sandbox job_id: {job_id}"}
    session_id, pid = job_id.split(":", 1)
    name = container_name(session_id)
    proc = subprocess.run(
        ["docker", "exec", "-i", name, "/bin/bash", "-lc", f"kill {pid}"],
        capture_output=True,
        text=True,
        timeout=10,
    )
    return {"ok": proc.returncode == 0, "job_id": job_id, "stopped": proc.returncode == 0}
