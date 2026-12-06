# Production Sandbox & Server Deployment Plan

## Goal

Enable **Hyper Agent IDE** to run safely in both environments using configuration switches in `.env`:
- **Local Development (`SANDBOX_MODE=local`, `ALLOW_LOCAL_BROWSE=true`):** Runs commands directly on the developer's machine and allows browsing local folders.
- **Multi-User / Server Production (`SANDBOX_MODE=docker`, `ALLOW_LOCAL_BROWSE=false`):** Isolates every IDE session inside its own disposable Docker container with strict resource caps, and disables host directory browsing.

---

## 1. Configuration (`.env` / `config.py`)

| Variable | Default (Dev) | Production | Description |
| :--- | :--- | :--- | :--- |
| `SANDBOX_MODE` | `local` | `docker` | `local` runs on host; `docker` runs each session in an isolated container. |
| `SANDBOX_IMAGE` | `hyperagent-sandbox:latest` | `hyperagent-sandbox:latest` | Base image for per-session containers. |
| `SANDBOX_MEMORY` | `1g` | `1g` | Container RAM limit (`--memory`). |
| `SANDBOX_CPUS` | `1.0` | `1.0` | Container CPU limit (`--cpus`). |
| `SANDBOX_PIDS_LIMIT` | `128` | `128` | Max processes per session (`--pids-limit`) to prevent fork bombs. |
| `ALLOW_LOCAL_BROWSE` | `true` | `false` | Disables `/ide/browse` and `local_path` sessions in production. |

---

## 2. Sandbox Base Image (`agent-service/sandbox.Dockerfile`)

A lightweight, non-root container image with common developer runtimes:
- `python:3.11-slim` + `nodejs` (20.x) + `git` + `ripgrep`
- Non-root user (`sandbox`, UID 1000)
- Working directory `/workspace`

```dockerfile
FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    git curl ripgrep ca-certificates \
    && curl -fsSL https://deb.nodesource.com/setup_20.x | bash - \
    && apt-get install -y --no-install-recommends nodejs \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1000 sandbox
USER sandbox
WORKDIR /workspace

CMD ["sleep", "infinity"]
```

---

## 3. Per-Session Sandbox Lifecycle (`agent_service/sandbox.py`)

```text
POST /ide/sessions (SANDBOX_MODE=docker)
  └─▶ docker run -d --name ide-{session_id}
        --memory=1g --cpus=1.0 --pids-limit=128
        -v {workspace_path}:/workspace -w /workspace
        hyperagent-sandbox:latest

Agent run_command / IDE Terminal WS
  └─▶ docker exec -i ide-{session_id} /bin/bash -lc "<command>"

DELETE /ide/sessions/{session_id} (or idle TTL reaper)
  └─▶ docker rm -f ide-{session_id}
```

- **Local mode (`SANDBOX_MODE=local`):** Existing `subprocess.run` / `subprocess.Popen` behavior is preserved unchanged.
- **Docker mode (`SANDBOX_MODE=docker`):** Every `run_command` and `WS /ide/sessions/{id}/terminal/ws` routes into `ide-{session_id}` via `docker exec`, keeping the host server untouched.

---

## 4. Production Hardening

1. **Disable Host Browsing (`ALLOW_LOCAL_BROWSE=false`):**
   - `GET /ide/browse` returns `403 Forbidden`.
   - `POST /ide/sessions` rejects `local_path` when `ALLOW_LOCAL_BROWSE=false` (allowing only `repo_url` and `task_id`).
   - Add `GET /ide/capabilities` returning `{"allow_local_browse": bool, "sandbox_mode": str}` so `SessionModal.tsx` hides the **Local folder** tab automatically in production.
2. **Resource Caps:**
   - Enforce `--memory`, `--cpus`, and `--pids-limit` on every session container so `pip install`, `npm install`, or runaway loops cannot degrade the host.
3. **Idle Session Reaper:**
   - Background cleanup task to stop and remove containers inactive for longer than a configured TTL (e.g. `60` minutes).
4. **Public Untrusted SaaS (Optional Future Upgrade):**
   - For internal/team servers, Docker with resource caps is sufficient.
   - If opening to untrusted public internet users, add `--runtime=runsc` (gVisor) to `docker run` or swap the `SandboxManager` backend to Firecracker microVMs / E2B / Daytona.

---

## 5. Implementation Checklist

- [ ] Add `sandbox_mode`, `sandbox_image`, `sandbox_memory`, `sandbox_cpus`, `sandbox_pids_limit`, and `allow_local_browse` to `agent_service/config.py` and `.env.example`.
- [ ] Create `agent-service/sandbox.Dockerfile`.
- [ ] Create `agent_service/sandbox.py` (`start_container`, `exec_command`, `open_shell`, `stop_container`).
- [ ] Wire `allow_local_browse` + `GET /ide/capabilities` + `SandboxManager` into `routes/ide.py` and `tools/ide_tools.py`.
- [ ] Update `SessionModal.tsx` to read `/ide/capabilities` and hide the **Local folder** tab when `allow_local_browse` is `false`.
- [ ] Add unit tests for `allow_local_browse=False` enforcement and `docker` command construction.
