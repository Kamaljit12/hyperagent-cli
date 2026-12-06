# Hyper Agent — Global Install & Update Guide

This guide explains how to install `hyperagent` globally, use it in any project, and update it whenever you make changes to the codebase.

---

## 1. Global Installation (One-Time Setup)

From the repository root (`Hyper-coder/`):

```bash
# Editable install (recommended while developing)
uv tool install --editable ./agent-service

# Add ~/.local/bin to PATH (then close and reopen your terminal)
uv tool update-shell
```

If Git Bash (MINGW64) does not pick up `hyperagent` after reopening:

```bash
echo 'export PATH="$HOME/.local/bin:$PATH"' >> ~/.bashrc
source ~/.bashrc
```

Verify from anywhere:

```bash
which hyperagent
hyperagent --help
```

---

## 2. Using `hyperagent` in Any Project

Navigate to any local repository or folder and run:

```bash
cd /path/to/your-project
hyperagent
```

Useful CLI flags:
- `hyperagent --path /path/to/repo` — target a specific directory
- `hyperagent --setup` — run the LLM provider/model setup wizard
- `hyperagent --mode agent --policy auto_edit` — start with a specific mode/policy

Common slash commands inside `hyperagent`:
- `/model` — configure provider (`ollama_chat`, `ollama_cloud`, `gemini`, `openai`, `anthropic`, `groq`, `mistral`)
- `/mode [ask|edit|agent]` — show or switch mode
- `/policy [safe|auto_edit|full_auto]` — show or switch approval policy
- `/session` or `/status` — view current session, model, and context usage
- `/rename <name>` — rename the current session
- `/files`, `/diff`, `/undo`, `/compact`, `/usage`, `/doctor`, `/clear`, `/help`

---

## 3. How to Update After Making Code Changes

### A. Python code changes in `agent-service/agent_service/`
If you installed with `--editable` (`uv tool install --editable ./agent-service`):
- **No reinstall is needed.**
- Just exit (`Ctrl+C` or `/exit`) and run `hyperagent` again to use your latest changes.

If you installed **without** `--editable` (regular wheel install):
```bash
# Run from Hyper-coder/
uv tool install --reinstall ./agent-service
```

### B. Dependency changes in `agent-service/pyproject.toml`
Whenever you add or update packages in `pyproject.toml`:
```bash
# Run from Hyper-coder/
uv tool install --editable --reinstall ./agent-service
```

### C. Docker sandbox image changes (`agent-service/sandbox.Dockerfile`)
Whenever you modify `sandbox.Dockerfile`:
```bash
docker build -f agent-service/sandbox.Dockerfile -t hyperagent-sandbox:latest agent-service
```

### D. Web IDE frontend changes (`frontend/`)
```bash
cd frontend
npm install        # only needed when package.json changes
npm run build      # verify TypeScript & Vite production build
npm run dev        # run dev server on http://localhost:5173
```

---

## 4. Verifying Changes Before Use

Run the backend test suite from `Hyper-coder/`:

```powershell
# PowerShell
$env:PYTHONPATH="agent-service"
pytest agent-service/tests/ -v
```

```bash
# Git Bash (MINGW64)
PYTHONPATH=agent-service pytest agent-service/tests/ -v
```

---

## 5. Uninstalling / Re-linking

```bash
uv tool list
uv tool uninstall agent-service
```
