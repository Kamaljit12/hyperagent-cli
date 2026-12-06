# Hyper Agent (`Hyper-coder`)

An AI-powered coding agent available as both a **global terminal CLI (`hyperagent`)** and a **3-column Web IDE (`frontend/` + `agent-service/`)**, with isolated Docker sandboxing, multi-provider LLM routing (`ollama_chat`, `ollama_cloud`, `gemini`, `openai`, `anthropic`, `groq`, `mistral`), and an autonomous bug-fixing pipeline.

---

## Repository Structure

```text
Hyper-coder/
├── README.md
├── .gitignore
├── agent-service/      # Python CLI (hyperagent), LangGraph agents, FastAPI backend, Docker sandbox
│   └── README.md
└── frontend/           # React + Vite + Monaco + xterm.js Web IDE
    └── README.md
```

---

## Quick Start

### 1. Terminal CLI (`hyperagent` — Global Install)

Install once from `Hyper-coder/`:

```bash
uv tool install --editable ./agent-service
uv tool update-shell
```

Close and reopen your terminal, then run `hyperagent` inside **any** project:

```bash
cd /path/to/any-project
hyperagent
```

### 2. Web IDE (Backend + Frontend)

1. **Build the sandbox image (once):**
   ```bash
   docker build -f agent-service/sandbox.Dockerfile -t hyperagent-sandbox:latest agent-service
   ```
2. **Start the backend (`agent-service/`):**
   ```bash
   cd agent-service
   uvicorn agent_service.main:app --reload --port 8000
   ```
3. **Start the frontend (`frontend/`):**
   ```bash
   cd frontend
   npm install
   npm run dev
   ```
   Open **http://localhost:5173**.

---

## Updating After Code Changes

- **Python edits in `agent-service/agent_service/`** (with `--editable` install): restart `hyperagent` — changes apply immediately.
- **Dependency changes in `agent-service/pyproject.toml`**:
  ```bash
  uv tool install --editable --reinstall ./agent-service
  ```
- **Sandbox changes (`agent-service/sandbox.Dockerfile`)**:
  ```bash
  docker build -f agent-service/sandbox.Dockerfile -t hyperagent-sandbox:latest agent-service
  ```
- **Frontend changes (`frontend/`)**:
  ```bash
  cd frontend && npm install && npm run build
  ```

---

## Documentation

- **CLI, Backend & Sandbox Guide:** [agent-service/README.md](agent-service/README.md)
- **Web IDE Frontend Guide:** [frontend/README.md](frontend/README.md)
