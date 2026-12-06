# Hyper Agent (`hyperagent-cli`)

An AI-powered coding agent available as both a **Claude Code-style terminal CLI (`hyperagent`)** and a **3-column Web IDE (`frontend/` + `agent-service/`)**, with isolated Docker sandboxing, multi-provider LLM routing, live Markdown rendering, and free web search/fetch tools.

---

## Repository Structure

```text
hyperagent-cli/
├── README.md
├── .gitignore
├── agent-service/      # Python CLI (hyperagent), LangGraph agents, FastAPI backend, Docker sandbox
│   └── README.md
└── frontend/           # React + Vite + Monaco + xterm.js Web IDE
    └── README.md
```

---

## 1. Install `hyperagent` CLI Globally

### From GitHub (Anyone, Anywhere)
```bash
uv tool install "git+https://github.com/Kamaljit12/hyperagent-cli#subdirectory=agent-service"
uv tool update-shell
```

### From Local Clone (Editable — Recommended for Development)
```bash
git clone https://github.com/Kamaljit12/hyperagent-cli.git
cd hyperagent-cli
uv tool install --editable ./agent-service
uv tool update-shell
```

Close and reopen your terminal. *(In Git Bash / MINGW64, if `hyperagent` is not found after reopening, run `echo 'export PATH="$HOME/.local/bin:$PATH"' >> ~/.bashrc && source ~/.bashrc`.)*

---

## 2. Run `hyperagent` in Any Project

```bash
cd /path/to/any-project
hyperagent
```

Useful startup flags:
```bash
hyperagent --path /path/to/repo                 # Target a specific workspace
hyperagent --setup                              # Run interactive LLM setup on startup
hyperagent --mode agent --policy auto_edit      # Set initial mode and approval policy
hyperagent --provider ollama_chat --model qwen2.5-coder:latest --base-url http://localhost:11434
```

---

## 3. Configure Models (`/model`)

Run `/model` inside `hyperagent` (or `hyperagent --setup`) to configure your LLM provider:

| Option | Provider | What It Asks For | Notes |
| --- | --- | --- | --- |
| `1` | `ollama_chat` (Local Ollama) | Base URL (default `http://localhost:11434`) + installed model | Free & unlimited locally |
| `2` | `ollama_cloud` (Ollama Cloud) | Model ID (e.g. `qwen3-coder:480b-cloud`) + API key | Routes to `https://ollama.com/v1` (requires Ollama Cloud credits) |
| `3` | `gemini` | Model ID (e.g. `gemini-2.5-flash`) + API key | Free tier available via Google AI Studio |
| `4` | `openai` | Model ID (e.g. `gpt-4.1`) + API key | OpenAI API |
| `5` | `anthropic` | Model ID + API key | Anthropic API |
| `6` | `groq` | Model ID (e.g. `llama-3.3-70b-versatile`) + API key | Free tier available via Groq Console |
| `7` | `mistral` | Model ID + API key | Free tier available via Mistral Console |

Profiles are saved locally under `~/.hyperagent/`.

---

## 4. CLI Slash Commands

| Command | Description |
| --- | --- |
| `/init` | Generate `HYPERAGENT.md` project context file |
| `/model` | Configure LLM provider, model ID, API key, or Ollama base URL |
| `/mode [ask\|edit\|agent]` | Show or switch agent mode (`ask`, `edit`, `agent`) |
| `/policy [safe\|auto_edit\|full_auto]` | Show or switch approval policy |
| `/session`, `/status` | Show session name/ID, workspace, model, mode, and context usage |
| `/rename <name>` | Rename the current session |
| `/files` | List workspace files (top 2 levels) |
| `/diff` | Show current Git diff |
| `/undo` | Discard uncommitted workspace changes |
| `/context` | Show context window usage meter |
| `/compact` | Summarize older chat history to save context |
| `/usage`, `/cost` | Show token count, USD cost, and context usage |
| `/copy` | Copy the last assistant reply to the clipboard |
| `/doctor` | Check Git, ripgrep, Docker, and model health |
| `/clear` | Start a fresh conversation session |
| `/help` | Show available commands |
| `/exit` | Quit `hyperagent` |

You can also attach files in prompts with `@path/to/file` (with `Tab` autocomplete).

---

## 5. Run the Web IDE (`agent-service` + `frontend`)

1. **Build the Docker sandbox image (once):**
   ```bash
   docker build -f agent-service/sandbox.Dockerfile -t hyperagent-sandbox:latest agent-service
   ```
2. **Start the backend (`agent-service/`):**
   ```bash
   cd agent-service
   cp .env.example .env
   uvicorn agent_service.main:app --reload --port 8000
   ```
3. **Start the frontend (`frontend/`):**
   ```bash
   cd frontend
   npm install
   npm run dev
   ```
   Open **http://localhost:5173** in your browser.

---

## 6. Updating, Testing & Uninstalling

- **Python edits (with `--editable` install):** just restart `hyperagent` — changes apply immediately.
- **Upgrade from GitHub:**
  ```bash
  uv tool install --reinstall "git+https://github.com/Kamaljit12/hyperagent-cli#subdirectory=agent-service"
  ```
- **Reinstall after `pyproject.toml` dependency edits:**
  ```bash
  uv tool install --editable --reinstall ./agent-service
  ```
- **Rebuild Docker sandbox after editing `sandbox.Dockerfile`:**
  ```bash
  docker build -f agent-service/sandbox.Dockerfile -t hyperagent-sandbox:latest agent-service
  ```
- **Run backend tests:**
  ```bash
  PYTHONPATH=agent-service pytest agent-service/tests/ -v
  ```
- **Build frontend:**
  ```bash
  cd frontend && npm run build
  ```
- **Uninstall CLI:**
  ```bash
  uv tool uninstall agent-service
  ```

---

## More Documentation
- **Backend, Architect/Coder Pipeline & `/ide/*` API:** [agent-service/README.md](agent-service/README.md)
- **Web IDE Frontend:** [frontend/README.md](frontend/README.md)
