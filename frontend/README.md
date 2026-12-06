# Hyper Agent Web IDE (`frontend`)

A browser-based AI coding IDE built with **React 19**, **TypeScript**, **Vite**, **Tailwind CSS**, **Monaco Editor**, and **xterm.js**.

---

## Features

- **VS Code-Style File Explorer**: Inline file/folder creation, right-click context menu (`New File`, `New Folder`, `Rename`, `Delete`), search filter, and root selection.
- **Monaco Code Editor & Diff Viewer**: Multi-tab editing with syntax highlighting, save shortcuts, and live Git diff inspection.
- **Sandboxed Interactive Terminal**: `xterm.js` terminal connected over WebSocket to a per-session Linux PTY inside Docker (`uv`, `python3`, `node`, `npm`, `git`, `ripgrep`).
- **Streaming Agent Chat**: Real-time token streaming, tool call traces (`web_search`, `web_fetch`, file/command tools), approval gates, stop/cancel button, session switching/deletion, and context compaction.

---

## Setup & Development

### 1. Start the Backend First
Make sure `agent-service` is running on `http://localhost:8000` (see [../agent-service/README.md](../agent-service/README.md)).

### 2. Install & Run Frontend
```bash
cd frontend
npm install
npm run dev
```

Open **http://localhost:5173** in your browser. Vite proxies `/ide`, `/config`, and `/health` (including WebSockets) to `http://localhost:8000`.

### 3. Production Build
```bash
cd frontend
npm run build
```

Output is written to `frontend/dist/`.
