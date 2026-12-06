import type {
  ApprovalPolicy,
  BudgetSummary,
  ChatMessage,
  ContextInfo,
  FileEntry,
  IDEMode,
  IDESession,
  PendingToolCall,
  StepItem,
} from "../types";

const BASE = "";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${BASE}${path}`, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers || {}),
    },
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || `HTTP ${res.status}`);
  }
  return res.json() as Promise<T>;
}

export const ideApi = {
  health: () => request<{ status: string; version: string }>("/health"),

  capabilities: () =>
    request<{ allow_local_browse: boolean; sandbox_mode: string; sandbox_runtime: string }>(
      "/ide/capabilities"
    ),

  browseDirs: (path = "") =>
    request<{
      current: string;
      parent: string | null;
      dirs: { name: string; path: string }[];
      roots: { label: string; path: string }[];
    }>(`/ide/browse?path=${encodeURIComponent(path)}`),

  createSession: (body: {
    local_path?: string;
    repo_url?: string;
    base_branch?: string;
    task_id?: string;
    llm_profile?: string;
  }) =>
    request<IDESession>("/ide/sessions", {
      method: "POST",
      body: JSON.stringify(body),
    }),

  deleteSession: (sessionId: string) =>
    request<{ deleted: string }>(`/ide/sessions/${sessionId}`, {
      method: "DELETE",
    }),

  listSessions: () => request<{ sessions: IDESession[] }>("/ide/sessions"),

  getMessages: (sessionId: string) =>
    request<{ messages: ChatMessage[]; steps?: StepItem[]; budget: BudgetSummary | null; context: ContextInfo }>(
      `/ide/sessions/${sessionId}/messages`
    ),

  compactSession: (sessionId: string) =>
    request<{
      compacted: boolean;
      message?: string;
      old_count?: number;
      new_count?: number;
      context?: ContextInfo;
      budget?: BudgetSummary;
    }>(`/ide/sessions/${sessionId}/compact`, { method: "POST" }),

  listFiles: (sessionId: string, subPath = "", maxDepth = 4) =>
    request<{ entries: FileEntry[] }>(
      `/ide/sessions/${sessionId}/files?sub_path=${encodeURIComponent(subPath)}&max_depth=${maxDepth}`
    ),

  readFile: (sessionId: string, path: string) =>
    request<{ path: string; content: string }>(
      `/ide/sessions/${sessionId}/file?path=${encodeURIComponent(path)}`
    ),

  saveFile: (sessionId: string, path: string, content: string, validateSyntax = true) =>
    request<{ ok: boolean; path: string; bytes: number }>(
      `/ide/sessions/${sessionId}/file`,
      {
        method: "PUT",
        body: JSON.stringify({ path, content, validate_syntax: validateSyntax }),
      }
    ),

  createDir: (sessionId: string, path: string) =>
    request<{ ok: boolean; path: string }>(`/ide/sessions/${sessionId}/mkdir`, {
      method: "POST",
      body: JSON.stringify({ path }),
    }),

  renamePath: (sessionId: string, oldPath: string, newPath: string) =>
    request<{ ok: boolean; old_path: string; new_path: string }>(
      `/ide/sessions/${sessionId}/rename`,
      {
        method: "POST",
        body: JSON.stringify({ old_path: oldPath, new_path: newPath }),
      }
    ),

  deletePath: (sessionId: string, path: string) =>
    request<{ ok: boolean; path: string }>(
      `/ide/sessions/${sessionId}/file?path=${encodeURIComponent(path)}`,
      { method: "DELETE" }
    ),

  runTerminal: (sessionId: string, command: string) =>
    request<{ command: string; exit_code: number; stdout: string; stderr: string }>(
      `/ide/sessions/${sessionId}/terminal`,
      {
        method: "POST",
        body: JSON.stringify({ command }),
      }
    ),

  getDiff: (sessionId: string) =>
    request<{ diff: string; summary: string }>(`/ide/sessions/${sessionId}/diff`),

  chat: (
    sessionId: string,
    body: {
      prompt: string;
      mode: IDEMode;
      approval_policy: ApprovalPolicy;
      llm_profile?: string;
      mentions?: string[];
    }
  ) =>
    request<{
      status: string;
      reply: string;
      changed_files: string[];
      pending_approval?: { session_id?: string; tool_calls: PendingToolCall[] };
      budget?: BudgetSummary;
      error_message?: string;
    }>(`/ide/sessions/${sessionId}/chat`, {
      method: "POST",
      body: JSON.stringify(body),
    }),

  approve: (sessionId: string, decision: "approve" | "reject", feedback = "") =>
    request<{
      status: string;
      reply: string;
      changed_files: string[];
      pending_approval?: { session_id?: string; tool_calls: PendingToolCall[] };
      budget?: BudgetSummary;
      error_message?: string;
    }>(`/ide/sessions/${sessionId}/approve`, {
      method: "POST",
      body: JSON.stringify({ decision, feedback }),
    }),

  cancelTurn: (sessionId: string) =>
    request<{ ok: boolean; session_id: string; status: string }>(
      `/ide/sessions/${sessionId}/cancel`,
      { method: "POST" }
    ),

  rollback: (sessionId: string) =>
    request<{ ok: boolean; message: string }>(`/ide/sessions/${sessionId}/rollback`, {
      method: "POST",
    }),

  commit: (sessionId: string, message: string, push = false, branch?: string) =>
    request<{ ok: boolean; commit_sha: string; pushed: boolean }>(
      `/ide/sessions/${sessionId}/commit`,
      {
        method: "POST",
        body: JSON.stringify({ message, push, branch }),
      }
    ),

  connectWebSocket: (
    sessionId: string,
    onMessage: (event: Record<string, unknown>) => void,
    onClose?: () => void
  ): WebSocket => {
    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    const ws = new WebSocket(`${proto}//${window.location.host}/ide/sessions/${sessionId}/ws`);
    ws.onmessage = (ev) => {
      try {
        onMessage(JSON.parse(ev.data));
      } catch {
        // ignore malformed frames
      }
    };
    if (onClose) ws.onclose = onClose;
    return ws;
  },
};
