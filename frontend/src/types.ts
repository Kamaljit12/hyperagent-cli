export type IDEMode = "ask" | "edit" | "agent";
export type ApprovalPolicy = "safe" | "auto_edit" | "full_auto";

export interface IDESession {
  session_id: string;
  title?: string;
  workspace_path: string;
  repo_url: string;
  base_branch: string;
  task_id: string | null;
  llm_profile: string;
  managed_workspace: boolean;
  created_at?: string;
  updated_at?: string;
}

export interface ContextInfo {
  context_tokens: number;
  context_limit: number;
  context_pct: number;
  needs_compact: boolean;
  message_count: number;
}

export interface StepItem {
  title: string;
  status: "pending" | "in_progress" | "done" | "failed";
}

export interface FileEntry {
  path: string;
  type: "file" | "dir";
  size: number;
}

export interface BudgetSummary {
  tokens_used: number;
  usd_spent: number;
  elapsed_seconds: number;
  retries_used: number;
}

export interface PendingToolCall {
  id: string;
  name: string;
  arguments: Record<string, unknown>;
  outside_workspace?: string;
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant" | "system" | "tool";
  content: string;
  changedFiles?: string[];
  pendingApproval?: {
    session_id?: string;
    tool_calls: PendingToolCall[];
  };
}
