import { useEffect, useMemo, useRef, useState } from "react";
import { Check, CheckCircle2, ChevronDown, ChevronRight, Circle, Code2, Loader2, Minimize2, Paperclip, Plus, Send, ShieldAlert, Square, Trash2, X, XCircle } from "lucide-react";
import type { ApprovalPolicy, ChatMessage, ContextInfo, IDEMode, IDESession, StepItem } from "../types";

interface Props {
  messages: ChatMessage[];
  steps: StepItem[];
  sessions: IDESession[];
  currentSessionId: string | null;
  contextInfo: ContextInfo | null;
  mode: IDEMode;
  policy: ApprovalPolicy;
  activeFile: string | null;
  busy: boolean;
  statusLabel: string;
  onChangeMode: (mode: IDEMode) => void;
  onChangePolicy: (policy: ApprovalPolicy) => void;
  onSendPrompt: (prompt: string, mentions: string[]) => void;
  onApprove: (decision: "approve" | "reject", feedback?: string) => void;
  onSelectSession: (sessionId: string) => void;
  onNewSession: () => void;
  onDeleteSession: () => void;
  onCompact: () => void;
  onStop: () => void;
  onSlashCommand: (cmd: string) => void;
}

const SLASH_COMMANDS = [
  { cmd: "/compact", desc: "Summarize older turns and free context" },
  { cmd: "/new", desc: "Start a new session in this workspace" },
  { cmd: "/clear", desc: "Clear current session and start fresh" },
  { cmd: "/diff", desc: "Open Git Diff view" },
  { cmd: "/undo", desc: "Rollback uncommitted changes" },
  { cmd: "/cost", desc: "Show token, USD, and context usage" },
];

function formatTokens(n: number): string {
  if (n >= 1000) return `${(n / 1000).toFixed(1)}k`;
  return String(n);
}

function CollapsibleCodeBlock({ lang, code }: { lang: string; code: string }) {
  const [open, setOpen] = useState(false);
  const lineCount = code.split("\n").length;

  return (
    <div className="my-2 rounded-[8px] border border-[#ededed]/[0.08] bg-[#141415] overflow-hidden">
      <button
        type="button"
        onClick={() => setOpen(!open)}
        className="w-full flex h-8 items-center justify-between px-3 text-[12px] text-[#a1a1a6] hover:bg-[#19191b] hover:text-[#ededed] transition-colors"
      >
        <span className="flex items-center gap-2">
          {open ? <ChevronDown className="w-3.5 h-3.5" strokeWidth={1.5} /> : <ChevronRight className="w-3.5 h-3.5" strokeWidth={1.5} />}
          <Code2 className="w-3.5 h-3.5 text-[#85858b]" strokeWidth={1.5} />
          <span className="font-mono">{lang || "code"}</span>
        </span>
        <span className="font-mono text-[11px] text-[#85858b] tabular-nums">{lineCount} lines</span>
      </button>
      {open && (
        <pre className="max-h-64 overflow-auto border-t border-[#ededed]/[0.08] p-3 font-mono text-[12px] leading-[18px] text-[#ededed]">
          {code}
        </pre>
      )}
    </div>
  );
}

function ToolPreview({ name, args }: { name: string; args: Record<string, unknown> }) {
  const filePath = typeof args.file_path === "string" ? args.file_path : "";
  const content = typeof args.content === "string" ? args.content : "";
  const oldText = typeof args.old_text === "string" ? args.old_text : "";
  const newText = typeof args.new_text === "string" ? args.new_text : "";

  if (content) {
    const ext = filePath.split(".").pop() || "code";
    return (
      <div className="space-y-1.5">
        {filePath && <div className="font-mono text-[11px] text-[#a1a1a6]">{filePath}</div>}
        <CollapsibleCodeBlock lang={ext} code={content} />
      </div>
    );
  }

  if (oldText || newText) {
    const patch = [
      oldText ? oldText.split("\n").map((l) => `- ${l}`).join("\n") : "",
      newText ? newText.split("\n").map((l) => `+ ${l}`).join("\n") : "",
    ]
      .filter(Boolean)
      .join("\n");
    return (
      <div className="space-y-1.5">
        {filePath && <div className="font-mono text-[11px] text-[#a1a1a6]">{filePath}</div>}
        <CollapsibleCodeBlock lang="diff" code={patch} />
      </div>
    );
  }

  return (
    <pre className="mt-1.5 max-h-36 overflow-auto font-mono text-[11px] text-[#a1a1a6]">
      {JSON.stringify(args, null, 2)}
    </pre>
  );
}


function MessageBody({ content }: { content: string }) {
  const trimmed = content.trim();
  if (trimmed.startsWith("{") && trimmed.endsWith("}")) {
    try {
      const obj = JSON.parse(trimmed) as { name?: string; arguments?: Record<string, unknown> };
      if (obj && typeof obj.name === "string" && obj.arguments && typeof obj.arguments === "object") {
        return (
          <div className="space-y-1">
            <div className="font-mono text-[12px] text-[#a1a1a6]">{obj.name}</div>
            <ToolPreview name={obj.name} args={obj.arguments} />
          </div>
        );
      }
    } catch {
      // fall through to normal markdown rendering
    }
  }

  const parts = content.split(/(```[\s\S]*?```)/g);
  return (
    <div className="space-y-1.5">
      {parts.map((part, idx) => {
        if (part.startsWith("```") && part.endsWith("```")) {
          const inner = part.slice(3, -3);
          const nl = inner.indexOf("\n");
          const lang = nl >= 0 ? inner.slice(0, nl).trim() : "";
          const code = nl >= 0 ? inner.slice(nl + 1).trimEnd() : inner;
          return <CollapsibleCodeBlock key={idx} lang={lang} code={code} />;
        }
        if (!part.trim()) return null;
        return (
          <div key={idx} className="whitespace-pre-wrap">
            {part}
          </div>
        );
      })}
    </div>
  );
}

export function AgentChat({
  messages,
  steps,
  sessions,
  currentSessionId,
  contextInfo,
  mode,
  policy,
  activeFile,
  busy,
  statusLabel,
  onChangeMode,
  onChangePolicy,
  onSendPrompt,
  onApprove,
  onSelectSession,
  onNewSession,
  onDeleteSession,
  onCompact,
  onStop,
  onSlashCommand,
}: Props) {
  const [prompt, setPrompt] = useState("");
  const [mentions, setMentions] = useState<string[]>([]);
  const [rejectFeedback, setRejectFeedback] = useState("");
  const endRef = useRef<HTMLDivElement | null>(null);

  const matchingCommands = useMemo(() => {
    const t = prompt.trim();
    if (!t.startsWith("/")) return [];
    return SLASH_COMMANDS.filter((c) => c.cmd.startsWith(t.toLowerCase()));
  }, [prompt]);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, busy]);

  function addActiveFileMention() {
    if (activeFile && !mentions.includes(activeFile)) {
      setMentions([...mentions, activeFile]);
    }
  }

  function runCommandOrPrompt(text: string) {
    const trimmed = text.trim();
    if (!trimmed || busy) return;
    if (trimmed.startsWith("/")) {
      onSlashCommand(trimmed.split(/\s+/)[0].toLowerCase());
      setPrompt("");
      return;
    }
    onSendPrompt(trimmed, mentions);
    setPrompt("");
  }

  function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    runCommandOrPrompt(prompt);
  }

  const ctxPct = contextInfo?.context_pct ?? 0;
  const ctxWarn = ctxPct >= 75;
  const ctxCritical = ctxPct >= 90;

  return (
    <aside className="flex h-full min-h-0 flex-col overflow-hidden border-l border-[#ededed]/[0.08] bg-[#0f0f10]">
      {/* Single-row 40px Header + Session Switcher */}
      <div className="flex h-10 shrink-0 items-center justify-between gap-2 border-b border-[#ededed]/[0.08] px-3">
        <div className="flex items-center gap-1 min-w-0 flex-1">
          <select
            value={currentSessionId || ""}
            onChange={(e) => e.target.value && onSelectSession(e.target.value)}
            disabled={busy || sessions.length === 0}
            title="Switch session"
            className="min-w-0 max-w-[180px] h-7 rounded-[6px] border border-transparent hover:border-[#ededed]/[0.08] bg-transparent hover:bg-[#19191b] px-1.5 text-[12px] font-medium text-[#ededed] focus:border-[#ededed]/20 focus:bg-[#19191b] focus:outline-none truncate transition-colors"
          >
            {sessions.length === 0 && <option value="">No sessions</option>}
            {sessions.length > 0 && !currentSessionId && <option value="">New chat</option>}
            {sessions.map((s) => (
              <option key={s.session_id} value={s.session_id} className="bg-[#19191b] text-[#ededed]">
                {s.title || s.session_id}
              </option>
            ))}
          </select>
          <button
            type="button"
            onClick={onNewSession}
            disabled={busy}
            title="New session"
            className="flex h-7 w-7 shrink-0 items-center justify-center rounded-[6px] text-[#85858b] hover:bg-[#232325] hover:text-[#ededed] disabled:opacity-40 transition-colors"
          >
            <Plus className="w-3.5 h-3.5" strokeWidth={1.5} />
          </button>
          <button
            type="button"
            onClick={onDeleteSession}
            disabled={busy || !currentSessionId}
            title="Delete current session"
            className="flex h-7 w-7 shrink-0 items-center justify-center rounded-[6px] text-[#85858b] hover:bg-[#e5484d]/15 hover:text-[#e5484d] disabled:opacity-35 transition-colors"
          >
            <Trash2 className="w-3.5 h-3.5" strokeWidth={1.5} />
          </button>
        </div>

        {busy ? (
          <span className="flex items-center gap-1.5 shrink-0 text-[11px] text-[#a1a1a6]">
            <Loader2 className="w-3 h-3 animate-spin text-[#4cc38a]" strokeWidth={1.5} />
            <span>{statusLabel || "Running"}</span>
          </span>
        ) : (
          <span className="shrink-0 text-[11px] text-[#85858b]">Ready</span>
        )}
      </div>

      {/* Slim Context Window Strip */}
      {contextInfo && (
        <div className="shrink-0 flex items-center justify-between gap-2 border-b border-[#ededed]/[0.06] bg-[#141415]/60 px-3 py-1.5">
          <div className="flex items-center gap-2 min-w-0 flex-1">
            <div className="h-1 w-12 shrink-0 overflow-hidden rounded-full bg-[#232325]">
              <div
                className={`h-full transition-[width] ${
                  ctxCritical ? "bg-[#e5484d]" : ctxWarn ? "bg-amber-400" : "bg-[#4cc38a]"
                }`}
                style={{ width: `${Math.max(2, ctxPct)}%` }}
              />
            </div>
            <span className="font-mono text-[11px] tabular-nums text-[#85858b] truncate">
              {formatTokens(contextInfo.context_tokens)} / {formatTokens(contextInfo.context_limit)} ({ctxPct}%)
            </span>
          </div>
          <button
            type="button"
            onClick={onCompact}
            disabled={busy || contextInfo.message_count < 4}
            title="Compact conversation history (/compact)"
            className={`flex h-5 shrink-0 items-center gap-1 rounded-[4px] px-1.5 text-[10px] font-medium transition-colors disabled:opacity-35 ${
              ctxWarn
                ? "bg-[#ededed] text-[#141415] hover:bg-[#ffffff]"
                : "text-[#85858b] hover:bg-[#232325] hover:text-[#ededed]"
            }`}
          >
            <Minimize2 className="w-2.5 h-2.5" strokeWidth={1.5} />
            <span>Compact</span>
          </button>
        </div>
      )}

      {/* Scrollable Messages */}
      <div className="flex-1 min-h-0 overflow-y-auto p-4 space-y-3">
        {messages.length === 0 && (
          <div className="rounded-[12px] border border-[#ededed]/[0.08] bg-[#19191b] p-4 space-y-1">
            <p className="text-[13px] font-medium text-[#ededed]">Session ready</p>
            <p className="text-[13px] text-[#a1a1a6]">
              Ask the agent to inspect files, modify code, or run verification commands
            </p>
          </div>
        )}

        {messages.map((m) => (
          <div
            key={m.id}
            className={`rounded-[12px] px-3.5 py-2.5 text-[13px] leading-[20px] ${
              m.role === "user"
                ? "bg-[#232325] border border-[#ededed]/[0.08] text-[#ededed] ml-4"
                : m.role === "system"
                ? "bg-[#e5484d]/10 border border-[#e5484d]/25 text-[#e5484d]"
                : m.role === "tool"
                ? "bg-[#141415] border border-[#ededed]/[0.06] font-mono text-[12px] text-[#85858b] py-1.5"
                : "bg-[#19191b] border border-[#ededed]/[0.08] text-[#ededed] mr-2"
            }`}
          >
            <MessageBody content={m.content} />

            {m.changedFiles && m.changedFiles.length > 0 && (
              <div className="mt-2 flex flex-wrap gap-1.5">
                {m.changedFiles.map((f) => (
                  <span
                    key={f}
                    className="rounded-[6px] border border-[#ededed]/[0.08] bg-[#232325] px-2 py-0.5 font-mono text-[11px] text-[#4cc38a]"
                  >
                    {f}
                  </span>
                ))}
              </div>
            )}

            {m.pendingApproval && (
              <div className="mt-3 rounded-[10px] border border-[#ededed]/[0.12] bg-[#141415] p-3 space-y-2.5">
                <div className="flex items-center gap-2 text-[13px] font-medium text-[#ededed]">
                  <ShieldAlert className="w-4 h-4 text-[#a1a1a6]" strokeWidth={1.5} />
                  <span>Approval required</span>
                </div>
                {m.pendingApproval.tool_calls.map((tc) => (
                  <div
                    key={tc.id}
                    className="rounded-[8px] border border-[#ededed]/[0.08] bg-[#19191b] p-2.5 text-[12px]"
                  >
                    {tc.outside_workspace && (
                      <div className="mb-1.5 font-mono text-[11px] text-[#e5484d]">
                        Outside workspace: {tc.outside_workspace}
                      </div>
                    )}
                    <div className="font-mono text-[#ededed] mb-1">{tc.name}</div>
                    <ToolPreview name={tc.name} args={tc.arguments} />
                  </div>
                ))}

                <input
                  value={rejectFeedback}
                  onChange={(e) => setRejectFeedback(e.target.value)}
                  placeholder="Optional rejection note"
                  className="w-full h-8 rounded-[8px] border border-[#ededed]/[0.08] bg-[#19191b] px-2.5 text-[12px] text-[#ededed] placeholder:text-[#85858b] focus:border-[#ededed]/30 focus:outline-none"
                />
                <div className="flex items-center justify-end gap-2">
                  <button
                    onClick={() => {
                      onApprove("reject", rejectFeedback.trim());
                      setRejectFeedback("");
                    }}
                    disabled={busy}
                    className="flex h-7 items-center justify-center gap-1 rounded-[6px] border border-[#ededed]/[0.08] bg-[#232325] hover:bg-[#2b2b2e] disabled:opacity-40 px-2.5 text-[12px] font-medium text-[#ededed] transition-colors"
                  >
                    <X className="w-3 h-3" strokeWidth={1.5} />
                    <span>Reject</span>
                  </button>
                  <button
                    onClick={() => onApprove("approve")}
                    disabled={busy}
                    className="flex h-7 items-center justify-center gap-1 rounded-[6px] bg-[#ededed] hover:bg-[#ffffff] disabled:opacity-40 px-3 text-[12px] font-medium text-[#141415] transition-colors"
                  >
                    <Check className="w-3 h-3" strokeWidth={1.5} />
                    <span>Approve</span>
                  </button>
                </div>
              </div>
            )}
          </div>
        ))}
        <div ref={endRef} />
      </div>

      {/* Live Plan / Execute / Test Checklist Card */}
      {steps.length > 0 && (
        <div className="shrink-0 mx-4 mb-2 rounded-[10px] border border-[#ededed]/[0.08] bg-[#141415] px-3 py-2.5 space-y-1.5">
          {steps.map((s, idx) => (
            <div key={idx} className="flex items-center gap-2 text-[12px]">
              {s.status === "done" ? (
                <CheckCircle2 className="w-3.5 h-3.5 shrink-0 text-[#4cc38a]" strokeWidth={1.5} />
              ) : s.status === "in_progress" ? (
                <Loader2 className="w-3.5 h-3.5 shrink-0 animate-spin text-[#ededed]" strokeWidth={1.5} />
              ) : s.status === "failed" ? (
                <XCircle className="w-3.5 h-3.5 shrink-0 text-[#e5484d]" strokeWidth={1.5} />
              ) : (
                <Circle className="w-3.5 h-3.5 shrink-0 text-[#85858b]" strokeWidth={1.5} />
              )}
              <span
                className={
                  s.status === "done"
                    ? "text-[#85858b]"
                    : s.status === "in_progress"
                    ? "text-[#ededed] font-medium"
                    : s.status === "failed"
                    ? "text-[#e5484d]"
                    : "text-[#a1a1a6]"
                }
              >
                {s.title}
              </span>
            </div>
          ))}
          {busy && statusLabel && (
            <div className="pt-1 text-[11px] text-[#85858b]">{statusLabel}</div>
          )}
        </div>
      )}

      {/* Compact Pinned Prompt Input + Slash Command Palette */}
      <form onSubmit={handleSubmit} className="relative shrink-0 border-t border-[#ededed]/[0.08] px-3 py-2.5 bg-[#0f0f10]">
        {matchingCommands.length > 0 && (
          <div className="absolute bottom-full left-3 right-3 mb-1 rounded-[10px] border border-[#ededed]/[0.12] bg-[#19191b] overflow-hidden shadow-xl">
            {matchingCommands.map((item) => (
              <button
                key={item.cmd}
                type="button"
                onClick={() => runCommandOrPrompt(item.cmd)}
                className="w-full flex items-center justify-between px-3 py-2 text-left text-[12px] hover:bg-[#232325] transition-colors"
              >
                <span className="font-mono text-[#ededed]">{item.cmd}</span>
                <span className="text-[#85858b] truncate ml-3">{item.desc}</span>
              </button>
            ))}
          </div>
        )}

        <div className="rounded-[10px] border border-[#ededed]/[0.08] bg-[#19191b] focus-within:border-[#ededed]/25 transition-colors">
          {mentions.length > 0 && (
            <div className="flex flex-wrap gap-1 px-2.5 pt-2">
              {mentions.map((file) => (
                <span
                  key={file}
                  className="flex items-center gap-1 rounded-[5px] border border-[#ededed]/[0.08] bg-[#232325] px-1.5 py-0.5 font-mono text-[11px] text-[#a1a1a6]"
                >
                  {file.split("/").pop()}
                  <button
                    type="button"
                    onClick={() => setMentions(mentions.filter((x) => x !== file))}
                    className="text-[#85858b] hover:text-[#ededed]"
                  >
                    ×
                  </button>
                </span>
              ))}
            </div>
          )}

          <textarea
            value={prompt}
            onChange={(e) => setPrompt(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                handleSubmit(e);
              }
            }}
            rows={2}
            placeholder="Ask, instruct, or / for commands"
            className="w-full resize-none bg-transparent px-3 pt-2.5 pb-1 text-[13px] leading-[18px] text-[#ededed] placeholder:text-[#85858b] focus:outline-none"
          />

          <div className="flex items-center justify-between gap-1.5 px-2 pb-2 pt-0.5">
            <div className="flex items-center gap-1 min-w-0">
              <select
                value={mode}
                onChange={(e) => onChangeMode(e.target.value as IDEMode)}
                title="Agent mode"
                className="h-6 rounded-[6px] border border-[#ededed]/[0.08] bg-[#232325] px-1.5 text-[11px] text-[#ededed] focus:border-[#ededed]/30 focus:outline-none"
              >
                <option value="agent">Agent</option>
                <option value="edit">Edit</option>
                <option value="ask">Ask</option>
              </select>

              <select
                value={policy}
                onChange={(e) => onChangePolicy(e.target.value as ApprovalPolicy)}
                title="Approval policy"
                className="h-6 rounded-[6px] border border-[#ededed]/[0.08] bg-[#232325] px-1.5 text-[11px] text-[#a1a1a6] focus:border-[#ededed]/30 focus:outline-none"
              >
                <option value="safe">Confirm</option>
                <option value="auto_edit">Auto-edit</option>
                <option value="full_auto">Auto-run</option>
              </select>

              <button
                type="button"
                onClick={addActiveFileMention}
                disabled={!activeFile}
                title="Attach active file"
                className="flex h-6 items-center gap-1 rounded-[6px] px-1.5 text-[11px] text-[#85858b] hover:bg-[#232325] hover:text-[#ededed] disabled:opacity-35 transition-colors"
              >
                <Paperclip className="w-3.5 h-3.5" strokeWidth={1.5} />
              </button>
            </div>

            {busy ? (
              <button
                type="button"
                onClick={onStop}
                className="flex h-7 items-center gap-1.5 rounded-[6px] border border-[#e5484d]/40 bg-[#e5484d]/15 hover:bg-[#e5484d]/25 px-2.5 text-[12px] font-medium text-[#e5484d] transition-colors"
              >
                <Square className="w-3 h-3 fill-current" strokeWidth={1.5} />
                <span>Stop</span>
              </button>
            ) : (
              <button
                type="submit"
                disabled={!prompt.trim()}
                className="flex h-7 items-center gap-1.5 rounded-[6px] bg-[#ededed] hover:bg-[#ffffff] disabled:opacity-35 px-2.5 text-[12px] font-medium text-[#141415] transition-colors"
              >
                <Send className="w-3 h-3" strokeWidth={1.5} />
                <span>Send</span>
              </button>
            )}
          </div>
        </div>
      </form>
    </aside>
  );
}
