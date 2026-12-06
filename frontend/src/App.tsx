import { useCallback, useEffect, useRef, useState } from "react";
import { Bug, Folder, FolderGit2, FolderOpen, GitBranch, GitCommit, PanelLeft, PanelRight, RotateCcw, Terminal } from "lucide-react";
import { ideApi } from "./api/ideClient";
import { AgentChat } from "./components/AgentChat";
import { CodeWorkspace } from "./components/CodeWorkspace";
import { FileTree } from "./components/FileTree";
import { SessionModal } from "./components/SessionModal";
import { TerminalPanel } from "./components/TerminalPanel";
import type { ApprovalPolicy, BudgetSummary, ChatMessage, ContextInfo, FileEntry, IDEMode, IDESession, StepItem } from "./types";

export function App() {
  const [session, setSession] = useState<IDESession | null>(null);
  const [sessions, setSessions] = useState<IDESession[]>([]);
  const [contextInfo, setContextInfo] = useState<ContextInfo | null>(null);
  const [steps, setSteps] = useState<StepItem[]>([]);
  const [showModal, setShowModal] = useState(false);
  const [modalTab, setModalTab] = useState<"local" | "repo" | "task">("local");
  const [entries, setEntries] = useState<FileEntry[]>([]);
  const [openTabs, setOpenTabs] = useState<string[]>([]);
  const [activeTab, setActiveTab] = useState<string | null>(null);
  const [fileContents, setFileContents] = useState<Record<string, string>>({});
  const [dirtyFiles, setDirtyFiles] = useState<Set<string>>(new Set());
  const [changedFiles, setChangedFiles] = useState<Set<string>>(new Set());
  const [diffText, setDiffText] = useState("");
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [pendingNewChat, setPendingNewChat] = useState(false);
  const [mode, setMode] = useState<IDEMode>("agent");
  const [policy, setPolicy] = useState<ApprovalPolicy>("safe");
  const [busy, setBusy] = useState(false);
  const [statusLabel, setStatusLabel] = useState("");
  const [budget, setBudget] = useState<BudgetSummary | null>(null);
  const [showFiles, setShowFiles] = useState(true);
  const [showChat, setShowChat] = useState(true);
  const [showTerminal, setShowTerminal] = useState(false);
  const [terminalHeight, setTerminalHeight] = useState(240);
  const [terminalExpanded, setTerminalExpanded] = useState(false);
  const [filesWidth, setFilesWidth] = useState(250);
  const [chatWidth, setChatWidth] = useState(380);
  const wsRef = useRef<WebSocket | null>(null);
  const openTabsRef = useRef<string[]>(openTabs);
  openTabsRef.current = openTabs;
  const streamMsgIdRef = useRef<string | null>(null);

  function startResize(side: "files" | "chat", startX: number) {
    const initWidth = side === "files" ? filesWidth : chatWidth;
    function onMove(ev: MouseEvent) {
      const delta = ev.clientX - startX;
      if (side === "files") {
        setFilesWidth(Math.max(180, Math.min(480, initWidth + delta)));
      } else {
        setChatWidth(Math.max(280, Math.min(720, initWidth - delta)));
      }
    }
    function onUp() {
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseup", onUp);
    }
    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", onUp);
  }

  function startTerminalResize(startY: number) {
    const initHeight = terminalHeight;
    setTerminalExpanded(false);
    function onMove(ev: MouseEvent) {
      const delta = startY - ev.clientY;
      setTerminalHeight(Math.max(140, Math.min(620, initHeight + delta)));
    }
    function onUp() {
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseup", onUp);
    }
    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", onUp);
  }

  const refreshFiles = useCallback(async (sid: string) => {
    const res = await ideApi.listFiles(sid);
    setEntries(res.entries);
  }, []);

  const refreshDiff = useCallback(async (sid: string) => {
    try {
      const res = await ideApi.getDiff(sid);
      setDiffText(res.diff);
    } catch {
      setDiffText("");
    }
  }, []);

  const refreshSessions = useCallback(async () => {
    try {
      const res = await ideApi.listSessions();
      setSessions(res.sessions);
    } catch {
      // ignore if backend not ready
    }
  }, []);

  useEffect(() => {
    refreshSessions();
  }, [refreshSessions]);

  async function handleOpenSession(payload: Parameters<typeof ideApi.createSession>[0]) {
    wsRef.current?.close();
    setPendingNewChat(false);
    const created = await ideApi.createSession(payload);
    setSession(created);
    setShowModal(false);
    setOpenTabs([]);
    setActiveTab(null);
    setFileContents({});
    setDirtyFiles(new Set());
    setChangedFiles(new Set());
    setMessages([]);
    setSteps([]);
    setBudget(null);
    setContextInfo(null);
    await refreshSessions();
    await refreshFiles(created.session_id);
    await refreshDiff(created.session_id);
  }

  async function handleSwitchSession(sessionId: string) {
    wsRef.current?.close();
    setPendingNewChat(false);
    const listRes = await ideApi.listSessions();
    setSessions(listRes.sessions);
    const target = listRes.sessions.find((s) => s.session_id === sessionId);
    if (!target) return;
    setSession(target);
    setOpenTabs([]);
    setActiveTab(null);
    setFileContents({});
    setDirtyFiles(new Set());
    setChangedFiles(new Set());
    const info = await ideApi.getMessages(sessionId);
    setMessages(info.messages);
    setSteps(info.steps || []);
    setBudget(info.budget);
    setContextInfo(info.context);
    await refreshFiles(sessionId);
    await refreshDiff(sessionId);
  }

  async function handleNewSession() {
    if (!session) {
      setShowModal(true);
      return;
    }
    // Don't create a new session if the current chat has no messages yet
    if (messages.length === 0) {
      return;
    }
    // Enter a draft chat state; only create the backend session when the user sends a query
    setPendingNewChat(true);
    setMessages([]);
    setSteps([]);
    setBudget(null);
    setContextInfo(null);
  }

  async function handleCompact() {
    if (!session || busy) return;
    setBusy(true);
    setStatusLabel("Compacting");
    try {
      const res = await ideApi.compactSession(session.session_id);
      if (res.context) setContextInfo(res.context);
      if (res.budget) setBudget(res.budget);
      setMessages((prev) => [
        ...prev,
        {
          id: crypto.randomUUID(),
          role: "assistant",
          content: res.compacted
            ? `Compacted conversation (${res.old_count} → ${res.new_count} messages).`
            : res.message || "Conversation is already compact.",
        },
      ]);
    } catch (err) {
      setMessages((prev) => [
        ...prev,
        { id: crypto.randomUUID(), role: "system", content: err instanceof Error ? err.message : "Compact failed" },
      ]);
    } finally {
      setBusy(false);
      setStatusLabel("");
    }
  }

  async function handleSlashCommand(cmd: string) {
    if (cmd === "/compact") {
      await handleCompact();
    } else if (cmd === "/new" || cmd === "/clear") {
      await handleNewSession();
    } else if (cmd === "/diff") {
      if (session) await refreshDiff(session.session_id);
      setActiveTab("__diff__");
    } else if (cmd === "/undo") {
      await handleRollback();
      setMessages((prev) => [
        ...prev,
        { id: crypto.randomUUID(), role: "assistant", content: "Rolled back uncommitted workspace changes." },
      ]);
    } else if (cmd === "/cost") {
      const tok = budget?.tokens_used ?? 0;
      const usd = budget?.usd_spent ?? 0;
      const pct = contextInfo?.context_pct ?? 0;
      setMessages((prev) => [
        ...prev,
        {
          id: crypto.randomUUID(),
          role: "assistant",
          content: `Session usage: ${tok.toLocaleString()} tokens · $${usd.toFixed(4)} · Context ${pct}%`,
        },
      ]);
    }
  }

  useEffect(() => {
    if (!session) return;
    const ws = ideApi.connectWebSocket(session.session_id, async (ev) => {
      const type = ev.type as string;
      if (type === "status") {
        setStatusLabel(String(ev.status || "Running"));
      } else if (type === "llm_start") {
        setStatusLabel("Thinking");
        streamMsgIdRef.current = null;
      } else if (type === "llm_end") {
        streamMsgIdRef.current = null;
      } else if (type === "steps_update") {
        setSteps((ev.steps as StepItem[]) || []);
      } else if (type === "tool_start") {
        streamMsgIdRef.current = null;
        const name = String(ev.name || "tool");
        const args = (ev.args as Record<string, unknown>) || {};
        const argHint = String(args.query || args.url || args.file_path || args.sub_path || args.pattern || args.command || "");
        setStatusLabel(`Running ${name}`);
        if (name !== "update_steps") {
          setMessages((prev) => [
            ...prev,
            { id: crypto.randomUUID(), role: "tool", content: `${name}(${argHint})` },
          ]);
        }
      } else if (type === "tool_end") {
        const modified = (ev.modified as string[]) || [];
        if (modified.length > 0) {
          setChangedFiles((prev) => new Set([...prev, ...modified]));
          await refreshFiles(session.session_id);
          await refreshDiff(session.session_id);
        }
      } else if (type === "workspace_updated") {
        const files = (ev.changed_files as string[]) || [];
        setChangedFiles((prev) => new Set([...prev, ...files]));
        await refreshFiles(session.session_id);
        await refreshDiff(session.session_id);
        for (const f of files) {
          if (openTabsRef.current.includes(f)) {
            ideApi
              .readFile(session.session_id, f)
              .then((r) => {
                setFileContents((prev) => ({ ...prev, [f]: r.content }));
              })
              .catch(() => {});
          }
        }
      } else if (type === "budget_update") {
        setBudget({
          tokens_used: Number(ev.tokens_used || 0),
          usd_spent: Number(ev.usd_spent || 0),
          elapsed_seconds: Number(ev.elapsed_seconds || 0),
          retries_used: Number(ev.retries_used || 0),
        });
      } else if (type === "context_update") {
        setContextInfo({
          context_tokens: Number(ev.context_tokens || 0),
          context_limit: Number(ev.context_limit || 32768),
          context_pct: Number(ev.context_pct || 0),
          needs_compact: Boolean(ev.needs_compact),
          message_count: Number(ev.message_count || 0),
        });
      } else if (type === "approval_required") {
        streamMsgIdRef.current = null;
        setBusy(false);
        setStatusLabel("");
        setMessages((prev) => [
          ...prev,
          {
            id: crypto.randomUUID(),
            role: "assistant",
            content: "Review and confirm the proposed action",
            pendingApproval: {
              session_id: ev.session_id as string,
              tool_calls: (ev.tool_calls as NonNullable<ChatMessage["pendingApproval"]>["tool_calls"]) || [],
            },
          },
        ]);
      } else if (type === "token") {
        const delta = String(ev.content || "");
        if (!delta) return;
        const currentId = streamMsgIdRef.current;
        if (!currentId) {
          const newId = crypto.randomUUID();
          streamMsgIdRef.current = newId;
          setMessages((prev) => [...prev, { id: newId, role: "assistant", content: delta }]);
        } else {
          setMessages((prev) =>
            prev.map((m) => (m.id === currentId ? { ...m, content: m.content + delta } : m))
          );
        }
      } else if (type === "error") {
        streamMsgIdRef.current = null;
        setBusy(false);
        setStatusLabel("");
        setMessages((prev) => [
          ...prev,
          { id: crypto.randomUUID(), role: "system", content: String(ev.message || "Error") },
        ]);
      } else if (type === "done") {
        streamMsgIdRef.current = null;
        setBusy(false);
        setStatusLabel("");
      }
    });
    wsRef.current = ws;
    return () => ws.close();
  }, [session, refreshFiles, refreshDiff]);

  async function handleSelectFile(path: string) {
    if (!session) return;
    if (!openTabs.includes(path)) {
      setOpenTabs((prev) => [...prev, path]);
    }
    setActiveTab(path);
    if (!(path in fileContents)) {
      const res = await ideApi.readFile(session.session_id, path);
      setFileContents((prev) => ({ ...prev, [path]: res.content }));
    }
  }

  function handleCloseTab(tab: string) {
    setOpenTabs((prev) => prev.filter((t) => t !== tab));
    if (activeTab === tab) {
      setActiveTab(openTabs.find((t) => t !== tab) || null);
    }
  }

  function handleChangeContent(path: string, value: string) {
    setFileContents((prev) => ({ ...prev, [path]: value }));
    setDirtyFiles((prev) => new Set([...prev, path]));
  }

  async function handleSaveFile(path: string) {
    if (!session) return;
    await ideApi.saveFile(session.session_id, path, fileContents[path] ?? "", true);
    setDirtyFiles((prev) => {
      const next = new Set(prev);
      next.delete(path);
      return next;
    });
    setChangedFiles((prev) => new Set([...prev, path]));
    await refreshDiff(session.session_id);
  }

  async function handleSendPrompt(prompt: string, mentions: string[]) {
    if (!session) return;
    setMessages((prev) => [...prev, { id: crypto.randomUUID(), role: "user", content: prompt }]);
    setBusy(true);
    setStatusLabel("Thinking");

    let activeSession = session;
    let useExistingWs = wsRef.current && wsRef.current.readyState === WebSocket.OPEN;

    if (pendingNewChat) {
      try {
        wsRef.current?.close();
        useExistingWs = false;
        const created = await ideApi.createSession({
          local_path: session.managed_workspace ? undefined : session.workspace_path,
          repo_url: session.repo_url || undefined,
          base_branch: session.base_branch,
          task_id: session.task_id || undefined,
          llm_profile: session.llm_profile,
        });
        activeSession = created;
        setSession(created);
        setPendingNewChat(false);
        await refreshSessions();
      } catch (err) {
        setMessages((prev) => [...prev, { id: crypto.randomUUID(), role: "system", content: String(err) }]);
        setBusy(false);
        setStatusLabel("");
        return;
      }
    }

    if (useExistingWs && wsRef.current) {
      wsRef.current.send(
        JSON.stringify({
          type: "prompt",
          content: prompt,
          mode,
          approval_policy: policy,
          llm_profile: activeSession.llm_profile,
          mentions,
        })
      );
    } else {
      ideApi
        .chat(activeSession.session_id, {
          prompt,
          mode,
          approval_policy: policy,
          llm_profile: activeSession.llm_profile,
          mentions,
        })
        .then(async (res) => {
          if (res.budget) setBudget(res.budget);
          if (res.changed_files?.length) {
            setChangedFiles((prev) => new Set([...prev, ...res.changed_files]));
            await refreshFiles(activeSession.session_id);
            await refreshDiff(activeSession.session_id);
          }
          if (res.status === "approval_required" && res.pending_approval) {
            setMessages((prev) => [
              ...prev,
              {
                id: crypto.randomUUID(),
                role: "assistant",
                content: "Review and confirm the proposed action",
                pendingApproval: res.pending_approval,
              },
            ]);
          } else {
            setMessages((prev) => [
              ...prev,
              {
                id: crypto.randomUUID(),
                role: res.error_message ? "system" : "assistant",
                content: res.error_message || res.reply,
                changedFiles: res.changed_files,
              },
            ]);
          }
        })
        .catch((err) => {
          setMessages((prev) => [...prev, { id: crypto.randomUUID(), role: "system", content: String(err) }]);
        })
        .finally(() => {
          setBusy(false);
          setStatusLabel("");
        });
    }
  }

  function handleApprove(decision: "approve" | "reject", feedback = "") {
    if (!session) return;
    // Immediately clear the approval card from chat so it disappears once acted on
    setMessages((prev) =>
      prev.map((m) =>
        m.pendingApproval
          ? {
              ...m,
              content:
                decision === "approve"
                  ? `Approved: ${m.pendingApproval.tool_calls.map((t) => t.name).join(", ")}`
                  : `Rejected: ${m.pendingApproval.tool_calls.map((t) => t.name).join(", ")}`,
              pendingApproval: undefined,
            }
          : m
      )
    );
    setBusy(true);
    setStatusLabel(decision === "approve" ? "Executing" : "Rejecting");
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ type: "approve", decision, feedback }));
    } else {
      ideApi.approve(session.session_id, decision, feedback).finally(() => {
        setBusy(false);
        setStatusLabel("");
      });
    }
  }

  async function handleRollback() {
    if (!session) return;
    await ideApi.rollback(session.session_id);
    setChangedFiles(new Set());
    await refreshFiles(session.session_id);
    await refreshDiff(session.session_id);
  }

  async function handleCommit() {
    if (!session) return;
    const msg = window.prompt("Commit message", "fix: update via Hyper Agent");
    if (!msg) return;
    const res = await ideApi.commit(session.session_id, msg, false);
    setMessages((prev) => [
      ...prev,
      { id: crypto.randomUUID(), role: "assistant", content: `Committed ${res.commit_sha.slice(0, 8)}` },
    ]);
    setChangedFiles(new Set());
    await refreshDiff(session.session_id);
  }

  async function handleDeleteCurrentSession() {
    if (!session || busy) return;
    const deletedId = session.session_id;
    wsRef.current?.close();
    await ideApi.deleteSession(deletedId).catch(() => {});
    const listRes = await ideApi.listSessions().catch(() => ({ sessions: [] }));
    const remaining = listRes.sessions.filter((s) => s.session_id !== deletedId);
    setSessions(remaining);
    if (remaining.length > 0) {
      await handleSwitchSession(remaining[0].session_id);
    } else {
      setSession(null);
      setEntries([]);
      setOpenTabs([]);
      setActiveTab(null);
      setFileContents({});
      setMessages([]);
      setSteps([]);
      setBudget(null);
      setContextInfo(null);
      setShowModal(true);
    }
  }

  async function handleStopAgent() {
    if (!session || !busy) return;
    setStatusLabel("Stopping");
    await ideApi.cancelTurn(session.session_id).catch(() => {});
  }

  async function handleCreateFile(path: string) {
    if (!session) return;
    await ideApi.saveFile(session.session_id, path, "", false);
    await refreshFiles(session.session_id);
    setFileContents((prev) => ({ ...prev, [path]: "" }));
    if (!openTabs.includes(path)) setOpenTabs((prev) => [...prev, path]);
    setActiveTab(path);
  }

  async function handleCreateDir(path: string) {
    if (!session) return;
    await ideApi.createDir(session.session_id, path);
    await refreshFiles(session.session_id);
  }

  async function handleRenamePath(oldPath: string, newPath: string) {
    if (!session) return;
    await ideApi.renamePath(session.session_id, oldPath, newPath);
    await refreshFiles(session.session_id);
    setOpenTabs((prev) =>
      prev.map((tab) => {
        if (tab === oldPath) return newPath;
        if (tab.startsWith(`${oldPath}/`)) return `${newPath}${tab.slice(oldPath.length)}`;
        return tab;
      })
    );
    setActiveTab((prev) => {
      if (!prev) return prev;
      if (prev === oldPath) return newPath;
      if (prev.startsWith(`${oldPath}/`)) return `${newPath}${prev.slice(oldPath.length)}`;
      return prev;
    });
    setFileContents((prev) => {
      const next: Record<string, string> = {};
      for (const [k, v] of Object.entries(prev)) {
        if (k === oldPath) next[newPath] = v;
        else if (k.startsWith(`${oldPath}/`)) next[`${newPath}${k.slice(oldPath.length)}`] = v;
        else next[k] = v;
      }
      return next;
    });
  }

  async function handleDeletePath(path: string) {
    if (!session) return;
    await ideApi.deletePath(session.session_id, path);
    await refreshFiles(session.session_id);
    const isMatch = (t: string) => t === path || t.startsWith(`${path}/`);
    setOpenTabs((prev) => {
      const next = prev.filter((t) => !isMatch(t));
      setActiveTab((curr) => (curr && isMatch(curr) ? (next[0] ?? null) : curr));
      return next;
    });
    setFileContents((prev) => {
      const next = { ...prev };
      for (const k of Object.keys(next)) {
        if (isMatch(k)) delete next[k];
      }
      return next;
    });
  }

  return (
    <div className="flex h-screen w-screen flex-col overflow-hidden bg-[#141415] text-[#ededed]">
      {/* Top Bar (56px / h-14 on 4px grid) */}
      <header className="flex h-14 shrink-0 items-center justify-between border-b border-[#ededed]/[0.08] bg-[#0f0f10] px-4">
        <div className="flex items-center gap-3 min-w-0">
          <div className="flex items-center gap-2 shrink-0">
            <Terminal className="w-4 h-4 text-[#a1a1a6]" strokeWidth={1.5} />
            <span className="text-[16px] leading-none font-medium tracking-tight text-[#ededed]">
              Hyper Agent
            </span>
          </div>

          {session && (
            <>
              <span className="text-[#ededed]/15">/</span>
              <span className="truncate max-w-md font-mono text-[12px] text-[#85858b]">
                {session.workspace_path}
              </span>
            </>
          )}
        </div>

        <div className="flex items-center gap-2">
          {budget && (
            <div className="flex items-center gap-2 rounded-[6px] border border-[#ededed]/[0.08] bg-[#19191b] px-2.5 py-1.5 font-mono text-[12px] tabular-nums text-[#a1a1a6]">
              <span>{budget.tokens_used.toLocaleString()} tok</span>
              <span className="text-[#ededed]/15">·</span>
              <span>${budget.usd_spent.toFixed(4)}</span>
            </div>
          )}

          {session && (
            <>
              <button
                onClick={handleRollback}
                className="flex h-8 items-center gap-2 rounded-[8px] border border-[#ededed]/[0.08] bg-[#232325] hover:bg-[#2b2b2e] px-3 text-[13px] font-medium text-[#ededed] transition-colors shadow-[inset_0_1px_0_rgba(255,255,255,0.08)]"
              >
                <RotateCcw className="w-4 h-4 text-[#a1a1a6]" strokeWidth={1.5} />
                <span>Rollback</span>
              </button>
              <button
                onClick={handleCommit}
                className="flex h-8 items-center gap-2 rounded-[8px] border border-[#ededed]/[0.08] bg-[#232325] hover:bg-[#2b2b2e] px-3 text-[13px] font-medium text-[#ededed] transition-colors shadow-[inset_0_1px_0_rgba(255,255,255,0.08)]"
              >
                <GitCommit className="w-4 h-4 text-[#a1a1a6]" strokeWidth={1.5} />
                <span>Commit</span>
              </button>
            </>
          )}

          {session && (
            <button
              onClick={() => setShowTerminal((v) => !v)}
              title="Toggle Terminal"
              className={`flex h-8 items-center gap-1.5 rounded-[8px] border border-[#ededed]/[0.08] px-2.5 text-[13px] font-medium transition-colors ${
                showTerminal ? "bg-[#232325] text-[#ededed]" : "bg-[#19191b] text-[#a1a1a6] hover:text-[#ededed]"
              }`}
            >
              <Terminal className="w-4 h-4" strokeWidth={1.5} />
              <span>Terminal</span>
            </button>
          )}
          <button
            onClick={() => setShowFiles((v) => !v)}
            title="Toggle Files sidebar"
            className={`flex h-8 w-8 items-center justify-center rounded-[8px] border border-[#ededed]/[0.08] transition-colors ${
              showFiles ? "bg-[#232325] text-[#ededed]" : "bg-[#19191b] text-[#85858b] hover:text-[#ededed]"
            }`}
          >
            <PanelLeft className="w-4 h-4" strokeWidth={1.5} />
          </button>
          <button
            onClick={() => setShowChat((v) => !v)}
            title="Toggle Agent panel"
            className={`flex h-8 w-8 items-center justify-center rounded-[8px] border border-[#ededed]/[0.08] transition-colors ${
              showChat ? "bg-[#232325] text-[#ededed]" : "bg-[#19191b] text-[#85858b] hover:text-[#ededed]"
            }`}
          >
            <PanelRight className="w-4 h-4" strokeWidth={1.5} />
          </button>

          <button
            onClick={() => setShowModal(true)}
            className="flex h-8 items-center gap-2 rounded-[8px] bg-[#ededed] hover:bg-[#ffffff] px-3 text-[13px] font-medium text-[#141415] transition-colors"
          >
            <FolderGit2 className="w-4 h-4" strokeWidth={1.5} />
            <span>Open workspace</span>
          </button>
        </div>
      </header>

      {/* Resizable 3-Column IDE Workspace */}
      <div className="flex flex-1 min-h-0 overflow-hidden">
        {showFiles && (
          <>
            <div style={{ width: filesWidth }} className="h-full min-h-0 shrink-0">
              <FileTree
                entries={entries}
                workspaceName={session?.title}
                activeFile={activeTab && activeTab !== "__diff__" ? activeTab : null}
                changedFiles={changedFiles}
                onSelectFile={handleSelectFile}
                onRefresh={() => session && refreshFiles(session.session_id)}
                onCreateFile={handleCreateFile}
                onCreateDir={handleCreateDir}
                onRenamePath={handleRenamePath}
                onDeletePath={handleDeletePath}
              />
            </div>
            <div
              onMouseDown={(e) => startResize("files", e.clientX)}
              className="w-1 shrink-0 cursor-col-resize bg-transparent hover:bg-[#ededed]/20 transition-colors"
              title="Drag to resize Files"
            />
          </>
        )}

        <div className="flex flex-1 flex-col min-w-0 min-h-0 h-full">
          <div className="flex-1 min-h-0">
            {!session ? (
              <div className="flex h-full w-full items-center justify-center bg-[#141415] p-8 overflow-y-auto">
                <div className="w-full max-w-xl space-y-8">
                  <div className="space-y-1.5">
                    <h1 className="text-[28px] leading-[34px] font-medium tracking-tight text-[#ededed]">
                      Hyper Agent
                    </h1>
                    <p className="text-[14px] text-[#a1a1a6]">
                      Open a local folder, clone a repository, or attach an issue task to begin
                    </p>
                  </div>

                  <div className="space-y-2">
                    <div className="text-[12px] font-medium text-[#85858b]">Start</div>
                    <div className="grid grid-cols-1 gap-2 sm:grid-cols-3">
                      <button
                        type="button"
                        onClick={() => {
                          setModalTab("local");
                          setShowModal(true);
                        }}
                        className="flex flex-col items-start gap-2 rounded-[12px] border border-[#ededed]/[0.08] bg-[#19191b] hover:bg-[#232325] p-4 text-left transition-colors"
                      >
                        <FolderOpen className="w-4 h-4 text-[#ededed]" strokeWidth={1.5} />
                        <div>
                          <div className="text-[13px] font-medium text-[#ededed]">Open folder</div>
                          <div className="text-[12px] text-[#85858b]">Local directory</div>
                        </div>
                      </button>

                      <button
                        type="button"
                        onClick={() => {
                          setModalTab("repo");
                          setShowModal(true);
                        }}
                        className="flex flex-col items-start gap-2 rounded-[12px] border border-[#ededed]/[0.08] bg-[#19191b] hover:bg-[#232325] p-4 text-left transition-colors"
                      >
                        <GitBranch className="w-4 h-4 text-[#ededed]" strokeWidth={1.5} />
                        <div>
                          <div className="text-[13px] font-medium text-[#ededed]">GitHub repo</div>
                          <div className="text-[12px] text-[#85858b]">Clone by URL</div>
                        </div>
                      </button>

                      <button
                        type="button"
                        onClick={() => {
                          setModalTab("task");
                          setShowModal(true);
                        }}
                        className="flex flex-col items-start gap-2 rounded-[12px] border border-[#ededed]/[0.08] bg-[#19191b] hover:bg-[#232325] p-4 text-left transition-colors"
                      >
                        <Bug className="w-4 h-4 text-[#ededed]" strokeWidth={1.5} />
                        <div>
                          <div className="text-[13px] font-medium text-[#ededed]">Issue task</div>
                          <div className="text-[12px] text-[#85858b]">From bug-tracker</div>
                        </div>
                      </button>
                    </div>
                  </div>

                  {sessions.length > 0 && (
                    <div className="space-y-2">
                      <div className="text-[12px] font-medium text-[#85858b]">Recent</div>
                      <div className="divide-y divide-[#ededed]/[0.06] rounded-[12px] border border-[#ededed]/[0.08] bg-[#19191b] overflow-hidden">
                        {(() => {
                          const seen = new Set<string>();
                          return sessions
                            .filter((s) => {
                              const key = (s.workspace_path || s.session_id)
                                .replace(/[\\/]+$/, "")
                                .toLowerCase();
                              if (seen.has(key)) return false;
                              seen.add(key);
                              return true;
                            })
                            .slice(0, 6)
                            .map((rs) => {
                              const folderName =
                                rs.workspace_path.split(/[\\/]/).filter(Boolean).pop() ||
                                rs.title ||
                                rs.session_id;
                              return (
                                <button
                                  key={rs.session_id}
                                  type="button"
                                  onClick={() => handleSwitchSession(rs.session_id)}
                                  className="w-full flex h-10 items-center justify-between gap-3 px-4 text-left hover:bg-[#232325] transition-colors"
                                >
                                  <span className="flex items-center gap-2.5 truncate text-[13px] text-[#ededed]">
                                    <Folder className="w-4 h-4 shrink-0 text-[#85858b]" strokeWidth={1.5} />
                                    <span className="truncate">{folderName}</span>
                                  </span>
                                  <span className="font-mono text-[11px] text-[#85858b] truncate max-w-[260px]">
                                    {rs.workspace_path}
                                  </span>
                                </button>
                              );
                            });
                        })()}
                      </div>
                    </div>
                  )}
                </div>
              </div>
            ) : (
              <CodeWorkspace
                openTabs={openTabs}
                activeTab={activeTab}
                fileContents={fileContents}
                dirtyFiles={dirtyFiles}
                diffText={diffText}
                onSelectTab={setActiveTab}
                onCloseTab={handleCloseTab}
                onChangeContent={handleChangeContent}
                onSaveFile={handleSaveFile}
                onRefreshDiff={() => session && refreshDiff(session.session_id)}
              />
            )}
          </div>
          {session && showTerminal && (
            <>
              <div
                onMouseDown={(e) => startTerminalResize(e.clientY)}
                className="h-1 shrink-0 cursor-row-resize bg-transparent hover:bg-[#ededed]/20 transition-colors"
                title="Drag to resize Terminal"
              />
              <TerminalPanel
                sessionId={session.session_id}
                workspacePath={session.workspace_path}
                height={terminalHeight}
                expanded={terminalExpanded}
                onToggleExpand={() => setTerminalExpanded((v) => !v)}
                onClose={() => setShowTerminal(false)}
              />
            </>
          )}
        </div>

        {showChat && (
          <>
            <div
              onMouseDown={(e) => startResize("chat", e.clientX)}
              className="w-1 shrink-0 cursor-col-resize bg-transparent hover:bg-[#ededed]/20 transition-colors"
              title="Drag to resize Agent"
            />
            <div style={{ width: chatWidth }} className="h-full min-h-0 shrink-0">
              <AgentChat
                messages={messages}
                steps={steps}
                sessions={sessions}
                currentSessionId={pendingNewChat ? null : (session?.session_id ?? null)}
                contextInfo={contextInfo}
                mode={mode}
                policy={policy}
                activeFile={activeTab && activeTab !== "__diff__" ? activeTab : null}
                busy={busy}
                statusLabel={statusLabel}
                onChangeMode={setMode}
                onChangePolicy={setPolicy}
                onSendPrompt={handleSendPrompt}
                onApprove={handleApprove}
                onSelectSession={handleSwitchSession}
                onNewSession={handleNewSession}
                onDeleteSession={handleDeleteCurrentSession}
                onCompact={handleCompact}
                onStop={handleStopAgent}
                onSlashCommand={handleSlashCommand}
              />
            </div>
          </>
        )}
      </div>

      {showModal && (
        <SessionModal
          initialTab={modalTab}
          onOpenSession={handleOpenSession}
          onClose={() => setShowModal(false)}
          canClose
        />
      )}
    </div>
  );
}
