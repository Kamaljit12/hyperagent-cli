import { useEffect, useRef } from "react";
import { Terminal } from "@xterm/xterm";
import { FitAddon } from "@xterm/addon-fit";
import "@xterm/xterm/css/xterm.css";
import { Maximize2, Minimize2, RotateCcw, Terminal as TerminalIcon, Trash2, X } from "lucide-react";

interface Props {
  sessionId: string;
  workspacePath: string;
  height: number;
  expanded: boolean;
  onToggleExpand: () => void;
  onClose: () => void;
}

export function TerminalPanel({ sessionId, workspacePath, height, expanded, onToggleExpand, onClose }: Props) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const termRef = useRef<Terminal | null>(null);
  const wsRef = useRef<WebSocket | null>(null);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;

    const term = new Terminal({
      cursorBlink: true,
      fontSize: 12,
      fontFamily: '"JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, monospace',
      theme: {
        background: "#0f0f10",
        foreground: "#ededed",
        cursor: "#ededed",
        selectionBackground: "rgba(237, 237, 237, 0.2)",
        green: "#4cc38a",
        red: "#e5484d",
        brightBlack: "#85858b",
      },
    });
    const fit = new FitAddon();
    term.loadAddon(fit);
    term.open(el);
    fit.fit();
    termRef.current = term;

    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    const ws = new WebSocket(`${proto}//${window.location.host}/ide/sessions/${sessionId}/terminal/ws`);
    wsRef.current = ws;

    let isPty = true;
    let lineBuf = "";
    const history: string[] = [];
    let histIdx = -1;

    ws.onmessage = (ev) => {
      try {
        const msg = JSON.parse(ev.data) as { type: string; data?: string; pty?: boolean };
        if (msg.type === "ready") {
          isPty = msg.pty !== false;
          term.writeln(`\x1b[90mConnected to ${workspacePath}\x1b[0m`);
        } else if (msg.type === "output" && msg.data) {
          term.write(msg.data);
        }
      } catch {
        // ignore malformed frames
      }
    };

    ws.onclose = () => {
      term.writeln("\r\n\x1b[90m[terminal disconnected]\x1b[0m");
    };

    const disposable = term.onData((data) => {
      if (ws.readyState !== WebSocket.OPEN) return;

      // In PTY mode (Docker sandbox / POSIX bash), forward all raw keystrokes
      // (Tab, Ctrl+C, arrows, Enter, Backspace) directly to the Linux PTY.
      if (isPty) {
        ws.send(JSON.stringify({ type: "input", data }));
        return;
      }

      // Non-PTY fallback (Windows PowerShell pipe)
      // Ctrl+C
      if (data === "\x03") {
        lineBuf = "";
        ws.send(JSON.stringify({ type: "interrupt" }));
        return;
      }

      // Enter
      if (data === "\r") {
        term.write("\r\n");
        const cmd = lineBuf;
        lineBuf = "";
        histIdx = -1;
        if (cmd.trim()) {
          history.unshift(cmd);
        }
        ws.send(JSON.stringify({ type: "input", data: cmd + "\n" }));
        return;
      }

      // Backspace
      if (data === "\x7f") {
        if (lineBuf.length > 0) {
          lineBuf = lineBuf.slice(0, -1);
          term.write("\b \b");
        }
        return;
      }

      // Arrow Up / Down history
      if (data === "\x1b[A") {
        if (history.length > 0 && histIdx < history.length - 1) {
          histIdx += 1;
          while (lineBuf.length > 0) {
            term.write("\b \b");
            lineBuf = lineBuf.slice(0, -1);
          }
          lineBuf = history[histIdx];
          term.write(lineBuf);
        }
        return;
      }
      if (data === "\x1b[B") {
        while (lineBuf.length > 0) {
          term.write("\b \b");
          lineBuf = lineBuf.slice(0, -1);
        }
        if (histIdx > 0) {
          histIdx -= 1;
          lineBuf = history[histIdx];
          term.write(lineBuf);
        } else {
          histIdx = -1;
        }
        return;
      }

      // Printable / pasted text
      if (data >= " " || data.length > 1) {
        lineBuf += data;
        term.write(data);
      }
    });

    const ro = new ResizeObserver(() => {
      try {
        fit.fit();
      } catch {
        // ignore resize errors during unmount
      }
    });
    ro.observe(el);

    return () => {
      ro.disconnect();
      disposable.dispose();
      ws.close();
      term.dispose();
    };
  }, [sessionId, workspacePath]);

  return (
    <section
      style={{ height: expanded ? "60vh" : `${height}px` }}
      className="flex shrink-0 flex-col border-t border-[#ededed]/[0.08] bg-[#0f0f10]"
    >
      <div className="flex h-9 shrink-0 items-center justify-between border-b border-[#ededed]/[0.08] px-4">
        <div className="flex items-center gap-2 min-w-0">
          <TerminalIcon className="w-3.5 h-3.5 text-[#a1a1a6] shrink-0" strokeWidth={1.5} />
          <span className="text-[12px] font-medium text-[#ededed]">Terminal</span>
          <span className="font-mono text-[11px] text-[#85858b] truncate max-w-md">{workspacePath}</span>
        </div>
        <div className="flex items-center gap-1">
          <button
            onClick={onToggleExpand}
            title={expanded ? "Restore terminal height" : "Expand terminal"}
            className="rounded-[6px] p-1 text-[#85858b] hover:bg-[#232325] hover:text-[#ededed] transition-colors"
          >
            {expanded ? <Minimize2 className="w-3.5 h-3.5" strokeWidth={1.5} /> : <Maximize2 className="w-3.5 h-3.5" strokeWidth={1.5} />}
          </button>
          <button
            onClick={() => wsRef.current?.send(JSON.stringify({ type: "interrupt" }))}
            title="Restart shell"
            className="rounded-[6px] p-1 text-[#85858b] hover:bg-[#232325] hover:text-[#ededed] transition-colors"
          >
            <RotateCcw className="w-3.5 h-3.5" strokeWidth={1.5} />
          </button>
          <button
            onClick={() => termRef.current?.clear()}
            title="Clear"
            className="rounded-[6px] p-1 text-[#85858b] hover:bg-[#232325] hover:text-[#ededed] transition-colors"
          >
            <Trash2 className="w-3.5 h-3.5" strokeWidth={1.5} />
          </button>
          <button
            onClick={onClose}
            title="Close terminal"
            className="rounded-[6px] p-1 text-[#85858b] hover:bg-[#232325] hover:text-[#ededed] transition-colors"
          >
            <X className="w-3.5 h-3.5" strokeWidth={1.5} />
          </button>
        </div>
      </div>

      <div ref={containerRef} className="flex-1 min-h-0 px-3 py-2 overflow-hidden" />
    </section>
  );
}
