import Editor from "@monaco-editor/react";
import { FileDiff, Save, X } from "lucide-react";

interface Props {
  openTabs: string[];
  activeTab: string | null;
  fileContents: Record<string, string>;
  dirtyFiles: Set<string>;
  diffText: string;
  onSelectTab: (tab: string) => void;
  onCloseTab: (tab: string) => void;
  onChangeContent: (path: string, value: string) => void;
  onSaveFile: (path: string) => void;
  onRefreshDiff: () => void;
}

function detectLanguage(path: string): string {
  const ext = path.split(".").pop()?.toLowerCase() || "";
  const map: Record<string, string> = {
    py: "python",
    ts: "typescript",
    tsx: "typescript",
    js: "javascript",
    jsx: "javascript",
    json: "json",
    md: "markdown",
    yml: "yaml",
    yaml: "yaml",
    css: "css",
    html: "html",
    sh: "shell",
    toml: "ini",
  };
  return map[ext] || "plaintext";
}

export function CodeWorkspace({
  openTabs,
  activeTab,
  fileContents,
  dirtyFiles,
  diffText,
  onSelectTab,
  onCloseTab,
  onChangeContent,
  onSaveFile,
  onRefreshDiff,
}: Props) {
  const isDiff = activeTab === "__diff__";
  const currentContent = activeTab && !isDiff ? fileContents[activeTab] ?? "" : "";
  const isDirty = activeTab && !isDiff ? dirtyFiles.has(activeTab) : false;

  return (
    <main className="flex h-full flex-col bg-[#141415] min-w-0">
      {/* Tab Bar (40px / h-10 on 4px grid) */}
      <div className="flex h-10 items-center justify-between border-b border-[#ededed]/[0.08] bg-[#0f0f10] pr-3">
        <div className="flex h-full items-center overflow-x-auto">
          <button
            onClick={() => {
              onRefreshDiff();
              onSelectTab("__diff__");
            }}
            className={`flex h-full items-center gap-2 px-3 text-[13px] border-r border-[#ededed]/[0.08] shrink-0 transition-colors ${
              isDiff
                ? "bg-[#141415] text-[#ededed] font-medium"
                : "text-[#85858b] hover:text-[#ededed]"
            }`}
          >
            <FileDiff className="w-4 h-4" strokeWidth={1.5} />
            <span>Diff</span>
          </button>

          {openTabs.map((tab) => {
            const active = activeTab === tab;
            const dirty = dirtyFiles.has(tab);
            const name = tab.split("/").pop() || tab;
            return (
              <div
                key={tab}
                className={`flex h-full items-center gap-2 px-3 text-[13px] border-r border-[#ededed]/[0.08] shrink-0 cursor-pointer transition-colors ${
                  active
                    ? "bg-[#141415] text-[#ededed] font-medium"
                    : "text-[#85858b] hover:bg-[#19191b] hover:text-[#ededed]"
                }`}
                onClick={() => onSelectTab(tab)}
              >
                <span>{name}</span>
                {dirty && <span className="w-1.5 h-1.5 rounded-full bg-[#4cc38a]" />}
                <button
                  onClick={(e) => {
                    e.stopPropagation();
                    onCloseTab(tab);
                  }}
                  className="rounded-[4px] p-0.5 text-[#85858b] hover:bg-[#232325] hover:text-[#ededed] transition-colors"
                >
                  <X className="w-3.5 h-3.5" strokeWidth={1.5} />
                </button>
              </div>
            );
          })}
        </div>

        {activeTab && !isDiff && (
          <button
            onClick={() => onSaveFile(activeTab)}
            disabled={!isDirty}
            className="flex h-7 items-center gap-1.5 rounded-[6px] bg-[#ededed] hover:bg-[#ffffff] disabled:opacity-35 px-2.5 text-[12px] font-medium text-[#141415] transition-colors"
          >
            <Save className="w-3.5 h-3.5" strokeWidth={1.5} />
            <span>Save</span>
          </button>
        )}
      </div>

      {/* Editor Body */}
      <div className="flex-1 min-h-0">
        {!activeTab && (
          <div className="flex h-full flex-col items-center justify-center p-8 text-center">
            <p className="text-[14px] font-medium text-[#a1a1a6]">Select a file to inspect</p>
            <p className="mt-1 text-[13px] text-[#85858b]">
              Open a file from the sidebar or ask the agent to edit code
            </p>
          </div>
        )}

        {isDiff && (
          <Editor
            height="100%"
            language="diff"
            theme="vs-dark"
            value={diffText || "# No uncommitted changes"}
            options={{ readOnly: true, minimap: { enabled: false }, fontSize: 13, wordWrap: "on" }}
          />
        )}

        {activeTab && !isDiff && (
          <Editor
            height="100%"
            path={activeTab}
            language={detectLanguage(activeTab)}
            theme="vs-dark"
            value={currentContent}
            onChange={(val) => onChangeContent(activeTab, val ?? "")}
            options={{ minimap: { enabled: false }, fontSize: 13, tabSize: 2, automaticLayout: true }}
          />
        )}
      </div>
    </main>
  );
}
