import { useEffect, useMemo, useState } from "react";
import { ArrowUp, Bug, Folder, FolderOpen, GitBranch, Loader2, Search, X } from "lucide-react";
import { ideApi } from "../api/ideClient";

interface Props {
  onOpenSession: (payload: {
    local_path?: string;
    repo_url?: string;
    base_branch?: string;
    task_id?: string;
    llm_profile?: string;
  }) => Promise<void>;
  onClose?: () => void;
  canClose?: boolean;
  initialTab?: "local" | "repo" | "task";
}

export function SessionModal({
  onOpenSession,
  onClose,
  canClose,
  initialTab = "local",
}: Props) {
  const [tab, setTab] = useState<"local" | "repo" | "task">(initialTab);
  const [allowLocal, setAllowLocal] = useState(true);
  const [localPath, setLocalPath] = useState(".");
  const [repoUrl, setRepoUrl] = useState("");
  const [baseBranch, setBaseBranch] = useState("main");
  const [taskId, setTaskId] = useState("");
  const [llmProfile, setLlmProfile] = useState("default");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [browseOpen, setBrowseOpen] = useState(true);
  const [currentDir, setCurrentDir] = useState("");
  const [parentDir, setParentDir] = useState<string | null>(null);
  const [subDirs, setSubDirs] = useState<{ name: string; path: string }[]>([]);
  const [roots, setRoots] = useState<{ label: string; path: string }[]>([]);
  const [dirFilter, setDirFilter] = useState("");

  const filteredDirs = useMemo(() => {
    const q = dirFilter.trim().toLowerCase();
    if (!q) return subDirs;
    return subDirs.filter((d) => d.name.toLowerCase().includes(q));
  }, [subDirs, dirFilter]);

  async function loadDir(targetPath = "") {
    setError("");
    setDirFilter("");
    try {
      const res = await ideApi.browseDirs(targetPath);
      setCurrentDir(res.current);
      setParentDir(res.parent);
      setSubDirs(res.dirs);
      setRoots(res.roots);
      setLocalPath(res.current);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not browse directory");
    }
  }

  useEffect(() => {
    ideApi
      .capabilities()
      .then((cap) => {
        setAllowLocal(cap.allow_local_browse);
        if (!cap.allow_local_browse && tab === "local") {
          setTab("repo");
          setBrowseOpen(false);
        }
      })
      .catch(() => {});
  }, [tab]);

  useEffect(() => {
    if (allowLocal && tab === "local" && browseOpen && !currentDir) {
      loadDir("");
    }
  }, [allowLocal, tab, browseOpen, currentDir]);

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    setError("");
    setLoading(true);
    try {
      if (tab === "local") {
        await onOpenSession({ local_path: localPath.trim(), llm_profile: llmProfile.trim() || "default" });
      } else if (tab === "repo") {
        await onOpenSession({
          repo_url: repoUrl.trim(),
          base_branch: baseBranch.trim() || "main",
          llm_profile: llmProfile.trim() || "default",
        });
      } else {
        await onOpenSession({
          task_id: taskId.trim(),
          repo_url: repoUrl.trim() || undefined,
          base_branch: baseBranch.trim() || "main",
          llm_profile: llmProfile.trim() || "default",
        });
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to open session");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-6">
      <div className="flex w-full max-w-3xl max-h-[88vh] flex-col overflow-hidden rounded-[16px] border border-[#ededed]/[0.08] bg-[#19191b]">
        <div className="flex shrink-0 items-center justify-between border-b border-[#ededed]/[0.08] px-6 py-4">
          <div>
            <h2 className="text-[16px] font-medium text-[#ededed]">Open workspace</h2>
            <p className="mt-1 text-[13px] text-[#a1a1a6]">
              Select a local directory, GitHub repository, or issue task
            </p>
          </div>
          {canClose && onClose && (
            <button
              onClick={onClose}
              className="rounded-[6px] p-1.5 text-[#85858b] hover:bg-[#232325] hover:text-[#ededed] transition-colors"
            >
              <X className="w-4 h-4" strokeWidth={1.5} />
            </button>
          )}
        </div>

        <div className="flex shrink-0 border-b border-[#ededed]/[0.08] px-6 pt-3 gap-2">
          {allowLocal && (
            <button
              type="button"
              onClick={() => setTab("local")}
              className={`flex h-9 items-center gap-2 px-3 text-[13px] font-medium rounded-t-[8px] border-b-2 transition-colors ${
                tab === "local"
                  ? "border-[#ededed] text-[#ededed] bg-[#232325]"
                  : "border-transparent text-[#85858b] hover:text-[#ededed]"
              }`}
            >
              <FolderOpen className="w-4 h-4" strokeWidth={1.5} />
              <span>Local folder</span>
            </button>
          )}
          <button
            type="button"
            onClick={() => setTab("repo")}
            className={`flex h-9 items-center gap-2 px-3 text-[13px] font-medium rounded-t-[8px] border-b-2 transition-colors ${
              tab === "repo"
                ? "border-[#ededed] text-[#ededed] bg-[#232325]"
                : "border-transparent text-[#85858b] hover:text-[#ededed]"
            }`}
          >
            <GitBranch className="w-4 h-4" strokeWidth={1.5} />
            <span>GitHub repo</span>
          </button>
          <button
            type="button"
            onClick={() => setTab("task")}
            className={`flex h-9 items-center gap-2 px-3 text-[13px] font-medium rounded-t-[8px] border-b-2 transition-colors ${
              tab === "task"
                ? "border-[#ededed] text-[#ededed] bg-[#232325]"
                : "border-transparent text-[#85858b] hover:text-[#ededed]"
            }`}
          >
            <Bug className="w-4 h-4" strokeWidth={1.5} />
            <span>Issue task</span>
          </button>
        </div>

        <form onSubmit={handleSubmit} className="flex flex-1 min-h-0 flex-col p-6 gap-4">
          {tab === "local" && (
            <div className="flex flex-1 min-h-0 flex-col gap-3">
              <div className="grid grid-cols-[1fr_180px] gap-3">
                <div>
                  <label className="block text-[13px] font-medium text-[#a1a1a6] mb-1.5">Directory path</label>
                  <input
                    value={localPath}
                    onChange={(e) => setLocalPath(e.target.value)}
                    placeholder="Select a folder"
                    required
                    className="w-full h-9 rounded-[8px] border border-[#ededed]/[0.08] bg-[#141415] px-3 font-mono text-[13px] text-[#ededed] focus:border-[#ededed]/30 focus:outline-none"
                  />
                </div>
                <div>
                  <label className="block text-[13px] font-medium text-[#a1a1a6] mb-1.5">Model profile</label>
                  <input
                    value={llmProfile}
                    onChange={(e) => setLlmProfile(e.target.value)}
                    className="w-full h-9 rounded-[8px] border border-[#ededed]/[0.08] bg-[#141415] px-3 font-mono text-[13px] text-[#ededed] focus:border-[#ededed]/30 focus:outline-none"
                  />
                </div>
              </div>

              {browseOpen && (
                <div className="flex flex-1 min-h-0 flex-col rounded-[12px] border border-[#ededed]/[0.08] bg-[#141415] overflow-hidden">
                  <div className="flex shrink-0 items-center justify-between gap-3 border-b border-[#ededed]/[0.08] bg-[#19191b] px-3 py-2.5">
                    <div className="flex items-center gap-1.5 flex-wrap">
                      {roots.map((r) => (
                        <button
                          key={r.label}
                          type="button"
                          onClick={() => loadDir(r.path)}
                          className={`rounded-[6px] border px-2.5 py-1 text-[12px] font-medium transition-colors ${
                            currentDir === r.path
                              ? "border-[#ededed]/25 bg-[#232325] text-[#ededed]"
                              : "border-[#ededed]/[0.08] bg-[#141415] text-[#a1a1a6] hover:bg-[#232325] hover:text-[#ededed]"
                          }`}
                        >
                          {r.label}
                        </button>
                      ))}
                    </div>

                    <div className="flex items-center gap-2">
                      <div className="relative">
                        <Search className="w-3.5 h-3.5 text-[#85858b] absolute left-2.5 top-2" strokeWidth={1.5} />
                        <input
                          value={dirFilter}
                          onChange={(e) => setDirFilter(e.target.value)}
                          placeholder="Filter"
                          className="h-7 w-40 rounded-[6px] border border-[#ededed]/[0.08] bg-[#141415] pl-8 pr-2.5 text-[12px] text-[#ededed] placeholder:text-[#85858b] focus:border-[#ededed]/30 focus:outline-none"
                        />
                      </div>
                      {parentDir && (
                        <button
                          type="button"
                          onClick={() => loadDir(parentDir)}
                          className="flex h-7 items-center gap-1 rounded-[6px] border border-[#ededed]/[0.08] bg-[#232325] hover:bg-[#2b2b2e] px-2.5 text-[12px] text-[#a1a1a6] hover:text-[#ededed] transition-colors shrink-0"
                        >
                          <ArrowUp className="w-3.5 h-3.5" strokeWidth={1.5} />
                          <span>Up</span>
                        </button>
                      )}
                    </div>
                  </div>

                  <div className="flex-1 overflow-y-auto divide-y divide-[#ededed]/[0.05]">
                    {filteredDirs.length === 0 ? (
                      <p className="px-4 py-6 text-[13px] text-[#85858b]">No matching subdirectories</p>
                    ) : (
                      filteredDirs.map((d) => (
                        <button
                          key={d.path}
                          type="button"
                          onClick={() => loadDir(d.path)}
                          className="w-full flex h-9 items-center justify-between gap-3 px-4 text-left text-[13px] text-[#ededed] hover:bg-[#232325] transition-colors"
                        >
                          <span className="flex items-center gap-2.5 truncate">
                            <Folder className="w-4 h-4 text-[#85858b] shrink-0" strokeWidth={1.5} />
                            <span className="truncate">{d.name}</span>
                          </span>
                          <span className="font-mono text-[11px] text-[#85858b] shrink-0">Open</span>
                        </button>
                      ))
                    )}
                  </div>
                </div>
              )}
            </div>
          )}

          {tab === "repo" && (
            <div className="space-y-4">
              <div>
                <label className="block text-[13px] font-medium text-[#a1a1a6] mb-1.5">Repository URL</label>
                <input
                  value={repoUrl}
                  onChange={(e) => setRepoUrl(e.target.value)}
                  placeholder="https://github.com/org/repo.git"
                  required
                  className="w-full h-9 rounded-[8px] border border-[#ededed]/[0.08] bg-[#141415] px-3 text-[13px] text-[#ededed] focus:border-[#ededed]/30 focus:outline-none"
                />
              </div>
              <div className="grid grid-cols-2 gap-3">
                <div>
                  <label className="block text-[13px] font-medium text-[#a1a1a6] mb-1.5">Base branch</label>
                  <input
                    value={baseBranch}
                    onChange={(e) => setBaseBranch(e.target.value)}
                    className="w-full h-9 rounded-[8px] border border-[#ededed]/[0.08] bg-[#141415] px-3 font-mono text-[13px] text-[#ededed] focus:border-[#ededed]/30 focus:outline-none"
                  />
                </div>
                <div>
                  <label className="block text-[13px] font-medium text-[#a1a1a6] mb-1.5">Model profile</label>
                  <input
                    value={llmProfile}
                    onChange={(e) => setLlmProfile(e.target.value)}
                    className="w-full h-9 rounded-[8px] border border-[#ededed]/[0.08] bg-[#141415] px-3 font-mono text-[13px] text-[#ededed] focus:border-[#ededed]/30 focus:outline-none"
                  />
                </div>
              </div>
            </div>
          )}

          {tab === "task" && (
            <div className="space-y-4">
              <div className="grid grid-cols-[1fr_180px] gap-3">
                <div>
                  <label className="block text-[13px] font-medium text-[#a1a1a6] mb-1.5">Issue ID</label>
                  <input
                    value={taskId}
                    onChange={(e) => setTaskId(e.target.value)}
                    placeholder="issue-123"
                    required
                    className="w-full h-9 rounded-[8px] border border-[#ededed]/[0.08] bg-[#141415] px-3 font-mono text-[13px] text-[#ededed] focus:border-[#ededed]/30 focus:outline-none"
                  />
                </div>
                <div>
                  <label className="block text-[13px] font-medium text-[#a1a1a6] mb-1.5">Model profile</label>
                  <input
                    value={llmProfile}
                    onChange={(e) => setLlmProfile(e.target.value)}
                    className="w-full h-9 rounded-[8px] border border-[#ededed]/[0.08] bg-[#141415] px-3 font-mono text-[13px] text-[#ededed] focus:border-[#ededed]/30 focus:outline-none"
                  />
                </div>
              </div>
              <div>
                <label className="block text-[13px] font-medium text-[#a1a1a6] mb-1.5">Repository URL</label>
                <input
                  value={repoUrl}
                  onChange={(e) => setRepoUrl(e.target.value)}
                  placeholder="Optional if workspace exists"
                  className="w-full h-9 rounded-[8px] border border-[#ededed]/[0.08] bg-[#141415] px-3 text-[13px] text-[#ededed] focus:border-[#ededed]/30 focus:outline-none"
                />
              </div>
            </div>
          )}

          {error && (
            <p className="rounded-[8px] border border-[#e5484d]/30 bg-[#e5484d]/10 px-3 py-2 text-[12px] text-[#e5484d]">
              {error}
            </p>
          )}

          <div className="flex shrink-0 items-center justify-between pt-2">
            <span className="text-[12px] text-[#85858b]">
              {tab === "local" ? `${filteredDirs.length} folders` : ""}
            </span>
            <button
              type="submit"
              disabled={loading}
              className="flex h-9 items-center gap-2 rounded-[8px] bg-[#ededed] hover:bg-[#ffffff] disabled:opacity-50 px-4 text-[13px] font-medium text-[#141415] transition-colors"
            >
              {loading && <Loader2 className="w-4 h-4 animate-spin" strokeWidth={1.5} />}
              <span>Open workspace</span>
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}
