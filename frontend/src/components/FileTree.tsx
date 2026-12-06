import { useEffect, useMemo, useRef, useState } from "react";
import {
  ChevronsDownUp,
  ChevronDown,
  ChevronRight,
  FileCode,
  FilePlus,
  Folder,
  FolderOpen,
  FolderPlus,
  Pencil,
  RefreshCw,
  Search,
  Trash2,
} from "lucide-react";
import type { FileEntry } from "../types";

interface Props {
  entries: FileEntry[];
  workspaceName?: string;
  activeFile: string | null;
  changedFiles: Set<string>;
  onSelectFile: (path: string) => void;
  onRefresh: () => void;
  onCreateFile: (path: string) => Promise<void>;
  onCreateDir: (path: string) => Promise<void>;
  onRenamePath: (oldPath: string, newPath: string) => Promise<void>;
  onDeletePath: (path: string) => Promise<void>;
}

interface CreatingState {
  kind: "file" | "dir";
  parentDir: string;
}

interface RenamingState {
  path: string;
  type: "file" | "dir";
}

interface ContextMenuState {
  x: number;
  y: number;
  targetPath: string | null;
  targetType: "file" | "dir" | "root";
}

function parentDirOf(p: string): string {
  const idx = p.lastIndexOf("/");
  return idx === -1 ? "" : p.slice(0, idx);
}

function baseNameOf(p: string): string {
  const idx = p.lastIndexOf("/");
  return idx === -1 ? p : p.slice(idx + 1);
}

export function FileTree({
  entries,
  workspaceName,
  activeFile,
  changedFiles,
  onSelectFile,
  onRefresh,
  onCreateFile,
  onCreateDir,
  onRenamePath,
  onDeletePath,
}: Props) {
  const [filter, setFilter] = useState("");
  const [creating, setCreating] = useState<CreatingState | null>(null);
  const [newName, setNewName] = useState("");
  const [renaming, setRenaming] = useState<RenamingState | null>(null);
  const [renameValue, setRenameValue] = useState("");
  const [actionError, setActionError] = useState("");
  const [collapsedDirs, setCollapsedDirs] = useState<Set<string>>(new Set());
  const [selectedPath, setSelectedPath] = useState<string | null>(null);
  const [selectedType, setSelectedType] = useState<"file" | "dir" | null>(null);
  const [contextMenu, setContextMenu] = useState<ContextMenuState | null>(null);

  const createInputRef = useRef<HTMLInputElement | null>(null);
  const renameInputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    if (creating) {
      requestAnimationFrame(() => createInputRef.current?.focus());
    }
  }, [creating]);

  useEffect(() => {
    if (renaming) {
      requestAnimationFrame(() => {
        renameInputRef.current?.focus();
        renameInputRef.current?.select();
      });
    }
  }, [renaming]);

  useEffect(() => {
    if (!contextMenu) return;
    function close() {
      setContextMenu(null);
    }
    function onKey(e: KeyboardEvent) {
      if (e.key === "Escape") setContextMenu(null);
    }
    window.addEventListener("click", close);
    window.addEventListener("keydown", onKey);
    return () => {
      window.removeEventListener("click", close);
      window.removeEventListener("keydown", onKey);
    };
  }, [contextMenu]);

  function getTargetDir(): string {
    if (selectedType === "dir" && selectedPath) return selectedPath;
    if (selectedType === "file" && selectedPath) return parentDirOf(selectedPath);
    return "";
  }

  function expandAncestors(dirPath: string) {
    if (!dirPath) return;
    const parts = dirPath.split("/");
    setCollapsedDirs((prev) => {
      const next = new Set(prev);
      for (let i = 1; i <= parts.length; i++) {
        next.delete(parts.slice(0, i).join("/"));
      }
      return next;
    });
  }

  function startCreate(kind: "file" | "dir", parentDir: string) {
    setContextMenu(null);
    setRenaming(null);
    setActionError("");
    expandAncestors(parentDir);
    setCreating({ kind, parentDir });
    setNewName("");
  }

  function startRename(path: string, type: "file" | "dir") {
    setContextMenu(null);
    setCreating(null);
    setActionError("");
    setRenaming({ path, type });
    setRenameValue(baseNameOf(path));
  }

  async function handleDelete(path: string) {
    setContextMenu(null);
    setActionError("");
    try {
      await onDeletePath(path);
      if (selectedPath === path || selectedPath?.startsWith(`${path}/`)) {
        setSelectedPath(null);
        setSelectedType(null);
      }
    } catch (err) {
      setActionError(err instanceof Error ? err.message : "Failed to delete");
    }
  }

  function toggleDir(dirPath: string) {
    setSelectedPath(dirPath);
    setSelectedType("dir");
    setCollapsedDirs((prev) => {
      const next = new Set(prev);
      if (next.has(dirPath)) {
        next.delete(dirPath);
      } else {
        next.add(dirPath);
      }
      return next;
    });
  }

  function collapseAll() {
    const allDirs = entries.filter((e) => e.type === "dir").map((e) => e.path);
    setCollapsedDirs(new Set(allDirs));
    setSelectedPath(null);
    setSelectedType(null);
  }

  const visibleEntries = useMemo(() => {
    const q = filter.trim().toLowerCase();
    if (q) {
      return entries.filter((e) => e.path.toLowerCase().includes(q));
    }
    return entries.filter((entry) => {
      const parts = entry.path.split("/");
      for (let i = 1; i < parts.length; i++) {
        const ancestor = parts.slice(0, i).join("/");
        if (collapsedDirs.has(ancestor)) {
          return false;
        }
      }
      return true;
    });
  }, [entries, filter, collapsedDirs]);

  async function handleCreateSubmit(e: React.FormEvent) {
    e.preventDefault();
    if (!creating) return;
    const cleaned = newName.trim().replace(/^[/\\]+/, "").replace(/\\+/g, "/");
    if (!cleaned) {
      setCreating(null);
      return;
    }
    const fullPath = creating.parentDir ? `${creating.parentDir}/${cleaned}` : cleaned;
    setActionError("");
    try {
      if (creating.kind === "file") {
        await onCreateFile(fullPath);
        setSelectedPath(fullPath);
        setSelectedType("file");
      } else {
        await onCreateDir(fullPath);
        expandAncestors(fullPath);
        setSelectedPath(fullPath);
        setSelectedType("dir");
      }
      setCreating(null);
      setNewName("");
    } catch (err) {
      setActionError(err instanceof Error ? err.message : "Failed to create");
    }
  }

  async function handleRenameSubmit(e: React.FormEvent) {
    e.preventDefault();
    if (!renaming) return;
    const cleaned = renameValue.trim().replace(/^[/\\]+|[/\\]+$/g, "").replace(/\\+/g, "/");
    if (!cleaned || cleaned === baseNameOf(renaming.path)) {
      setRenaming(null);
      return;
    }
    const parent = parentDirOf(renaming.path);
    const newPath = parent ? `${parent}/${cleaned}` : cleaned;
    setActionError("");
    try {
      await onRenamePath(renaming.path, newPath);
      setSelectedPath(newPath);
      setSelectedType(renaming.type);
      setRenaming(null);
    } catch (err) {
      setActionError(err instanceof Error ? err.message : "Failed to rename");
    }
  }

  function renderCreateInputRow(depth: number) {
    if (!creating) return null;
    const indentPx = creating.kind === "dir" ? 8 + depth * 12 : 26 + depth * 12;
    return (
      <form
        onSubmit={handleCreateSubmit}
        style={{ paddingLeft: `${indentPx}px` }}
        className="flex h-8 items-center gap-1.5 pr-2 bg-[#19191b]"
        onClick={(e) => e.stopPropagation()}
      >
        {creating.kind === "dir" ? (
          <Folder className="w-4 h-4 shrink-0 text-[#85858b]" strokeWidth={1.5} />
        ) : (
          <FileCode className="w-4 h-4 shrink-0 text-[#85858b]" strokeWidth={1.5} />
        )}
        <input
          ref={createInputRef}
          value={newName}
          onChange={(e) => setNewName(e.target.value)}
          onBlur={() => {
            if (!newName.trim()) {
              setCreating(null);
              setActionError("");
            }
          }}
          onKeyDown={(e) => {
            if (e.key === "Escape") {
              setCreating(null);
              setNewName("");
              setActionError("");
            }
          }}
          placeholder={creating.kind === "file" ? "filename.ext" : "folder-name"}
          className="flex-1 min-w-0 h-6 rounded-[4px] border border-[#ededed]/30 bg-[#141415] px-2 font-mono text-[12px] text-[#ededed] placeholder:text-[#85858b] focus:outline-none"
        />
      </form>
    );
  }

  const contextParentDir = contextMenu
    ? contextMenu.targetType === "dir" && contextMenu.targetPath
      ? contextMenu.targetPath
      : contextMenu.targetType === "file" && contextMenu.targetPath
      ? parentDirOf(contextMenu.targetPath)
      : ""
    : "";

  return (
    <aside className="relative flex h-full min-h-0 flex-col overflow-hidden border-r border-[#ededed]/[0.08] bg-[#0f0f10] select-none">
      {/* Explorer Header */}
      <div className="flex h-10 shrink-0 items-center justify-between border-b border-[#ededed]/[0.08] px-3">
        <button
          type="button"
          onClick={() => {
            setSelectedPath(null);
            setSelectedType(null);
          }}
          title="Click to target workspace root"
          className="truncate text-left text-[13px] font-medium text-[#a1a1a6] hover:text-[#ededed] transition-colors"
        >
          {workspaceName || "Files"}
        </button>
        <div className="flex items-center gap-0.5 shrink-0">
          <button
            type="button"
            onClick={() => startCreate("file", getTargetDir())}
            title={getTargetDir() ? `New file in ${getTargetDir()}` : "New file in root"}
            className="rounded-[6px] p-1 text-[#85858b] hover:bg-[#232325] hover:text-[#ededed] transition-colors"
          >
            <FilePlus className="w-4 h-4" strokeWidth={1.5} />
          </button>
          <button
            type="button"
            onClick={() => startCreate("dir", getTargetDir())}
            title={getTargetDir() ? `New folder in ${getTargetDir()}` : "New folder in root"}
            className="rounded-[6px] p-1 text-[#85858b] hover:bg-[#232325] hover:text-[#ededed] transition-colors"
          >
            <FolderPlus className="w-4 h-4" strokeWidth={1.5} />
          </button>
          <button
            type="button"
            onClick={onRefresh}
            title="Refresh explorer"
            className="rounded-[6px] p-1 text-[#85858b] hover:bg-[#232325] hover:text-[#ededed] transition-colors"
          >
            <RefreshCw className="w-4 h-4" strokeWidth={1.5} />
          </button>
          <button
            type="button"
            onClick={collapseAll}
            title="Collapse folders"
            className="rounded-[6px] p-1 text-[#85858b] hover:bg-[#232325] hover:text-[#ededed] transition-colors"
          >
            <ChevronsDownUp className="w-4 h-4" strokeWidth={1.5} />
          </button>
        </div>
      </div>

      {/* Search */}
      <div className="shrink-0 p-3 border-b border-[#ededed]/[0.08]">
        <div className="relative">
          <Search className="w-4 h-4 text-[#85858b] absolute left-2.5 top-2" strokeWidth={1.5} />
          <input
            value={filter}
            onChange={(e) => setFilter(e.target.value)}
            placeholder="Search"
            className="w-full h-8 rounded-[8px] border border-[#ededed]/[0.08] bg-[#19191b] pl-8 pr-2.5 text-[13px] text-[#ededed] placeholder:text-[#85858b] focus:border-[#ededed]/30 focus:outline-none"
          />
        </div>
      </div>

      {actionError && (
        <div className="shrink-0 border-b border-[#e5484d]/25 bg-[#e5484d]/10 px-3 py-1.5 text-[11px] text-[#e5484d]">
          {actionError}
        </div>
      )}

      {/* File Tree + Root Click/Context-Menu Target */}
      <div
        className="flex-1 min-h-0 flex flex-col overflow-y-auto py-1"
        onClick={(e) => {
          if (e.target === e.currentTarget) {
            setSelectedPath(null);
            setSelectedType(null);
          }
        }}
        onContextMenu={(e) => {
          if (e.target === e.currentTarget) {
            e.preventDefault();
            setSelectedPath(null);
            setSelectedType(null);
            setContextMenu({ x: e.clientX, y: e.clientY, targetPath: null, targetType: "root" });
          }
        }}
      >
        {creating && creating.parentDir === "" && renderCreateInputRow(0)}

        {visibleEntries.length === 0 && !creating && (
          <div
            className="px-4 py-3 text-[13px] text-[#85858b]"
            onClick={() => {
              setSelectedPath(null);
              setSelectedType(null);
            }}
          >
            No files
          </div>
        )}

        {visibleEntries.map((entry) => {
          const depth = entry.path.split("/").length - 1;
          const name = baseNameOf(entry.path);
          const isRenamingThis = renaming?.path === entry.path;

          if (entry.type === "dir") {
            const isCollapsed = collapsedDirs.has(entry.path);
            const isSelectedDir = selectedPath === entry.path;
            return (
              <div key={entry.path}>
                {isRenamingThis ? (
                  <form
                    onSubmit={handleRenameSubmit}
                    style={{ paddingLeft: `${8 + depth * 12}px` }}
                    className="flex h-8 items-center gap-1.5 pr-2 bg-[#19191b]"
                    onClick={(e) => e.stopPropagation()}
                  >
                    <Folder className="w-4 h-4 shrink-0 text-[#85858b]" strokeWidth={1.5} />
                    <input
                      ref={renameInputRef}
                      value={renameValue}
                      onChange={(e) => setRenameValue(e.target.value)}
                      onBlur={() => setRenaming(null)}
                      onKeyDown={(e) => {
                        if (e.key === "Escape") setRenaming(null);
                      }}
                      className="flex-1 min-w-0 h-6 rounded-[4px] border border-[#ededed]/30 bg-[#141415] px-2 font-mono text-[12px] text-[#ededed] focus:outline-none"
                    />
                  </form>
                ) : (
                  <button
                    type="button"
                    onClick={(e) => {
                      e.stopPropagation();
                      toggleDir(entry.path);
                    }}
                    onContextMenu={(e) => {
                      e.preventDefault();
                      e.stopPropagation();
                      setSelectedPath(entry.path);
                      setSelectedType("dir");
                      setContextMenu({
                        x: e.clientX,
                        y: e.clientY,
                        targetPath: entry.path,
                        targetType: "dir",
                      });
                    }}
                    style={{ paddingLeft: `${8 + depth * 12}px` }}
                    className={`w-full flex h-8 items-center gap-1.5 pr-3 text-left text-[13px] transition-colors ${
                      isSelectedDir
                        ? "bg-[#232325] text-[#ededed] shadow-[inset_0_1px_0_rgba(255,255,255,0.06)]"
                        : "text-[#a1a1a6] hover:bg-[#19191b] hover:text-[#ededed]"
                    }`}
                  >
                    {isCollapsed ? (
                      <ChevronRight className="w-3.5 h-3.5 shrink-0 text-[#85858b]" strokeWidth={1.5} />
                    ) : (
                      <ChevronDown className="w-3.5 h-3.5 shrink-0 text-[#85858b]" strokeWidth={1.5} />
                    )}
                    {isCollapsed ? (
                      <Folder className="w-4 h-4 shrink-0 text-[#85858b]" strokeWidth={1.5} />
                    ) : (
                      <FolderOpen className="w-4 h-4 shrink-0 text-[#85858b]" strokeWidth={1.5} />
                    )}
                    <span className="truncate">{name}</span>
                  </button>
                )}
                {creating && creating.parentDir === entry.path && renderCreateInputRow(depth + 1)}
              </div>
            );
          }

          const isSelectedFile = selectedPath === entry.path || activeFile === entry.path;
          const isChanged = changedFiles.has(entry.path);

          if (isRenamingThis) {
            return (
              <form
                key={entry.path}
                onSubmit={handleRenameSubmit}
                style={{ paddingLeft: `${26 + depth * 12}px` }}
                className="flex h-8 items-center gap-2 pr-2 bg-[#19191b]"
                onClick={(e) => e.stopPropagation()}
              >
                <FileCode className="w-4 h-4 shrink-0 text-[#85858b]" strokeWidth={1.5} />
                <input
                  ref={renameInputRef}
                  value={renameValue}
                  onChange={(e) => setRenameValue(e.target.value)}
                  onBlur={() => setRenaming(null)}
                  onKeyDown={(e) => {
                    if (e.key === "Escape") setRenaming(null);
                  }}
                  className="flex-1 min-w-0 h-6 rounded-[4px] border border-[#ededed]/30 bg-[#141415] px-2 font-mono text-[12px] text-[#ededed] focus:outline-none"
                />
              </form>
            );
          }

          return (
            <button
              key={entry.path}
              type="button"
              onClick={(e) => {
                e.stopPropagation();
                setSelectedPath(entry.path);
                setSelectedType("file");
                onSelectFile(entry.path);
              }}
              onContextMenu={(e) => {
                e.preventDefault();
                e.stopPropagation();
                setSelectedPath(entry.path);
                setSelectedType("file");
                setContextMenu({
                  x: e.clientX,
                  y: e.clientY,
                  targetPath: entry.path,
                  targetType: "file",
                });
              }}
              style={{ paddingLeft: `${26 + depth * 12}px` }}
              className={`w-full flex h-8 items-center justify-between gap-2 pr-3 text-left text-[13px] transition-colors ${
                isSelectedFile
                  ? "bg-[#232325] text-[#ededed] font-medium shadow-[inset_0_1px_0_rgba(255,255,255,0.08)]"
                  : "text-[#a1a1a6] hover:bg-[#19191b] hover:text-[#ededed]"
              }`}
            >
              <span className="flex items-center gap-2 truncate">
                <FileCode className="w-4 h-4 shrink-0 text-[#85858b]" strokeWidth={1.5} />
                <span className="truncate">{name}</span>
              </span>
              {isChanged && <span className="font-mono text-[11px] text-[#4cc38a]">M</span>}
            </button>
          );
        })}

        {/* Empty space below tree: clicking clears selection to workspace root (VS Code behavior) */}
        <div
          className="flex-1 min-h-[64px]"
          onClick={() => {
            setSelectedPath(null);
            setSelectedType(null);
          }}
          onContextMenu={(e) => {
            e.preventDefault();
            setSelectedPath(null);
            setSelectedType(null);
            setContextMenu({ x: e.clientX, y: e.clientY, targetPath: null, targetType: "root" });
          }}
        />
      </div>

      {/* VS Code-style Context Menu */}
      {contextMenu && (
        <div
          style={{ top: contextMenu.y, left: contextMenu.x }}
          onClick={(e) => e.stopPropagation()}
          className="fixed z-50 w-44 rounded-[8px] border border-[#ededed]/[0.08] bg-[#19191b] py-1 shadow-xl"
        >
          <button
            type="button"
            onClick={() => startCreate("file", contextParentDir)}
            className="flex w-full items-center gap-2 px-3 py-1.5 text-left text-[12px] text-[#ededed] hover:bg-[#232325] transition-colors"
          >
            <FilePlus className="w-3.5 h-3.5 text-[#a1a1a6]" strokeWidth={1.5} />
            <span>New File...</span>
          </button>
          <button
            type="button"
            onClick={() => startCreate("dir", contextParentDir)}
            className="flex w-full items-center gap-2 px-3 py-1.5 text-left text-[12px] text-[#ededed] hover:bg-[#232325] transition-colors"
          >
            <FolderPlus className="w-3.5 h-3.5 text-[#a1a1a6]" strokeWidth={1.5} />
            <span>New Folder...</span>
          </button>

          {contextMenu.targetPath && contextMenu.targetType !== "root" ? (
            <>
              <div className="my-1 border-t border-[#ededed]/[0.08]" />
              <button
                type="button"
                onClick={() =>
                  startRename(
                    contextMenu.targetPath!,
                    contextMenu.targetType === "dir" ? "dir" : "file"
                  )
                }
                className="flex w-full items-center gap-2 px-3 py-1.5 text-left text-[12px] text-[#ededed] hover:bg-[#232325] transition-colors"
              >
                <Pencil className="w-3.5 h-3.5 text-[#a1a1a6]" strokeWidth={1.5} />
                <span>Rename</span>
              </button>
              <button
                type="button"
                onClick={() => handleDelete(contextMenu.targetPath!)}
                className="flex w-full items-center gap-2 px-3 py-1.5 text-left text-[12px] text-[#e5484d] hover:bg-[#232325] transition-colors"
              >
                <Trash2 className="w-3.5 h-3.5" strokeWidth={1.5} />
                <span>Delete</span>
              </button>
            </>
          ) : (
            <>
              <div className="my-1 border-t border-[#ededed]/[0.08]" />
              <button
                type="button"
                onClick={() => {
                  setContextMenu(null);
                  onRefresh();
                }}
                className="flex w-full items-center gap-2 px-3 py-1.5 text-left text-[12px] text-[#ededed] hover:bg-[#232325] transition-colors"
              >
                <RefreshCw className="w-3.5 h-3.5 text-[#a1a1a6]" strokeWidth={1.5} />
                <span>Refresh</span>
              </button>
            </>
          )}
        </div>
      )}
    </aside>
  );
}
