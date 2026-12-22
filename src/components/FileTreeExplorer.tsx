import React, { useEffect, useMemo, useState } from "react";
import {
  ChevronDown,
  ChevronRight,
  Database,
  Download,
  FileCode2,
  FileImage,
  FileJson,
  FileSpreadsheet,
  FileText,
  Folder,
  FolderOpen,
  FolderPlus,
  Pencil,
  Plus,
  Search,
  Trash2,
  X,
} from "lucide-react";
import { buildFileTree, type FileTreeNode } from "../utils/diffEngine";
import {
  isValidWorkspaceFolderPath,
  isValidWorkspacePath,
} from "../utils/fileFormats";
import type { DiagnosticItem } from "../types/studio";

interface FileTreeExplorerProps {
  projectFiles: Record<string, string>;
  emptyFolders?: string[];
  activeFileName: string;
  changedFilesSet: Set<string>;
  diagnostics: DiagnosticItem[];
  onSelectFile: (fileName: string) => void;
  onCreateFile: (fileName: string) => void;
  onRenameFile: (oldName: string, newName: string) => void;
  onDeleteFile: (fileName: string) => void;
  onCreateFolder?: (folderPath: string) => void;
  onRenameFolder?: (oldPath: string, newPath: string) => void;
  onDeleteFolder?: (folderPath: string) => void;
  onDownloadFile?: (fileName: string) => void;
}

function getFileIcon(path: string) {
  const low = path.toLowerCase();
  if (low.endsWith(".json") || low.endsWith(".yaml") || low.endsWith(".yml") || low.endsWith(".toml")) {
    return <FileJson className="w-3.5 h-3.5 text-amber-600 shrink-0" />;
  }
  if (low.endsWith(".sql")) {
    return <Database className="w-3.5 h-3.5 text-cyan-600 shrink-0" />;
  }
  if (low.endsWith(".csv")) {
    return <FileSpreadsheet className="w-3.5 h-3.5 text-emerald-600 shrink-0" />;
  }
  if (low.endsWith(".svg")) {
    return <FileImage className="w-3.5 h-3.5 text-pink-600 shrink-0" />;
  }
  if (
    low.endsWith(".js") ||
    low.endsWith(".mjs") ||
    low.endsWith(".cjs") ||
    low.endsWith(".ts") ||
    low.endsWith(".tsx") ||
    low.endsWith(".jsx")
  ) {
    return <FileCode2 className="w-3.5 h-3.5 text-sky-600 shrink-0" />;
  }
  if (low.endsWith(".py") || low.endsWith(".sh")) {
    return <FileCode2 className="w-3.5 h-3.5 text-emerald-600 shrink-0" />;
  }
  if (low.endsWith(".html") || low.endsWith(".htm") || low.endsWith(".xml")) {
    return <FileCode2 className="w-3.5 h-3.5 text-orange-600 shrink-0" />;
  }
  if (low.endsWith(".css") || low.endsWith(".scss")) {
    return <FileCode2 className="w-3.5 h-3.5 text-violet-600 shrink-0" />;
  }
  return <FileText className="w-3.5 h-3.5 text-[#6B7280] dark:text-[#9CA3AF] shrink-0" />;
}

export function FileTreeExplorer({
  projectFiles,
  emptyFolders = [],
  activeFileName,
  changedFilesSet,
  diagnostics,
  onSelectFile,
  onCreateFile,
  onRenameFile,
  onDeleteFile,
  onCreateFolder,
  onRenameFolder,
  onDeleteFolder,
  onDownloadFile,
}: FileTreeExplorerProps) {
  const [collapsedFolders, setCollapsedFolders] = useState<Set<string>>(
    () => new Set(),
  );
  const [filterQuery, setFilterQuery] = useState("");
  const [isAdding, setIsAdding] = useState(false);
  const [newPath, setNewPath] = useState("");
  const [addError, setAddError] = useState<string | null>(null);
  const [isAddingFolder, setIsAddingFolder] = useState(false);
  const [newFolderPath, setNewFolderPath] = useState("");
  const [folderError, setFolderError] = useState<string | null>(null);
  const [renamingPath, setRenamingPath] = useState<string | null>(null);
  const [renamingKind, setRenamingKind] = useState<"file" | "folder">("file");
  const [renameValue, setRenameValue] = useState("");
  const [renameError, setRenameError] = useState<string | null>(null);

  const fileCount = Object.keys(projectFiles).length;
  useEffect(() => {
    if (fileCount <= 5 && filterQuery) {
      setFilterQuery("");
    }
  }, [fileCount, filterQuery]);

  useEffect(() => {
    if (renameError) {
      setRenameError(null);
    }
  }, [activeFileName]);

  const diagnosticsByFile = useMemo(() => {
    const map = new Map<string, { errors: number; warnings: number }>();
    for (const d of diagnostics) {
      const cur = map.get(d.file) || { errors: 0, warnings: 0 };
      if (d.severity === "error") cur.errors += 1;
      else cur.warnings += 1;
      map.set(d.file, cur);
    }
    return map;
  }, [diagnostics]);

  const filteredPaths = useMemo(() => {
    const allPaths = Object.keys(projectFiles);
    const q = filterQuery.trim().toLowerCase();
    if (!q) return allPaths;
    return allPaths.filter((p) => p.toLowerCase().includes(q));
  }, [projectFiles, filterQuery]);

  const filteredFolders = useMemo(() => {
    const q = filterQuery.trim().toLowerCase();
    if (!q) return emptyFolders;
    return emptyFolders.filter((f) => f.toLowerCase().includes(q));
  }, [emptyFolders, filterQuery]);

  const tree = useMemo(
    () => buildFileTree(filteredPaths, filteredFolders),
    [filteredPaths, filteredFolders],
  );

  const toggleFolder = (folderPath: string) => {
    setCollapsedFolders((prev) => {
      const next = new Set(prev);
      if (next.has(folderPath)) next.delete(folderPath);
      else next.add(folderPath);
      return next;
    });
  };

  const handleSubmitAdd = (e: React.FormEvent) => {
    e.preventDefault();
    const cleaned = newPath
      .trim()
      .replace(/\\/g, "/")
      .replace(/^\.\//, "")
      .replace(/^\/+/, "");
    if (!isValidWorkspacePath(cleaned)) {
      setAddError("Masalan: masalalar/1-qism.js, tekshirilgan/natija.md");
      return;
    }
    onCreateFile(cleaned);
    setNewPath("");
    setAddError(null);
    setIsAdding(false);
  };

  const handleSubmitAddFolder = (e: React.FormEvent) => {
    e.preventDefault();
    const cleaned = newFolderPath
      .trim()
      .replace(/\\/g, "/")
      .replace(/^\.\//, "")
      .replace(/^\/+/, "")
      .replace(/\/+$/, "");
    if (!isValidWorkspaceFolderPath(cleaned)) {
      setFolderError("Masalan: masalalar yoki src/utils");
      return;
    }
    onCreateFolder?.(cleaned);
    setNewFolderPath("");
    setFolderError(null);
    setIsAddingFolder(false);
  };

  const handleSubmitRename = (oldPath: string, fromSubmit = false) => {
    const cleaned = renameValue
      .trim()
      .replace(/\\/g, "/")
      .replace(/^\.\//, "")
      .replace(/^\/+/, "")
      .replace(/\/+$/, "");
    if (!cleaned || cleaned === oldPath) {
      setRenamingPath(null);
      setRenameError(null);
      return;
    }
    if (renamingKind === "folder") {
      if (!isValidWorkspaceFolderPath(cleaned)) {
        setRenameError("Noto'g'ri papka nomi (masalan: masalalar/yangi)");
        if (!fromSubmit) {
          setRenamingPath(null);
        }
        return;
      }
      setRenamingPath(null);
      setRenameError(null);
      onRenameFolder?.(oldPath, cleaned);
      return;
    }
    if (!isValidWorkspacePath(cleaned)) {
      setRenameError("Noto'g'ri fayl nomi (masalan: src/utils.js)");
      if (!fromSubmit) {
        setRenamingPath(null);
      }
      return;
    }
    setRenamingPath(null);
    setRenameError(null);
    onRenameFile(oldPath, cleaned);
  };

  const renderNode = (node: FileTreeNode, depth: number) => {
    if (node.type === "folder") {
      const isCollapsed = collapsedFolders.has(node.path);
      if (renamingPath === node.path && renamingKind === "folder") {
        return (
          <form
            key={`ren-dir-${node.path}`}
            onSubmit={(e) => {
              e.preventDefault();
              handleSubmitRename(node.path, true);
            }}
            style={{ paddingLeft: `${8 + depth * 12}px` }}
            className="pr-2 py-0.5 flex items-center gap-1"
          >
            <input
              type="text"
              value={renameValue}
              onChange={(e) => {
                setRenameValue(e.target.value);
                if (renameError) setRenameError(null);
              }}
              onBlur={() => handleSubmitRename(node.path, false)}
              onKeyDown={(e) => {
                if (e.key === "Escape") {
                  e.preventDefault();
                  e.stopPropagation();
                  setRenamingPath(null);
                  setRenameError(null);
                }
              }}
              aria-label={`${node.path} papka yangi nomi`}
              className="w-full px-1.5 py-0.5 rounded-lg bg-white dark:bg-[#111214] border border-[#D4CFC7] dark:border-[#45433E] text-[11.5px] font-mono text-[#18181B] dark:text-[#ECEEF0] focus:outline-none"
              autoFocus
            />
          </form>
        );
      }
      return (
        <div key={`dir-${node.path}`}>
          <div
            style={{ paddingLeft: `${8 + depth * 12}px` }}
            className="group flex items-center justify-between gap-1 pr-1.5 py-1 text-[12px] text-[#18181B] dark:text-[#ECEEF0] hover:bg-[#ECEEF1]/70 dark:hover:bg-[#1F2228]/80 transition-colors"
          >
            <button
              type="button"
              onClick={() => toggleFolder(node.path)}
              className="flex-1 min-w-0 flex items-center gap-1.5 cursor-pointer text-left"
              title={node.path}
            >
              {isCollapsed ? (
                <ChevronRight className="w-3.5 h-3.5 text-[#8A857C] dark:text-[#7E7A72] shrink-0" />
              ) : (
                <ChevronDown className="w-3.5 h-3.5 text-[#6B7280] dark:text-[#9CA3AF] shrink-0" />
              )}
              {isCollapsed ? (
                <Folder className="w-3.5 h-3.5 text-[#8A857C] dark:text-[#7E7A72] shrink-0" />
              ) : (
                <FolderOpen className="w-3.5 h-3.5 text-[#6B7280] dark:text-[#9CA3AF] shrink-0" />
              )}
              <span className="truncate font-medium">{node.name}</span>
            </button>
            <div className="flex items-center gap-0.5 opacity-100 sm:opacity-0 sm:pointer-events-none sm:group-hover:opacity-100 sm:group-hover:pointer-events-auto sm:group-focus-within:opacity-100 sm:group-focus-within:pointer-events-auto transition-opacity shrink-0">
              <button
                type="button"
                onClick={(e) => {
                  e.stopPropagation();
                  setIsAddingFolder(false);
                  setIsAdding(true);
                  setNewPath(`${node.path}/`);
                  setAddError(null);
                  setCollapsedFolders((prev) => {
                    const next = new Set(prev);
                    next.delete(node.path);
                    return next;
                  });
                }}
                aria-label={`${node.path} ichida yangi fayl`}
                title="Papka ichida fayl yaratish"
                className="p-0.5 text-[#8A857C] dark:text-[#9CA3AF] hover:text-[#18181B] dark:hover:text-[#ECEEF0] rounded cursor-pointer"
              >
                <Plus className="w-2.5 h-2.5" />
              </button>
              {onRenameFolder && (
                <button
                  type="button"
                  onClick={(e) => {
                    e.stopPropagation();
                    setRenameError(null);
                    setRenamingKind("folder");
                    setRenamingPath(node.path);
                    setRenameValue(node.path);
                  }}
                  aria-label={`${node.path} papka nomini o'zgartirish`}
                  title="Papka nomini o'zgartirish"
                  className="p-0.5 text-[#8A857C] dark:text-[#9CA3AF] hover:text-[#18181B] dark:hover:text-[#ECEEF0] rounded cursor-pointer"
                >
                  <Pencil className="w-2.5 h-2.5" />
                </button>
              )}
              {onDeleteFolder && (
                <button
                  type="button"
                  onClick={(e) => {
                    e.stopPropagation();
                    onDeleteFolder(node.path);
                  }}
                  aria-label={`${node.path} papkasini o'chirish`}
                  title="Papkani o'chirish"
                  className="p-0.5 text-[#8A857C] dark:text-[#9CA3AF] hover:text-rose-600 dark:hover:text-rose-400 rounded cursor-pointer"
                >
                  <Trash2 className="w-2.5 h-2.5" />
                </button>
              )}
            </div>
          </div>
          {!isCollapsed && (
            <div className="border-l border-[#E2E4E9] dark:border-[#272A30] ml-3">
              {node.children?.map((child) => renderNode(child, depth + 1))}
            </div>
          )}
        </div>
      );
    }

    const isActive = activeFileName === node.path;
    const isProtected = node.path === "index.html";
    const isChanged = changedFilesSet.has(node.path);
    const fileDiag = diagnosticsByFile.get(node.path);

    if (renamingPath === node.path) {
      return (
        <form
          key={`ren-${node.path}`}
          onSubmit={(e) => {
            e.preventDefault();
            handleSubmitRename(node.path, true);
          }}
          style={{ paddingLeft: `${12 + depth * 12}px` }}
          className="pr-2 py-0.5 flex items-center gap-1"
        >
          <input
            type="text"
            value={renameValue}
            onChange={(e) => {
              setRenameValue(e.target.value);
              if (renameError) setRenameError(null);
            }}
            onBlur={() => handleSubmitRename(node.path, false)}
            onKeyDown={(e) => {
              if (e.key === "Escape") {
                e.preventDefault();
                e.stopPropagation();
                setRenamingPath(null);
                setRenameError(null);
              }
            }}
            aria-label={`${node.path} yangi nomi`}
            className="w-full px-1.5 py-0.5 rounded-lg bg-white dark:bg-[#111214] border border-[#D4CFC7] dark:border-[#45433E] text-[11.5px] font-mono text-[#18181B] dark:text-[#ECEEF0] focus:outline-none"
            autoFocus
          />
        </form>
      );
    }

    return (
      <div
        key={`file-${node.path}`}
        style={{ paddingLeft: `${10 + depth * 12}px` }}
        className={`group mx-1 rounded-lg flex items-center justify-between gap-1 pr-1.5 py-1 text-[12px] transition-colors border ${
          isActive
            ? "bg-white dark:bg-[#1F2228] border-[#E2E4E9] dark:border-[#3D3B37] text-[#18181B] dark:text-[#ECEEF0] font-medium"
            : "border-transparent text-[#52525B] dark:text-[#B5B0A6] hover:bg-[#ECEEF1]/70 dark:hover:bg-[#1F2228]/70 hover:text-[#18181B] dark:hover:text-[#ECEEF0]"
        }`}
      >
        <button
          type="button"
          onClick={() => onSelectFile(node.path)}
          className="flex-1 min-w-0 flex items-center gap-1.5 text-left cursor-pointer"
          title={node.path}
        >
          {getFileIcon(node.path)}
          <span className="truncate font-mono text-[11.5px]">{node.name}</span>
        </button>

        <div className="flex items-center gap-1 shrink-0">
          {fileDiag && fileDiag.errors > 0 && (
            <span
              className="text-[10px] font-mono text-rose-600 dark:text-rose-400 tabular-nums"
              title={`${fileDiag.errors} ta xato`}
            >
              {fileDiag.errors}
            </span>
          )}
          {fileDiag && fileDiag.errors === 0 && fileDiag.warnings > 0 && (
            <span
              className="text-[10px] font-mono text-amber-600 dark:text-amber-400 tabular-nums"
              title={`${fileDiag.warnings} ta ogohlantirish`}
            >
              {fileDiag.warnings}
            </span>
          )}
          {isChanged && (
            <span
              className="text-[10px] font-mono font-semibold text-amber-600 dark:text-amber-400"
              title="O'zgartirilgan"
            >
              M
            </span>
          )}

          <div className="flex items-center gap-0.5 opacity-100 sm:opacity-0 sm:pointer-events-none sm:group-hover:opacity-100 sm:group-hover:pointer-events-auto sm:group-focus-within:opacity-100 sm:group-focus-within:pointer-events-auto transition-opacity">
            {onDownloadFile && (
              <button
                type="button"
                onClick={(e) => {
                  e.stopPropagation();
                  onDownloadFile(node.path);
                }}
                aria-label={`${node.path} ni yuklab olish`}
                title="Faylni yuklab olish"
                className="p-0.5 text-[#8A857C] dark:text-[#9CA3AF] hover:text-[#18181B] dark:hover:text-[#ECEEF0] focus-visible:text-[#18181B] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#D4CFC7] dark:focus-visible:ring-[#45433E] rounded cursor-pointer"
              >
                <Download className="w-2.5 h-2.5" />
              </button>
            )}
            {!isProtected && (
              <>
                <button
                  type="button"
                  onClick={(e) => {
                    e.stopPropagation();
                    setRenameError(null);
                    setRenamingKind("file");
                    setRenamingPath(node.path);
                    setRenameValue(node.path);
                  }}
                  aria-label={`${node.path} nomini o'zgartirish`}
                  title="Nomini o'zgartirish"
                  className="p-0.5 text-[#8A857C] dark:text-[#9CA3AF] hover:text-[#18181B] dark:hover:text-[#ECEEF0] focus-visible:text-[#18181B] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#D4CFC7] dark:focus-visible:ring-[#45433E] rounded cursor-pointer"
                >
                  <Pencil className="w-2.5 h-2.5" />
                </button>
                <button
                  type="button"
                  onClick={(e) => {
                    e.stopPropagation();
                    onDeleteFile(node.path);
                  }}
                  aria-label={`${node.path} ni o'chirish`}
                  title="O'chirish"
                  className="p-0.5 text-[#8A857C] dark:text-[#9CA3AF] hover:text-rose-600 dark:hover:text-rose-400 focus-visible:text-rose-600 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-rose-300 rounded cursor-pointer"
                >
                  <Trash2 className="w-2.5 h-2.5" />
                </button>
              </>
            )}
          </div>
        </div>
      </div>
    );
  };

  return (
    <div className="w-40 xl:w-48 shrink-0 border-r border-[#E2E4E9] dark:border-[#272A30] bg-[#F1F3F5] dark:bg-[#16181C] flex flex-col min-h-0 select-none">
      <div className="h-9 px-2.5 border-b border-[#E2E4E9] dark:border-[#272A30] flex items-center justify-between gap-1 shrink-0">
        <span className="text-[11.5px] font-medium text-[#6B7280] dark:text-[#9CA3AF] tabular-nums truncate">
          Fayllar ({Object.keys(projectFiles).length})
        </span>
        <div className="flex items-center gap-0.5 shrink-0">
          {onCreateFolder && (
            <button
              id="file-tree-add-folder-btn"
              type="button"
              onClick={() => {
                setIsAddingFolder((prev) => !prev);
                setIsAdding(false);
                setFolderError(null);
              }}
              title="Yangi papka yaratish"
              aria-label="Yangi papka yaratish"
              className="p-1 rounded-lg hover:bg-[#ECEEF1] dark:hover:bg-[#1F2228] text-[#6B7280] dark:text-[#9CA3AF] hover:text-[#18181B] dark:hover:text-[#ECEEF0] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#D4CFC7] dark:focus-visible:ring-[#45433E] transition-colors cursor-pointer shrink-0"
            >
              {isAddingFolder ? <X className="w-3.5 h-3.5" /> : <FolderPlus className="w-3.5 h-3.5" />}
            </button>
          )}
          <button
            id="file-tree-add-btn"
            type="button"
            onClick={() => {
              setIsAdding((prev) => !prev);
              setIsAddingFolder(false);
              setAddError(null);
            }}
            title="Yangi fayl yaratish"
            aria-label="Yangi fayl yaratish"
            className="p-1 rounded-lg hover:bg-[#ECEEF1] dark:hover:bg-[#1F2228] text-[#6B7280] dark:text-[#9CA3AF] hover:text-[#18181B] dark:hover:text-[#ECEEF0] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#D4CFC7] dark:focus-visible:ring-[#45433E] transition-colors cursor-pointer shrink-0"
          >
            {isAdding ? <X className="w-3.5 h-3.5" /> : <Plus className="w-3.5 h-3.5" />}
          </button>
        </div>
      </div>

      {fileCount > 5 && (
        <div className="px-2 py-1.5 border-b border-[#E2E4E9] dark:border-[#272A30] shrink-0">
          <div className="relative flex items-center">
            <Search className="w-3 h-3 text-[#8A857C] dark:text-[#7E7A72] absolute left-2 pointer-events-none" />
            <input
              type="text"
              value={filterQuery}
              onChange={(e) => setFilterQuery(e.target.value)}
              placeholder="Fayl qidirish..."
              className="w-full pl-6 pr-6 py-1 rounded-lg bg-[#FFFFFF] dark:bg-[#111214] border border-[#E2E4E9] dark:border-[#272A30] text-[11px] text-[#18181B] dark:text-[#ECEEF0] placeholder:text-[#8A857C] dark:placeholder:text-[#7E7A72] focus:outline-none focus:border-[#B9B4AA] dark:focus:border-[#4A4842]"
            />
            {filterQuery && (
              <button
                type="button"
                onClick={() => setFilterQuery("")}
                aria-label="Fayl qidiruvini tozalash"
                className="absolute right-1.5 text-[#8A857C] dark:text-[#9CA3AF] hover:text-[#18181B] dark:hover:text-[#ECEEF0] cursor-pointer"
              >
                <X className="w-3 h-3" />
              </button>
            )}
          </div>
        </div>
      )}

      {isAddingFolder && (
        <form
          onSubmit={handleSubmitAddFolder}
          className="p-2 border-b border-[#E2E4E9] dark:border-[#272A30] bg-[#FFFFFF] dark:bg-[#111214] space-y-1.5 shrink-0"
        >
          <input
            id="new-folder-path-input"
            type="text"
            value={newFolderPath}
            onChange={(e) => {
              setNewFolderPath(e.target.value);
              if (folderError) setFolderError(null);
            }}
            placeholder="masalalar"
            className="w-full px-2 py-1 rounded-lg bg-white dark:bg-[#16181C] border border-[#D4CFC7] dark:border-[#3A3935] text-[11.5px] font-mono text-[#18181B] dark:text-[#ECEEF0] placeholder:text-[#8A857C] dark:placeholder:text-[#7E7A72] focus:outline-none focus:border-[#18181B] dark:focus:border-[#ECEEF0]"
            autoFocus
            onKeyDown={(e) => {
              if (e.key === "Escape") {
                e.preventDefault();
                e.stopPropagation();
                setIsAddingFolder(false);
                setNewFolderPath("");
                setFolderError(null);
              }
            }}
          />
          {folderError && (
            <p className="text-[10px] text-rose-600 dark:text-rose-400 leading-snug">{folderError}</p>
          )}
          <div className="flex items-center justify-end gap-1">
            <button
              type="button"
              onClick={() => {
                setIsAddingFolder(false);
                setNewFolderPath("");
                setFolderError(null);
              }}
              className="px-2 py-0.5 rounded-lg text-[10.5px] text-[#6B7280] dark:text-[#9CA3AF] hover:text-[#18181B] dark:hover:text-[#ECEEF0] cursor-pointer"
            >
              Bekor
            </button>
            <button
              type="submit"
              className="px-2 py-0.5 rounded-lg bg-[#18181B] dark:bg-[#ECEEF0] hover:opacity-90 text-[10.5px] font-medium text-[#FFFFFF] dark:text-[#111214] cursor-pointer"
            >
              Papka
            </button>
          </div>
        </form>
      )}

      {isAdding && (
        <form
          onSubmit={handleSubmitAdd}
          className="p-2 border-b border-[#E2E4E9] dark:border-[#272A30] bg-[#FFFFFF] dark:bg-[#111214] space-y-1.5 shrink-0"
        >
          <input
            id="new-file-path-input"
            type="text"
            value={newPath}
            onChange={(e) => {
              setNewPath(e.target.value);
              if (addError) setAddError(null);
            }}
            placeholder="src/utils.js"
            className="w-full px-2 py-1 rounded-lg bg-white dark:bg-[#16181C] border border-[#D4CFC7] dark:border-[#3A3935] text-[11.5px] font-mono text-[#18181B] dark:text-[#ECEEF0] placeholder:text-[#8A857C] dark:placeholder:text-[#7E7A72] focus:outline-none focus:border-[#18181B] dark:focus:border-[#ECEEF0]"
            autoFocus
            onKeyDown={(e) => {
              if (e.key === "Escape") {
                e.preventDefault();
                e.stopPropagation();
                setIsAdding(false);
                setNewPath("");
                setAddError(null);
              }
            }}
          />
          {addError && (
            <p className="text-[10px] text-rose-600 dark:text-rose-400 leading-snug">{addError}</p>
          )}
          <div className="flex items-center justify-end gap-1">
            <button
              type="button"
              onClick={() => {
                setIsAdding(false);
                setNewPath("");
                setAddError(null);
              }}
              className="px-2 py-0.5 rounded-lg text-[10.5px] text-[#6B7280] dark:text-[#9CA3AF] hover:text-[#18181B] dark:hover:text-[#ECEEF0] cursor-pointer"
            >
              Bekor
            </button>
            <button
              type="submit"
              className="px-2 py-0.5 rounded-lg bg-[#18181B] dark:bg-[#ECEEF0] hover:opacity-90 text-[10.5px] font-medium text-[#FFFFFF] dark:text-[#111214] cursor-pointer"
            >
              Yaratish
            </button>
          </div>
        </form>
      )}

      {renameError && (
        <div className="px-2.5 py-1 border-b border-rose-200 dark:border-rose-900/50 bg-rose-50 dark:bg-rose-950/30 text-[10.5px] text-rose-700 dark:text-rose-300 flex items-center justify-between gap-1 shrink-0">
          <span className="truncate">{renameError}</span>
          <button
            type="button"
            onClick={() => setRenameError(null)}
            aria-label="Xabarni yopish"
            className="text-rose-600 dark:text-rose-400 hover:text-rose-800 dark:hover:text-rose-200 cursor-pointer shrink-0"
          >
            <X className="w-3 h-3" />
          </button>
        </div>
      )}

      <div className="flex-1 overflow-y-auto py-1">
        {tree.length === 0 ? (
          <div className="px-3 py-4 text-[11px] text-[#8A857C] dark:text-[#7E7A72] text-center">
            Mos fayl topilmadi
          </div>
        ) : (
          tree.map((node) => renderNode(node, 0))
        )}
      </div>
    </div>
  );
}
