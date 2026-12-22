import React, { useState, useEffect, useMemo, useRef } from "react";
import {
  Eye,
  Code2,
  CheckCircle2,
  RotateCcw,
  Maximize2,
  Minimize2,
  X,
  Monitor,
  Smartphone,
  Download,
  AlignLeft,
  FolderTree,
  Upload,
  Loader2,
  ArrowLeft,
  Copy,
  Check,
  AlertTriangle,
  RefreshCw,
  Wrench,
  ChevronDown,
  ChevronUp,
  Terminal,
} from "lucide-react";
import type {
  ArtifactTab,
  DiagnosticItem,
  PreviewDomReport,
  PreviewIssueItem,
  ProjectSnapshotItem,
  TerminalEntry,
} from "../types/studio";
import {
  FILE_UPLOAD_ACCEPT,
  getWorkspacePreviewMode,
  isRunnableWorkspaceFile,
  parseCsvForPreview,
} from "../utils/fileFormats";
import { injectPreviewInspectorBridge } from "../utils/previewInspector";
import { tokenizeCodeLine, TOKEN_CLASS_MAP } from "../utils/syntaxHighlight";
import { FileTreeExplorer } from "./FileTreeExplorer";
import { CodeEditor } from "./CodeEditor";
import { UnifiedTerminal } from "./UnifiedTerminal";
import { FormattedMessage } from "./FormattedMessage";
import { UI_LAYER_PRIORITY } from "../utils/uiLayerStack";
import {
  useAnimatedPresence,
  useEscapeLayer,
  useExclusiveMenu,
  type PresencePhase,
} from "../utils/useUiLayerHooks";

interface WorkspacePanelProps {
  isMobile: boolean;
  isArtifactFullscreen: boolean;
  onToggleFullscreen: () => void;
  onClose: () => void;
  artifactTab: ArtifactTab;
  onChangeArtifactTab: (tab: ArtifactTab) => void;
  saveToast: string | null;
  snapshotsCount: number;
  currentProjectId: number | null;
  onRestoreSnapshot: (snapshotId?: number) => void;
  onDownloadZip: () => void;
  isGenerating: boolean;
  isStreaming?: boolean;
  previewHtml: string;
  projectFiles: Record<string, string>;
  emptyFolders?: string[];
  activeFileName: string;
  onSelectFile: (fileName: string) => void;
  onCreateFile: (fileName: string) => void;
  onRenameFile: (oldName: string, newName: string) => void;
  onDeleteFile: (fileName: string) => void;
  onCreateFolder?: (folderPath: string) => void;
  onRenameFolder?: (oldPath: string, newPath: string) => void;
  onDeleteFolder?: (folderPath: string) => void;
  onDownloadFile?: (fileName: string) => void;
  onUploadFiles?: (files: FileList | File[]) => void;
  isUploadingFiles?: boolean;
  codeEditorRef: React.RefObject<HTMLTextAreaElement | null>;
  onEditorChange: (fileName: string, newCode: string) => void;
  onEditorKeyDown: (e: React.KeyboardEvent<HTMLTextAreaElement>) => void;
  onExplicitSave: () => void;
  onFormatFile: (fileName: string) => void;
  diagnostics: DiagnosticItem[];
  terminalEntries: TerminalEntry[];
  isTerminalOpen: boolean;
  onToggleTerminalOpen: (open: boolean) => void;
  isTerminalBusy: boolean;
  onRunTerminalCommand: (command: string) => void;
  onClearTerminal: () => void;
  onFixTerminalIssue: (issueText: string, file?: string, line?: number) => void;
  liveStreamingFile?: string | null;
  previewDomReport?: PreviewDomReport | null;
  previewIssues?: PreviewIssueItem[];
  onAutoFixPreview?: () => void;
  animationState?: PresencePhase;
}

const EMPTY_CHANGED_SET = new Set<string>();

function isRunnableFile(fileName: string): boolean {
  return isRunnableWorkspaceFile(fileName);
}

export function WorkspacePanel({
  isMobile,
  isArtifactFullscreen,
  onToggleFullscreen,
  onClose,
  artifactTab,
  onChangeArtifactTab,
  saveToast,
  snapshotsCount,
  currentProjectId,
  onRestoreSnapshot,
  onDownloadZip,
  isGenerating,
  isStreaming = false,
  previewHtml,
  projectFiles,
  emptyFolders = [],
  activeFileName,
  onSelectFile,
  onCreateFile,
  onRenameFile,
  onDeleteFile,
  onCreateFolder,
  onRenameFolder,
  onDeleteFolder,
  onDownloadFile,
  onUploadFiles,
  isUploadingFiles = false,
  codeEditorRef,
  onEditorChange,
  onEditorKeyDown,
  onExplicitSave,
  onFormatFile,
  diagnostics,
  terminalEntries,
  isTerminalOpen,
  onToggleTerminalOpen,
  isTerminalBusy,
  onRunTerminalCommand,
  onClearTerminal,
  onFixTerminalIssue,
  liveStreamingFile = null,
  previewDomReport = null,
  previewIssues = [],
  onAutoFixPreview,
  animationState = "entered",
}: WorkspacePanelProps) {
  const [previewViewport, setPreviewViewport] = useState<"desktop" | "mobile">(
    "desktop",
  );
  const [isExplorerOpen, setIsExplorerOpen] = useState<boolean>(() => !isMobile);
  const [isSnapshotMenuOpen, setIsSnapshotMenuOpen] = useState(false);
  const [snapshotsList, setSnapshotsList] = useState<ProjectSnapshotItem[]>([]);
  const [jumpToLine, setJumpToLine] = useState<{ line: number; seq: number } | null>(null);
  const [mdCopiedKey, setMdCopiedKey] = useState<string | null>(null);
  const [copiedActiveCode, setCopiedActiveCode] = useState(false);
  const [isPreviewIssuesOpen, setIsPreviewIssuesOpen] = useState(false);
  const previewIframeRef = useRef<HTMLIFrameElement>(null);
  const snapshotMenuRef = useRef<HTMLDivElement>(null);
  const uploadInputRef = useRef<HTMLInputElement>(null);
  const mdCopyTimerRef = useRef<number | null>(null);
  const activeCopyTimerRef = useRef<number | null>(null);

  useEffect(() => {
    return () => {
      if (mdCopyTimerRef.current !== null) {
        window.clearTimeout(mdCopyTimerRef.current);
      }
      if (activeCopyTimerRef.current !== null) {
        window.clearTimeout(activeCopyTimerRef.current);
      }
    };
  }, []);

  const handleCopyActiveWorkspaceCode = () => {
    const codeToCopy = projectFiles[activeFileName] ?? previewHtml ?? "";
    if (!codeToCopy) return;
    try {
      Promise.resolve(navigator.clipboard?.writeText(codeToCopy)).catch(() => {});
    } catch {
      // ignore clipboard errors in restricted frames
    }
    setCopiedActiveCode(true);
    if (activeCopyTimerRef.current !== null) {
      window.clearTimeout(activeCopyTimerRef.current);
    }
    activeCopyTimerRef.current = window.setTimeout(() => {
      setCopiedActiveCode(false);
    }, 1800);
  };

  useEffect(() => {
    setIsSnapshotMenuOpen(false);
  }, [currentProjectId, artifactTab]);

  useEffect(() => {
    if (!isSnapshotMenuOpen) return;
    const handleOutside = (ev: MouseEvent) => {
      if (
        snapshotMenuRef.current &&
        !snapshotMenuRef.current.contains(ev.target as Node)
      ) {
        setIsSnapshotMenuOpen(false);
      }
    };
    document.addEventListener("mousedown", handleOutside);
    return () => {
      document.removeEventListener("mousedown", handleOutside);
    };
  }, [isSnapshotMenuOpen]);

  useEscapeLayer(
    "workspace-snapshot-menu",
    isSnapshotMenuOpen,
    UI_LAYER_PRIORITY.DROPDOWN,
    () => setIsSnapshotMenuOpen(false),
  );

  useExclusiveMenu("workspace-snapshot-menu", isSnapshotMenuOpen, () =>
    setIsSnapshotMenuOpen(false),
  );

  useEscapeLayer(
    "workspace-panel",
    isMobile || isArtifactFullscreen,
    UI_LAYER_PRIORITY.WORKSPACE,
    () => {
      if (isArtifactFullscreen && !isMobile) {
        onToggleFullscreen();
      } else {
        onClose();
      }
    },
  );

  const previewIssuesPresence = useAnimatedPresence(
    Boolean(artifactTab === "preview" && previewIssues.length > 0 && isPreviewIssuesOpen),
    170,
  );

  const handleToggleSnapshotMenu = async () => {
    if (isSnapshotMenuOpen) {
      setIsSnapshotMenuOpen(false);
      return;
    }
    if (!currentProjectId) {
      onRestoreSnapshot();
      return;
    }
    try {
      const res = await fetch(
        `/api/projects/snapshots?project_id=${currentProjectId}&include_files=true`,
      );
      if (res.ok) {
        const data = await res.json();
        setSnapshotsList(data.snapshots || []);
      }
    } catch {
      setSnapshotsList([]);
    }
    setIsSnapshotMenuOpen(true);
  };

  const activeRunnableFile = useMemo(() => {
    if (isRunnableFile(activeFileName)) return activeFileName;
    const found = Object.keys(projectFiles).find(isRunnableFile);
    return found || null;
  }, [activeFileName, projectFiles]);

  const errorCount = useMemo(
    () => diagnostics.filter((d) => d.severity === "error").length,
    [diagnostics],
  );
  const runtimeErrorCount = useMemo(
    () => terminalEntries.filter((e) => e.kind === "error").length,
    [terminalEntries],
  );
  const totalWorkspaceErrors = errorCount + runtimeErrorCount;

  const [stablePreviewHtml, setStablePreviewHtml] = useState(previewHtml);

  useEffect(() => {
    if (!isStreaming) {
      setStablePreviewHtml((prev) => (prev === previewHtml ? prev : previewHtml));
    }
  }, [previewHtml, isStreaming]);

  const bridgedPreviewHtml = useMemo(
    () => injectPreviewInspectorBridge(stablePreviewHtml),
    [stablePreviewHtml],
  );

  const handleTriggerPreviewDomCheck = () => {
    try {
      previewIframeRef.current?.contentWindow?.postMessage(
        { type: "studio_run_dom_check" },
        "*",
      );
    } catch {
      // ignore iframe postMessage errors
    }
  };

  useEffect(() => {
    if (previewIssues.length === 0) {
      setIsPreviewIssuesOpen((prev) => (prev ? false : prev));
    }
  }, [previewIssues.length]);

  const handleJumpToFileLine = (file: string, line: number) => {
    onChangeArtifactTab("code");
    if (projectFiles[file] !== undefined) {
      onSelectFile(file);
    }
    setJumpToLine((prev) => ({
      line: line || 1,
      seq: (prev?.seq || 0) + 1,
    }));
  };

  const handleToggleTerminalOrCheck = () => {
    if (isTerminalOpen) {
      onToggleTerminalOpen(false);
      return;
    }
    onToggleTerminalOpen(true);
    if (Object.keys(projectFiles).length > 0 && !isTerminalBusy) {
      onRunTerminalCommand("check");
    }
  };

  const handleTriggerRunActive = () => {
    if (!activeRunnableFile) return;
    onToggleTerminalOpen(true);
    onRunTerminalCommand(`run ${activeRunnableFile}`);
  };

  const breadcrumbSegments = activeFileName.split("/");

  const hasWorkspaceFiles =
    currentProjectId !== null || Object.keys(projectFiles).length > 0;

  return (
    <aside
      data-phase={animationState}
      className={`studio-workspace-aside bg-[#FFFFFF] dark:bg-[#111214] text-[#18181B] dark:text-[#ECEEF0] border-l border-[#E4E6EA] dark:border-[#1F2228] flex flex-col min-h-0 min-w-0 ${
        animationState === "exiting" ? "pointer-events-none" : ""
      } ${
        isMobile
          ? "fixed inset-0 z-50 border-l-0"
          : isArtifactFullscreen
            ? "fixed inset-0 z-50 border-l-0"
            : "flex-1 md:w-1/2"
      }`}
    >
      {/* YUQORI ISH MUHITI PANELI */}
      <div className="h-12 px-2.5 sm:px-3 border-b border-[#E4E6EA] dark:border-[#1F2228] bg-[#F4F5F7] dark:bg-[#141619] flex items-center justify-between gap-2 shrink-0 relative">
        <div className="flex items-center gap-1.5 sm:gap-2 min-w-0 shrink-0">
          {(isMobile || isArtifactFullscreen) && (
            <button
              id="workspace-back-to-chat-btn"
              type="button"
              onClick={onClose}
              aria-label="Chatga qaytish"
              title="Chatga qaytish"
              className="h-8 inline-flex items-center gap-1 px-2 sm:px-2.5 rounded-lg text-[12px] font-medium bg-[#18181B] dark:bg-[#ECEEF0] text-[#FFFFFF] dark:text-[#111214] hover:bg-[#343330] dark:hover:bg-[#D5D9E0] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#18181B]/20 transition-colors cursor-pointer whitespace-nowrap shrink-0"
            >
              <ArrowLeft className="w-3.5 h-3.5" />
              <span>Chat</span>
            </button>
          )}

          {onUploadFiles && (
            <input
              ref={uploadInputRef}
              id="workspace-upload-input"
              type="file"
              multiple
              accept={FILE_UPLOAD_ACCEPT}
              className="hidden"
              onChange={(e) => {
                if (e.target.files && e.target.files.length > 0) {
                  onUploadFiles(e.target.files);
                }
                e.target.value = "";
              }}
            />
          )}

          {/* SEGMENTED CONTROL: KO'RINISH / KOD */}
          <div
            id="workspace-segmented-tabs"
            className="inline-flex items-center p-0.5 rounded-lg bg-[#EAE7DF]/90 dark:bg-[#111214] border border-[#E2E4E9] dark:border-[#272A30] shrink-0"
          >
            <button
              id="tab-preview-btn"
              type="button"
              onClick={() => onChangeArtifactTab("preview")}
              className={`h-7 flex items-center gap-1.5 px-2 sm:px-2.5 rounded-md text-[12px] font-medium focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#18181B]/20 transition-colors cursor-pointer whitespace-nowrap border ${
                artifactTab === "preview"
                  ? "bg-white dark:bg-[#1F2228] border-[#D5D9E0] dark:border-[#3C3B37] text-[#18181B] dark:text-[#ECEEF0]"
                  : "border-transparent text-[#6B7280] dark:text-[#9CA3AF] hover:text-[#18181B] dark:hover:text-[#ECEEF0]"
              }`}
            >
              <Eye className="w-3.5 h-3.5" />
              <span>Ko'rinish</span>
            </button>
            <button
              id="tab-code-btn"
              type="button"
              onClick={() => onChangeArtifactTab("code")}
              className={`h-7 flex items-center gap-1.5 px-2 sm:px-2.5 rounded-md text-[12px] font-medium focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#18181B]/20 transition-colors cursor-pointer whitespace-nowrap border ${
                artifactTab === "code"
                  ? "bg-white dark:bg-[#1F2228] border-[#D5D9E0] dark:border-[#3C3B37] text-[#18181B] dark:text-[#ECEEF0]"
                  : "border-transparent text-[#6B7280] dark:text-[#9CA3AF] hover:text-[#18181B] dark:hover:text-[#ECEEF0]"
              }`}
            >
              <Code2 className="w-3.5 h-3.5" />
              <span className="tabular-nums">
                Kod ({Object.keys(projectFiles).length})
              </span>
            </button>
          </div>
        </div>

        {/* IXCHAM GURUHLANGAN BOSHQARUV TUGMALARI */}
        <div className="flex items-center gap-1.5 shrink-0">
          {saveToast && (isArtifactFullscreen || isMobile) && (
            <span className="hidden sm:inline-block px-2 py-0.5 rounded-lg bg-emerald-500/10 border border-emerald-500/25 text-[11px] text-emerald-700 dark:text-emerald-300 font-medium whitespace-nowrap">
              {saveToast}
            </span>
          )}

          {/* Qurilma o'lchamlari (Desktop / Mobil) */}
          {artifactTab === "preview" && !isMobile && (
            <div className="inline-flex items-center gap-0.5 pr-1 border-r border-[#E2E4E9] dark:border-[#272A30]">
              <button
                type="button"
                onClick={() => setPreviewViewport("desktop")}
                aria-label="Kompyuter ko'rinishi"
                aria-pressed={previewViewport === "desktop"}
                title="Kompyuter (to'liq kenglik)"
                className={`h-8 w-8 inline-flex items-center justify-center rounded-md focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#18181B]/20 transition-colors cursor-pointer ${
                  previewViewport === "desktop"
                    ? "bg-[#EAE7DF] dark:bg-[#1F2228] text-[#18181B] dark:text-[#ECEEF0]"
                    : "text-[#8A857C] dark:text-[#7D7971] hover:text-[#18181B] dark:hover:text-[#ECEEF0] hover:bg-[#EAE7DF]/60 dark:hover:bg-[#1F2228]/60"
                }`}
              >
                <Monitor className="w-3.5 h-3.5" />
              </button>
              <button
                type="button"
                onClick={() => setPreviewViewport("mobile")}
                aria-label="Mobil ko'rinish"
                aria-pressed={previewViewport === "mobile"}
                title="Mobil ko'rinish (390px)"
                className={`h-8 w-8 inline-flex items-center justify-center rounded-md focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#18181B]/20 transition-colors cursor-pointer ${
                  previewViewport === "mobile"
                    ? "bg-[#EAE7DF] dark:bg-[#1F2228] text-[#18181B] dark:text-[#ECEEF0]"
                    : "text-[#8A857C] dark:text-[#7D7971] hover:text-[#18181B] dark:hover:text-[#ECEEF0] hover:bg-[#EAE7DF]/60 dark:hover:bg-[#1F2228]/60"
                }`}
              >
                <Smartphone className="w-3.5 h-3.5" />
              </button>
            </div>
          )}

          {/* Fayl yuklash, Nusxalash va Yuklab olish */}
          {(hasWorkspaceFiles || onUploadFiles) && (
            <div className="inline-flex items-center gap-0.5 pr-1 border-r border-[#E2E4E9] dark:border-[#272A30]">
              {onUploadFiles && (
                <button
                  id="workspace-upload-btn"
                  type="button"
                  disabled={isUploadingFiles}
                  onClick={() => uploadInputRef.current?.click()}
                  aria-label="Fayl yuklash"
                  title="Fayllar yoki .zip arxiv yuklash"
                  className="h-8 w-8 inline-flex items-center justify-center rounded-md hover:bg-[#EAE7DF] dark:hover:bg-[#1F2228] text-[#6B7280] dark:text-[#9CA3AF] hover:text-[#18181B] dark:hover:text-[#ECEEF0] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#18181B]/20 transition-colors cursor-pointer disabled:opacity-50"
                >
                  {isUploadingFiles ? (
                    <Loader2 className="w-3.5 h-3.5 animate-spin" />
                  ) : (
                    <Upload className="w-3.5 h-3.5" />
                  )}
                </button>
              )}
              {hasWorkspaceFiles && (
                <>
                  <button
                    id="workspace-copy-code-btn"
                    type="button"
                    onClick={handleCopyActiveWorkspaceCode}
                    aria-label="Faol fayl kodini nusxalash"
                    title={copiedActiveCode ? "Nusxalandi" : `${activeFileName} kodini nusxalash`}
                    className="h-8 w-8 inline-flex items-center justify-center rounded-md hover:bg-[#EAE7DF] dark:hover:bg-[#1F2228] text-[#6B7280] dark:text-[#9CA3AF] hover:text-[#18181B] dark:hover:text-[#ECEEF0] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#18181B]/20 transition-colors cursor-pointer"
                  >
                    {copiedActiveCode ? (
                      <Check className="w-3.5 h-3.5 text-emerald-600 dark:text-emerald-400" />
                    ) : (
                      <Copy className="w-3.5 h-3.5" />
                    )}
                  </button>
                  <button
                    id="download-project-zip-btn"
                    type="button"
                    onClick={onDownloadZip}
                    aria-label="ZIP yuklab olish"
                    title="Loyihani ZIP arxiv qilib yuklab olish"
                    className="h-8 w-8 inline-flex items-center justify-center rounded-md hover:bg-[#EAE7DF] dark:hover:bg-[#1F2228] text-[#6B7280] dark:text-[#9CA3AF] hover:text-[#18181B] dark:hover:text-[#ECEEF0] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#18181B]/20 transition-colors cursor-pointer"
                  >
                    <Download className="w-3.5 h-3.5" />
                  </button>
                </>
              )}
            </div>
          )}

          {/* Terminal ochish/tekshirish + Versiyalar + Kattalashtirish + Yopish */}
          <button
            id="workspace-check-btn"
            type="button"
            onClick={handleToggleTerminalOrCheck}
            aria-pressed={isTerminalOpen}
            title={isTerminalOpen ? "Terminalni yopish" : "Terminalni ochish va loyihani tekshirish"}
            aria-label={isTerminalOpen ? "Terminalni yopish" : "Terminal va tekshiruv"}
            className={`h-8 inline-flex items-center gap-1.5 px-2.5 rounded-md text-[12px] font-medium focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#18181B]/20 transition-colors cursor-pointer whitespace-nowrap shrink-0 ${
              totalWorkspaceErrors > 0
                ? "bg-rose-500/12 text-rose-700 dark:text-rose-300"
                : isTerminalOpen
                  ? "bg-[#EAE7DF] dark:bg-[#1F2228] text-[#18181B] dark:text-[#ECEEF0]"
                  : "text-[#6B7280] dark:text-[#9CA3AF] hover:bg-[#EAE7DF] dark:hover:bg-[#1F2228] hover:text-[#18181B] dark:hover:text-[#ECEEF0]"
            }`}
          >
            <Terminal className="w-3.5 h-3.5" />
            <span className="hidden lg:inline">Terminal</span>
            {totalWorkspaceErrors > 0 && (
              <span className="text-[11px] font-mono font-semibold tabular-nums">
                {totalWorkspaceErrors}
              </span>
            )}
          </button>

          {snapshotsCount > 0 && (
            <div className="relative" ref={snapshotMenuRef}>
              <button
                id="restore-snapshot-btn"
                type="button"
                onClick={handleToggleSnapshotMenu}
                aria-label="Versiyalar tarixi"
                aria-expanded={isSnapshotMenuOpen}
                className={`h-8 w-8 inline-flex items-center justify-center rounded-lg border focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#18181B]/20 cursor-pointer transition-colors ${
                  isSnapshotMenuOpen
                    ? "bg-white dark:bg-[#1F2228] border-[#D5D9E0] dark:border-[#3C3B37] text-[#18181B] dark:text-[#ECEEF0]"
                    : "border-transparent hover:bg-[#EAE7DF] dark:hover:bg-[#1F2228] text-[#6B7280] dark:text-[#9CA3AF] hover:text-[#18181B] dark:hover:text-[#ECEEF0]"
                }`}
                title={`Versiyalar tarixi (${snapshotsCount})`}
              >
                <RotateCcw className="w-3.5 h-3.5" />
              </button>

              {isSnapshotMenuOpen && (
                <div
                  role="menu"
                  aria-label="Saqlangan versiyalar"
                  className="studio-popover-surface studio-popover-enter absolute right-0 mt-1.5 w-64 z-30 py-1.5 text-xs"
                >
                  <div className="px-3 py-1.5 text-[11px] font-medium text-[#6B7280] dark:text-[#9CA3AF] border-b border-[#E2E4E9] dark:border-[#272A30]">
                    Saqlangan versiyalar
                  </div>
                  <div className="max-h-52 overflow-y-auto py-1">
                    {snapshotsList.length === 0 ? (
                      <button
                        type="button"
                        onClick={() => {
                          setIsSnapshotMenuOpen(false);
                          onRestoreSnapshot();
                        }}
                        className="w-full text-left px-3 py-1.5 text-[#18181B] dark:text-[#ECEEF0] hover:bg-[#F1F3F5] dark:hover:bg-[#1F2228] cursor-pointer"
                      >
                        Oxirgi versiyaga qaytarish
                      </button>
                    ) : (
                      snapshotsList.map((snap) => (
                        <button
                          key={snap.id}
                          type="button"
                          onClick={() => {
                            setIsSnapshotMenuOpen(false);
                            onRestoreSnapshot(snap.id);
                          }}
                          className="w-full text-left px-3 py-1.5 hover:bg-[#F1F3F5] dark:hover:bg-[#1F2228] flex items-center justify-between gap-2 cursor-pointer"
                        >
                          <span className="truncate text-[#18181B] dark:text-[#ECEEF0]">
                            {snap.label}
                          </span>
                          <span className="text-[10.5px] text-[#6B7280] dark:text-[#9CA3AF] shrink-0">
                            Tiklash
                          </span>
                        </button>
                      ))
                    )}
                  </div>
                </div>
              )}
            </div>
          )}

          {!isMobile && (
            <button
              type="button"
              onClick={onToggleFullscreen}
              aria-label={isArtifactFullscreen ? "Kichraytirish" : "Kattalashtirish"}
              className="h-8 w-8 inline-flex items-center justify-center rounded-lg hover:bg-[#EAE7DF] dark:hover:bg-[#1F2228] text-[#6B7280] dark:text-[#9CA3AF] hover:text-[#18181B] dark:hover:text-[#ECEEF0] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#18181B]/20 transition-colors cursor-pointer"
              title={isArtifactFullscreen ? "Kichraytirish" : "Kattalashtirish"}
            >
              {isArtifactFullscreen ? (
                <Minimize2 className="w-3.5 h-3.5" />
              ) : (
                <Maximize2 className="w-3.5 h-3.5" />
              )}
            </button>
          )}
          {!isMobile && !isArtifactFullscreen && (
            <button
              id="close-workspace-btn"
              type="button"
              onClick={onClose}
              aria-label="Ish muhitini yopish"
              className="h-8 w-8 inline-flex items-center justify-center rounded-lg hover:bg-[#EAE7DF] dark:hover:bg-[#1F2228] text-[#6B7280] dark:text-[#9CA3AF] hover:text-[#18181B] dark:hover:text-[#ECEEF0] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#18181B]/20 transition-colors cursor-pointer shrink-0"
              title="Chatga qaytish / Yopish"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          )}
        </div>
      </div>

      {/* ASOSIY TANA */}
      <div className="flex-1 flex flex-col min-h-0 bg-[#FFFFFF] dark:bg-[#111214] overflow-hidden">
        {/* 1. KO'RINISH (HTML / SVG / Markdown / CSV / JSON) */}
        {artifactTab === "preview" && (() => {
          const previewMode = getWorkspacePreviewMode(activeFileName, projectFiles);
          const activeContent = projectFiles[activeFileName] || "";

          if (previewMode === "svg") {
            const sanitizedSvg = activeContent
              .replace(/<script[\s\S]*?<\/script>/gi, "")
              .replace(/<foreignObject[\s\S]*?<\/foreignObject>/gi, "")
              .replace(/<use\b[^>]*\/?>/gi, "")
              .replace(/\son[a-z]+\s*=\s*(?:"[^"]*"|'[^']*'|[^\s>]+)/gi, "")
              .replace(
                /\b(?:xlink:)?href\s*=\s*(?:"\s*(?:javascript:|data:|https?:)[^"]*"|'\s*(?:javascript:|data:|https?:)[^']*')/gi,
                "",
              );
            const safeSvgDoc = `<!doctype html><html><head><meta charset="utf-8"/><style>html,body{margin:0;width:100%;height:100%;display:flex;align-items:center;justify-content:center;background:#FFFFFF;background-image:radial-gradient(#E2E4E9 1px,transparent 1px);background-size:16px 16px;}svg{max-width:92%;max-height:92%;}</style></head><body>${sanitizedSvg}</body></html>`;
            return (
              <div className="flex-1 min-h-0 flex flex-col bg-[#FFFFFF] dark:bg-[#111214] overflow-hidden">
                <div className="h-8 px-3 border-b border-[#E2E4E9] dark:border-[#272A30] bg-[#F1F3F5] dark:bg-[#16181C] flex items-center justify-between text-[11px] text-[#6B7280] dark:text-[#9CA3AF]">
                  <span className="font-mono text-[#18181B] dark:text-[#ECEEF0]">{activeFileName}</span>
                  <span>SVG Ko'rinishi</span>
                </div>
                <iframe
                  srcDoc={safeSvgDoc}
                  title="SVG Preview"
                  sandbox=""
                  className="flex-1 w-full border-none bg-[#FFFFFF]"
                />
              </div>
            );
          }

          if (previewMode === "csv") {
            const parsedCsv = parseCsvForPreview(activeContent, 150);
            return (
              <div className="flex-1 min-h-0 flex flex-col bg-[#FFFFFF] dark:bg-[#111214] overflow-hidden">
                <div className="h-8 px-3 border-b border-[#E2E4E9] dark:border-[#272A30] bg-[#F1F3F5] dark:bg-[#16181C] flex items-center justify-between text-[11px] text-[#6B7280] dark:text-[#9CA3AF] shrink-0">
                  <span className="font-mono text-[#18181B] dark:text-[#ECEEF0]">{activeFileName}</span>
                  <span className="tabular-nums">
                    {parsedCsv.headers.length} ustun · {parsedCsv.rows.length} qator
                    {parsedCsv.truncated ? "+" : ""}
                  </span>
                </div>
                <div className="flex-1 overflow-auto p-3">
                  {parsedCsv.headers.length === 0 ? (
                    <div className="text-xs text-[#6B7280] dark:text-[#9CA3AF] p-4 text-center">
                      CSV fayl bo'sh.
                    </div>
                  ) : (
                    <div className="overflow-x-auto rounded-xl border border-[#E2E4E9] dark:border-[#272A30] bg-white dark:bg-[#16181C]">
                      <table className="w-full border-collapse text-left text-[12px]">
                        <thead className="bg-[#F1F3F5] dark:bg-[#1C1F24] border-b border-[#E2E4E9] dark:border-[#272A30] text-[#18181B] dark:text-[#ECEEF0] sticky top-0">
                          <tr>
                            <th className="px-2.5 py-1.5 text-[#8A857C] dark:text-[#7D7971] font-mono text-[10.5px] w-10">#</th>
                            {parsedCsv.headers.map((h, i) => (
                              <th key={i} className="px-3 py-1.5 font-semibold whitespace-nowrap">
                                {h || `Ustun ${i + 1}`}
                              </th>
                            ))}
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-[#E2E4E9] dark:divide-[#272A30]">
                          {parsedCsv.rows.map((r, rIdx) => (
                            <tr key={rIdx} className="hover:bg-[#F1F3F5]/50 dark:hover:bg-[#1F2228]/60">
                              <td className="px-2.5 py-1.5 text-[#8A857C] dark:text-[#7D7971] font-mono text-[10.5px] tabular-nums">
                                {rIdx + 1}
                              </td>
                              {parsedCsv.headers.map((_, cIdx) => (
                                <td key={cIdx} className="px-3 py-1.5 text-[#18181B] dark:text-[#ECEEF0] whitespace-nowrap">
                                  {r[cIdx] ?? ""}
                                </td>
                              ))}
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                </div>
              </div>
            );
          }

          if (previewMode === "json") {
            let formattedJson = activeContent;
            let jsonError: string | null = null;
            let summaryLabel = "JSON";
            try {
              const parsed = JSON.parse(activeContent || "{}");
              formattedJson = JSON.stringify(parsed, null, 2);
              summaryLabel = Array.isArray(parsed)
                ? `JSON Massiv (${parsed.length} element)`
                : typeof parsed === "object" && parsed !== null
                  ? `JSON Obyekt (${Object.keys(parsed).length} kalit)`
                  : `JSON (${typeof parsed})`;
            } catch (err: any) {
              jsonError = err?.message || "JSON sintaksis xatosi";
            }
            return (
              <div className="flex-1 min-h-0 flex flex-col bg-[#FFFFFF] dark:bg-[#111214] overflow-hidden">
                <div className="h-8 px-3 border-b border-[#E2E4E9] dark:border-[#272A30] bg-[#F1F3F5] dark:bg-[#16181C] flex items-center justify-between text-[11px] shrink-0">
                  <span className="font-mono text-[#18181B] dark:text-[#ECEEF0]">{activeFileName}</span>
                  <span className={jsonError ? "text-rose-600 dark:text-rose-400" : "text-emerald-700 dark:text-emerald-400"}>
                    {jsonError ? "Sintaksis xatosi" : summaryLabel}
                  </span>
                </div>
                {jsonError && (
                  <div className="px-3 py-2 bg-rose-500/10 border-b border-rose-500/25 text-xs text-rose-700 dark:text-rose-300 font-mono">
                    {jsonError}
                  </div>
                )}
                <pre className="flex-1 overflow-auto p-4 text-[12px] font-mono leading-[1.65] bg-[#FFFFFF] dark:bg-[#111214] text-[#18181B] dark:text-[#ECEEF0]">
                  {formattedJson.split("\n").map((ln, idx) => (
                    <div key={idx} className="whitespace-pre">
                      {tokenizeCodeLine(ln, "data.json").map((tok, tIdx) => (
                        <span key={tIdx} className={TOKEN_CLASS_MAP[tok.type]}>
                          {tok.value}
                        </span>
                      ))}
                    </div>
                  ))}
                </pre>
              </div>
            );
          }

          if (previewMode === "markdown") {
            return (
              <div className="flex-1 min-h-0 flex flex-col bg-[#FFFFFF] dark:bg-[#111214] overflow-hidden">
                <div className="h-8 px-3 border-b border-[#E2E4E9] dark:border-[#272A30] bg-[#F1F3F5] dark:bg-[#16181C] flex items-center justify-between text-[11px] text-[#6B7280] dark:text-[#9CA3AF] shrink-0">
                  <span className="font-mono text-[#18181B] dark:text-[#ECEEF0]">{activeFileName}</span>
                  <span>Markdown Ko'rinishi</span>
                </div>
                <div className="flex-1 overflow-auto p-5 max-w-3xl">
                  <FormattedMessage
                    content={activeContent}
                    onCopyCode={(code, key) => {
                      try {
                        Promise.resolve(navigator.clipboard?.writeText(code)).catch(() => {});
                      } catch {
                        // ignore clipboard errors in restricted frames
                      }
                      setMdCopiedKey(key);
                      if (mdCopyTimerRef.current !== null) {
                        window.clearTimeout(mdCopyTimerRef.current);
                      }
                      mdCopyTimerRef.current = window.setTimeout(() => {
                        setMdCopiedKey(null);
                      }, 1800);
                    }}
                    copiedKey={mdCopiedKey}
                    onOpenArtifact={() => {}}
                  />
                </div>
              </div>
            );
          }

          const previewErrorIssues = previewIssues.filter((it) => it.severity === "error");
          const previewWarnIssues = previewIssues.filter((it) => it.severity === "warning");
          const hasPreviewProblems = previewIssues.length > 0;
          const hasRenderedUserProject = Object.values(projectFiles).some(
            (v) => typeof v === "string" && v.trim().length > 0,
          );

          return (
            <div className="flex-1 min-h-0 flex flex-col bg-[#F1F3F5] dark:bg-[#161615] overflow-hidden relative">
              {isStreaming && liveStreamingFile && (
                <div className="h-7 px-3 border-b border-[#E2E4E9] dark:border-[#272A30] bg-[#FFFFFF] dark:bg-[#1F1F1D] text-[#6B7280] dark:text-[#9CA3AF] text-[11px] flex items-center gap-2 shrink-0">
                  <Loader2 className="w-3 h-3 animate-spin shrink-0" />
                  <span className="font-mono truncate">{liveStreamingFile}</span>
                </div>
              )}

              {hasRenderedUserProject && !isStreaming && hasPreviewProblems && (
                <div
                  id="preview-inspector-bar"
                  className="border-b border-[#E2E4E9] dark:border-[#272A30] bg-[#FFFFFF] dark:bg-[#1F1F1D] shrink-0"
                >
                  <div className="h-9 px-3 flex items-center justify-between gap-2 text-[11.5px]">
                    <div className="flex items-center gap-2 min-w-0">
                      <button
                        id="preview-issues-toggle-btn"
                        type="button"
                        aria-expanded={isPreviewIssuesOpen}
                        onClick={() => setIsPreviewIssuesOpen((prev) => !prev)}
                        className={`inline-flex items-center gap-1.5 font-medium truncate cursor-pointer focus-visible:outline-none ${
                          previewErrorIssues.length > 0
                            ? "text-rose-700 dark:text-rose-400"
                            : "text-amber-700 dark:text-amber-400"
                        }`}
                      >
                        <AlertTriangle className="w-3.5 h-3.5 shrink-0" />
                        <span className="tabular-nums truncate">
                          {previewErrorIssues.length > 0
                            ? `${previewErrorIssues.length} ta xato${previewWarnIssues.length > 0 ? `, ${previewWarnIssues.length} ta ogohlantirish` : ""}`
                            : `${previewWarnIssues.length} ta ogohlantirish`}
                        </span>
                        {isPreviewIssuesOpen ? (
                          <ChevronUp className="w-3.5 h-3.5 shrink-0 opacity-70" />
                        ) : (
                          <ChevronDown className="w-3.5 h-3.5 shrink-0 opacity-70" />
                        )}
                      </button>
                    </div>

                    <div className="flex items-center gap-1.5 shrink-0">
                      <button
                        id="preview-inspect-btn"
                        type="button"
                        onClick={handleTriggerPreviewDomCheck}
                        title="Preview DOM va layout holatini qayta tekshirish"
                        className="h-7 inline-flex items-center gap-1.5 px-2 rounded-md text-[#6B7280] dark:text-[#9CA3AF] hover:text-[#18181B] dark:hover:text-[#ECEEF0] hover:bg-[#EAE7DF] dark:hover:bg-[#252930] transition-colors cursor-pointer whitespace-nowrap text-[11px] font-medium"
                      >
                        <RefreshCw className="w-3 h-3" />
                        <span>Tekshirish</span>
                      </button>

                      {onAutoFixPreview && (
                        <button
                          id="preview-autofix-btn"
                          type="button"
                          disabled={isGenerating}
                          onClick={onAutoFixPreview}
                          title="Aniqlangan runtime va layout xatolarini tuzatish"
                          className="h-7 inline-flex items-center gap-1.5 px-2.5 rounded-md bg-[#18181B] dark:bg-[#ECEEF0] hover:bg-[#343330] dark:hover:bg-[#D5D9E0] disabled:opacity-45 text-[#FFFFFF] dark:text-[#111214] transition-colors cursor-pointer whitespace-nowrap text-[11px] font-medium"
                        >
                          <Wrench className="w-3 h-3" />
                          <span>Tuzatish</span>
                        </button>
                      )}
                    </div>
                  </div>

                  {previewIssuesPresence.shouldRender && (
                    <div
                      data-phase={previewIssuesPresence.phase}
                      className={`studio-collapse-grid ${
                        previewIssuesPresence.phase === "exiting" ? "pointer-events-none" : ""
                      }`}
                    >
                      <div className="studio-collapse-grid-inner">
                        <div
                          id="preview-issues-list"
                          className="px-3 pb-2.5 pt-1 border-t border-[#E2E4E9] dark:border-[#272A30] space-y-1 max-h-36 overflow-y-auto text-[11.5px]"
                        >
                          {previewIssues.map((issue, idx) => (
                            <div
                              key={`${issue.kind}-${idx}`}
                              className="flex items-start gap-2 leading-snug"
                            >
                              <span
                                className={`font-mono text-[10.5px] uppercase shrink-0 mt-0.5 ${
                                  issue.severity === "error"
                                    ? "text-rose-600 dark:text-rose-400"
                                    : "text-amber-600 dark:text-amber-400"
                                }`}
                              >
                                {issue.kind === "runtime" ? "JS" : "DOM"}
                              </span>
                              <span className="text-[#18181B] dark:text-[#ECEEF0] break-words min-w-0">
                                {issue.message}
                              </span>
                            </div>
                          ))}
                        </div>
                      </div>
                    </div>
                  )}
                </div>
              )}

              <div className="flex-1 min-h-0 flex justify-center overflow-hidden">
                <iframe
                  ref={previewIframeRef}
                  srcDoc={bridgedPreviewHtml}
                  title="Live Preview"
                  sandbox="allow-scripts allow-modals allow-forms allow-popups"
                  className={`h-full border-none bg-white transition-all duration-200 ${
                    previewViewport === "mobile"
                      ? "w-[390px] max-w-full border-x border-[#E2E4E9] dark:border-[#272A30]"
                      : "w-full"
                  }`}
                />
              </div>
            </div>
          );
        })()}

        {/* 2. KOD MUHARRIRI + FAYL DARAXTI */}
        {artifactTab === "code" && (
          <div className="flex-1 flex flex-col min-h-0 overflow-hidden">
            <div className="h-10 px-3 bg-[#F1F3F5] dark:bg-[#16181C] border-b border-[#E2E4E9] dark:border-[#272A30] flex items-center justify-between gap-2 shrink-0">
              <div className="flex items-center gap-2 min-w-0">
                <button
                  id="toggle-explorer-btn"
                  type="button"
                  onClick={() => setIsExplorerOpen((prev) => !prev)}
                  title={isExplorerOpen ? "Fayl daraxtini yashirish" : "Fayl daraxtini ko'rsatish"}
                  aria-label="Fayl daraxtini almashtirish"
                  aria-expanded={isExplorerOpen}
                  className={`h-7 w-7 inline-flex items-center justify-center rounded-lg border focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#18181B]/20 transition-colors cursor-pointer shrink-0 ${
                    isExplorerOpen
                      ? "bg-white dark:bg-[#111214] border-[#E2E4E9] dark:border-[#272A30] text-[#18181B] dark:text-[#ECEEF0]"
                      : "border-transparent text-[#6B7280] dark:text-[#9CA3AF] hover:text-[#18181B] dark:hover:text-[#ECEEF0] hover:bg-[#EAE7DF] dark:hover:bg-[#1F2228]"
                  }`}
                >
                  <FolderTree className="w-3.5 h-3.5" />
                </button>

                <div className="flex items-center gap-1 text-[11.5px] font-mono text-[#6B7280] dark:text-[#9CA3AF] min-w-0 truncate">
                  {breadcrumbSegments.map((seg, idx) => (
                    <React.Fragment key={`${seg}-${idx}`}>
                      {idx > 0 && <span className="text-[#96928A] dark:text-[#737069]">/</span>}
                      <span
                        className={
                          idx === breadcrumbSegments.length - 1
                            ? "text-[#18181B] dark:text-[#ECEEF0] font-medium truncate"
                            : "text-[#6B7280] dark:text-[#9CA3AF] truncate"
                        }
                      >
                        {seg}
                      </span>
                    </React.Fragment>
                  ))}
                </div>
              </div>

              <div className="flex items-center gap-1.5 shrink-0">
                {liveStreamingFile && (
                  <span
                    id="workspace-live-writing-indicator"
                    className="hidden sm:inline-flex items-center gap-1.5 text-[11px] font-mono text-[#6B7280] dark:text-[#9CA3AF] whitespace-nowrap pr-1"
                  >
                    <Loader2 className="w-3 h-3 animate-spin shrink-0" />
                    <span>Yozilmoqda · {liveStreamingFile}</span>
                  </span>
                )}
                {onDownloadFile && activeFileName && (
                  <button
                    id="download-active-file-btn"
                    type="button"
                    onClick={() => onDownloadFile(activeFileName)}
                    title={`${activeFileName} faylini yuklab olish`}
                    className="h-7 inline-flex items-center gap-1 px-2.5 rounded-lg bg-white dark:bg-[#111214] hover:bg-[#EAE7DF] dark:hover:bg-[#1F2228] border border-[#E2E4E9] dark:border-[#272A30] text-[11px] font-medium text-[#18181B] dark:text-[#ECEEF0] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#18181B]/20 transition-colors cursor-pointer whitespace-nowrap"
                  >
                    <Download className="w-3 h-3" />
                    <span className="hidden sm:inline">Yuklab olish</span>
                  </button>
                )}
                <button
                  id="format-code-btn"
                  type="button"
                  onClick={() => onFormatFile(activeFileName)}
                  title={`${activeFileName} kodini tartiblash (Ctrl+Shift+F)`}
                  className="h-7 inline-flex items-center gap-1 px-2.5 rounded-lg bg-white dark:bg-[#111214] hover:bg-[#EAE7DF] dark:hover:bg-[#1F2228] border border-[#E2E4E9] dark:border-[#272A30] text-[11px] font-medium text-[#18181B] dark:text-[#ECEEF0] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#18181B]/20 transition-colors cursor-pointer whitespace-nowrap"
                >
                  <AlignLeft className="w-3 h-3" />
                  <span>Tartiblash</span>
                </button>
              </div>
            </div>

            <div className="flex-1 flex min-h-0 overflow-hidden bg-[#FFFFFF] dark:bg-[#111214]">
              {isExplorerOpen && (
                <FileTreeExplorer
                  projectFiles={projectFiles}
                  emptyFolders={emptyFolders}
                  activeFileName={activeFileName}
                  changedFilesSet={EMPTY_CHANGED_SET}
                  diagnostics={diagnostics}
                  onSelectFile={(fn) => {
                    onSelectFile(fn);
                    if (isMobile) setIsExplorerOpen(false);
                  }}
                  onCreateFile={onCreateFile}
                  onRenameFile={onRenameFile}
                  onDeleteFile={onDeleteFile}
                  onCreateFolder={onCreateFolder}
                  onRenameFolder={onRenameFolder}
                  onDeleteFolder={onDeleteFolder}
                  onDownloadFile={onDownloadFile}
                />
              )}

              <CodeEditor
                fileName={activeFileName}
                value={projectFiles[activeFileName] || ""}
                diagnostics={diagnostics}
                jumpToLine={jumpToLine}
                isLiveStreaming={Boolean(liveStreamingFile && liveStreamingFile === activeFileName)}
                textareaRef={codeEditorRef}
                onChange={(newCode) => onEditorChange(activeFileName, newCode)}
                onKeyDown={onEditorKeyDown}
                onExplicitSave={onExplicitSave}
                onFormat={() => onFormatFile(activeFileName)}
                onRunFile={handleTriggerRunActive}
              />
            </div>
          </div>
        )}

        {/* PASTKI TERMINAL — FAQAT XATO CHIQQANDA YOKI TEKSHIRISH BOSILGANDA KO'RINADI */}
        <UnifiedTerminal
          entries={terminalEntries}
          diagnostics={diagnostics}
          isOpen={isTerminalOpen}
          onToggleOpen={onToggleTerminalOpen}
          isBusy={isTerminalBusy}
          isGenerating={isGenerating}
          activeRunnableFile={activeRunnableFile}
          onRunCommand={onRunTerminalCommand}
          onClear={onClearTerminal}
          onJumpToFileLine={handleJumpToFileLine}
          onFixWithAI={onFixTerminalIssue}
        />
      </div>
    </aside>
  );
}
