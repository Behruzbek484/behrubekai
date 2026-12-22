import React, { useState, useEffect, useRef, useMemo } from "react";
import {
  ArrowUp,
  X,
  PanelLeftOpen,
  PanelRight,
  Menu,
  Square,
  Pencil,
  Loader2,
  Plus,
  ImagePlus,
  ChevronDown,
  Check,
  Bug,
} from "lucide-react";
import {
  generatePreviewHtml,
  extractLiveWorkspaceFilesFromStream,
} from "./utils/codeHelpers";
import {
  classifyStreamFinishReason,
  initExecutionTrace,
  isAbortLikeError,
  parseSseBuffer,
  reduceSseStreamEvent,
  reduceStatusStageEvent,
  validateWorkspaceUploadEntries,
  normalizeChatRunMode,
  chatModeToThinkMode,
} from "./utils/chatStreamHelpers";
import {
  FILE_UPLOAD_ACCEPT,
  isValidWorkspaceFolderPath,
  isValidWorkspacePath,
} from "./utils/fileFormats";
import {
  expandEditorTabShortcut,
  formatWorkspaceCode,
  handleEditorAutoCloseKey,
  handleEditorEnterKey,
} from "./utils/editorHelpers";
import {
  formatPreviewReportForLlm,
  mergePreviewIssues,
  normalizePreviewDomReport,
} from "./utils/previewInspector";
import {
  CHAT_IMAGE_ACCEPT,
  MAX_CHAT_IMAGES,
  buildChatImageRequestPayload,
  isSupportedChatImageFile,
  resolveMessageTextWithImages,
  validateChatImageFiles,
} from "./utils/chatImageAttachments";
import {
  createTurnNavState,
  onFinalProjectUpdated,
  onStreamLiveFileUpdate,
  onUserCloseWorkspace,
  onUserOpenWorkspace,
  onUserSelectArtifactTab,
  resolveActiveSidebarSection,
  type TurnNavState,
} from "./utils/workspaceNavigation";
import { EMPTY_USER_PROFILE } from "./utils/profileHelpers";
import { UI_LAYER_PRIORITY } from "./utils/uiLayerStack";
import {
  useAnimatedPresence,
  useEscapeLayer,
  useExclusiveMenu,
} from "./utils/useUiLayerHooks";
import type {
  AgentStepItem,
  ArtifactTab,
  ChatAttachedImage,
  ChatMessage,
  ChatRunMode,
  ChatSessionItem,
  CodeOutputMode,
  DiagnosticItem,
  PermissionApprovalItem,
  PreviewDomReport,
  SavedProject,
  TerminalEntry,
  ThemeMode,
  ThinkMode,
  UserProfile,
} from "./types/studio";
import { FormattedMessage } from "./components/FormattedMessage";
import { PermissionApprovalCard } from "./components/PermissionApprovalCard";
import { Sidebar } from "./components/Sidebar";
import { WorkspacePanel } from "./components/WorkspacePanel";
import { NewProjectModal } from "./components/NewProjectModal";
import { SettingsModal } from "./components/SettingsModal";
import { DebugPanel } from "./components/DebugPanel";

function normalizeThinkMode(raw: unknown): ThinkMode {
  if (raw === "auto" || raw === "on" || raw === "off") return raw;
  return "auto";
}

const CHAT_MODE_OPTIONS: ReadonlyArray<{
  value: ChatRunMode;
  label: string;
  title: string;
}> = [
  { value: "fast", label: "Fast", title: "Tezkor javob rejimi" },
  { value: "standard", label: "Standard", title: "Muvozanatli standart rejim" },
  { value: "think", label: "Think", title: "Chuqur fikrlash rejimi" },
];

const DEFAULT_TEMPERATURE = 0.3;
const TEMPERATURE_SCHEMA_KEY = "qwen_v3_temp_schema";
const TEMPERATURE_SCHEMA_VERSION = "v2_030";

function normalizeTemperature(raw: unknown): number {
  const num = typeof raw === "number" ? raw : Number(raw);
  if (!Number.isFinite(num)) return DEFAULT_TEMPERATURE;
  const clamped = Math.max(0.1, Math.min(1.0, num));
  return Math.round(clamped * 100) / 100;
}

export default function App() {
  const [isMobile, setIsMobile] = useState<boolean>(() =>
    typeof window !== "undefined" ? window.innerWidth < 768 : false,
  );

  const [isSidebarOpen, setIsSidebarOpen] = useState<boolean>(() =>
    typeof window !== "undefined" ? window.innerWidth >= 768 : true,
  );

  const isArtifactOpenRef = useRef<boolean>(false);

  useEffect(() => {
    const handleResize = () => {
      const mobile = window.innerWidth < 768;
      setIsMobile(mobile);
      if (mobile || (window.innerWidth < 1280 && isArtifactOpenRef.current)) {
        setIsSidebarOpen(false);
      }
    };
    window.addEventListener("resize", handleResize);
    return () => window.removeEventListener("resize", handleResize);
  }, []);

  const hadSavedSessionOnMountRef = useRef<boolean>((() => {
    try {
      const saved = window.localStorage.getItem("qwen_v3_session_id");
      return Boolean(saved && saved.trim() && !saved.trim().startsWith("project_"));
    } catch {
      return false;
    }
  })());

  const [currentSessionId, setCurrentSessionId] = useState<string>(() => {
    try {
      window.localStorage.removeItem("qwen_active_session_id");
      const saved = window.localStorage.getItem("qwen_v3_session_id");
      if (saved && saved.trim() && !saved.trim().startsWith("project_")) {
        return saved.trim();
      }
    } catch {
      // ignore
    }
    return `chat-${Date.now()}`;
  });
  const [sessions, setSessions] = useState<ChatSessionItem[]>([]);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState("");
  const [isGenerating, setIsGenerating] = useState(false);
  const [isSending, setIsSending] = useState(false);
  const [theme, setTheme] = useState<ThemeMode>(() => {
    try {
      const saved = window.localStorage.getItem("behrubekai_theme");
      if (saved === "dark" || saved === "light") return saved;
    } catch {
      // ignore
    }
    return "light";
  });

  useEffect(() => {
    document.documentElement.classList.toggle("dark", theme === "dark");
    try {
      window.localStorage.setItem("behrubekai_theme", theme);
    } catch {
      // ignore
    }
  }, [theme]);

  const hasExplicitLocalChatModeRef = useRef<boolean>(false);
  const [chatMode, setChatMode] = useState<ChatRunMode>(() => {
    try {
      const saved = window.localStorage.getItem("behrubekai_chat_mode");
      if (saved) {
        hasExplicitLocalChatModeRef.current = true;
        return normalizeChatRunMode(saved);
      }
    } catch {
      // ignore
    }
    return "standard";
  });

  useEffect(() => {
    try {
      window.localStorage.setItem("behrubekai_chat_mode", chatMode);
    } catch {
      // ignore
    }
  }, [chatMode]);

  const [ephemeralSearchEnabled, setEphemeralSearchEnabled] = useState<boolean>(() => {
    try {
      const saved = window.localStorage.getItem("behrubekai_ephemeral_search");
      if (saved === "0" || saved === "false") return false;
      if (saved === "1" || saved === "true") return true;
    } catch {
      // ignore
    }
    return true;
  });

  useEffect(() => {
    try {
      window.localStorage.setItem(
        "behrubekai_ephemeral_search",
        ephemeralSearchEnabled ? "1" : "0",
      );
    } catch {
      // ignore
    }
  }, [ephemeralSearchEnabled]);

  useEffect(() => {
    let active = true;
    fetch("/api/settings", { cache: "no-store" })
      .then((res) => (res.ok ? res.json() : null))
      .then((data) => {
        if (active && data && typeof data.web_search_enabled === "boolean") {
          setEphemeralSearchEnabled(data.web_search_enabled);
        }
      })
      .catch(() => {
        // ignore offline init error
      });
    return () => {
      active = false;
    };
  }, []);

  const [isDebugOpen, setIsDebugOpen] = useState(false);

  const [thinkMode, setThinkMode] = useState<ThinkMode>(() => {
    try {
      const savedChatMode = window.localStorage.getItem("behrubekai_chat_mode");
      if (savedChatMode) {
        return chatModeToThinkMode(normalizeChatRunMode(savedChatMode));
      }
      const saved = window.localStorage.getItem("qwen_v3_think_mode");
      if (saved === "auto" || saved === "on" || saved === "off") {
        return saved;
      }
      const legacy = window.localStorage.getItem("qwen_v3_thinking_mode");
      if (legacy === "1") return "on";
    } catch {
      // ignore
    }
    return "auto";
  });
  const [temperature, setTemperature] = useState<number>(() => {
    try {
      const schema = window.localStorage.getItem(TEMPERATURE_SCHEMA_KEY);
      if (schema !== TEMPERATURE_SCHEMA_VERSION) {
        window.localStorage.setItem(
          TEMPERATURE_SCHEMA_KEY,
          TEMPERATURE_SCHEMA_VERSION,
        );
        window.localStorage.setItem(
          "qwen_v3_temperature",
          DEFAULT_TEMPERATURE.toFixed(2),
        );
        return DEFAULT_TEMPERATURE;
      }
      const saved = window.localStorage.getItem("qwen_v3_temperature");
      if (saved !== null) {
        return normalizeTemperature(saved);
      }
    } catch {
      // ignore
    }
    return DEFAULT_TEMPERATURE;
  });
  const tempSaveTimerRef = useRef<number | null>(null);
  const lastPreviewErrRef = useRef<{ sig: string; ts: number } | null>(null);
  const [modelBootNotice, setModelBootNotice] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [copiedKey, setCopiedKey] = useState<string | null>(null);

  const [isArtifactOpen, setIsArtifactOpen] = useState(false);
  isArtifactOpenRef.current = isArtifactOpen;
  const [isArtifactFullscreen, setIsArtifactFullscreen] = useState(false);
  const [artifactTab, setArtifactTab] = useState<ArtifactTab>("preview");
  const turnNavRef = useRef<TurnNavState>(createTurnNavState());
  const [codeOutputMode, setCodeOutputMode] = useState<CodeOutputMode>("chat");
  const codeOutputModeRef = useRef<CodeOutputMode>("chat");
  codeOutputModeRef.current = codeOutputMode;
  const [liveStreamingFile, setLiveStreamingFile] = useState<string | null>(null);
  const [previewDomReport, setPreviewDomReport] = useState<PreviewDomReport | null>(null);
  const previewDomReportRef = useRef<PreviewDomReport | null>(null);
  previewDomReportRef.current = previewDomReport;
  const [isModeMenuOpen, setIsModeMenuOpen] = useState(false);
  const [searchFocusSignal, setSearchFocusSignal] = useState(0);
  const modeMenuRef = useRef<HTMLDivElement | null>(null);
  const workspacePresence = useAnimatedPresence(isArtifactOpen, 170);

  useEffect(() => {
    if (!isModeMenuOpen) return;
    const handleOutside = (e: MouseEvent) => {
      if (modeMenuRef.current && !modeMenuRef.current.contains(e.target as Node)) {
        setIsModeMenuOpen(false);
      }
    };
    document.addEventListener("mousedown", handleOutside);
    return () => {
      document.removeEventListener("mousedown", handleOutside);
    };
  }, [isModeMenuOpen]);

  useEscapeLayer(
    "chat-mode-menu",
    isModeMenuOpen,
    UI_LAYER_PRIORITY.DROPDOWN,
    () => setIsModeMenuOpen(false),
  );

  useExclusiveMenu("chat-mode-menu", isModeMenuOpen, () =>
    setIsModeMenuOpen(false),
  );

  useEffect(() => {
    const handleGlobalShortcuts = (e: KeyboardEvent) => {
      const mod = e.metaKey || e.ctrlKey;
      if (!mod) return;
      const keyLow = e.key.toLowerCase();
      if (keyLow === "k" && !e.shiftKey && !e.altKey) {
        e.preventDefault();
        setIsSidebarOpen(true);
        setSearchFocusSignal((prev) => prev + 1);
      } else if (e.key === "\\" && !e.shiftKey && !e.altKey) {
        e.preventDefault();
        setIsArtifactOpen((prev) => {
          const next = !prev;
          turnNavRef.current = next
            ? onUserOpenWorkspace(turnNavRef.current, null, isGeneratingRef.current)
            : onUserCloseWorkspace(turnNavRef.current, isGeneratingRef.current);
          return next;
        });
      }
    };
    window.addEventListener("keydown", handleGlobalShortcuts);
    return () => window.removeEventListener("keydown", handleGlobalShortcuts);
  }, []);

  const closeWorkspace = () => {
    turnNavRef.current = onUserCloseWorkspace(turnNavRef.current, isGeneratingRef.current);
    setIsArtifactOpen(false);
    setIsArtifactFullscreen(false);
    if (currentProjectIdRef.current === null) {
      codeOutputModeRef.current = "chat";
      setCodeOutputMode("chat");
    }
  };

  const handleUserChangeArtifactTab = (tab: ArtifactTab) => {
    turnNavRef.current = onUserSelectArtifactTab(
      turnNavRef.current,
      tab,
      isGeneratingRef.current,
    );
    setArtifactTab(tab);
  };

  const prevArtifactOpenRef = useRef<boolean>(false);
  useEffect(() => {
    if (isArtifactOpen && !prevArtifactOpenRef.current) {
      if (typeof window !== "undefined" && window.innerWidth < 1280) {
        setIsSidebarOpen(false);
      }
    }
    prevArtifactOpenRef.current = isArtifactOpen;
  }, [isArtifactOpen]);

  const [activeFileName, setActiveFileName] = useState("index.html");
  const [projectFiles, setProjectFiles] = useState<Record<string, string>>({});
  const [activeProjectTitle, setActiveProjectTitle] = useState("Yangi Loyiha");
  const [projects, setProjects] = useState<SavedProject[]>([]);
  const [currentProjectId, setCurrentProjectId] = useState<number | null>(null);
  const [snapshotsCount, setSnapshotsCount] = useState<number>(0);
  const [sessionSearch, setSessionSearch] = useState<string>("");

  const [isNewProjectModalOpen, setIsNewProjectModalOpen] = useState(false);
  const [isCreatingProject, setIsCreatingProject] = useState(false);
  const [newProjectName, setNewProjectName] = useState("");
  const [newProjectDesc, setNewProjectDesc] = useState("");
  const [isSettingsOpen, setIsSettingsOpen] = useState(false);
  const [userProfile, setUserProfile] = useState<UserProfile>(EMPTY_USER_PROFILE);

  const [isEditingTitle, setIsEditingTitle] = useState(false);
  const [editingTitleText, setEditingTitleText] = useState("");
  const [saveToast, setSaveToast] = useState<string | null>(null);
  const [diagnostics, setDiagnostics] = useState<DiagnosticItem[]>([]);
  const [terminalEntries, setTerminalEntries] = useState<TerminalEntry[]>([]);
  const [isTerminalOpen, setIsTerminalOpen] = useState(false);
  const [isTerminalBusy, setIsTerminalBusy] = useState(false);
  const [emptyFolders, setEmptyFolders] = useState<string[]>([]);
  const [isUploadingFiles, setIsUploadingFiles] = useState(false);
  const [attachedImages, setAttachedImages] = useState<ChatAttachedImage[]>([]);
  const [isDraggingChatFiles, setIsDraggingChatFiles] = useState(false);

  const attachedImagesRef = useRef<ChatAttachedImage[]>(attachedImages);
  attachedImagesRef.current = attachedImages;
  const chatDragDepthRef = useRef(0);

  const chatInputRef = useRef<HTMLTextAreaElement>(null);
  const composerUploadInputRef = useRef<HTMLInputElement>(null);
  const composerImageInputRef = useRef<HTMLInputElement>(null);
  const chatScrollRef = useRef<HTMLDivElement>(null);
  const codeEditorRef = useRef<HTMLTextAreaElement>(null);
  const abortControllerRef = useRef<AbortController | null>(null);
  const activeClientReqIdRef = useRef<string | null>(null);
  const activeReqSessionIdRef = useRef<string | null>(null);
  const lastHandledDoneJobIdRef = useRef<string | null>(null);
  const autoSaveTimerRef = useRef<number | null>(null);
  const sessionsReqSeqRef = useRef(0);
  const historyReqSeqRef = useRef(0);
  const isFirstSessionEffectRef = useRef(true);

  const currentSessionIdRef = useRef(currentSessionId);
  currentSessionIdRef.current = currentSessionId;
  const currentProjectIdRef = useRef(currentProjectId);
  currentProjectIdRef.current = currentProjectId;
  const projectsRef = useRef(projects);
  projectsRef.current = projects;
  const projectFilesRef = useRef(projectFiles);
  projectFilesRef.current = projectFiles;
  const activeFileNameRef = useRef(activeFileName);
  activeFileNameRef.current = activeFileName;
  const hasRestoredProjectRef = useRef(false);
  const isGeneratingRef = useRef(isGenerating);
  isGeneratingRef.current = isGenerating;
  const isSendingRef = useRef(isSending);
  isSendingRef.current = isSending;
  const messagesRef = useRef(messages);
  messagesRef.current = messages;
  const terminalEntriesRef = useRef(terminalEntries);
  terminalEntriesRef.current = terminalEntries;
  const diagnosticsRef = useRef(diagnostics);
  diagnosticsRef.current = diagnostics;

  const skipNextHistoryLoadRef = useRef(false);

  const safeParseJson = async <T = any,>(res: Response): Promise<T | null> => {
    try {
      const raw = await res.text();
      if (!raw || !raw.trim()) return null;
      return JSON.parse(raw) as T;
    } catch {
      return null;
    }
  };

  const fetchMutationJson = async <T = any,>(
    url: string,
    init: RequestInit,
    maxRetries = 1,
  ): Promise<{ ok: boolean; status: number; data: T | null; error?: string }> => {
    for (let attempt = 0; attempt <= maxRetries; attempt++) {
      const res = await fetch(url, init);
      const data = await safeParseJson<any>(res);
      if (data?.bootstrapping === true) {
        if (attempt < maxRetries) {
          await new Promise((resolve) => setTimeout(resolve, 1500));
          continue;
        }
        return {
          ok: false,
          status: 503,
          data: null,
          error:
            data?.detail ||
            "Backend hali ishga tushmoqda. Biroz kutib, qayta urinib ko'ring.",
        };
      }
      if (!res.ok || data?.ok === false) {
        return {
          ok: false,
          status: res.status,
          data: data as T | null,
          error:
            data?.detail ||
            data?.error ||
            `Server xatoligi (${res.status}).`,
        };
      }
      return { ok: true, status: res.status, data: data as T | null };
    }
    return {
      ok: false,
      status: 503,
      data: null,
      error: "Server bilan aloqa tiklanmadi.",
    };
  };

  const finalizeRunningSteps = (
    steps?: AgentStepItem[],
  ): AgentStepItem[] | undefined => {
    if (!steps || steps.length === 0) return steps;
    let changed = false;
    const next = steps.map((s) => {
      if (s.status === "running") {
        changed = true;
        return { ...s, status: "done" as const, ok: s.ok ?? true };
      }
      return s;
    });
    return changed ? next : steps;
  };

  const fetchJsonWithRetry = async (
    url: string,
    retries = 6,
    delayMs = 1400,
  ) => {
    for (let attempt = 0; attempt <= retries; attempt++) {
      try {
        const res = await fetch(url);
        if (res.ok) {
          const data = await safeParseJson(res);
          if (data && data.bootstrapping && attempt < retries) {
            await new Promise((r) => setTimeout(r, delayMs));
            continue;
          }
          if (data !== null) {
            return data;
          }
          if (attempt < retries) {
            await new Promise((r) => setTimeout(r, delayMs));
            continue;
          }
          return null;
        }
        if (res.status === 429 && attempt < retries) {
          const retryAfterSec = Number(res.headers.get("Retry-After") || "2");
          await new Promise((r) =>
            setTimeout(r, Math.max(1000, retryAfterSec * 1000)),
          );
          continue;
        }
        if (
          attempt < retries &&
          (res.status === 502 || res.status === 503 || res.status === 504)
        ) {
          await new Promise((r) => setTimeout(r, delayMs * (attempt + 1)));
          continue;
        }
        return null;
      } catch {
        if (attempt < retries) {
          await new Promise((r) => setTimeout(r, delayMs));
          continue;
        }
        return null;
      }
    }
    return null;
  };

  const loadChatHistory = async (sessionId: string) => {
    const seq = ++historyReqSeqRef.current;
    const data = await fetchJsonWithRetry(
      `/api/chat/history?session_id=${encodeURIComponent(sessionId)}`,
    );
    if (!data || seq !== historyReqSeqRef.current) return;
    const rawLoaded: ChatMessage[] = (data.messages || []).map(
      (m: any, idx: number) => ({
        id: `${sessionId}-${m.id || idx}`,
        dbId: typeof m.id === "number" ? m.id : undefined,
        role: m.role,
        content: m.content,
        isStreaming: false,
      }),
    );
    const loaded: ChatMessage[] = [];
    for (const msg of rawLoaded) {
      const prev = loaded[loaded.length - 1];
      if (
        prev &&
        msg.role === "user" &&
        prev.role === "user" &&
        prev.content.trim() === msg.content.trim()
      ) {
        continue;
      }
      loaded.push(msg);
    }
      if (
        sessionId === currentSessionIdRef.current &&
        !isGeneratingRef.current
      ) {
        setMessages(loaded);
        const hasLoadedFiles = Object.values(projectFilesRef.current).some(
          (v) => typeof v === "string" && v.trim().length > 0,
        );
        if (!hasLoadedFiles) {
          let restoredFromMsg = false;
          for (let i = loaded.length - 1; i >= 0; i--) {
            if (loaded[i].role === "assistant" && loaded[i].content.trim()) {
              const hasClosedFileTagInHistory = /<file\s+[^>]+>[\s\S]*?<\/file>/i.test(loaded[i].content);
              if (currentProjectIdRef.current === null && !hasClosedFileTagInHistory) {
                continue;
              }
              const extracted = extractLiveWorkspaceFilesFromStream(
                loaded[i].content,
                false,
                undefined,
                { requireClosed: true, allowInference: false },
              );
              if (extracted && Object.keys(extracted).length > 0) {
                restoredFromMsg = true;
                projectFilesRef.current = extracted;
                setProjectFiles(extracted);
                const firstFile =
                  extracted["index.html"] !== undefined
                    ? "index.html"
                    : Object.keys(extracted)[0];
                activeFileNameRef.current = firstFile;
                setActiveFileName(firstFile);
                if (currentProjectIdRef.current !== null) {
                  setIsArtifactOpen(true);
                }
                break;
              }
            }
          }
          if (!restoredFromMsg && currentProjectIdRef.current === null) {
            const linkedProj = projectsRef.current.find(
              (p) =>
                (p.chat_id === sessionId || `project_${p.id}` === sessionId) &&
                p.files &&
                Object.keys(p.files).length > 0,
            );
            if (linkedProj && linkedProj.files) {
              currentProjectIdRef.current = linkedProj.id;
              setCurrentProjectId(linkedProj.id);
              setActiveProjectTitle(linkedProj.title);
              setSnapshotsCount(linkedProj.snapshots_count || 0);
              projectFilesRef.current = linkedProj.files;
              setProjectFiles(linkedProj.files);
              const firstFile =
                linkedProj.files["index.html"] !== undefined
                  ? "index.html"
                  : Object.keys(linkedProj.files)[0];
              activeFileNameRef.current = firstFile;
              setActiveFileName(firstFile);
              setIsArtifactOpen(true);
            }
          }
        }
        void reattachActiveStreamIfRunning(sessionId, loaded);
      }
    };

    const reattachActiveStreamIfRunning = async (
      sessionId: string,
      loadedMessages: ChatMessage[],
    ) => {
      if (isGeneratingRef.current || sessionId !== currentSessionIdRef.current) return;
      const status = await fetchJsonWithRetry(
        `/api/chat/stream/status?session_id=${encodeURIComponent(sessionId)}`,
        1,
      );
      if (
        !status ||
        !status.active ||
        status.done ||
        !status.client_request_id ||
        isGeneratingRef.current ||
        sessionId !== currentSessionIdRef.current
      ) {
        return;
      }

      const resumeReqId = String(status.client_request_id);
      const controller = new AbortController();
      abortControllerRef.current = controller;
      activeClientReqIdRef.current = resumeReqId;
      activeReqSessionIdRef.current = sessionId;
      isGeneratingRef.current = true;
      isSendingRef.current = true;
      turnNavRef.current = createTurnNavState();
      setIsGenerating(true);
      setIsSending(true);
      setErrorMsg(null);

      const resumeAssistantId = `asst-resume-${Date.now()}`;
      const lastLoaded = loadedMessages[loadedMessages.length - 1];
      const shouldReplaceLastDraft = Boolean(lastLoaded && lastLoaded.role === "assistant");
      const targetAsstId = shouldReplaceLastDraft ? lastLoaded.id : resumeAssistantId;
      if (!shouldReplaceLastDraft) {
        setMessages((prev) => [
          ...prev,
          {
            id: targetAsstId,
            role: "assistant",
            content: "",
            isStreaming: true,
            statusStage: "reading",
            statusMode: chatMode,
            statusDetail: "Oqimga qayta ulanilmoqda...",
            statusHistory: [
              {
                stage: "reading",
                mode: chatMode,
                detail: "Oqimga qayta ulanilmoqda...",
                status: "running",
              },
            ],
            executionTrace: initExecutionTrace(),
          },
        ]);
      } else {
        setMessages((prev) =>
          prev.map((m) =>
            m.id === targetAsstId
              ? {
                  ...m,
                  isStreaming: true,
                  pipelinePhase: undefined,
                  executionTrace: m.executionTrace ?? initExecutionTrace(),
                  ...reduceStatusStageEvent(m, {
                    stage: "reading",
                    mode: chatMode,
                    detail: "Oqimga qayta ulanilmoqda...",
                  }),
                }
              : m,
          ),
        );
      }

      let activeTrackedSession = sessionId;
      let accumulatedText = "";
      let receivedAnyContent = false;
      let lastSeq = 0;
      let streamDone = false;
      const isSameSession = () => currentSessionIdRef.current === activeTrackedSession;
      const isStale = () =>
        controller.signal.aborted ||
        activeClientReqIdRef.current !== resumeReqId ||
        !isSameSession();

      const waitResumeAbortable = (ms: number) =>
        new Promise<void>((resolve) => {
          if (controller.signal.aborted) {
            resolve();
            return;
          }
          const finish = () => {
            window.clearTimeout(t);
            controller.signal.removeEventListener("abort", finish);
            document.removeEventListener("visibilitychange", onWake);
            window.removeEventListener("online", onWake);
            resolve();
          };
          const onWake = () => {
            if (document.visibilityState === "visible" && navigator.onLine) {
              finish();
            }
          };
          const waitDuration =
            typeof document !== "undefined" &&
            (document.visibilityState === "hidden" || !navigator.onLine)
              ? Math.max(ms, 15000)
              : ms;
          const t = window.setTimeout(finish, waitDuration);
          controller.signal.addEventListener("abort", finish, { once: true });
          document.addEventListener("visibilitychange", onWake);
          window.addEventListener("online", onWake);
        });

      try {
        let consecutiveErrors = 0;
        const maxConsecutiveErrors = 12;
        while (!streamDone && !isStale()) {
          let res: Response;
          try {
            res = await fetch(
              `/api/chat/stream/resume?client_request_id=${encodeURIComponent(resumeReqId)}&session_id=${encodeURIComponent(activeTrackedSession)}&after_seq=${lastSeq}`,
              { signal: controller.signal },
            );
          } catch (netErr) {
            if (isAbortLikeError(netErr, controller.signal) || isStale()) break;
            if (typeof document === "undefined" || (document.visibilityState === "visible" && navigator.onLine)) {
              consecutiveErrors += 1;
            }
            if (consecutiveErrors > maxConsecutiveErrors) break;
            await waitResumeAbortable(Math.min(4500, 700 * Math.max(1, consecutiveErrors)));
            continue;
          }
          if (!res.ok || !res.body) {
            if (res.status === 404) break;
            consecutiveErrors += 1;
            if (consecutiveErrors > maxConsecutiveErrors) break;
            await waitResumeAbortable(Math.min(4500, 700 * consecutiveErrors));
            continue;
          }
          const reader = res.body.getReader();
          const decoder = new TextDecoder();
          let lineBuffer = "";
          let receivedInThisConn = false;
          try {
            while (!streamDone && !isStale()) {
              const { value, done } = await reader.read();
              if (done || isStale()) break;
              lineBuffer += decoder.decode(value, { stream: true });
              const parsed = parseSseBuffer(lineBuffer, false);
              lineBuffer = parsed.remainingBuffer;
              if (parsed.events.length > 0) {
                receivedInThisConn = true;
                consecutiveErrors = 0;
              }
              for (const ev of parsed.events) {
                if (isStale()) break;
                if (typeof ev._seq === "number") {
                  if (ev._seq <= lastSeq) continue;
                  lastSeq = ev._seq;
                }
                if (ev.type === "session_ready" && typeof ev.session_id === "string") {
                  void fetchSessions(false);
                  continue;
                }
                if (
                  ev.type === "live_file_update" &&
                  typeof ev.path === "string" &&
                  typeof ev.content === "string"
                ) {
                  const cleanPath = ev.path.trim().replace(/^\/+/, "");
                  if (cleanPath && projectFilesRef.current[cleanPath] !== ev.content) {
                    const mergedLive = { ...projectFilesRef.current, [cleanPath]: ev.content };
                    projectFilesRef.current = mergedLive;
                    setProjectFiles(mergedLive);
                    if (activeFileNameRef.current !== cleanPath) {
                      activeFileNameRef.current = cleanPath;
                      setActiveFileName(cleanPath);
                    }
                    const navDecision = onStreamLiveFileUpdate(
                      turnNavRef.current,
                      Boolean(ev.done),
                    );
                    turnNavRef.current = navDecision.nextState;
                    if (navDecision.shouldOpen) {
                      setIsArtifactOpen(true);
                    }
                    if (navDecision.targetTab) {
                      setArtifactTab(navDecision.targetTab);
                    }
                    setLiveStreamingFile(ev.done ? null : cleanPath);
                  }
                  continue;
                }
                if (ev.type === "project_updated" && ev.project) {
                  const updated = ev.project as {
                    id?: number;
                    title?: string;
                    snapshots_count?: number;
                    files?: Record<string, string>;
                    session_id?: string;
                  };
                  if (typeof updated.id === "number") {
                    currentProjectIdRef.current = updated.id;
                    setCurrentProjectId(updated.id);
                  }
                  if (typeof updated.title === "string") {
                    setActiveProjectTitle(updated.title);
                  }
                  setSnapshotsCount(updated.snapshots_count || 0);
                  if (updated.files) {
                    projectFilesRef.current = updated.files;
                    setProjectFiles(updated.files);
                    const hasPreviewable =
                      Boolean(updated.files["index.html"]?.trim()) ||
                      /\.(?:svg|md|csv|json|html|htm)$/i.test(activeFileNameRef.current);
                    const navDecision = onFinalProjectUpdated(
                      turnNavRef.current,
                      hasPreviewable,
                    );
                    turnNavRef.current = navDecision.nextState;
                    if (navDecision.shouldOpen) {
                      setIsArtifactOpen(true);
                    }
                    if (navDecision.targetTab) {
                      setArtifactTab(navDecision.targetTab);
                    }
                  }
                  if (updated.session_id && updated.session_id !== currentSessionIdRef.current) {
                    skipNextHistoryLoadRef.current = true;
                    activeTrackedSession = updated.session_id;
                    currentSessionIdRef.current = updated.session_id;
                    activeReqSessionIdRef.current = updated.session_id;
                    setCurrentSessionId(updated.session_id);
                  }
                  void fetchProjects(false);
                  continue;
                }

                let nextContentOverride: string | undefined;
                if (ev.type === "token" && ev.text !== undefined) {
                  if (String(ev.text).length > 0) receivedAnyContent = true;
                  accumulatedText += String(ev.text);
                  nextContentOverride = accumulatedText;
                } else if (ev.type === "replace_text" && typeof ev.text === "string") {
                  if (ev.text.trim().length > 0) receivedAnyContent = true;
                  accumulatedText = ev.text;
                  nextContentOverride = accumulatedText;
                }

                if (ev.type === "error") {
                  streamDone = true;
                  setMessages((prev) =>
                    prev.map((m) =>
                      m.id === targetAsstId
                        ? reduceSseStreamEvent(m, ev, { chatMode }).message
                        : m,
                    ),
                  );
                  break;
                }

                if (ev.type === "done") {
                  streamDone = true;
                  lastHandledDoneJobIdRef.current = resumeReqId;
                  const doneUserDbId =
                    typeof ev.user_db_id === "number" ? ev.user_db_id : undefined;
                  setMessages((prev) => {
                    const asstIdx = prev.findIndex((m) => m.id === targetAsstId);
                    let targetUserIdx = -1;
                    if (doneUserDbId !== undefined && asstIdx > 0) {
                      for (let i = asstIdx - 1; i >= 0; i -= 1) {
                        if (prev[i].role === "user") {
                          targetUserIdx = i;
                          break;
                        }
                      }
                    }
                    return prev.map((m, idx) => {
                      if (idx === targetUserIdx && doneUserDbId !== undefined) {
                        return { ...m, dbId: doneUserDbId };
                      }
                      if (m.id === targetAsstId) {
                        return reduceSseStreamEvent(m, ev, { chatMode }).message;
                      }
                      return m;
                    });
                  });
                  void fetchSessions(false);
                  void fetchProjects(false);
                  break;
                }

                setMessages((prev) =>
                  prev.map((m) =>
                    m.id === targetAsstId
                      ? reduceSseStreamEvent(m, ev, {
                          chatMode,
                          nextContent: nextContentOverride,
                        }).message
                      : m,
                  ),
                );
              }
            }
          } catch (readErr) {
            if (isAbortLikeError(readErr, controller.signal) || isStale()) break;
            if (!receivedInThisConn && (typeof document === "undefined" || (document.visibilityState === "visible" && navigator.onLine))) {
              consecutiveErrors += 1;
            }
            if (consecutiveErrors > maxConsecutiveErrors) break;
            await waitResumeAbortable(Math.min(4500, 700 * Math.max(1, consecutiveErrors)));
          } finally {
            await reader.cancel().catch(() => {});
          }
          if (!streamDone && !isStale()) {
            if (!receivedInThisConn && (typeof document === "undefined" || (document.visibilityState === "visible" && navigator.onLine))) {
              consecutiveErrors += 1;
            }
            if (consecutiveErrors > maxConsecutiveErrors) break;
            await waitResumeAbortable(Math.min(4500, 700 * Math.max(1, consecutiveErrors)));
          }
        }
      } finally {
        if (abortControllerRef.current === controller) {
          abortControllerRef.current = null;
          activeClientReqIdRef.current = null;
          activeReqSessionIdRef.current = null;
          isGeneratingRef.current = false;
          isSendingRef.current = false;
          setIsGenerating(false);
          setIsSending(false);
          if (isSameSession()) {
            setMessages((prev) =>
              prev
                .filter(
                  (m) =>
                    !(
                      m.id === targetAsstId &&
                      !shouldReplaceLastDraft &&
                      !receivedAnyContent &&
                      m.content.trim().length === 0 &&
                      (!m.agentSteps || m.agentSteps.length === 0)
                    ),
                )
                .map((m) =>
                  m.id === targetAsstId
                    ? {
                        ...m,
                        ...(m.isStreaming
                          ? reduceStatusStageEvent(m, {
                              stage: m.statusStage === "error" ? "error" : "done",
                            })
                          : {}),
                        isStreaming: false,
                        pipelinePhase: undefined,
                        pipelineMode: undefined,
                        agentSteps: finalizeRunningSteps(m.agentSteps),
                      }
                    : m,
                ),
            );
          }
        }
      }
    };

    const fetchSessions = async (
      restoreIfEmpty = false,
      queryOverride?: string,
    ) => {
      const seq = ++sessionsReqSeqRef.current;
      const qVal = queryOverride !== undefined ? queryOverride : sessionSearch;
      const url = qVal.trim()
        ? `/api/chat/sessions?q=${encodeURIComponent(qVal.trim())}`
        : "/api/chat/sessions";
      const data = await fetchJsonWithRetry(url);
      if (data && seq === sessionsReqSeqRef.current) {
        const list: ChatSessionItem[] = data.sessions || [];
        setSessions(list);
        if (restoreIfEmpty && list.length > 0 && !qVal.trim()) {
          const hasSavedProject = Boolean(
            window.localStorage.getItem("qwen_v3_last_project_id"),
          );
          if (
            !hasSavedProject &&
            !currentSessionIdRef.current.startsWith("project_")
          ) {
            if (!hadSavedSessionOnMountRef.current) {
              hadSavedSessionOnMountRef.current = true;
              setCurrentSessionId(list[0].session_id);
            }
          }
        }
      }
    };

    const fetchProjects = async (restoreLast = false) => {
      const data = await fetchJsonWithRetry("/api/projects");
      if (data) {
        const list: SavedProject[] = data.projects || [];
        setProjects(list);
        if (restoreLast && !hasRestoredProjectRef.current) {
          hasRestoredProjectRef.current = true;
          try {
            const savedProjId = window.localStorage.getItem(
              "qwen_v3_last_project_id",
            );
            const curSid = currentSessionIdRef.current;
            const match = savedProjId
              ? list.find((p) => String(p.id) === savedProjId)
              : list.find(
                  (p) =>
                    p.chat_id === curSid ||
                    p.session_id === curSid ||
                    curSid === `project_${p.id}`,
                ) ||
                (!hadSavedSessionOnMountRef.current && list.length > 0
                  ? list.find((p) => p.title !== "Yangi Loyiha") || list[0]
                  : undefined);
            if (match) {
              const savedFile =
                window.localStorage.getItem("qwen_v3_active_file") || undefined;
              handleOpenProjectInStudio(match, savedFile);
            } else if (savedProjId) {
              window.localStorage.removeItem("qwen_v3_last_project_id");
              window.localStorage.removeItem("qwen_v3_active_file");
            }
          } catch {
            // ignore
          }
        }
      }
    };

  const lastStandardThinkModeRef = useRef<ThinkMode>("auto");

  useEffect(() => {
    try {
      window.localStorage.setItem("qwen_v3_think_mode", thinkMode);
      if (chatMode === "standard") {
        lastStandardThinkModeRef.current = thinkMode;
        window.localStorage.setItem("behrubekai_standard_think_mode", thinkMode);
      }
    } catch {
      // ignore
    }
  }, [thinkMode, chatMode]);

  useEffect(() => {
    try {
      const savedStd = window.localStorage.getItem("behrubekai_standard_think_mode");
      if (savedStd === "auto" || savedStd === "on" || savedStd === "off") {
        lastStandardThinkModeRef.current = savedStd;
      }
    } catch {
      // ignore
    }
  }, []);

  const handleChangeThinkMode = (nextMode: ThinkMode) => {
    if (chatMode === "fast") return;
    hasExplicitLocalChatModeRef.current = true;
    const safeMode = normalizeThinkMode(nextMode);
    setThinkMode(safeMode);
    if (chatMode === "standard") {
      lastStandardThinkModeRef.current = safeMode;
    }
    try {
      window.localStorage.setItem("qwen_v3_think_mode", safeMode);
      if (chatMode === "standard") {
        window.localStorage.setItem("behrubekai_standard_think_mode", safeMode);
      }
    } catch {
      // ignore
    }
    void fetch("/api/settings/think-mode", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ think_mode: safeMode }),
    }).catch(() => {
      // ignore offline save error
    });
  };

  const handleChangeChatMode = (nextMode: ChatRunMode) => {
    hasExplicitLocalChatModeRef.current = true;
    const safeChatMode = normalizeChatRunMode(nextMode);
    if (chatMode === "standard") {
      lastStandardThinkModeRef.current = thinkMode;
    }
    setChatMode(safeChatMode);
    const syncedThinkMode: ThinkMode =
      safeChatMode === "fast"
        ? "off"
        : safeChatMode === "think"
          ? "on"
          : normalizeThinkMode(lastStandardThinkModeRef.current || chatModeToThinkMode("standard"));
    setThinkMode(syncedThinkMode);
    try {
      window.localStorage.setItem("behrubekai_chat_mode", safeChatMode);
      window.localStorage.setItem("qwen_v3_think_mode", syncedThinkMode);
    } catch {
      // ignore
    }
    void fetch("/api/settings/think-mode", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ think_mode: syncedThinkMode }),
    }).catch(() => {
      // ignore offline save error
    });
  };

  useEffect(() => {
    try {
      window.localStorage.setItem("qwen_v3_temperature", temperature.toFixed(2));
    } catch {
      // ignore
    }
  }, [temperature]);

  useEffect(() => {
    return () => {
      if (tempSaveTimerRef.current !== null) {
        window.clearTimeout(tempSaveTimerRef.current);
      }
    };
  }, []);

  const handleChangeTemperature = (nextVal: number) => {
    const safeTemp = normalizeTemperature(nextVal);
    setTemperature(safeTemp);
    try {
      window.localStorage.setItem(
        TEMPERATURE_SCHEMA_KEY,
        TEMPERATURE_SCHEMA_VERSION,
      );
      window.localStorage.setItem("qwen_v3_temperature", safeTemp.toFixed(2));
    } catch {
      // ignore
    }
    if (tempSaveTimerRef.current !== null) {
      window.clearTimeout(tempSaveTimerRef.current);
    }
    tempSaveTimerRef.current = window.setTimeout(() => {
      void fetch("/api/settings/temperature", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ temperature: safeTemp }),
      }).catch(() => {
        // ignore offline save error
      });
    }, 250);
  };

  const fetchUserProfile = async () => {
    const data = await fetchJsonWithRetry("/api/profile", 2, 1000);
    if (data?.profile) {
      setUserProfile({
        ...EMPTY_USER_PROFILE,
        ...data.profile,
      });
    }
  };

  useEffect(() => {
    fetchSessions(true);
    fetchProjects(true);
    void fetchUserProfile();
  }, []);

  useEffect(() => {
    let active = true;
    let intervalId: number | null = null;

    const stopPolling = () => {
      if (intervalId !== null) {
        window.clearInterval(intervalId);
        intervalId = null;
      }
    };

    const pollModelReady = async () => {
      if (!active) return;
      try {
        const res = await fetch("/api/status");
        if (!active) return;
        if (res.ok) {
          const data = await safeParseJson(res);
          if (!active || !data) return;
          if (
            data.think_mode === "auto" ||
            data.think_mode === "on" ||
            data.think_mode === "off"
          ) {
            if (!hasExplicitLocalChatModeRef.current) {
              const serverThinkMode: ThinkMode = data.think_mode;
              const syncedChatMode: ChatRunMode =
                serverThinkMode === "off"
                  ? "fast"
                  : serverThinkMode === "on"
                    ? "think"
                    : "standard";
              hasExplicitLocalChatModeRef.current = true;
              setChatMode(syncedChatMode);
              setThinkMode(serverThinkMode);
            }
          }
          if (typeof data.temperature === "number" && Number.isFinite(data.temperature)) {
            setTemperature((prev) => {
              try {
                const schema = window.localStorage.getItem(TEMPERATURE_SCHEMA_KEY);
                const localSaved = window.localStorage.getItem("qwen_v3_temperature");
                if (
                  schema === TEMPERATURE_SCHEMA_VERSION &&
                  localSaved !== null &&
                  Number.isFinite(Number(localSaved))
                ) {
                  return prev;
                }
              } catch {
                // ignore
              }
              return normalizeTemperature(data.temperature);
            });
          }
          if (data.status === "ready") {
            setModelBootNotice(null);
            stopPolling();
            return;
          }
          if (data.status === "error") {
            setModelBootNotice(
              `Model yuklanishida xatolik: ${data.error || "noma'lum xato"}`,
            );
            stopPolling();
            return;
          }
          if (data.is_downloading) {
            const pct =
              typeof data.download_percent === "number"
                ? `${Math.round(data.download_percent)}%`
                : "";
            const mbInfo =
              data.download_mb_total > 0
                ? ` (${Math.round(data.download_mb_done || 0)}/${Math.round(data.download_mb_total)} MB)`
                : "";
            setModelBootNotice(
              `Qwen3.5-2B modeli yuklab olinmoqda${pct ? ` — ${pct}` : ""}${mbInfo}...`,
            );
          } else {
            setModelBootNotice("Qwen3.5-2B modeli xotiraga yuklanmoqda...");
          }
        }
      } catch {
        // backend hali ishga tushmoqda
      }
    };

    intervalId = window.setInterval(pollModelReady, 2000);
    pollModelReady();
    return () => {
      active = false;
      stopPolling();
    };
  }, []);

  useEffect(() => {
    const isInitialRun = isFirstSessionEffectRef.current;
    isFirstSessionEffectRef.current = false;
    try {
      if (!currentSessionId.startsWith("project_")) {
        window.localStorage.setItem("qwen_v3_session_id", currentSessionId);
      }
    } catch {
      // ignore
    }
    if (skipNextHistoryLoadRef.current) {
      skipNextHistoryLoadRef.current = false;
      return;
    }
    // Skip redundant history fetch for a brand-new generated session ID before fetchSessions(true) restores the latest saved session
    if (isInitialRun && !hadSavedSessionOnMountRef.current) {
      return;
    }
    loadChatHistory(currentSessionId);
  }, [currentSessionId]);

  useEffect(() => {
    let lastWakeCheckTs = 0;
    const handleTabResume = async () => {
      if (document.visibilityState === "hidden") return;
      const now = Date.now();
      if (now - lastWakeCheckTs < 1500) return;
      lastWakeCheckTs = now;
      const sid = currentSessionIdRef.current;
      if (!sid || isGeneratingRef.current) return;
      const status = await fetchJsonWithRetry(
        `/api/chat/stream/status?session_id=${encodeURIComponent(sid)}`,
        1,
      );
      if (sid !== currentSessionIdRef.current || isGeneratingRef.current) return;
      if (status && status.active && !status.done && status.client_request_id) {
        void reattachActiveStreamIfRunning(sid, messagesRef.current);
      } else if (
        status &&
        status.done &&
        status.client_request_id &&
        String(status.client_request_id) !== lastHandledDoneJobIdRef.current
      ) {
        // Model fonda tugatgan bo'lsa tarix va loyihalarni faqat bir marta yangilaymiz
        lastHandledDoneJobIdRef.current = String(status.client_request_id);
        void fetchProjects(false);
        void fetchSessions(false);
        void loadChatHistory(sid);
      }
    };
    const onVisibility = () => {
      if (document.visibilityState === "visible") {
        void handleTabResume();
      }
    };
    const onOnline = () => {
      void handleTabResume();
    };
    document.addEventListener("visibilitychange", onVisibility);
    window.addEventListener("online", onOnline);
    return () => {
      document.removeEventListener("visibilitychange", onVisibility);
      window.removeEventListener("online", onOnline);
    };
  }, []);

  useEffect(() => {
    try {
      if (currentProjectId !== null && activeFileName) {
        window.localStorage.setItem("qwen_v3_active_file", activeFileName);
      }
    } catch {
      // ignore
    }
  }, [currentProjectId, activeFileName]);

  const formatNowTime = () =>
    new Date().toLocaleTimeString([], {
      hour12: false,
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit",
    });

  useEffect(() => {
    const handlePreviewMessage = (event: MessageEvent) => {
      if (isGeneratingRef.current) return;
      if (event.origin !== "null" && event.origin !== window.location.origin) return;
      if (!event.data || typeof event.data !== "object") return;
      if (
        event.data.type === "preview_runtime_error" &&
        typeof event.data.message === "string"
      ) {
        const msg = event.data.message.trim().slice(0, 600);
        if (msg && !msg.includes("ResizeObserver")) {
          const lineNum =
            typeof event.data.line === "number" && Number.isFinite(event.data.line)
              ? event.data.line
              : undefined;
          const fileName =
            typeof event.data.file === "string" && event.data.file.trim()
              ? event.data.file.trim()
              : undefined;
          const kindLabel =
            typeof event.data.kind === "string" && event.data.kind.trim()
              ? event.data.kind.trim()
              : "runtime";
          const formattedMsg =
            kindLabel !== "error" && !msg.toLowerCase().includes(kindLabel.toLowerCase())
              ? `[${kindLabel}] ${msg}`
              : msg;
          const errSig = `${formattedMsg}|${lineNum ?? ""}`;
          const nowTs = Date.now();
          if (
            lastPreviewErrRef.current &&
            lastPreviewErrRef.current.sig === errSig &&
            nowTs - lastPreviewErrRef.current.ts < 350
          ) {
            return;
          }
          lastPreviewErrRef.current = { sig: errSig, ts: nowTs };
          setTerminalEntries((prev) => [
            ...prev.slice(-99),
            {
              id: `prev-err-${nowTs}-${Math.random()}`,
              kind: "error",
              source: "Preview",
              file: fileName,
              line: lineNum,
              text: formattedMsg,
              timestamp: formatNowTime(),
            },
          ]);
          setIsTerminalOpen(true);
        }
      } else if (
        event.data.type === "preview_console" &&
        typeof event.data.text === "string"
      ) {
        const lvl =
          event.data.level === "warn"
            ? "warn"
            : event.data.level === "error"
              ? "error"
              : "output";
        const text = event.data.text.trim();
        if (text) {
          if (lvl === "error") {
            const nowTs = Date.now();
            if (
              lastPreviewErrRef.current &&
              lastPreviewErrRef.current.sig === text &&
              nowTs - lastPreviewErrRef.current.ts < 350
            ) {
              return;
            }
            lastPreviewErrRef.current = { sig: text, ts: nowTs };
          }
          setTerminalEntries((prev) => [
            ...prev.slice(-99),
            {
              id: `prev-log-${Date.now()}-${Math.random()}`,
              kind: lvl,
              source: "Preview",
              text,
              timestamp: formatNowTime(),
            },
          ]);
          if (lvl === "error") {
            setIsTerminalOpen(true);
          }
        }
      } else if (
        event.data.type === "preview_dom_report" &&
        event.data.report
      ) {
        const normalizedReport = normalizePreviewDomReport(event.data.report);
        if (normalizedReport) {
          const prev = previewDomReportRef.current;
          const prevSig = prev ? JSON.stringify({ ...prev, checkedAt: 0 }) : "";
          const nextSig = JSON.stringify({ ...normalizedReport, checkedAt: 0 });
          if (prevSig !== nextSig) {
            previewDomReportRef.current = normalizedReport;
            setPreviewDomReport(normalizedReport);
          }
        }
      }
    };
    window.addEventListener("message", handlePreviewMessage);
    return () => window.removeEventListener("message", handlePreviewMessage);
  }, []);

  const previewIssues = useMemo(() => {
    const runtimeErrors = terminalEntries
      .filter((e) => e.source === "Preview" && e.kind === "error")
      .map((e) => ({ text: e.text, line: e.line }));
    return mergePreviewIssues(previewDomReport, runtimeErrors);
  }, [previewDomReport, terminalEntries]);

  const wasGeneratingRef = useRef<boolean>(false);
  useEffect(() => {
    if (wasGeneratingRef.current && !isGenerating) {
      lastPreviewErrRef.current = null;
      setLiveStreamingFile(null);
      setPreviewDomReport(null);
      setTerminalEntries((prev) =>
        prev.filter((entry) => entry.source !== "Preview"),
      );
    }
    wasGeneratingRef.current = isGenerating;
  }, [isGenerating]);

  useEffect(() => {
    const el = chatInputRef.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 140)}px`;
  }, [input]);

  useEffect(() => {
    const container = chatScrollRef.current;
    if (!container || messages.length === 0) return;
    const distanceFromBottom =
      container.scrollHeight - container.scrollTop - container.clientHeight;
    if (distanceFromBottom < 220 || !isGenerating) {
      container.scrollTop = container.scrollHeight;
    }
  }, [messages, isGenerating]);

  // Faqat lokal brauzer SSE ulanishini uzadi — backenddagi LLM generatsiyani o'ldirmaydi!
  // Chat almashtirish, yangi chat ochish yoki sahifa qayta yuklanganda eski javob fonda xavfsiz tugallanadi.
  const detachActiveStreamOnly = () => {
    activeClientReqIdRef.current = null;
    activeReqSessionIdRef.current = null;
    if (abortControllerRef.current) {
      abortControllerRef.current.abort();
      abortControllerRef.current = null;
    }
    isGeneratingRef.current = false;
    isSendingRef.current = false;
    setIsGenerating(false);
    setIsSending(false);
  };

  // Faqat foydalanuvchi aniq "To'xtatish" (Stop) tugmasini bosganda yoki faol chat/loyihani o'chirganda
  // backendga `/api/chat/stop` yuborib generatsiyani to'xtatadi.
  const stopGenerationSync = (sessionIdOverride?: string) => {
    const reqIdToStop = activeClientReqIdRef.current;
    const reqSessionToStop = activeReqSessionIdRef.current;
    const hadActive = Boolean(
      reqIdToStop || abortControllerRef.current || isGeneratingRef.current,
    );
    detachActiveStreamOnly();
    setMessages((prev) =>
      prev
        .filter((m) => !(m.isStreaming && m.content.trim().length === 0))
        .map((m) =>
          m.isStreaming || m.pipelinePhase || m.agentSteps?.some((s) => s.status === "running")
            ? {
                ...m,
                ...reduceStatusStageEvent(m, { stage: "done", detail: "To'xtatildi" }),
                isStreaming: false,
                pipelinePhase: undefined,
                pipelineMode: undefined,
                agentSteps: finalizeRunningSteps(m.agentSteps),
              }
            : m,
        ),
    );
    if (hadActive) {
      const targetSid =
        sessionIdOverride || reqSessionToStop || currentSessionIdRef.current;
      void fetch("/api/chat/stop", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        keepalive: true,
        body: JSON.stringify({
          ...(reqIdToStop ? { client_request_id: reqIdToStop } : {}),
          session_id: targetSid,
        }),
      }).catch(() => {});
    }
  };

  useEffect(() => {
    return () => {
      // Unmount paytida faqat lokal SSE reader yopiladi; backend generatsiyasi o'chirilmaydi
      if (abortControllerRef.current) {
        abortControllerRef.current.abort();
        abortControllerRef.current = null;
      }
    };
  }, []);

  const handleStopGeneration = async () => {
    stopGenerationSync();
  };

  const handleNewChat = () => {
    detachActiveStreamOnly();
    const newId = `chat-${Date.now()}`;
    currentSessionIdRef.current = newId;
    setCurrentSessionId(newId);
    setMessages([]);
    setErrorMsg(null);
    currentProjectIdRef.current = null;
    setCurrentProjectId(null);
    setActiveProjectTitle("Yangi Loyiha");
    const emptyFiles: Record<string, string> = {};
    projectFilesRef.current = emptyFiles;
    setProjectFiles(emptyFiles);
    activeFileNameRef.current = "index.html";
    setActiveFileName("index.html");
    try {
      window.localStorage.removeItem("qwen_v3_last_project_id");
      window.localStorage.removeItem("qwen_v3_active_file");
    } catch {
      // ignore
    }
    setDiagnostics([]);
    setTerminalEntries([]);
    setPreviewDomReport(null);
    setLiveStreamingFile(null);
    setEmptyFolders([]);
    setIsTerminalOpen(false);
    codeOutputModeRef.current = "chat";
    setCodeOutputMode("chat");
    closeWorkspace();
    if (isMobile) {
      setIsSidebarOpen(false);
    }
  };

  const handleSelectCodeMode = () => {
    codeOutputModeRef.current = "workspace";
    setCodeOutputMode("workspace");
    turnNavRef.current = onUserOpenWorkspace(
      turnNavRef.current,
      "code",
      isGeneratingRef.current,
    );
    setIsArtifactOpen(true);
    setArtifactTab("code");
    if (isMobile) {
      setIsSidebarOpen(false);
    }
  };

  const handleOpenProjectInStudio = (
    proj: SavedProject,
    preferredFile?: string,
  ) => {
    codeOutputModeRef.current = "workspace";
    setCodeOutputMode("workspace");
    setPreviewDomReport(null);
    const targetProjSession = proj.session_id || proj.chat_id || `project_${proj.id}`;
    if (
      proj.id === currentProjectIdRef.current ||
      targetProjSession === currentSessionIdRef.current
    ) {
      setIsArtifactOpen(true);
      if (preferredFile && projectFilesRef.current[preferredFile] !== undefined) {
        activeFileNameRef.current = preferredFile;
        setActiveFileName(preferredFile);
      }
      if (isMobile) {
        setIsSidebarOpen(false);
      }
      return;
    }
    detachActiveStreamOnly();
    setErrorMsg(null);
    setEmptyFolders([]);
    currentProjectIdRef.current = proj.id;
    setCurrentProjectId(proj.id);
    setActiveProjectTitle(proj.title);
    setSnapshotsCount(proj.snapshots_count || 0);
    const files = proj.files || (proj.code_content?.trim() ? { "index.html": proj.code_content } : {});
    projectFilesRef.current = files;
    setProjectFiles(files);
    setDiagnostics([]);
    setTerminalEntries([]);
    const nextActiveFile =
      preferredFile && files[preferredFile] !== undefined
        ? preferredFile
        : files["index.html"] !== undefined
          ? "index.html"
          : Object.keys(files)[0] || "index.html";
    activeFileNameRef.current = nextActiveFile;
    setActiveFileName(nextActiveFile);
    setIsArtifactOpen(true);
    const hasRenderablePreview =
      Boolean(files["index.html"]?.trim()) ||
      /\.(?:svg|md|csv|json|html|htm)$/i.test(nextActiveFile) ||
      Object.keys(files).length === 0;
    setArtifactTab(hasRenderablePreview ? "preview" : "code");
    const projSession = proj.session_id || proj.chat_id || `project_${proj.id}`;
    currentSessionIdRef.current = projSession;
    setCurrentSessionId(projSession);
    try {
      window.localStorage.setItem("qwen_v3_last_project_id", String(proj.id));
      window.localStorage.setItem("qwen_v3_active_file", nextActiveFile);
    } catch {
      // ignore
    }
    if (isMobile) {
      setIsSidebarOpen(false);
    }
  };

  const handleCreateProjectSubmit = async (e?: React.FormEvent) => {
    if (e) e.preventDefault();
    if (isCreatingProject) return;
    const title = newProjectName.trim() || `Loyiha ${projects.length + 1}`;
    const desc = newProjectDesc.trim();
    const initialFiles: Record<string, string> = {};

    setIsCreatingProject(true);
    setErrorMsg(null);
    try {
      const result = await fetchMutationJson<any>("/api/projects", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          title,
          category: "web_app",
          files: initialFiles,
          description: desc,
        }),
      });
      if (!result.ok) {
        setErrorMsg(result.error || `Loyiha yaratishda xatolik (${result.status}).`);
        return;
      }
      const data = result.data;
      setIsNewProjectModalOpen(false);
      setNewProjectName("");
      setNewProjectDesc("");
      await fetchProjects();
      if (data?.project) {
        skipNextHistoryLoadRef.current = true;
        handleOpenProjectInStudio(data.project);
        const projSession = `project_${data.project.id}`;
        setMessages([]);
        const kickPrompt = desc
          ? `«${title}» loyihasi uchun (${desc}) to'liq ishlaydigan index.html, style.css va app.js kodlarini yozib ber.`
          : `«${title}» veb-loyihasi uchun to'liq ishlaydigan index.html, style.css va app.js kodlarini yozib ber.`;
        setTimeout(() => {
          handleSendMessage(
            kickPrompt,
            false,
            projSession,
            data.project.id,
            [],
          );
        }, 80);
      }
    } catch {
      setErrorMsg("Loyiha yaratishda server bilan aloqa uzildi.");
    } finally {
      setIsCreatingProject(false);
    }
  };

  const handleRenameProject = async (newTitle: string) => {
    const trimmed = newTitle.trim();
    if (!trimmed || !currentProjectId) {
      setIsEditingTitle(false);
      return;
    }
    try {
      const result = await fetchMutationJson<any>("/api/projects/rename", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ id: currentProjectId, title: trimmed }),
      });
      if (result.ok) {
        const data = result.data;
        if (data?.project) {
          setActiveProjectTitle(data.project.title);
        }
        setIsEditingTitle(false);
        fetchProjects();
        setSaveToast("Nomi yangilandi");
        setTimeout(() => setSaveToast(null), 2000);
      } else {
        setIsEditingTitle(false);
        setErrorMsg(result.error || `Loyiha nomini o'zgartirishda xatolik (${result.status}).`);
      }
    } catch {
      setIsEditingTitle(false);
      setErrorMsg("Loyiha nomini o'zgartirib bo'lmadi.");
    }
  };

  const handleDeleteProject = async (id: number, e: React.MouseEvent) => {
    e.stopPropagation();
    const targetProj = projects.find((p) => p.id === id);
    const linkedChatId = targetProj?.chat_id;
    const isActiveLinked =
      currentProjectId === id ||
      currentSessionId === `project_${id}` ||
      (linkedChatId ? currentSessionId === linkedChatId : false) ||
      activeReqSessionIdRef.current === `project_${id}` ||
      (linkedChatId ? activeReqSessionIdRef.current === linkedChatId : false);
    if (isActiveLinked) {
      stopGenerationSync(`project_${id}`);
    }
    try {
      const result = await fetchMutationJson<any>(`/api/projects?id=${id}`, {
        method: "DELETE",
      });
      if (result.ok) {
        if (isActiveLinked) {
          handleNewChat();
        }
        await Promise.all([fetchProjects(), fetchSessions(false)]);
      } else {
        setErrorMsg(result.error || `Loyihani o'chirishda xatolik (${result.status}).`);
      }
    } catch {
      setErrorMsg("Loyihani o'chirishda server bilan aloqa uzildi.");
    }
  };

  const handleDeleteSession = async (targetId: string, e: React.MouseEvent) => {
    e.stopPropagation();
    if (
      targetId === currentSessionId ||
      targetId === activeReqSessionIdRef.current
    ) {
      stopGenerationSync(targetId);
    }
    try {
      const result = await fetchMutationJson<any>(
        `/api/chat/history?session_id=${encodeURIComponent(targetId)}`,
        {
          method: "DELETE",
        },
      );
      if (!result.ok) {
        setErrorMsg(result.error || `Suhbatni o'chirishda xatolik (${result.status}).`);
        return;
      }
      if (targetId === currentSessionId) {
        handleNewChat();
      } else {
        await fetchSessions(false);
      }
    } catch {
      setErrorMsg("Suhbatni o'chirishda server bilan aloqa uzildi.");
    }
  };

  const handleSaveFiles = async (
    overrideFiles?: Record<string, string>,
    toastLabel = "Avto-saqlandi",
  ): Promise<number | null> => {
    const filesToSave = overrideFiles || projectFilesRef.current;
    try {
      const result = await fetchMutationJson<any>("/api/projects", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          id: currentProjectIdRef.current || undefined,
          title: activeProjectTitle,
          category: "web_app",
          files: filesToSave,
          session_id: currentSessionIdRef.current,
          skip_verify: true,
        }),
      });
      if (result.ok) {
        const data = result.data;
        const savedId: number | null =
          data?.project?.id ?? currentProjectIdRef.current;
        if (data?.project) {
          currentProjectIdRef.current = data.project.id;
          setCurrentProjectId(data.project.id);
          setActiveProjectTitle(data.project.title);
          setSnapshotsCount(data.project.snapshots_count || 0);
          if (
            !isGeneratingRef.current &&
            data.project.session_id &&
            data.project.session_id !== currentSessionIdRef.current
          ) {
            skipNextHistoryLoadRef.current = true;
            currentSessionIdRef.current = data.project.session_id;
            setCurrentSessionId(data.project.session_id);
            void fetchSessions(false);
          }
          try {
            window.localStorage.setItem(
              "qwen_v3_last_project_id",
              String(data.project.id),
            );
          } catch {
            // ignore
          }
        }
        setSaveToast(toastLabel);
        setTimeout(() => setSaveToast(null), 1600);
        fetchProjects();
        return savedId;
      } else {
        setErrorMsg(result.error || `Fayllarni saqlashda xatolik (${result.status}).`);
      }
    } catch {
      setErrorMsg("Fayllarni saqlashda server bilan aloqa uzildi.");
    }
    return null;
  };

  const flushPendingAutoSave = async (): Promise<void> => {
    if (autoSaveTimerRef.current) {
      window.clearTimeout(autoSaveTimerRef.current);
      autoSaveTimerRef.current = null;
      await handleSaveFiles(projectFilesRef.current);
    }
  };

  const handleSaveCodeBlockToWorkspace = (fileName: string, code: string) => {
    const cleanName = fileName.trim().replace(/^\.?\//, "") || "script.js";
    const nextFiles = {
      ...projectFilesRef.current,
      [cleanName]: code,
    };
    projectFilesRef.current = nextFiles;
    setProjectFiles(nextFiles);
    activeFileNameRef.current = cleanName;
    setActiveFileName(cleanName);
    codeOutputModeRef.current = "workspace";
    setCodeOutputMode("workspace");
    setIsArtifactOpen(true);
    setArtifactTab("code");
    if (autoSaveTimerRef.current) {
      window.clearTimeout(autoSaveTimerRef.current);
      autoSaveTimerRef.current = null;
    }
    void handleSaveFiles(nextFiles, `${cleanName} saqlandi`);
  };

  const handleCodeEditorChange = (fileName: string, newCode: string) => {
    const nextFiles = {
      ...projectFilesRef.current,
      [fileName]: newCode,
    };
    projectFilesRef.current = nextFiles;
    setProjectFiles(nextFiles);
    if (autoSaveTimerRef.current) {
      window.clearTimeout(autoSaveTimerRef.current);
    }
    autoSaveTimerRef.current = window.setTimeout(() => {
      autoSaveTimerRef.current = null;
      handleSaveFiles(nextFiles);
    }, 650);
  };

  const handleCreateWorkspaceFile = (fileName: string) => {
    const currentFiles = projectFilesRef.current;
    if (currentFiles[fileName] !== undefined) {
      activeFileNameRef.current = fileName;
      setActiveFileName(fileName);
      return;
    }
    const low = fileName.toLowerCase();
    const starter = low.endsWith(".json")
      ? "{\n  \n}\n"
      : low.endsWith(".css")
        ? `/* ${fileName} */\n`
        : low.endsWith(".py")
          ? `# ${fileName}\n`
          : low.endsWith(".md")
            ? `# ${fileName}\n`
            : low.endsWith(".js") || low.endsWith(".ts")
              ? `// ${fileName}\n`
              : "";
    const nextFiles = {
      ...currentFiles,
      [fileName]: starter,
    };
    projectFilesRef.current = nextFiles;
    setProjectFiles(nextFiles);
    setEmptyFolders((prev) =>
      prev.filter((folder) => !fileName.startsWith(`${folder}/`)),
    );
    activeFileNameRef.current = fileName;
    setActiveFileName(fileName);
    handleSaveFiles(nextFiles);
  };

  const handleRenameWorkspaceFile = (oldName: string, newName: string) => {
    if (oldName === "index.html" || oldName === newName) return;
    if (!isValidWorkspacePath(newName)) {
      setErrorMsg("Yaroqsiz fayl nomi yoki yo'li.");
      return;
    }
    const currentFiles = projectFilesRef.current;
    if (currentFiles[newName] !== undefined) {
      setSaveToast("Bunday nomli fayl mavjud");
      setTimeout(() => setSaveToast(null), 1800);
      return;
    }
    const nextFiles: Record<string, string> = {};
    for (const [k, v] of Object.entries(currentFiles)) {
      nextFiles[k === oldName ? newName : k] = v;
    }
    projectFilesRef.current = nextFiles;
    setProjectFiles(nextFiles);
    setEmptyFolders((prev) =>
      prev.filter((folder) => !newName.startsWith(`${folder}/`)),
    );
    if (activeFileNameRef.current === oldName) {
      activeFileNameRef.current = newName;
      setActiveFileName(newName);
    }
    handleSaveFiles(nextFiles);
  };

  const handleDeleteWorkspaceFile = (fileName: string) => {
    if (fileName === "index.html") {
      return;
    }
    const nextFiles = { ...projectFilesRef.current };
    delete nextFiles[fileName];
    projectFilesRef.current = nextFiles;
    setProjectFiles(nextFiles);
    if (activeFileNameRef.current === fileName) {
      const nextActive = Object.keys(nextFiles)[0] || "index.html";
      activeFileNameRef.current = nextActive;
      setActiveFileName(nextActive);
    }
    handleSaveFiles(nextFiles);
  };

  const handleCreateWorkspaceFolder = (folderPath: string) => {
    const clean = folderPath.trim().replace(/\\/g, "/").replace(/^\/+|\/+$/g, "");
    if (!isValidWorkspaceFolderPath(clean)) {
      setErrorMsg("Yaroqsiz papka yo'li (masalan: masalalar yoki src/utils).");
      return;
    }
    const alreadyHasFiles = Object.keys(projectFilesRef.current).some((k) =>
      k.startsWith(`${clean}/`),
    );
    if (!alreadyHasFiles) {
      setEmptyFolders((prev) => (prev.includes(clean) ? prev : [...prev, clean]));
    }
    setSaveToast(`${clean}/ papkasi yaratildi`);
    setTimeout(() => setSaveToast(null), 1600);
  };

  const handleRenameWorkspaceFolder = (oldPath: string, newPath: string) => {
    const oldClean = oldPath.trim().replace(/\\/g, "/").replace(/^\/+|\/+$/g, "");
    const newClean = newPath.trim().replace(/\\/g, "/").replace(/^\/+|\/+$/g, "");
    if (!oldClean || oldClean === newClean) return;
    if (!isValidWorkspaceFolderPath(newClean)) {
      setErrorMsg("Yaroqsiz yangi papka nomi.");
      return;
    }
    const currentFiles = projectFilesRef.current;
    const prefix = `${oldClean}/`;
    const newPrefix = `${newClean}/`;
    const nextFiles: Record<string, string> = {};
    let movedCount = 0;

    for (const [k, v] of Object.entries(currentFiles)) {
      if (k.startsWith(prefix)) {
        const targetKey = `${newPrefix}${k.slice(prefix.length)}`;
        if (currentFiles[targetKey] !== undefined && !targetKey.startsWith(prefix)) {
          setErrorMsg(`"${targetKey}" allaqachon mavjud.`);
          return;
        }
        nextFiles[targetKey] = v;
        movedCount += 1;
      } else {
        nextFiles[k] = v;
      }
    }

    setEmptyFolders((prev) =>
      prev.map((folder) => {
        if (folder === oldClean) return newClean;
        if (folder.startsWith(prefix)) return `${newPrefix}${folder.slice(prefix.length)}`;
        return folder;
      }),
    );

    if (movedCount > 0) {
      projectFilesRef.current = nextFiles;
      setProjectFiles(nextFiles);
      if (activeFileNameRef.current.startsWith(prefix)) {
        const nextActive = `${newPrefix}${activeFileNameRef.current.slice(prefix.length)}`;
        activeFileNameRef.current = nextActive;
        setActiveFileName(nextActive);
      }
      handleSaveFiles(nextFiles, "Papka nomi yangilandi");
    } else {
      setSaveToast("Papka nomi yangilandi");
      setTimeout(() => setSaveToast(null), 1600);
    }
  };

  const handleDeleteWorkspaceFolder = (folderPath: string) => {
    const clean = folderPath.trim().replace(/\\/g, "/").replace(/^\/+|\/+$/g, "");
    if (!clean) return;
    const prefix = `${clean}/`;
    const nextFiles = { ...projectFilesRef.current };
    let removedCount = 0;
    for (const key of Object.keys(nextFiles)) {
      if (key.startsWith(prefix)) {
        delete nextFiles[key];
        removedCount += 1;
      }
    }
    setEmptyFolders((prev) =>
      prev.filter((folder) => folder !== clean && !folder.startsWith(prefix)),
    );
    if (removedCount > 0) {
      projectFilesRef.current = nextFiles;
      setProjectFiles(nextFiles);
      if (activeFileNameRef.current.startsWith(prefix)) {
        const nextActive = Object.keys(nextFiles)[0] || "index.html";
        activeFileNameRef.current = nextActive;
        setActiveFileName(nextActive);
      }
      handleSaveFiles(nextFiles, "Papka o'chirildi");
    } else {
      setSaveToast("Papka o'chirildi");
      setTimeout(() => setSaveToast(null), 1600);
    }
  };

  const handleDownloadSingleFile = (fileName: string) => {
    const content = projectFilesRef.current[fileName];
    if (content === undefined) return;
    const blob = new Blob([content], { type: "text/plain;charset=utf-8" });
    const blobUrl = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = blobUrl;
    const baseName = fileName.split("/").pop() || "file.txt";
    link.download = baseName;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    window.setTimeout(() => URL.revokeObjectURL(blobUrl), 1000);
  };

  const handleUploadWorkspaceFiles = async (fileList: FileList | File[]) => {
    const rawFiles = Array.from(fileList || []);
    if (rawFiles.length === 0 || isUploadingFiles) return;

    const getRelPath = (file: File) => {
      const withRel = file as File & { webkitRelativePath?: string };
      const raw = (withRel.webkitRelativePath || file.name || "").trim().replace(/\\/g, "/");
      return raw.replace(/^\.\//, "").replace(/^\/+/, "");
    };

    const candidates = rawFiles.map((f) => ({
      name: getRelPath(f),
      size: f.size,
    }));
    const { validIndices, rejected } = validateWorkspaceUploadEntries(candidates);

    if (validIndices.length === 0) {
      setErrorMsg(
        rejected[0]
          ? `${rejected[0].name}: ${rejected[0].reason}`
          : "Yuklash uchun yaroqli fayl topilmadi.",
      );
      return;
    }

    setIsUploadingFiles(true);
    setErrorMsg(null);
    try {
      const items: Array<{
        path: string;
        content?: string;
        content_base64?: string;
        is_zip?: boolean;
      }> = [];

      for (const idx of validIndices) {
        const file = rawFiles[idx];
        const relPath = candidates[idx].name;
        const isZip = relPath.toLowerCase().endsWith(".zip");
        if (isZip) {
          const bytes = new Uint8Array(await file.arrayBuffer());
          let binary = "";
          for (let i = 0; i < bytes.length; i += 0x8000) {
            binary += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
          }
          items.push({
            path: relPath,
            content_base64: btoa(binary),
            is_zip: true,
          });
        } else {
          const textContent = await file.text();
          items.push({
            path: relPath,
            content: textContent,
            is_zip: false,
          });
        }
      }

      const result = await fetchMutationJson<any>("/api/projects/upload", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          project_id: currentProjectIdRef.current || undefined,
          title: currentProjectIdRef.current ? activeProjectTitle : "Yuklangan Loyiha",
          session_id: currentSessionIdRef.current,
          items,
        }),
      });

      if (!result.ok || !result.data?.project) {
        setErrorMsg(result.error || "Fayllarni import qilishda xatolik yuz berdi.");
        return;
      }

      const data = result.data;
      const savedProj = data.project;
      const updatedFiles: Record<string, string> = savedProj.files || {};
      const importedList: string[] = Array.isArray(data.imported_files)
        ? data.imported_files
        : [];
      const serverSkipped: Array<{ path?: string; reason?: string }> = Array.isArray(
        data.skipped_files,
      )
        ? data.skipped_files
        : [];

      currentProjectIdRef.current = savedProj.id;
      setCurrentProjectId(savedProj.id);
      setActiveProjectTitle(savedProj.title);
      setSnapshotsCount(savedProj.snapshots_count || 0);
      projectFilesRef.current = updatedFiles;
      setProjectFiles(updatedFiles);
      setEmptyFolders((prev) =>
        prev.filter((folder) => !Object.keys(updatedFiles).some((k) => k.startsWith(`${folder}/`))),
      );

      const firstImported = importedList[0] || Object.keys(updatedFiles)[0] || "index.html";
      activeFileNameRef.current = firstImported;
      setActiveFileName(firstImported);
      setIsArtifactOpen(true);

      const hasRenderablePreview =
        Boolean(updatedFiles["index.html"]?.trim()) ||
        /\.(?:svg|md|csv|json|html|htm)$/i.test(firstImported);
      setArtifactTab(hasRenderablePreview ? "preview" : "code");

      if (Array.isArray(savedProj.verification?.diagnostics)) {
        setDiagnostics(savedProj.verification.diagnostics);
      }

      if (
        savedProj.session_id &&
        savedProj.session_id !== currentSessionIdRef.current
      ) {
        skipNextHistoryLoadRef.current = true;
        currentSessionIdRef.current = savedProj.session_id;
        setCurrentSessionId(savedProj.session_id);
        void fetchSessions(false);
      }

      try {
        window.localStorage.setItem("qwen_v3_last_project_id", String(savedProj.id));
        window.localStorage.setItem("qwen_v3_active_file", firstImported);
      } catch {
        // ignore
      }

      fetchProjects();
      setSaveToast(`${importedList.length || items.length} ta fayl yuklandi`);
      setTimeout(() => setSaveToast(null), 2400);

      const allSkipped = [
        ...rejected.map((r) => `${r.name}: ${r.reason}`),
        ...serverSkipped.map((s) => `${s.path || "fayl"}: ${s.reason || "rad etildi"}`),
      ];
      if (allSkipped.length > 0) {
        setErrorMsg(`Ayrim fayllar o'tkazib yuborildi: ${allSkipped.slice(0, 3).join("; ")}`);
      }
    } catch {
      setErrorMsg("Fayllarni yuklashda server bilan aloqa uzildi.");
    } finally {
      setIsUploadingFiles(false);
    }
  };

  const handleCodeEditorKeyDown = (
    e: React.KeyboardEvent<HTMLTextAreaElement>,
  ) => {
    const el = e.currentTarget;
    const start = el.selectionStart ?? 0;
    const end = el.selectionEnd ?? 0;
    const val = el.value;

    if (e.key === "Tab" && !e.shiftKey && !e.ctrlKey && !e.metaKey) {
      e.preventDefault();
      const res = expandEditorTabShortcut(
        val,
        start,
        end,
        activeFileName,
        activeProjectTitle,
      );
      handleCodeEditorChange(activeFileName, res.value);
      window.requestAnimationFrame(() => {
        if (codeEditorRef.current) {
          codeEditorRef.current.selectionStart = res.selectionStart;
          codeEditorRef.current.selectionEnd = res.selectionEnd;
        }
      });
      return;
    }

    if (e.key === "Enter" && !e.shiftKey && !e.ctrlKey && !e.metaKey && !e.altKey) {
      e.preventDefault();
      const res = handleEditorEnterKey(val, start, end);
      handleCodeEditorChange(activeFileName, res.value);
      window.requestAnimationFrame(() => {
        if (codeEditorRef.current) {
          codeEditorRef.current.selectionStart = res.selectionStart;
          codeEditorRef.current.selectionEnd = res.selectionEnd;
        }
      });
      return;
    }

    if (
      !e.ctrlKey &&
      !e.metaKey &&
      !e.altKey &&
      (e.key === ">" ||
        e.key === "(" ||
        e.key === "{" ||
        e.key === "[" ||
        e.key === '"' ||
        e.key === "'" ||
        e.key === ")" ||
        e.key === "}" ||
        e.key === "]")
    ) {
      const res = handleEditorAutoCloseKey(
        val,
        start,
        end,
        e.key,
        activeFileName,
      );
      if (res) {
        e.preventDefault();
        if (res.value !== val) {
          handleCodeEditorChange(activeFileName, res.value);
          window.requestAnimationFrame(() => {
            if (codeEditorRef.current) {
              codeEditorRef.current.selectionStart = res.selectionStart;
              codeEditorRef.current.selectionEnd = res.selectionEnd;
            }
          });
        } else {
          el.selectionStart = res.selectionStart;
          el.selectionEnd = res.selectionEnd;
        }
      }
    }
  };

  const handleFormatActiveFile = (fileName: string) => {
    const raw = projectFiles[fileName] || "";
    const formatted = formatWorkspaceCode(raw, fileName);
    if (formatted !== raw) {
      handleCodeEditorChange(fileName, formatted);
      setSaveToast("Kod tartiblandi");
    } else {
      setSaveToast("Kod allaqachon tartibli");
    }
    setTimeout(() => setSaveToast(null), 1800);
  };

  const handleExplicitSave = async () => {
    if (autoSaveTimerRef.current) {
      window.clearTimeout(autoSaveTimerRef.current);
      autoSaveTimerRef.current = null;
    }
    await handleSaveFiles(projectFilesRef.current, "Saqlandi");
  };

  const handleRunTerminalCommand = async (rawCommand: string) => {
    const trimmed = rawCommand.trim();
    if (!trimmed) return;
    const lowCmd = trimmed.toLowerCase();
    if (lowCmd === "clear" || lowCmd === "cls") {
      setTerminalEntries([]);
      return;
    }
    if (isTerminalBusy) return;

    flushPendingAutoSave();
    setIsTerminalOpen(true);
    setIsTerminalBusy(true);
    const ts = formatNowTime();
    setTerminalEntries((prev) => [
      ...prev.slice(-99),
      {
        id: `cmd-${Date.now()}-${Math.random()}`,
        kind: "command",
        text: trimmed,
        timestamp: ts,
      },
    ]);

    try {
      let res: Response | null = null;
      const maxAttempts = 5;
      for (let attempt = 0; attempt < maxAttempts; attempt++) {
        res = await fetch("/api/terminal/exec", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            command: trimmed,
            project_id: currentProjectIdRef.current ?? undefined,
            files: projectFilesRef.current,
            active_file: activeFileNameRef.current,
          }),
        });
        if (res.status !== 429) break;
        if (attempt < maxAttempts - 1) {
          const hdrSec = Number(res.headers.get("Retry-After") || "0");
          const expMs = 350 * Math.pow(2, attempt);
          const delayMs = Math.min(4000, Math.max(expMs, hdrSec > 0 ? hdrSec * 1000 : 0));
          await new Promise((r) => setTimeout(r, delayMs));
        }
      }
      if (!res || !res.ok) {
        const statusCode = res?.status ?? 0;
        setTerminalEntries((prev) => [
          ...prev.slice(-99),
          {
            id: `err-${Date.now()}-${Math.random()}`,
            kind: "error",
            source: "Terminal",
            text:
              statusCode === 429
                ? "Terminal so'rovlari vaqtincha cheklangan (429). Birozdan so'ng qayta urining."
                : `Server xatosi: ${statusCode || "aloqa yo'q"}`,
            timestamp: formatNowTime(),
          },
        ]);
        return;
      }

      const data = await safeParseJson(res);
      if (!data) {
        return;
      }
      const firstToken = lowCmd.split(/\s+/)[0];
      const isCheckOrRunCmd =
        firstToken === "check" ||
        firstToken === "verify" ||
        firstToken === "lint" ||
        firstToken === "run" ||
        firstToken === "node";

      if (isCheckOrRunCmd && Array.isArray(data.diagnostics)) {
        setDiagnostics(data.diagnostics);
      }

      const nextItems: TerminalEntry[] = [];
      if (Array.isArray(data.diagnostics) && data.diagnostics.length > 0) {
        nextItems.push({
          id: `diag-${Date.now()}-${Math.random()}`,
          kind: "diagnostic",
          text: data.output || "",
          diagnostics: data.diagnostics,
          elapsed_ms: data.elapsed_ms,
          timestamp: formatNowTime(),
        });
      } else {
        if (data.output) {
          nextItems.push({
            id: `out-${Date.now()}-${Math.random()}`,
            kind: data.ok ? "output" : "warn",
            source: data.file || undefined,
            text: String(data.output),
            elapsed_ms: data.elapsed_ms,
            timestamp: formatNowTime(),
          });
        }
        if (data.error) {
          nextItems.push({
            id: `err-${Date.now()}-${Math.random()}`,
            kind: "error",
            source: data.language || "Terminal",
            file: data.file || undefined,
            text: String(data.error),
            elapsed_ms: data.elapsed_ms,
            timestamp: formatNowTime(),
          });
        }
      }

      if (nextItems.length > 0 || isCheckOrRunCmd) {
        setTerminalEntries((prev) => {
          const base = isCheckOrRunCmd
            ? prev.filter(
                (entry) =>
                  entry.kind !== "diagnostic" &&
                  !(entry.kind === "error" && entry.source !== "Preview"),
              )
            : prev;
          return [...base.slice(-95), ...nextItems];
        });
      }
    } catch (err: any) {
      setTerminalEntries((prev) => [
        ...prev.slice(-99),
        {
          id: `err-${Date.now()}-${Math.random()}`,
          kind: "error",
          source: "Terminal",
          text: err?.message || "Terminal bilan aloqa uzildi",
          timestamp: formatNowTime(),
        },
      ]);
    } finally {
      setIsTerminalBusy(false);
    }
  };

  const buildTerminalContext = (): string => {
    const lines: string[] = [];
    const currentDiags = diagnosticsRef.current;
    if (currentDiags.length > 0) {
      lines.push("Diagnostika muammolari:");
      for (const d of currentDiags.slice(0, 8)) {
        lines.push(`- [${d.source}] ${d.file}:${d.line} (${d.severity}): ${d.message}`);
      }
    }
    const recentEntries = terminalEntriesRef.current.slice(-10);
    for (const entry of recentEntries) {
      if (entry.kind === "command") {
        lines.push(`$ ${entry.text}`);
      } else if (entry.kind === "error" || entry.kind === "warn") {
        const loc = entry.file ? ` (${entry.file}${entry.line ? `:${entry.line}` : ""})` : "";
        lines.push(`[${entry.source || entry.kind}${loc}] ${entry.text.slice(0, 260)}`);
      } else if (entry.kind === "output" && entry.text) {
        lines.push(entry.text.slice(0, 240));
      }
    }
    return lines.join("\n").slice(0, 1400);
  };

  const handleFixTerminalIssue = (
    issueText: string,
    file?: string,
    line?: number,
  ) => {
    if (isGeneratingRef.current || isSendingRef.current) return;
    codeOutputModeRef.current = "workspace";
    setCodeOutputMode("workspace");
    if (file && projectFilesRef.current[file] !== undefined) {
      activeFileNameRef.current = file;
      setActiveFileName(file);
    }
    const locationText = file
      ? `\`${file}\`${line ? ` (${line}-qator)` : ""} bo'yicha `
      : "";
    void handleSendMessage(
      `Terminalda ${locationText}quyidagi muammo chiqdi:\n"${issueText}"\n\nKerakli fayllarni o'qib, asl sababini top va to'g'rilab qayta tekshir.`,
      false,
      undefined,
      undefined,
      undefined,
      false,
    );
  };

  const handleAutoFixPreview = () => {
    if (isGenerating || isSending || previewIssues.length === 0) return;
    codeOutputModeRef.current = "workspace";
    setCodeOutputMode("workspace");
    setIsArtifactOpen(true);
    const conciseSummary = formatPreviewReportForLlm(
      previewIssues,
      previewDomReportRef.current,
      500,
    );
    const prompt = conciseSummary
      ? `Preview oynasida quyidagi runtime/DOM muammolari aniqlandi:\n${conciseSummary}\n\nShu xato va dizayn nuqsonlarini to'g'rilab, loyiha fayllarini yangila.`
      : "Preview oynasidagi runtime va dizayn xatolarini tuzatib, loyiha fayllarini yangila.";
    void handleSendMessage(prompt, false, undefined, undefined, undefined, false);
  };

  const handleRestoreSnapshot = async (snapshotId?: number) => {
    if (!currentProjectId) return;
    try {
      const result = await fetchMutationJson<any>("/api/projects/restore", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          project_id: currentProjectId,
          snapshot_id: snapshotId,
        }),
      });
      if (result.ok) {
        const data = result.data;
        if (data?.project) {
          const restoredFiles = data.project.files || projectFilesRef.current;
          projectFilesRef.current = restoredFiles;
          setProjectFiles(restoredFiles);
          setSnapshotsCount(data.project.snapshots_count || 0);
          const diags: DiagnosticItem[] = Array.isArray(data.verification?.diagnostics)
            ? data.verification.diagnostics
            : [];
          setDiagnostics(diags);
          setTerminalEntries((prev) =>
            prev.filter((entry) => !entry.id.startsWith("auto-diag-")),
          );
          setSaveToast("Oldingi versiya tiklandi");
          setTimeout(() => setSaveToast(null), 2200);
          fetchProjects();
        }
      } else {
        setErrorMsg(result.error || `Oldingi versiyani tiklashda xatolik (${result.status}).`);
      }
    } catch {
      setErrorMsg("Oldingi versiyani tiklashda server bilan aloqa uzildi.");
    }
  };

  const handleDownloadZip = (projId?: number) => {
    const triggerDownload = (id: number) => {
      const link = document.createElement("a");
      link.href = `/api/projects/zip?id=${id}`;
      link.download = `${activeProjectTitle.toLowerCase().replace(/\s+/g, "_")}.zip`;
      document.body.appendChild(link);
      link.click();
      document.body.removeChild(link);
    };

    const idToDownload = projId || currentProjectId;
    if (!idToDownload) {
      handleSaveFiles().then((savedId) => {
        if (savedId) {
          triggerDownload(savedId);
        }
      });
      return;
    }
    triggerDownload(idToDownload);
  };

  const handleDeleteMessage = async (msgIndex: number) => {
    if (isGeneratingRef.current || isSendingRef.current) return;
    const list = messagesRef.current;
    const target = list[msgIndex];
    if (!target) return;
    const sid = currentSessionIdRef.current;
    setErrorMsg(null);
    const res = await fetchMutationJson<{ ok?: boolean; deleted_count?: number }>(
      "/api/chat/message",
      {
        method: "DELETE",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          session_id: sid,
          message_id: target.dbId,
          role: target.role,
          content: target.content,
          truncate_after: false,
        }),
      },
    );
    if (!res.ok) {
      setErrorMsg(res.error || "Xabarni o'chirishda xatolik yuz berdi.");
      return;
    }
    const nextMsgs = list.filter((m) => m.id !== target.id);
    messagesRef.current = nextMsgs;
    setMessages(nextMsgs);
    void fetchSessions(false);
  };

  const handlePermissionDecision = async (
    messageId: string,
    approval: PermissionApprovalItem,
    decision: "approved" | "denied",
  ) => {
    const sid = approval.session_id || currentSessionIdRef.current;
    const res = await fetchMutationJson<{
      ok?: boolean;
      decision?: string;
      grant?: { grant_id?: string };
    }>("/api/permissions/decide", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        approval_id: approval.approval_id,
        session_id: sid,
        decision,
        grant_scope: "session",
      }),
    });
    setMessages((prev) =>
      prev.map((m) => {
        if (m.id !== messageId || !m.permissionApprovals) return m;
        return {
          ...m,
          permissionApprovals: m.permissionApprovals.map((item) =>
            item.approval_id === approval.approval_id
              ? res.ok
                ? {
                    ...item,
                    status: decision,
                    grant_id: res.data?.grant?.grant_id || item.grant_id,
                    error: undefined,
                  }
                : {
                    ...item,
                    error: res.error || "Ruxsat qarorini saqlashda xatolik yuz berdi.",
                  }
              : item,
          ),
        };
      }),
    );
  };

  const handleRevokePermission = async (
    messageId: string,
    approval: PermissionApprovalItem,
  ) => {
    const sid = approval.session_id || currentSessionIdRef.current;
    const res = await fetchMutationJson<{ ok?: boolean; revoked?: number }>(
      "/api/permissions/revoke",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          session_id: sid,
          grant_id: approval.grant_id || undefined,
        }),
      },
    );
    setMessages((prev) =>
      prev.map((m) => {
        if (m.id !== messageId || !m.permissionApprovals) return m;
        return {
          ...m,
          permissionApprovals: m.permissionApprovals.map((item) =>
            item.approval_id === approval.approval_id
              ? res.ok
                ? { ...item, status: "revoked", error: undefined }
                : { ...item, error: res.error || "Ruxsatni bekor qilishda xatolik yuz berdi." }
              : item,
          ),
        };
      }),
    );
  };

  const handleRegenerateMessage = async (msgIndex: number) => {
    if (isGeneratingRef.current || isSendingRef.current) return;
    const list = messagesRef.current;
    const target = list[msgIndex];
    if (!target || target.role !== "assistant") return;

    let userIdx = -1;
    for (let i = msgIndex - 1; i >= 0; i -= 1) {
      if (list[i].role === "user" && list[i].content.trim()) {
        userIdx = i;
        break;
      }
    }
    if (userIdx === -1) return;

    const sid = currentSessionIdRef.current;
    const projId = currentProjectIdRef.current;
    const promptToRetry = list[userIdx].content;
    setErrorMsg(null);

    const delRes = await fetchMutationJson<{ ok?: boolean; deleted_count?: number }>(
      "/api/chat/message",
      {
        method: "DELETE",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          session_id: sid,
          message_id: target.dbId,
          role: "assistant",
          content: target.content,
          truncate_after: true,
        }),
      },
    );
    if (!delRes.ok) {
      setErrorMsg(delRes.error || "Eski javobni tozalashda xatolik yuz berdi.");
      return;
    }

    const trimmedHistory = list.slice(0, userIdx + 1);
    messagesRef.current = trimmedHistory;
    setMessages(trimmedHistory);
    await handleSendMessage(
      promptToRetry,
      false,
      sid,
      projId,
      trimmedHistory,
      false,
      true,
    );
  };

  const handleSendMessage = async (
    textToSend: string,
    continueLast = false,
    overrideSessionId?: string,
    overrideProjectId?: number | null,
    overrideHistory?: ChatMessage[],
    skipDuplicateTerminalCtx = false,
    regenerate = false,
    overrideImages?: ChatAttachedImage[],
  ) => {
    const imagesToSend: ChatAttachedImage[] =
      continueLast || regenerate
        ? []
        : (overrideImages ?? attachedImagesRef.current);
    const trimmed = resolveMessageTextWithImages(textToSend, imagesToSend.length);
    if (!trimmed && !continueLast) return;

    // Qat'iy in-flight lock: joriy javob tugamaguncha dublikat so'rov yuborilmasin
    if (isSendingRef.current || isGeneratingRef.current) {
      return;
    }
    if (!continueLast && !regenerate) {
      const recentMsgs = messagesRef.current;
      const lastMsg = recentMsgs[recentMsgs.length - 1];
      const prevMsg = recentMsgs[recentMsgs.length - 2];
      if (
        lastMsg?.role === "assistant" &&
        lastMsg.isStreaming &&
        prevMsg?.role === "user" &&
        prevMsg.content.trim() === trimmed
      ) {
        return;
      }
    }

    const targetSession = overrideSessionId || currentSessionIdRef.current;
    const targetProject =
      overrideProjectId !== undefined
        ? overrideProjectId
        : currentProjectIdRef.current;

    const clientReqId = `req-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
    activeClientReqIdRef.current = clientReqId;
    activeReqSessionIdRef.current = targetSession;
    const controller = new AbortController();
    abortControllerRef.current = controller;
    isSendingRef.current = true;
    isGeneratingRef.current = true;
    turnNavRef.current = createTurnNavState();
    setIsSending(true);
    setIsGenerating(true);

    setErrorMsg(null);

    const optimisticUserId = !continueLast && !regenerate ? `user-${Date.now()}` : null;
    let targetAssistantId = `assistant-${Date.now() + 1}`;
    let previousText = "";

    if (regenerate) {
      const initialAssistantMsg: ChatMessage = {
        id: targetAssistantId,
        role: "assistant",
        content: "",
        isStreaming: true,
        statusStage: "reading",
        statusMode: chatMode,
        statusDetail: "So'rov tayyorlanmoqda...",
        statusHistory: [
          {
            stage: "reading",
            mode: chatMode,
            detail: "So'rov tayyorlanmoqda...",
            status: "running",
          },
        ],
        executionTrace: initExecutionTrace(),
      };
      const baseHistory = overrideHistory ?? messagesRef.current;
      setMessages([...baseHistory, initialAssistantMsg]);
    } else if (!continueLast && optimisticUserId) {
      const userMsg: ChatMessage = {
        id: optimisticUserId,
        role: "user",
        content: trimmed,
        images: imagesToSend.length > 0 ? imagesToSend : undefined,
      };
      const initialAssistantMsg: ChatMessage = {
        id: targetAssistantId,
        role: "assistant",
        content: "",
        isStreaming: true,
        statusStage: "reading",
        statusMode: chatMode,
        statusDetail:
          imagesToSend.length > 0
            ? "Rasmdan matn o'qilmoqda..."
            : "So'rov tayyorlanmoqda...",
        statusHistory: [
          {
            stage: "reading",
            mode: chatMode,
            detail:
              imagesToSend.length > 0
                ? "Rasmdan matn o'qilmoqda..."
                : "So'rov tayyorlanmoqda...",
            status: "running",
          },
        ],
        executionTrace: initExecutionTrace(),
      };
      setMessages((prev) => [...prev, userMsg, initialAssistantMsg]);
      setInput("");
      if (imagesToSend.length > 0) {
        setAttachedImages([]);
      }
    } else {
      const baseList = overrideHistory ?? messagesRef.current;
      let syncLastIdx = -1;
      for (let i = baseList.length - 1; i >= 0; i--) {
        if (baseList[i].role === "assistant") {
          syncLastIdx = i;
          break;
        }
      }
      if (syncLastIdx !== -1) {
        targetAssistantId = baseList[syncLastIdx].id;
        const rawPrev = baseList[syncLastIdx].content
          .replace(/\s*\*\((?:Javob\s+)?[Tt]o['’`]?xtatildi\)\*\s*$/, "")
          .trimEnd();
        const fenceMatches = rawPrev.match(/```/g) || [];
        previousText =
          (fenceMatches.length % 2 === 1 && /```[a-zA-Z0-9_+-]*\s*$/.test(rawPrev)) ||
          (fenceMatches.length >= 2 && /\n?```\s*$/.test(rawPrev))
            ? rawPrev.replace(/\n?```[a-zA-Z0-9_+-]*\s*$/, "")
            : rawPrev;
      }
      const resolvedTargetId = targetAssistantId;
      const resolvedPrevText = previousText;
      setMessages((prev) => {
        const idx = prev.findIndex((m) => m.id === resolvedTargetId);
        if (idx !== -1) {
          const next = [...prev];
          next[idx] = {
            ...next[idx],
            content: resolvedPrevText,
            isStreaming: true,
            finishReason: undefined,
            lastSseSeq: undefined,
            executionTrace: initExecutionTrace(),
            ...reduceStatusStageEvent(next[idx], {
              stage: "reading",
              mode: chatMode,
              detail: "Davom ettirilmoqda...",
            }),
          };
          return next;
        }
        return [
          ...prev,
          {
            id: resolvedTargetId,
            role: "assistant",
            content: "",
            isStreaming: true,
            statusStage: "reading",
            statusMode: chatMode,
            statusDetail: "Davom ettirilmoqda...",
            statusHistory: [
              {
                stage: "reading",
                mode: chatMode,
                detail: "Davom ettirilmoqda...",
                status: "running",
              },
            ],
            executionTrace: initExecutionTrace(),
          },
        ];
      });
    }

    const sourceMessages = (overrideHistory ?? messagesRef.current).filter(
      (m) => m.content.trim().length > 0 && !m.isStreaming,
    );
    const historyPayload = sourceMessages.slice(-20).map((m) => ({
      role: m.role,
      content: m.content,
    }));

    let receivedAnyStreamData = false;
    let activeTrackedSession = targetSession;
    let liveSyncTimer: number | null = null;
    const clearPendingLiveSync = () => {
      if (liveSyncTimer !== null) {
        window.clearTimeout(liveSyncTimer);
        liveSyncTimer = null;
      }
    };
    const isSameSession = () => currentSessionIdRef.current === activeTrackedSession;
    const isStaleStream = () =>
      controller.signal.aborted ||
      activeClientReqIdRef.current !== clientReqId ||
      !isSameSession();
    try {
      await flushPendingAutoSave();
      const latestFiles = projectFilesRef.current;
      const latestActiveFile = activeFileNameRef.current;
      const activeCodeTarget = codeOutputModeRef.current;
      const isExplicitWorkspaceMode =
        Boolean(targetProject) || activeCodeTarget === "workspace";
      const isLiveWorkspaceSession = isExplicitWorkspaceMode;
      const terminalCtx = skipDuplicateTerminalCtx ? "" : buildTerminalContext();
      const previewErrors = terminalEntriesRef.current
        .filter((e) => e.source === "Preview" && e.kind === "error")
        .slice(-6)
        .map((e) => (e.line ? `${e.text} (qator ${e.line})` : e.text));
      const liveMergedPreviewIssues = mergePreviewIssues(
        previewDomReportRef.current,
        terminalEntriesRef.current
          .filter((e) => e.source === "Preview" && e.kind === "error")
          .map((e) => ({ text: e.text, line: e.line })),
      );
      const previewDomSummary =
        isLiveWorkspaceSession && liveMergedPreviewIssues.length > 0
          ? formatPreviewReportForLlm(
              liveMergedPreviewIssues,
              previewDomReportRef.current,
              650,
            )
          : "";

      const terminalErrorsSet = new Set<string>();
      const terminalErrors: string[] = [];
      const pushTerminalErr = (rawErr: string) => {
        const cleaned = rawErr.replace(/\s+/g, " ").trim().slice(0, 260);
        if (!cleaned) return;
        const key = cleaned.toLowerCase();
        if (terminalErrorsSet.has(key)) return;
        terminalErrorsSet.add(key);
        terminalErrors.push(cleaned);
      };
      for (const e of terminalEntriesRef.current.slice(-16)) {
        if (e.kind === "error" && e.text.trim()) {
          const loc = e.file ? `${e.file}${e.line ? `:${e.line}` : ""}` : e.line ? `qator ${e.line}` : "";
          const prefix = e.source ? `[${e.source}] ` : "";
          pushTerminalErr(`${prefix}${loc ? `${loc} — ` : ""}${e.text}`);
        }
      }
      for (const d of diagnosticsRef.current) {
        if (d.severity === "error") {
          pushTerminalErr(`[${d.source}] ${d.file}:${d.line} — ${d.message}`);
        }
      }
      const recentTerminalErrors = terminalErrors.slice(-8);

      const imageRequestPayload = buildChatImageRequestPayload(imagesToSend);

      const payloadBody = JSON.stringify({
        message: trimmed,
        session_id: targetSession,
        history: historyPayload,
        mode: chatMode,
        project_id: targetProject,
        workspace_open: isLiveWorkspaceSession,
        code_target: activeCodeTarget === "workspace" ? "workspace" : "auto",
        project_title: activeProjectTitle,
        workspace_files: latestFiles,
        active_file: latestActiveFile,
        terminal_context: terminalCtx || undefined,
        terminal_errors: recentTerminalErrors.length > 0 ? recentTerminalErrors : undefined,
        preview_errors: previewErrors.length > 0 ? previewErrors : undefined,
        preview_dom_report: previewDomSummary || undefined,
        images: imageRequestPayload.length > 0 ? imageRequestPayload : undefined,
        continue_last: continueLast,
        regenerate,
        use_rag: false,
        ephemeral_search: ephemeralSearchEnabled,
        ephemeral_mode: false,
        think_mode: thinkMode,
        thinking_mode: thinkMode === "on",
        temperature,
        client_request_id: clientReqId,
      });

      let response: Response | null = null;
      for (let attempt = 0; attempt < 3; attempt++) {
        response = await fetch("/api/chat/stream", {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            "X-Stream-Request-Id": clientReqId,
          },
          signal: controller.signal,
          body: payloadBody,
        });
        if (response.status !== 429) break;
        const retrySec = Math.min(
          3,
          Math.max(0.5, Number(response.headers.get("Retry-After") || "1")),
        );
        await new Promise((resolve, reject) => {
          const timer = window.setTimeout(resolve, retrySec * 1000);
          controller.signal.addEventListener(
            "abort",
            () => {
              window.clearTimeout(timer);
              reject(new DOMException("Aborted", "AbortError"));
            },
            { once: true },
          );
        });
      }

      if (!response) {
        throw new Error("Server bilan aloqa o'rnatilmadi.");
      }
      if (response.status === 429) {
        const retryHeader = response.headers.get("Retry-After") || "2";
        throw new Error(
          `Juda ko'p ketma-ket so'rov yuborildi (429). Iltimos ${retryHeader} soniya kuting.`,
        );
      }
      if (!response.ok || !response.body) {
        throw new Error(`Server xatosi: ${response.status}`);
      }

      let reader = response.body.getReader();
      let decoder = new TextDecoder();
      let accumulatedText = "";
      let lineBuffer = "";
      let streamDone = false;
      let streamTerminalFailure = false;
      let hasReceivedRealToken = false;
      let lastEventSeq = 0;
      let lastExtractedFencePairs = 0;
      let receivedProjectUpdatedSse = false;
      let liveExtractedAnyFiles = false;
      let receivedLiveFileSse = false;
      let lastLiveSyncTs = 0;
      let pendingLiveSyncText = "";
      const LIVE_SYNC_THROTTLE_MS = 55;

      const syncLiveFilesFromText = (fullTextSoFar: string, forceExtract = false) => {
        if (!isSameSession()) return;
        if (forceExtract) {
          clearPendingLiveSync();
        }
        lastLiveSyncTs = Date.now();
        const fenceCount = (fullTextSoFar.match(/```/g) || []).length;
        const closedPairs = Math.floor(fenceCount / 2);
        const hasClosedFileTag = /<\/file>/i.test(fullTextSoFar) && /<file\s+[^>]+>/i.test(fullTextSoFar);
        const isExplicitWorkspaceTarget =
          codeOutputModeRef.current === "workspace";
        const isWorkspaceCurrentlyActive = Boolean(
          targetProject || isExplicitWorkspaceTarget,
        );
        if (!forceExtract && !hasClosedFileTag && closedPairs <= lastExtractedFencePairs) return;
        lastExtractedFencePairs = closedPairs;
        if (!hasClosedFileTag && !isExplicitWorkspaceTarget) {
          return;
        }
        const liveExtracted = extractLiveWorkspaceFilesFromStream(
          fullTextSoFar,
          isExplicitWorkspaceTarget,
          projectFilesRef.current,
          { requireClosed: true, allowInference: false },
        );
        if (
          liveExtracted &&
          (isWorkspaceCurrentlyActive || hasClosedFileTag) &&
          Object.keys(liveExtracted).length > 0
        ) {
          const prevFilesSnapshot = projectFilesRef.current;
          const changedKeys = Object.keys(liveExtracted).filter(
            (k) => prevFilesSnapshot[k] !== liveExtracted[k],
          );
          if (changedKeys.length === 0) return;
          const mergedLive = {
            ...prevFilesSnapshot,
            ...liveExtracted,
          };
          projectFilesRef.current = mergedLive;
          setProjectFiles(mergedLive);
          liveExtractedAnyFiles = true;
          const activeTargetKey = changedKeys[changedKeys.length - 1];
          if (activeTargetKey) {
            activeFileNameRef.current = activeTargetKey;
            setActiveFileName(activeTargetKey);
          }
          const navDecision = onStreamLiveFileUpdate(
            turnNavRef.current,
            forceExtract,
          );
          turnNavRef.current = navDecision.nextState;
          if (navDecision.shouldOpen) {
            setIsArtifactOpen(true);
          }
          if (navDecision.targetTab) {
            setArtifactTab(navDecision.targetTab);
          }
          if (!forceExtract && activeTargetKey) {
            setLiveStreamingFile(activeTargetKey);
          }
        }
      };

      const scheduleLiveFileSync = (fullTextSoFar: string) => {
        pendingLiveSyncText = fullTextSoFar;
        const now = Date.now();
        const elapsed = now - lastLiveSyncTs;
        if (elapsed >= LIVE_SYNC_THROTTLE_MS) {
          clearPendingLiveSync();
          syncLiveFilesFromText(fullTextSoFar, false);
          return;
        }
        if (liveSyncTimer === null) {
          liveSyncTimer = window.setTimeout(() => {
            liveSyncTimer = null;
            if (isStaleStream()) return;
            syncLiveFilesFromText(pendingLiveSyncText, false);
          }, LIVE_SYNC_THROTTLE_MS - elapsed);
        }
      };

      const processSseEvent = (data: Record<string, any>) => {
        if (isStaleStream()) return;
        if (typeof data._seq === "number") {
          if (data._seq <= lastEventSeq) return;
          lastEventSeq = data._seq;
        }
        receivedAnyStreamData = true;
        if (data.type === "session_ready" && typeof data.session_id === "string") {
          void fetchSessions(false);
          return;
        }
        if (
          data.type === "live_file_update" &&
          typeof data.path === "string" &&
          typeof data.content === "string"
        ) {
          const cleanPath = data.path.trim().replace(/^\/+/, "");
          if (cleanPath) {
            receivedLiveFileSse = true;
            if (projectFilesRef.current[cleanPath] !== data.content) {
              const mergedLive = {
                ...projectFilesRef.current,
                [cleanPath]: data.content,
              };
              projectFilesRef.current = mergedLive;
              setProjectFiles(mergedLive);
              liveExtractedAnyFiles = true;
            }
            if (activeFileNameRef.current !== cleanPath) {
              activeFileNameRef.current = cleanPath;
              setActiveFileName(cleanPath);
            }
            const navDecision = onStreamLiveFileUpdate(
              turnNavRef.current,
              Boolean(data.done),
            );
            turnNavRef.current = navDecision.nextState;
            if (navDecision.shouldOpen) {
              setIsArtifactOpen(true);
            }
            if (navDecision.targetTab) {
              setArtifactTab(navDecision.targetTab);
            }
            setLiveStreamingFile(data.done ? null : cleanPath);
          }
          return;
        }
        if (data.type === "workspace_notice" && typeof data.message === "string" && data.message.trim()) {
          if (data.level === "warning") {
            setErrorMsg(data.message.trim());
          } else {
            setSaveToast(data.message.trim());
            window.setTimeout(() => {
              setSaveToast((curr) => (curr === data.message.trim() ? null : curr));
            }, 3200);
          }
          return;
        }
        if (data.type === "profile_updated" && data.profile) {
          setSaveToast("Yaxlit profil yangilandi");
          window.setTimeout(() => {
            setSaveToast((curr) => (curr === "Yaxlit profil yangilandi" ? null : curr));
          }, 2600);
          return;
        }
        if (data.type === "project_updated" && data.project) {
          receivedProjectUpdatedSse = true;
          const updated = data.project;
          const prevFiles = projectFilesRef.current;
          currentProjectIdRef.current = updated.id;
          setCurrentProjectId(updated.id);
          setActiveProjectTitle(updated.title);
          setSnapshotsCount(updated.snapshots_count || 0);
          try {
            window.localStorage.setItem(
              "qwen_v3_last_project_id",
              String(updated.id),
            );
          } catch {
            // ignore
          }
          let changedProjectFiles = false;
          if (updated.files) {
            const updatedFiles: Record<string, string> = updated.files;
            const changedKeys = Object.keys(updatedFiles).filter(
              (k) => prevFiles[k] !== updatedFiles[k],
            );
            changedProjectFiles = changedKeys.length > 0;
            projectFilesRef.current = updatedFiles;
            setProjectFiles(updatedFiles);
            if (changedProjectFiles) {
              lastPreviewErrRef.current = null;
              setPreviewDomReport(null);
            }
            const curActive = activeFileNameRef.current;
            let nextFocus = curActive;
            if (changedKeys.length === 1) {
              nextFocus = changedKeys[0];
            } else if (updatedFiles[curActive] === undefined) {
              nextFocus =
                updatedFiles["index.html"] !== undefined
                  ? "index.html"
                  : Object.keys(updatedFiles)[0] || "index.html";
            } else if (
              changedKeys.length > 0 &&
              !changedKeys.includes(curActive)
            ) {
              nextFocus = changedKeys[0];
            }
            if (nextFocus !== curActive) {
              activeFileNameRef.current = nextFocus;
              setActiveFileName(nextFocus);
            }
            setLiveStreamingFile(null);
            const hasPreviewable =
              Boolean(updatedFiles["index.html"]?.trim()) ||
              /\.(?:svg|md|csv|json|html|htm)$/i.test(nextFocus);
            const navDecision = onFinalProjectUpdated(
              turnNavRef.current,
              hasPreviewable,
            );
            turnNavRef.current = navDecision.nextState;
            if (navDecision.shouldOpen) {
              setIsArtifactOpen(true);
            }
            if (navDecision.targetTab) {
              setArtifactTab(navDecision.targetTab);
            }
          }
          if (Array.isArray(data.verification?.diagnostics)) {
            const diags: DiagnosticItem[] = data.verification.diagnostics;
            setDiagnostics(diags);
            setTerminalEntries((prev) => {
              const hadOldErrors = prev.some(
                (entry) => entry.id.startsWith("auto-diag-") || entry.kind === "error",
              );
              const cleanedPrev = prev.filter((entry) => {
                if (entry.id.startsWith("auto-diag-")) return false;
                if (changedProjectFiles && entry.kind === "error") return false;
                return true;
              });
              if (diags.length === 0) {
                if (changedProjectFiles && hadOldErrors) {
                  return [
                    ...cleanedPrev.slice(-94),
                    {
                      id: `auto-clean-${Date.now()}`,
                      kind: "info",
                      source: "Tekshiruv",
                      text: "Tekshiruv: xato topilmadi",
                      timestamp: formatNowTime(),
                    },
                  ];
                }
                return cleanedPrev;
              }
              return [
                ...cleanedPrev.slice(-94),
                {
                  id: `auto-diag-${Date.now()}`,
                  kind: "diagnostic",
                  text: "",
                  diagnostics: diags,
                  timestamp: formatNowTime(),
                },
              ];
            });
            if (diags.some((d) => d.severity === "error")) {
              setIsTerminalOpen(true);
            }
          }
          const didSessionTransition = Boolean(
            updated.session_id &&
              updated.session_id !== currentSessionIdRef.current,
          );
          if (didSessionTransition) {
            skipNextHistoryLoadRef.current = true;
            activeTrackedSession = updated.session_id;
            currentSessionIdRef.current = updated.session_id;
            activeReqSessionIdRef.current = updated.session_id;
            setCurrentSessionId(updated.session_id);
          }
          setMessages((prev) =>
            prev.map((m) =>
              m.id === targetAssistantId
                ? {
                    ...m,
                    updatedProjectId: updated.id,
                    verification: data.verification,
                  }
                : m,
            ),
          );
          fetchProjects();
          if (didSessionTransition) {
            void fetchSessions(false);
          }
          return;
        }

        if (data.type === "token" && data.text !== undefined) {
          const chunkText = String(data.text);
          if (
            !chunkText.startsWith("⏳") &&
            !chunkText.startsWith("⚠️") &&
            chunkText.trim().length > 0
          ) {
            hasReceivedRealToken = true;
          }
          accumulatedText += chunkText;
          let fullTextSoFar = previousText + accumulatedText;
          if (continueLast && previousText) {
            const prevTail = previousText.slice(-60).trim();
            if (prevTail && accumulatedText.trim().startsWith(prevTail)) {
              const idx = accumulatedText.indexOf(prevTail);
              if (idx !== -1) {
                fullTextSoFar =
                  previousText +
                  accumulatedText.slice(idx + prevTail.length);
              }
            }
          }
          setMessages((prev) =>
            prev.map((m) =>
              m.id === targetAssistantId
                ? reduceSseStreamEvent(m, data, {
                    chatMode,
                    nextContent: fullTextSoFar,
                  }).message
                : m,
            ),
          );
          scheduleLiveFileSync(fullTextSoFar);
          return;
        }

        if (data.type === "replace_text" && typeof data.text === "string") {
          accumulatedText = data.text;
          hasReceivedRealToken = accumulatedText.trim().length > 0;
          const replacedFull = previousText + accumulatedText;
          setMessages((prev) =>
            prev.map((m) =>
              m.id === targetAssistantId
                ? reduceSseStreamEvent(m, data, {
                    chatMode,
                    nextContent: replacedFull,
                  }).message
                : m,
            ),
          );
          syncLiveFilesFromText(replacedFull, true);
          return;
        }

        if (data.type === "error") {
          streamDone = true;
          streamTerminalFailure = true;
          const errText = String(data.text || data.error || "Xatolik yuz berdi");
          setErrorMsg(errText);
          setMessages((prev) =>
            prev.map((m) =>
              m.id === targetAssistantId
                ? reduceSseStreamEvent(m, data, { chatMode }).message
                : m,
            ),
          );
          lastHandledDoneJobIdRef.current = clientReqId;
          isGeneratingRef.current = false;
          isSendingRef.current = false;
          activeClientReqIdRef.current = null;
          activeReqSessionIdRef.current = null;
          setIsGenerating(false);
          setIsSending(false);
          return;
        }

        if (data.type === "done") {
          streamDone = true;
          setLiveStreamingFile(null);
          if (!receivedLiveFileSse) {
            syncLiveFilesFromText(previousText + accumulatedText, true);
          }
          if (liveExtractedAnyFiles && !receivedProjectUpdatedSse) {
            void handleSaveFiles(projectFilesRef.current);
            const navDecision = onFinalProjectUpdated(
              turnNavRef.current,
              Boolean(projectFilesRef.current["index.html"]?.trim()),
            );
            turnNavRef.current = navDecision.nextState;
            if (navDecision.shouldOpen) {
              setIsArtifactOpen(true);
            }
            if (navDecision.targetTab) {
              setArtifactTab(navDecision.targetTab);
            }
          }
          const terminalNotice = classifyStreamFinishReason(
            typeof data.finish_reason === "string" ? data.finish_reason : undefined,
            accumulatedText,
            hasReceivedRealToken,
          );
          if (
            terminalNotice?.isTransientFailure &&
            terminalNotice.shouldRestoreInput &&
            data.finish_reason !== "error"
          ) {
            streamTerminalFailure = true;
            setErrorMsg(terminalNotice.noticeText);
            if (optimisticUserId) {
              setInput((prev) => (prev.trim() ? prev : trimmed));
              setMessages((prev) =>
                prev.filter(
                  (m) => m.id !== optimisticUserId && m.id !== targetAssistantId,
                ),
              );
            } else {
              setMessages((prev) =>
                prev.filter(
                  (m) => m.id !== targetAssistantId || m.content.trim().length > 0,
                ),
              );
            }
          } else {
            if (terminalNotice?.isTransientFailure) {
              setErrorMsg(terminalNotice.noticeText);
            }
            const doneUserDbId =
              typeof data.user_db_id === "number" ? data.user_db_id : undefined;
            setMessages((prev) => {
              const asstIdx = prev.findIndex((m) => m.id === targetAssistantId);
              let targetUserIdx = -1;
              if (doneUserDbId !== undefined) {
                if (optimisticUserId) {
                  targetUserIdx = prev.findIndex((m) => m.id === optimisticUserId);
                }
                if (targetUserIdx === -1 && asstIdx > 0) {
                  for (let i = asstIdx - 1; i >= 0; i -= 1) {
                    if (prev[i].role === "user") {
                      targetUserIdx = i;
                      break;
                    }
                  }
                }
              }
              return prev.map((m, idx) => {
                if (idx === targetUserIdx && doneUserDbId !== undefined) {
                  return { ...m, dbId: doneUserDbId };
                }
                if (m.id === targetAssistantId) {
                  const reduced = reduceSseStreamEvent(m, data, { chatMode }).message;
                  if (
                    reduced.statusStage === "error" &&
                    !reduced.statusErrorMessage &&
                    terminalNotice?.noticeText
                  ) {
                    return { ...reduced, statusErrorMessage: terminalNotice.noticeText };
                  }
                  return reduced;
                }
                return m;
              });
            });
          }
          lastHandledDoneJobIdRef.current = clientReqId;
          isGeneratingRef.current = false;
          isSendingRef.current = false;
          activeClientReqIdRef.current = null;
          activeReqSessionIdRef.current = null;
          setIsGenerating(false);
          setIsSending(false);
          return;
        }

        setMessages((prev) =>
          prev.map((m) =>
            m.id === targetAssistantId
              ? reduceSseStreamEvent(m, data, { chatMode }).message
              : m,
          ),
        );
      };

      const waitAbortable = (ms: number) =>
        new Promise<void>((resolve, reject) => {
          if (controller.signal.aborted) {
            reject(new DOMException("Aborted", "AbortError"));
            return;
          }
          const cleanup = () => {
            window.clearTimeout(t);
            controller.signal.removeEventListener("abort", onAbort);
            document.removeEventListener("visibilitychange", onWake);
            window.removeEventListener("online", onWake);
          };
          const finish = () => {
            cleanup();
            resolve();
          };
          const onWake = () => {
            if (document.visibilityState === "visible" && navigator.onLine) {
              finish();
            }
          };
          const onAbort = () => {
            cleanup();
            reject(new DOMException("Aborted", "AbortError"));
          };
          const waitDuration =
            typeof document !== "undefined" &&
            (document.visibilityState === "hidden" || !navigator.onLine)
              ? Math.max(ms, 15000)
              : ms;
          const t = window.setTimeout(finish, waitDuration);
          controller.signal.addEventListener("abort", onAbort, { once: true });
          document.addEventListener("visibilitychange", onWake);
          window.addEventListener("online", onWake);
        });

      const MAX_STREAM_RECONNECTS = 12;
      let reconnectCount = 0;

      while (!streamDone && !isStaleStream()) {
        let shouldAttemptReconnect = false;
        let receivedEventsInConn = false;
        try {
          while (!streamDone) {
            if (isStaleStream()) break;
            const { value, done } = await reader.read();
            if (done || isStaleStream()) break;

            lineBuffer += decoder.decode(value, { stream: true });
            const parsedChunk = parseSseBuffer(lineBuffer, false);
            lineBuffer = parsedChunk.remainingBuffer;
            if (parsedChunk.events.length > 0) {
              receivedEventsInConn = true;
              reconnectCount = 0;
            }
            for (const ev of parsedChunk.events) {
              processSseEvent(ev);
              if (streamDone || isStaleStream()) break;
            }
          }

          // Flush final decoder bytes and any trailing SSE line without terminating newline
          lineBuffer += decoder.decode();
          if (!streamDone && !isStaleStream() && lineBuffer.trim().length > 0) {
            const finalChunk = parseSseBuffer(lineBuffer, true);
            if (finalChunk.events.length > 0) {
              receivedEventsInConn = true;
              reconnectCount = 0;
            }
            for (const ev of finalChunk.events) {
              processSseEvent(ev);
              if (streamDone || isStaleStream()) break;
            }
          }
          if (!streamDone && !isStaleStream()) {
            shouldAttemptReconnect = true;
          }
        } catch (readErr) {
          if (isAbortLikeError(readErr, controller.signal) || isStaleStream()) {
            throw readErr;
          }
          // Vaqtinchalik Network Error: backend fonda davom etmoqda, to'xtagan _seq dan qayta ulanamiz
          shouldAttemptReconnect = true;
        } finally {
          await reader.cancel().catch(() => {});
        }

        if (!shouldAttemptReconnect || streamDone || isStaleStream()) {
          break;
        }

        if (
          !receivedEventsInConn &&
          (typeof document === "undefined" ||
            (document.visibilityState === "visible" && navigator.onLine))
        ) {
          reconnectCount += 1;
        }
        if (reconnectCount > MAX_STREAM_RECONNECTS) {
          break;
        }
        await waitAbortable(Math.min(4500, 700 * Math.max(1, reconnectCount)));
        if (isStaleStream()) break;

        let resumeRes: Response | null = null;
        try {
          resumeRes = await fetch(
            `/api/chat/stream/resume?client_request_id=${encodeURIComponent(clientReqId)}&session_id=${encodeURIComponent(activeTrackedSession)}&after_seq=${lastEventSeq}`,
            {
              method: "GET",
              headers: { "X-Stream-Request-Id": clientReqId },
              signal: controller.signal,
            },
          );
        } catch (resumeErr) {
          if (isAbortLikeError(resumeErr, controller.signal) || isStaleStream()) {
            throw resumeErr;
          }
          continue;
        }

        if (resumeRes.status === 404) {
          break;
        }
        if (!resumeRes.ok || !resumeRes.body) {
          continue;
        }
        reader = resumeRes.body.getReader();
        decoder = new TextDecoder();
        lineBuffer = "";
      }
      const isActiveOrSameSessionStop =
        isSameSession() &&
        (activeClientReqIdRef.current === clientReqId ||
          activeClientReqIdRef.current === null);
      if (controller.signal.aborted) {
        if (isActiveOrSameSessionStop) {
          syncLiveFilesFromText(previousText + accumulatedText, true);
          if (liveExtractedAnyFiles && !receivedProjectUpdatedSse) {
            void handleSaveFiles(projectFilesRef.current);
          }
          setMessages((prev) =>
            prev
              .filter(
                (m) => m.id !== targetAssistantId || m.content.trim().length > 0,
              )
              .map((m) =>
                m.id === targetAssistantId
                  ? {
                      ...m,
                      ...reduceStatusStageEvent(m, { stage: "done", detail: "To'xtatildi" }),
                      isStreaming: false,
                      pipelinePhase: undefined,
                      pipelineMode: undefined,
                      agentSteps: finalizeRunningSteps(m.agentSteps),
                    }
                  : m,
              ),
          );
        }
      } else if (isSameSession() && activeClientReqIdRef.current === clientReqId) {
        if (!accumulatedText.trim() && !streamDone) {
          const dropMsg = "Backend bilan aloqa uzildi, iltimos qayta urinib ko'ring.";
          setErrorMsg(dropMsg);
          setMessages((prev) =>
            prev.map((m) =>
              m.id === targetAssistantId
                ? {
                    ...m,
                    ...reduceStatusStageEvent(m, {
                      stage: "error",
                      detail: "Aloqa uzildi",
                      error_message: dropMsg,
                    }),
                    isStreaming: false,
                    pipelinePhase: undefined,
                    pipelineMode: undefined,
                    agentSteps: finalizeRunningSteps(m.agentSteps),
                  }
                : m,
            ),
          );
        } else if (!streamTerminalFailure) {
          setMessages((prev) =>
            prev.map((m) =>
              m.id === targetAssistantId
                ? {
                    ...m,
                    ...reduceStatusStageEvent(m, { stage: "done", detail: "Tayyor" }),
                    isStreaming: false,
                    pipelinePhase: undefined,
                    pipelineMode: undefined,
                    agentSteps: finalizeRunningSteps(m.agentSteps),
                  }
                : m,
            ),
          );
        }
      }
      fetchSessions();
      void fetchUserProfile();
    } catch (err: unknown) {
      const isActiveOrSameSessionStop =
        isSameSession() &&
        (activeClientReqIdRef.current === clientReqId ||
          activeClientReqIdRef.current === null);
      if (isAbortLikeError(err, controller.signal)) {
        if (isActiveOrSameSessionStop) {
          setMessages((prev) =>
            prev
              .filter(
                (m) => m.id !== targetAssistantId || m.content.trim().length > 0,
              )
              .map((m) =>
                m.id === targetAssistantId ||
                m.isStreaming ||
                m.pipelinePhase ||
                m.agentSteps?.some((s) => s.status === "running")
                  ? {
                      ...m,
                      ...reduceStatusStageEvent(m, { stage: "done", detail: "To'xtatildi" }),
                      isStreaming: false,
                      pipelinePhase: undefined,
                      pipelineMode: undefined,
                      agentSteps: finalizeRunningSteps(m.agentSteps),
                    }
                  : m,
              ),
          );
        }
        return;
      }
      if (!isSameSession() || activeClientReqIdRef.current !== clientReqId) {
        return;
      }
      const errMsg =
        err instanceof Error && err.message
          ? err.message
          : "Javob olishda xatolik yuz berdi.";
      setErrorMsg(errMsg);
      if (!receivedAnyStreamData && optimisticUserId) {
        setInput((prev) => (prev.trim() ? prev : trimmed));
        setMessages((prev) =>
          prev.filter(
            (m) => m.id !== optimisticUserId && m.id !== targetAssistantId,
          ),
        );
      } else {
        setMessages((prev) =>
          prev.map((m) =>
            m.id === targetAssistantId
              ? {
                  ...m,
                  ...reduceStatusStageEvent(m, {
                    stage: "error",
                    detail: "Xatolik",
                    error_message: errMsg,
                  }),
                  isStreaming: false,
                  pipelinePhase: undefined,
                  pipelineMode: undefined,
                  agentSteps: finalizeRunningSteps(m.agentSteps),
                }
              : m.isStreaming ||
                  m.pipelinePhase ||
                  m.agentSteps?.some((s) => s.status === "running")
                ? {
                    ...m,
                    ...reduceStatusStageEvent(m, { stage: "done" }),
                    isStreaming: false,
                    pipelinePhase: undefined,
                    pipelineMode: undefined,
                    agentSteps: finalizeRunningSteps(m.agentSteps),
                  }
                : m,
          ),
        );
      }
    } finally {
      clearPendingLiveSync();
      if (abortControllerRef.current === controller) {
        abortControllerRef.current = null;
        activeClientReqIdRef.current = null;
        activeReqSessionIdRef.current = null;
        isGeneratingRef.current = false;
        isSendingRef.current = false;
        setIsGenerating(false);
        setIsSending(false);
      }
      setTimeout(() => {
        chatInputRef.current?.focus();
      }, 15);
    }
  };

  const readImageAsDataUrl = (file: File): Promise<string> =>
    new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () =>
        resolve(typeof reader.result === "string" ? reader.result : "");
      reader.onerror = () => reject(new Error("Rasmni o'qishda xatolik yuz berdi."));
      reader.readAsDataURL(file);
    });

  const handleAttachChatImages = async (rawFiles: FileList | File[]) => {
    const incoming = Array.from(rawFiles || []);
    if (incoming.length === 0) return;

    const { accepted, errors } = validateChatImageFiles(
      incoming,
      attachedImagesRef.current.length,
    );
    if (errors.length > 0) {
      setErrorMsg(errors[0]);
    } else {
      setErrorMsg(null);
    }
    if (accepted.length === 0) return;

    const nextItems: ChatAttachedImage[] = [];
    for (const file of accepted) {
      try {
        const dataUrl = await readImageAsDataUrl(file);
        if (!dataUrl) continue;
        nextItems.push({
          id: `img-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
          filename: file.name || `rasm_${Date.now()}.png`,
          dataUrl,
          sizeBytes: file.size,
          mimeType: file.type || "image/png",
        });
      } catch {
        setErrorMsg(`«${file.name || "rasm"}» faylini o'qib bo'lmadi.`);
      }
    }
    if (nextItems.length > 0) {
      setAttachedImages((prev) => [...prev, ...nextItems].slice(0, MAX_CHAT_IMAGES));
      setTimeout(() => chatInputRef.current?.focus(), 10);
    }
  };

  const handleRemoveAttachedImage = (imageId: string) => {
    setAttachedImages((prev) => prev.filter((img) => img.id !== imageId));
  };

  const handleChatPaste = (e: React.ClipboardEvent<HTMLTextAreaElement>) => {
    const dt = e.clipboardData;
    if (!dt) return;
    const pastedImages: File[] = [];
    for (const item of Array.from(dt.items || [])) {
      if (item.kind === "file") {
        const f = item.getAsFile();
        if (f && isSupportedChatImageFile(f)) {
          pastedImages.push(f);
        }
      }
    }
    if (pastedImages.length > 0) {
      e.preventDefault();
      void handleAttachChatImages(pastedImages);
    }
  };

  const isFileDragEvent = (e: React.DragEvent): boolean =>
    Array.from(e.dataTransfer?.types || []).includes("Files");

  const handleChatDragEnter = (e: React.DragEvent) => {
    if (!isFileDragEvent(e)) return;
    e.preventDefault();
    e.stopPropagation();
    chatDragDepthRef.current += 1;
    setIsDraggingChatFiles(true);
  };

  const handleChatDragOver = (e: React.DragEvent) => {
    if (!isFileDragEvent(e)) return;
    e.preventDefault();
    e.stopPropagation();
    if (e.dataTransfer) {
      e.dataTransfer.dropEffect = "copy";
    }
  };

  const handleChatDragLeave = (e: React.DragEvent) => {
    if (chatDragDepthRef.current === 0 && !isDraggingChatFiles) return;
    e.preventDefault();
    e.stopPropagation();
    const related = e.relatedTarget as Node | null;
    if (!related || !e.currentTarget.contains(related)) {
      chatDragDepthRef.current = 0;
      setIsDraggingChatFiles(false);
      return;
    }
    chatDragDepthRef.current = Math.max(0, chatDragDepthRef.current - 1);
    if (chatDragDepthRef.current === 0) {
      setIsDraggingChatFiles(false);
    }
  };

  const handleChatDrop = (e: React.DragEvent) => {
    if (!isFileDragEvent(e)) return;
    e.preventDefault();
    e.stopPropagation();
    chatDragDepthRef.current = 0;
    setIsDraggingChatFiles(false);

    const droppedFiles = Array.from(e.dataTransfer?.files || []);
    if (droppedFiles.length === 0) return;

    const imageFiles: File[] = [];
    const workspaceFiles: File[] = [];
    for (const file of droppedFiles) {
      if (
        isSupportedChatImageFile(file) ||
        (file.type || "").toLowerCase().startsWith("image/")
      ) {
        imageFiles.push(file);
      } else {
        workspaceFiles.push(file);
      }
    }
    if (imageFiles.length > 0) {
      void handleAttachChatImages(imageFiles);
    }
    if (workspaceFiles.length > 0) {
      void handleUploadWorkspaceFiles(workspaceFiles);
    }
  };

  const handleFormSubmit = (e?: React.FormEvent) => {
    if (e) e.preventDefault();
    if (isSendingRef.current || isGeneratingRef.current) return;
    const finalPrompt = input.trim();
    const hasImages = attachedImagesRef.current.length > 0;
    if (!finalPrompt && !hasImages) return;
    handleSendMessage(finalPrompt);
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      handleFormSubmit();
    }
  };

  const copyTimerRef = useRef<number | null>(null);
  const handleCopyCode = (code: string, key: string) => {
    const markCopied = () => {
      setCopiedKey(key);
      if (copyTimerRef.current !== null) window.clearTimeout(copyTimerRef.current);
      copyTimerRef.current = window.setTimeout(() => {
        setCopiedKey((prev) => (prev === key ? null : prev));
        copyTimerRef.current = null;
      }, 1800);
    };
    const fallbackCopy = () => {
      try {
        const ta = document.createElement("textarea");
        ta.value = code;
        ta.style.position = "fixed";
        ta.style.opacity = "0";
        document.body.appendChild(ta);
        ta.select();
        document.execCommand("copy");
        document.body.removeChild(ta);
        markCopied();
      } catch {
        setErrorMsg("Nusxalab bo'lmadi.");
      }
    };
    try {
      if (navigator.clipboard?.writeText) {
        navigator.clipboard.writeText(code).then(markCopied).catch(fallbackCopy);
        return;
      }
    } catch {
      // fallback below
    }
    fallbackCopy();
  };

  const rawPreviewHtml = useMemo(
    () => generatePreviewHtml(projectFiles, activeProjectTitle, theme === "dark"),
    [projectFiles, activeProjectTitle, theme],
  );
  const [previewHtml, setPreviewHtml] = useState<string>(rawPreviewHtml);
  const prevPreviewGenRef = useRef<boolean>(isGenerating);
  const prevPreviewProjIdRef = useRef<number | null>(currentProjectId);

  useEffect(() => {
    if (isGenerating) {
      prevPreviewGenRef.current = true;
      return;
    }
    const justFinishedStream = prevPreviewGenRef.current && !isGenerating;
    const projectSwitched = prevPreviewProjIdRef.current !== currentProjectId;
    prevPreviewGenRef.current = false;
    prevPreviewProjIdRef.current = currentProjectId;

    if (justFinishedStream || projectSwitched) {
      setPreviewHtml(rawPreviewHtml);
      return;
    }
    const timer = window.setTimeout(() => {
      setPreviewHtml(rawPreviewHtml);
    }, 650);
    return () => window.clearTimeout(timer);
  }, [rawPreviewHtml, isGenerating, currentProjectId]);

  const activeSessionTitle =
    sessions.find((s) => s.session_id === currentSessionId)?.title || "";
  const activeModeMeta =
    CHAT_MODE_OPTIONS.find((opt) => opt.value === chatMode) || CHAT_MODE_OPTIONS[1];

  return (
    <div className="h-dvh w-screen bg-[#FFFFFF] dark:bg-[#111214] text-[#18181B] dark:text-[#ECEEF0] flex flex-row font-sans overflow-hidden antialiased">
      {/* CHAP TO'LIQ BALANDLIKDAGI CLAUDE-USLUBI YON PANEL */}
      <Sidebar
        isMobile={isMobile}
        isSidebarOpen={isSidebarOpen}
        onCloseMobile={() => setIsSidebarOpen(false)}
        onToggleSidebar={() => setIsSidebarOpen((prev) => !prev)}
        activeSection={resolveActiveSidebarSection({
          isArtifactOpen,
          artifactTab,
          currentProjectId,
        })}
        onSelectCodeMode={handleSelectCodeMode}
        onNewChat={handleNewChat}
        projects={projects}
        currentProjectId={currentProjectId}
        onOpenNewProjectModal={() => setIsNewProjectModalOpen(true)}
        onOpenProject={handleOpenProjectInStudio}
        onDeleteProject={handleDeleteProject}
        sessionSearch={sessionSearch}
        onSearchChange={(val) => {
          setSessionSearch(val);
          fetchSessions(false, val);
        }}
        sessions={sessions}
        currentSessionId={currentSessionId}
        onSelectSession={(sid) => {
          if (sid === currentSessionIdRef.current) {
            if (!isGeneratingRef.current && currentProjectIdRef.current === null) {
              closeWorkspace();
            }
            if (isMobile) setIsSidebarOpen(false);
            return;
          }
          detachActiveStreamOnly();
          setErrorMsg(null);
          setEmptyFolders([]);
          currentProjectIdRef.current = null;
          setCurrentProjectId(null);
          setActiveProjectTitle("Yangi Loyiha");
          const emptyFiles: Record<string, string> = {};
          projectFilesRef.current = emptyFiles;
          setProjectFiles(emptyFiles);
          activeFileNameRef.current = "index.html";
          setActiveFileName("index.html");
          codeOutputModeRef.current = "chat";
          setCodeOutputMode("chat");
          setPreviewDomReport(null);
          setLiveStreamingFile(null);
          closeWorkspace();
          setDiagnostics([]);
          setTerminalEntries([]);
          currentSessionIdRef.current = sid;
          setCurrentSessionId(sid);
          try {
            window.localStorage.removeItem("qwen_v3_last_project_id");
            window.localStorage.removeItem("qwen_v3_active_file");
          } catch {
            // ignore
          }
          if (isMobile) setIsSidebarOpen(false);
        }}
        onDeleteSession={handleDeleteSession}
        theme={theme}
        onToggleTheme={() =>
          setTheme((prev) => (prev === "dark" ? "light" : "dark"))
        }
        onOpenSettings={() => setIsSettingsOpen(true)}
        userProfile={userProfile}
        searchFocusSignal={searchFocusSignal}
      />

      {/* O'NG ASOSIY USTUN: MINIMAL YUQORI SARLAVHA + SUHBAT + ISH MUHITI */}
      <div className="flex-1 flex flex-col min-w-0 min-h-0 overflow-hidden bg-[#FFFFFF] dark:bg-[#111214]">
        <header className="h-12 shrink-0 bg-[#FFFFFF] dark:bg-[#111214] border-b border-[#E4E6EA]/80 dark:border-[#1F2228] px-3 sm:px-4 flex items-center justify-between gap-3 z-20">
          <div className="flex items-center gap-2 min-w-0">
            {(isMobile || !isSidebarOpen) && (
              <>
                <button
                  id="toggle-sidebar-btn"
                  type="button"
                  onClick={() => setIsSidebarOpen((prev) => !prev)}
                  className="p-1.5 rounded-lg hover:bg-[#ECEEF1] dark:hover:bg-[#1F2228] text-[#6B7280] dark:text-[#9CA3AF] hover:text-[#18181B] dark:hover:text-[#ECEEF0] transition-colors cursor-pointer shrink-0"
                  title="Yon panelni ochish"
                  aria-label="Yon panelni ochish"
                >
                  {isMobile ? (
                    <Menu className="w-4 h-4" />
                  ) : (
                    <PanelLeftOpen className="w-4 h-4" />
                  )}
                </button>
                {!isMobile && (
                  <button
                    type="button"
                    onClick={handleNewChat}
                    className="p-1.5 rounded-lg hover:bg-[#ECEEF1] dark:hover:bg-[#1F2228] text-[#6B7280] dark:text-[#9CA3AF] hover:text-[#18181B] dark:hover:text-[#ECEEF0] transition-colors cursor-pointer shrink-0"
                    title="Yangi suhbat"
                    aria-label="Yangi suhbat"
                  >
                    <Plus className="w-4 h-4" />
                  </button>
                )}
              </>
            )}

            <div className="flex items-center gap-1.5 text-[14px] min-w-0 truncate">
              {currentProjectId ? (
                isEditingTitle ? (
                  <form
                    onSubmit={(e) => {
                      e.preventDefault();
                      e.currentTarget.querySelector("input")?.blur();
                    }}
                    className="inline-flex items-center gap-1"
                  >
                    <input
                      type="text"
                      value={editingTitleText}
                      onChange={(e) => setEditingTitleText(e.target.value)}
                      onBlur={() => {
                        if (isEditingTitle) {
                          setIsEditingTitle(false);
                          if (
                            editingTitleText.trim() &&
                            editingTitleText.trim() !== activeProjectTitle
                          ) {
                            handleRenameProject(editingTitleText);
                          }
                        }
                      }}
                      className="px-2.5 py-1 rounded-lg bg-white dark:bg-[#1F2228] border border-[#C9C4BA] dark:border-[#3F3F46] text-[13.5px] text-[#18181B] dark:text-[#ECEEF0] focus:outline-none w-52"
                      autoFocus
                    />
                  </form>
                ) : (
                  <button
                    type="button"
                    onClick={() => {
                      setEditingTitleText(activeProjectTitle);
                      setIsEditingTitle(true);
                    }}
                    className="inline-flex items-center gap-1.5 font-medium text-[#18181B] dark:text-[#ECEEF0] truncate max-w-[240px] sm:max-w-[380px] rounded-lg px-2 py-1 hover:bg-[#ECEEF1] dark:hover:bg-[#1F2228] transition-colors cursor-pointer group"
                    title="Loyiha nomini tahrirlash"
                  >
                    <span className="truncate">{activeProjectTitle}</span>
                    <Pencil className="w-3 h-3 text-[#71717A] opacity-0 group-hover:opacity-100 transition-opacity shrink-0" />
                  </button>
                )
              ) : (
                <span
                  title={activeSessionTitle || "Yangi suhbat"}
                  className="font-medium text-[#18181B] dark:text-[#ECEEF0] truncate max-w-[260px] sm:max-w-[420px] px-1"
                >
                  {activeSessionTitle || "Yangi suhbat"}
                </span>
              )}
            </div>
          </div>

          <div className="flex items-center gap-2 shrink-0">
            {saveToast && (
              <span className="text-[12px] font-medium text-emerald-700 dark:text-emerald-300 whitespace-nowrap">
                {saveToast}
              </span>
            )}

            <button
              id="toggle-debug-btn"
              type="button"
              onClick={() => setIsDebugOpen((prev) => !prev)}
              className={`h-8 w-8 rounded-lg flex items-center justify-center transition-colors cursor-pointer shrink-0 ${
                isDebugOpen
                  ? "bg-[#E8EAEE] dark:bg-[#252930] text-[#18181B] dark:text-[#ECEEF0]"
                  : "text-[#6B7280] dark:text-[#9CA3AF] hover:text-[#18181B] dark:hover:text-[#ECEEF0] hover:bg-[#ECEEF1] dark:hover:bg-[#1F2228]"
              }`}
              title="Debug panel (prompt, xom javob, xatolar)"
              aria-label="Debug panelni ochish"
            >
              <Bug className="w-4 h-4" />
            </button>

            <button
              id="toggle-workspace-btn"
              type="button"
              onClick={() => {
                if (isArtifactOpen) {
                  closeWorkspace();
                } else {
                  turnNavRef.current = onUserOpenWorkspace(
                    turnNavRef.current,
                    null,
                    isGeneratingRef.current,
                  );
                  setIsArtifactOpen(true);
                }
              }}
              className={`h-8 w-8 rounded-lg flex items-center justify-center transition-colors cursor-pointer shrink-0 ${
                isArtifactOpen
                  ? "bg-[#E8EAEE] dark:bg-[#252930] text-[#18181B] dark:text-[#ECEEF0]"
                  : "text-[#6B7280] dark:text-[#9CA3AF] hover:text-[#18181B] dark:hover:text-[#ECEEF0] hover:bg-[#ECEEF1] dark:hover:bg-[#1F2228]"
              }`}
              title={isArtifactOpen ? "Yon panelni yopish" : "Kod va ko'rinish oynasi"}
              aria-label="Kod va ko'rinish oynasini almashtirish"
            >
              <PanelRight className="w-4 h-4" />
            </button>
          </div>
        </header>

        {/* ASOSIY TANA: SUHBAT + O'NG ISH MUHITI */}
        <div className="flex-1 flex min-h-0 relative overflow-hidden">
          <main
            onDragEnter={handleChatDragEnter}
            onDragOver={handleChatDragOver}
            onDragLeave={handleChatDragLeave}
            onDrop={handleChatDrop}
            className={`relative flex-1 flex flex-col min-w-0 min-h-0 bg-[#FFFFFF] dark:bg-[#111214] transition-all duration-200 ${
              isArtifactOpen && !isMobile && !isArtifactFullscreen
                ? "md:w-1/2"
                : "w-full"
            }`}
          >
            {isDraggingChatFiles && (
              <div
                data-testid="chat-dropzone-overlay"
                className="pointer-events-none absolute inset-0 z-40 p-3 sm:p-4 bg-[#FFFFFF]/92 dark:bg-[#111214]/92 backdrop-blur-[3px]"
              >
                <div className="w-full h-full rounded-2xl border-2 border-dashed border-[#B5AFA2] dark:border-[#6E6B62] flex flex-col items-center justify-center gap-2 text-center px-6">
                  <div className="w-11 h-11 rounded-2xl bg-[#EDEAE1] dark:bg-[#252930] flex items-center justify-center text-[#18181B] dark:text-[#ECEEF0]">
                    <ImagePlus className="w-5 h-5" />
                  </div>
                  <p className="text-[15px] font-medium text-[#18181B] dark:text-[#ECEEF0]">
                    Rasm yoki faylni shu yerga tashlang
                  </p>
                  <p className="text-xs text-[#7A776F] dark:text-[#9CA3AF]">
                    PNG, JPG, WEBP, GIF, BMP (ko‘pi bilan {MAX_CHAT_IMAGES} ta, 6 MB gacha) yoki loyiha fayllari
                  </p>
                </div>
              </div>
            )}
            <div
              ref={chatScrollRef}
              className={`flex-1 overflow-y-auto py-8 ${
                isArtifactOpen ? "px-4 sm:px-6" : "px-4 sm:px-8"
              }`}
            >
              <div className="max-w-3xl mx-auto space-y-7">
                {messages.length === 0 ? (
                  <div className="pt-20 sm:pt-32 text-center space-y-2.5">
                    <h1
                      className="text-2xl sm:text-3xl font-medium text-[#18181B] dark:text-[#ECEEF0] tracking-tight"
                      style={{ fontFamily: "Georgia, 'Times New Roman', serif" }}
                    >
                      {currentProjectId
                        ? `«${activeProjectTitle}»`
                        : "Qanday yordam bera olaman?"}
                    </h1>
                    <p className="text-[14px] text-[#7A776F] dark:text-[#9CA3AF] leading-relaxed max-w-md mx-auto">
                      {currentProjectId
                        ? "Loyiha bo'yicha vazifa yozing — o'zgarishlar jonli tarzda yoziladi."
                        : "Savol bering, rasm yuklang, kod yozing yoki yangi loyiha yarating."}
                    </p>
                  </div>
                ) : (
                  (() => {
                    let lastAssistantIdx = -1;
                    for (let i = messages.length - 1; i >= 0; i -= 1) {
                      if (messages[i].role === "assistant") {
                        lastAssistantIdx = i;
                        break;
                      }
                    }
                    return messages.map((msg, idx) => (
                      <div
                        key={msg.id}
                        className={`flex ${msg.role === "user" ? "justify-end" : "justify-start"}`}
                      >
                        {msg.role === "user" ? (
                          <div className="max-w-[85%] sm:max-w-[75%] rounded-2xl px-4 py-2.5 bg-[#EDEAE1] dark:bg-[#252930] text-[14.5px] leading-relaxed text-[#18181B] dark:text-[#ECEEF0] space-y-2 break-words overflow-hidden">
                            {msg.images && msg.images.length > 0 && (
                              <div className="flex flex-wrap gap-2">
                                {msg.images.map((img) => (
                                  <img
                                    key={img.id}
                                    src={img.dataUrl}
                                    alt={img.filename}
                                    className="max-h-40 max-w-[200px] rounded-xl object-cover border border-[#D5D9E0] dark:border-[#363A43]"
                                  />
                                ))}
                              </div>
                            )}
                            <p className="whitespace-pre-wrap break-words">{msg.content}</p>
                          </div>
                        ) : (
                          <div className="w-full py-0.5 flex items-start gap-3 min-w-0">
                            <div
                              aria-hidden="true"
                              className="w-7 h-7 mt-0.5 rounded-lg bg-[#EDEAE1] dark:bg-[#1F2228] border border-[#DFDCD2] dark:border-[#32363E] flex items-center justify-center shrink-0 text-[13px] font-semibold text-[#9A5D3B] dark:text-[#DC8E64] select-none"
                              style={{ fontFamily: "Georgia, 'Times New Roman', serif" }}
                            >
                              M
                            </div>
                            <div className="flex-1 min-w-0">
                            <FormattedMessage
                              messageId={msg.id}
                              content={msg.content}
                              isStreaming={msg.isStreaming}
                              pipelinePhase={msg.pipelinePhase}
                              pipelineMode={msg.pipelineMode}
                              statusStage={msg.statusStage}
                              statusMode={msg.statusMode}
                              statusDetail={msg.statusDetail}
                              statusErrorMessage={msg.statusErrorMessage}
                              statusHistory={msg.statusHistory}
                              executionTrace={msg.executionTrace}
                              finishReason={msg.finishReason}
                              isLatestAssistant={idx === lastAssistantIdx}
                              onCopyCode={handleCopyCode}
                              copiedKey={copiedKey}
                              onSaveCodeToWorkspace={handleSaveCodeBlockToWorkspace}
                              updatedProjectId={msg.updatedProjectId}
                              agentSteps={msg.agentSteps}
                              verification={msg.verification}
                              selfVerification={msg.selfVerification}
                              ephemeralSources={msg.ephemeralSources}
                              onOpenArtifact={() => {
                                turnNavRef.current = onUserOpenWorkspace(
                                  turnNavRef.current,
                                  "preview",
                                  isGeneratingRef.current,
                                );
                                setIsArtifactOpen(true);
                                setArtifactTab("preview");
                              }}
                              onQuickReply={(replyText) =>
                                handleSendMessage(replyText, false)
                              }
                              onContinueResponse={() => handleSendMessage("", true)}
                              onRegenerate={() => void handleRegenerateMessage(idx)}
                              onDeleteMessage={() => void handleDeleteMessage(idx)}
                              actionsDisabled={isGenerating || isSending}
                            />
                            {msg.permissionApprovals &&
                              msg.permissionApprovals.length > 0 && (
                                <div className="space-y-2">
                                  {msg.permissionApprovals.map((approval) => (
                                    <PermissionApprovalCard
                                      key={approval.approval_id}
                                      approval={approval}
                                      disabled={isGenerating || isSending}
                                      onDecide={(item, decision) =>
                                        handlePermissionDecision(msg.id, item, decision)
                                      }
                                      onRevoke={(item) =>
                                        handleRevokePermission(msg.id, item)
                                      }
                                      onRetryAfterApprove={
                                        approval.capability === "host_repo_read"
                                          ? () => void handleRegenerateMessage(idx)
                                          : undefined
                                      }
                                    />
                                  ))}
                                </div>
                              )}
                            </div>
                          </div>
                        )}
                      </div>
                    ));
                  })()
                )}
              </div>
            </div>

            {/* PASTKI MINIMAL CLAUDE COMPOSER */}
            <div
              className={`pb-4 pt-2 bg-[#FFFFFF] dark:bg-[#111214] shrink-0 ${
                isArtifactOpen ? "px-4 sm:px-6" : "px-4 sm:px-8"
              }`}
            >
              <form
                onSubmit={handleFormSubmit}
                className="max-w-3xl mx-auto bg-white dark:bg-[#1F2228] border border-[#DFE2E7] dark:border-[#2F333B] focus-within:border-[#C2C7D0] dark:focus-within:border-[#454A54] rounded-2xl px-3.5 py-2.5 flex flex-col gap-2 transition-colors"
              >
                {modelBootNotice && (
                  <div className="px-2.5 py-1.5 rounded-xl bg-[#F4F5F7] dark:bg-[#111214] border border-[#E4E6EA] dark:border-[#2B2F36] text-xs text-[#6B7280] dark:text-[#9CA3AF] flex items-center gap-2">
                    <Loader2 className="w-3.5 h-3.5 animate-spin shrink-0" />
                    <span className="min-w-0 truncate">{modelBootNotice}</span>
                  </div>
                )}

                {errorMsg && (
                  <div className="px-2.5 py-1.5 rounded-xl bg-rose-500/10 border border-rose-500/25 text-xs text-rose-700 dark:text-rose-300 flex items-center justify-between gap-2">
                    <span className="min-w-0 break-words">{errorMsg}</span>
                    <button
                      type="button"
                      onClick={() => setErrorMsg(null)}
                      className="p-0.5 rounded-md hover:bg-rose-500/15 cursor-pointer shrink-0"
                    >
                      <X className="w-3.5 h-3.5" />
                    </button>
                  </div>
                )}

                {attachedImages.length > 0 && (
                  <div
                    data-testid="composer-image-strip"
                    className="flex items-center gap-2 flex-wrap px-1 pt-0.5"
                  >
                    {attachedImages.map((img) => (
                      <div
                        key={img.id}
                        className="relative group w-16 h-16 rounded-xl overflow-hidden border border-[#D5D9E0] dark:border-[#363A43] bg-[#F4F5F7] dark:bg-[#111214] shrink-0"
                        title={img.filename}
                      >
                        <img
                          src={img.dataUrl}
                          alt={img.filename}
                          className="w-full h-full object-cover"
                        />
                        <button
                          type="button"
                          onClick={() => handleRemoveAttachedImage(img.id)}
                          className="absolute top-1 right-1 w-5 h-5 rounded-full bg-black/70 hover:bg-black/90 text-white flex items-center justify-center transition-colors cursor-pointer"
                          aria-label={`Rasmni olib tashlash: ${img.filename}`}
                          title="Olib tashlash"
                        >
                          <X className="w-3 h-3" />
                        </button>
                      </div>
                    ))}
                    <span className="text-[11px] text-[#71717A] dark:text-[#9CA3AF] select-none ml-1">
                      {attachedImages.length}/{MAX_CHAT_IMAGES} rasm
                    </span>
                  </div>
                )}

                <div className="flex items-end gap-1.5">
                  <input
                    ref={composerUploadInputRef}
                    id="composer-upload-input"
                    type="file"
                    multiple
                    accept={FILE_UPLOAD_ACCEPT}
                    className="hidden"
                    onChange={(e) => {
                      if (e.target.files && e.target.files.length > 0) {
                        const selected = Array.from(e.target.files);
                        const imgFiles = selected.filter((f) => isSupportedChatImageFile(f));
                        const codeFiles = selected.filter((f) => !isSupportedChatImageFile(f));
                        if (imgFiles.length > 0) {
                          void handleAttachChatImages(imgFiles);
                        }
                        if (codeFiles.length > 0) {
                          void handleUploadWorkspaceFiles(codeFiles);
                        }
                      }
                      e.target.value = "";
                    }}
                  />

                  <input
                    ref={composerImageInputRef}
                    id="composer-image-input"
                    type="file"
                    multiple
                    accept={CHAT_IMAGE_ACCEPT}
                    className="hidden"
                    onChange={(e) => {
                      if (e.target.files && e.target.files.length > 0) {
                        void handleAttachChatImages(e.target.files);
                      }
                      e.target.value = "";
                    }}
                  />

                  <button
                    id="composer-upload-btn"
                    type="button"
                    disabled={isUploadingFiles || isGenerating}
                    onClick={() => composerUploadInputRef.current?.click()}
                    className="w-8 h-8 rounded-lg hover:bg-[#F4F5F7] dark:hover:bg-[#2B2F36] disabled:opacity-40 text-[#6B7280] dark:text-[#9CA3AF] hover:text-[#18181B] dark:hover:text-[#ECEEF0] flex items-center justify-center transition-colors cursor-pointer shrink-0"
                    title="Fayl yoki .zip arxiv biriktirish"
                    aria-label="Fayl biriktirish"
                  >
                    {isUploadingFiles ? (
                      <Loader2 className="w-4 h-4 animate-spin" />
                    ) : (
                      <Plus className="w-4 h-4" />
                    )}
                  </button>

                  <button
                    id="composer-image-btn"
                    type="button"
                    disabled={isGenerating || attachedImages.length >= MAX_CHAT_IMAGES}
                    onClick={() => composerImageInputRef.current?.click()}
                    className="w-8 h-8 rounded-lg hover:bg-[#F4F5F7] dark:hover:bg-[#2B2F36] disabled:opacity-40 text-[#6B7280] dark:text-[#9CA3AF] hover:text-[#18181B] dark:hover:text-[#ECEEF0] flex items-center justify-center transition-colors cursor-pointer shrink-0"
                    title="Galereyadan rasm qo'shish (PNG, JPG, WEBP)"
                    aria-label="Galereyadan rasm qo'shish"
                  >
                    <ImagePlus className="w-4 h-4" />
                  </button>

                  <textarea
                    ref={chatInputRef}
                    id="chat-input"
                    rows={1}
                    value={input}
                    onChange={(e) => setInput(e.target.value)}
                    onKeyDown={handleKeyDown}
                    onPaste={handleChatPaste}
                    placeholder={
                      attachedImages.length > 0
                        ? "Rasm haqida savol yozing yoki darhol yuboring..."
                        : currentProjectId
                          ? `«${activeProjectTitle}» uchun vazifa yozing...`
                          : "Xabar yozing yoki rasm tashlang..."
                    }
                    className="flex-1 min-w-0 py-1.5 text-[14.5px] text-[#18181B] dark:text-[#ECEEF0] placeholder:text-[#71717A] dark:placeholder:text-[#71717A] bg-transparent focus:outline-none resize-none max-h-40 leading-relaxed"
                  />

                  {/* O'ng minimal rejim tanlagichi + Yuborish tugmasi */}
                  <div className="flex items-center gap-1 shrink-0">
                    <button
                      id="code-output-mode-toggle"
                      type="button"
                      onClick={() => {
                        const next = codeOutputMode === "workspace" ? "chat" : "workspace";
                        codeOutputModeRef.current = next;
                        setCodeOutputMode(next);
                      }}
                      title={
                        codeOutputMode === "workspace"
                          ? "Loyiha rejimi faol: faqat to'liq yopilgan kod bloklari Ish muhitiga yoziladi"
                          : "Suhbat rejimi (standart): kod chatda qoladi, Ish muhitiga faqat yopilgan <file> tegida yoziladi"
                      }
                      aria-pressed={codeOutputMode === "workspace"}
                      className={`h-8 px-2.5 rounded-lg text-[12px] transition-colors cursor-pointer whitespace-nowrap ${
                        codeOutputMode === "workspace"
                          ? "bg-zinc-900 dark:bg-zinc-100 text-white dark:text-zinc-900 font-medium"
                          : "text-zinc-500 dark:text-zinc-400 hover:text-zinc-900 dark:hover:text-zinc-100 hover:bg-zinc-100 dark:hover:bg-zinc-800"
                      }`}
                    >
                      {codeOutputMode === "workspace" ? "Loyiha" : "Suhbat"}
                    </button>
                    <div ref={modeMenuRef} className="relative">
                      <button
                        id="chat-mode-selector"
                        type="button"
                        aria-haspopup="menu"
                        aria-expanded={isModeMenuOpen}
                        onClick={() => setIsModeMenuOpen((prev) => !prev)}
                        className="h-8 px-2.5 rounded-lg text-[12.5px] text-[#6B7280] dark:text-[#9CA3AF] hover:text-[#18181B] dark:hover:text-[#ECEEF0] hover:bg-[#F4F5F7] dark:hover:bg-[#2B2F36] inline-flex items-center gap-1 transition-colors cursor-pointer whitespace-nowrap"
                        title={activeModeMeta.title}
                      >
                        <span>{activeModeMeta.label}</span>
                        <ChevronDown className="w-3.5 h-3.5 opacity-75" />
                      </button>

                      {isModeMenuOpen && (
                        <div
                          role="menu"
                          aria-label="Javob rejimi"
                          className="studio-popover-surface studio-popover-enter absolute right-0 bottom-10 w-44 py-1 z-30"
                        >
                          {CHAT_MODE_OPTIONS.map((opt) => {
                            const isActive = chatMode === opt.value;
                            return (
                              <button
                                key={opt.value}
                                id={`chat-mode-${opt.value}`}
                                type="button"
                                role="menuitemradio"
                                aria-checked={isActive}
                                onClick={() => {
                                  handleChangeChatMode(opt.value);
                                  setIsModeMenuOpen(false);
                                }}
                                className="w-full px-3 py-1.5 text-left text-[12.5px] flex items-center justify-between gap-2 text-[#18181B] dark:text-[#ECEEF0] hover:bg-[#F4F5F7] dark:hover:bg-[#2B2F36] transition-colors cursor-pointer"
                              >
                                <span className="truncate font-medium">
                                  {opt.label}
                                </span>
                                {isActive && (
                                  <Check className="w-3.5 h-3.5 text-[#18181B] dark:text-[#ECEEF0] shrink-0" />
                                )}
                              </button>
                            );
                          })}
                        </div>
                      )}
                    </div>

                    {isGenerating || isSending ? (
                      <button
                        id="chat-stop-btn"
                        type="button"
                        onClick={handleStopGeneration}
                        className="w-8 h-8 rounded-full bg-rose-500/15 hover:bg-rose-500/25 border border-rose-500/30 text-rose-700 dark:text-rose-300 flex items-center justify-center transition-colors cursor-pointer shrink-0"
                        title="To'xtatish"
                        aria-label="To'xtatish"
                      >
                        <Square className="w-3.5 h-3.5 fill-current" />
                      </button>
                    ) : (
                      <button
                        id="chat-send-btn"
                        type="submit"
                        disabled={
                          isSending ||
                          isGenerating ||
                          (!input.trim() && attachedImages.length === 0)
                        }
                        className="w-8 h-8 rounded-full bg-[#18181B] dark:bg-[#ECEEF0] hover:bg-[#2B2F36] dark:hover:bg-[#D4D8DE] disabled:opacity-30 text-[#FFFFFF] dark:text-[#141619] flex items-center justify-center transition-colors cursor-pointer shrink-0"
                        title="Yuborish"
                        aria-label="Yuborish"
                      >
                        <ArrowUp className="w-4 h-4 stroke-[2.2]" />
                      </button>
                    )}
                  </div>
                </div>
              </form>
            </div>
          </main>

        {/* O'NG PANEL: KOD VA KO'RINISH ISH MUHITI */}
        {workspacePresence.shouldRender && (
          <WorkspacePanel
            animationState={workspacePresence.phase}
            isMobile={isMobile}
            isArtifactFullscreen={isArtifactFullscreen}
            onToggleFullscreen={() => setIsArtifactFullscreen((prev) => !prev)}
            onClose={closeWorkspace}
            artifactTab={artifactTab}
            onChangeArtifactTab={handleUserChangeArtifactTab}
            saveToast={saveToast}
            snapshotsCount={snapshotsCount}
            currentProjectId={currentProjectId}
            onRestoreSnapshot={handleRestoreSnapshot}
            onDownloadZip={() => handleDownloadZip()}
            isGenerating={isGenerating}
            isStreaming={isGenerating}
            previewHtml={previewHtml}
            projectFiles={projectFiles}
            emptyFolders={emptyFolders}
            activeFileName={activeFileName}
            onSelectFile={setActiveFileName}
            onCreateFile={handleCreateWorkspaceFile}
            onRenameFile={handleRenameWorkspaceFile}
            onDeleteFile={handleDeleteWorkspaceFile}
            onCreateFolder={handleCreateWorkspaceFolder}
            onRenameFolder={handleRenameWorkspaceFolder}
            onDeleteFolder={handleDeleteWorkspaceFolder}
            onDownloadFile={handleDownloadSingleFile}
            onUploadFiles={handleUploadWorkspaceFiles}
            isUploadingFiles={isUploadingFiles}
            codeEditorRef={codeEditorRef}
            onEditorChange={handleCodeEditorChange}
            onEditorKeyDown={handleCodeEditorKeyDown}
            onExplicitSave={handleExplicitSave}
            onFormatFile={handleFormatActiveFile}
            diagnostics={diagnostics}
            terminalEntries={terminalEntries}
            isTerminalOpen={isTerminalOpen}
            onToggleTerminalOpen={setIsTerminalOpen}
            isTerminalBusy={isTerminalBusy}
            onRunTerminalCommand={handleRunTerminalCommand}
            onClearTerminal={() => setTerminalEntries([])}
            onFixTerminalIssue={handleFixTerminalIssue}
            liveStreamingFile={liveStreamingFile}
            previewDomReport={previewDomReport}
            previewIssues={previewIssues}
            onAutoFixPreview={handleAutoFixPreview}
          />
        )}
        </div>
      </div>

      <NewProjectModal
        isOpen={isNewProjectModalOpen}
        isSubmitting={isCreatingProject}
        title={newProjectName}
        description={newProjectDesc}
        onChangeTitle={setNewProjectName}
        onChangeDescription={setNewProjectDesc}
        onClose={() => setIsNewProjectModalOpen(false)}
        onSubmit={handleCreateProjectSubmit}
      />

      <SettingsModal
        isOpen={isSettingsOpen}
        onClose={() => setIsSettingsOpen(false)}
        chatMode={chatMode}
        thinkMode={thinkMode}
        onChangeThinkMode={handleChangeThinkMode}
        temperature={temperature}
        onChangeTemperature={handleChangeTemperature}
        webSearchEnabled={ephemeralSearchEnabled}
        onChangeWebSearchEnabled={setEphemeralSearchEnabled}
        onProfileChange={setUserProfile}
      />

      <DebugPanel
        isOpen={isDebugOpen}
        onClose={() => setIsDebugOpen(false)}
        messages={messages}
      />
    </div>
  );
}
