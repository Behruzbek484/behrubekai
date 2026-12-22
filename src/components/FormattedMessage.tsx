import React, { useEffect, useId, useRef, useState } from "react";
import {
  CheckCircle2,
  Loader2,
  Copy,
  Check,
  Play,
  ChevronRight,
  Terminal,
  Brain,
  ChevronDown,
  AlertTriangle,
  AlertCircle,
  BookOpen,
  Pencil,
  Sparkles,
  FolderInput,
  Globe,
  Send,
  RotateCcw,
  Trash2,
  Activity,
} from "lucide-react";
import {
  inferFilenameFromCodeBlock,
} from "../utils/codeHelpers";
import {
  getHighlightFilenameForLang,
  isSafeExternalUrl,
} from "../utils/fileFormats";
import { tokenizeCodeLine, TOKEN_CLASS_MAP } from "../utils/syntaxHighlight";
import { formatCleanMath, tryParseMarkdownTable } from "../utils/mathFormat";
import {
  extractClarificationChoices,
  extractClarificationQuestionGroups,
  extractThinkAndMainContent,
  formatConciseErrorMessage,
  getCompactStatusPillPresentation,
  hasContinueOfferInText,
  mapToolOrPhaseToSimpleStatus,
  sanitizeInternalSystemMentions,
} from "../utils/chatStreamHelpers";
import type {
  AgentStepItem,
  ChatRunMode,
  EphemeralSearchHit,
  ExecutionTrace,
  PipelinePhase,
  SelfVerificationReport,
  StatusStageHistoryItem,
  StatusStageName,
  VerificationReport,
} from "../types/studio";
import { UI_LAYER_PRIORITY } from "../utils/uiLayerStack";
import { useEscapeLayer, useExclusiveMenu } from "../utils/useUiLayerHooks";

interface FormattedMessageProps {
  messageId?: string;
  content: string;
  isStreaming?: boolean;
  pipelinePhase?: PipelinePhase | "tools_check" | "done";
  pipelineMode?: string;
  statusStage?: StatusStageName;
  statusMode?: ChatRunMode;
  statusDetail?: string;
  statusErrorMessage?: string;
  statusHistory?: StatusStageHistoryItem[];
  executionTrace?: ExecutionTrace;
  finishReason?: string;
  onCopyCode: (code: string, key: string) => void;
  copiedKey: string | null;
  updatedProjectId?: number;
  agentSteps?: AgentStepItem[];
  verification?: VerificationReport;
  selfVerification?: SelfVerificationReport;
  ephemeralSources?: EphemeralSearchHit[];
  onOpenArtifact: () => void;
  onContinueResponse?: () => void;
  onQuickReply?: (replyText: string) => void;
  isLatestAssistant?: boolean;
  onSaveCodeToWorkspace?: (fileName: string, code: string) => void;
  onRegenerate?: () => void;
  onDeleteMessage?: () => void;
  actionsDisabled?: boolean;
}

const PHASE_TO_STAGE_FALLBACK: Record<string, StatusStageName> = {
  routing: "reading",
  searching: "searching",
  thinking: "generating",
  workspace_action: "editing",
  verifying: "editing",
  tools_check: "editing",
  deleting: "editing",
  error: "error",
  done: "done",
};

const STAGE_META: Record<
  StatusStageName,
  { label: string; toneClass: string }
> = {
  reading: {
    label: "Reading",
    toneClass:
      "bg-[#F1F3F5] dark:bg-[#16181C] border-[#E2E4E9] dark:border-[#272A30] text-[#4A4844] dark:text-[#C5C1B8]",
  },
  searching: {
    label: "Searching",
    toneClass:
      "bg-sky-500/10 dark:bg-sky-400/10 border-sky-500/25 dark:border-sky-400/25 text-sky-800 dark:text-sky-200",
  },
  editing: {
    label: "Editing",
    toneClass:
      "bg-amber-500/10 dark:bg-amber-400/10 border-amber-500/25 dark:border-amber-400/25 text-amber-800 dark:text-amber-200",
  },
  generating: {
    label: "Generating",
    toneClass:
      "bg-[#F1F3F5] dark:bg-[#16181C] border-[#D9D5CD] dark:border-[#3A3935] text-[#18181B] dark:text-[#ECEEF0]",
  },
  error: {
    label: "Error",
    toneClass:
      "bg-rose-500/10 dark:bg-rose-400/10 border-rose-500/35 dark:border-rose-400/35 text-rose-700 dark:text-rose-300",
  },
  done: {
    label: "Tayyor",
    toneClass:
      "bg-[#F1F3F5]/70 dark:bg-[#16181C]/70 border-[#E2E4E9] dark:border-[#272A30] text-[#6B7280] dark:text-[#9CA3AF]",
  },
};

const MODE_BADGE_LABELS: Record<ChatRunMode, string> = {
  fast: "Fast",
  standard: "Standard",
  think: "Think",
};

function renderStageIcon(stage: StatusStageName, isLive: boolean) {
  if (stage === "error") {
    return <AlertCircle className="w-3.5 h-3.5 text-rose-600 dark:text-rose-400 shrink-0" />;
  }
  if (stage === "done") {
    return <CheckCircle2 className="w-3.5 h-3.5 text-emerald-600 dark:text-emerald-400 shrink-0" />;
  }
  if (stage === "searching") {
    return (
      <Globe
        className={`w-3.5 h-3.5 text-sky-600 dark:text-sky-300 shrink-0 ${
          isLive ? "animate-pulse" : ""
        }`}
      />
    );
  }
  if (stage === "editing") {
    return (
      <Pencil
        className={`w-3.5 h-3.5 text-amber-600 dark:text-amber-300 shrink-0 ${
          isLive ? "animate-pulse" : ""
        }`}
      />
    );
  }
  if (stage === "reading") {
    return (
      <BookOpen
        className={`w-3.5 h-3.5 text-[#6B7280] dark:text-[#9CA3AF] shrink-0 ${
          isLive ? "animate-pulse" : ""
        }`}
      />
    );
  }
  return isLive ? (
    <Loader2 className="w-3.5 h-3.5 animate-spin text-[#6B7280] dark:text-[#9CA3AF] shrink-0" />
  ) : (
    <Sparkles className="w-3.5 h-3.5 text-[#6B7280] dark:text-[#9CA3AF] shrink-0" />
  );
}

export function FormattedMessage({
  messageId,
  content,
  isStreaming,
  pipelinePhase,
  pipelineMode,
  statusStage,
  statusMode,
  statusDetail,
  statusErrorMessage,
  statusHistory,
  executionTrace,
  finishReason,
  onCopyCode,
  copiedKey,
  updatedProjectId,
  agentSteps,
  verification,
  selfVerification,
  ephemeralSources,
  onOpenArtifact,
  onContinueResponse,
  onQuickReply,
  isLatestAssistant,
  onSaveCodeToWorkspace,
  onRegenerate,
  onDeleteMessage,
  actionsDisabled,
}: FormattedMessageProps) {
  const [jsRunOutputs, setJsRunOutputs] = useState<
    Record<
      string,
      { ok: boolean; logs: string[]; error?: string; loading?: boolean }
    >
  >({});
  const [isStatusPopoverOpen, setIsStatusPopoverOpen] = useState<boolean>(false);
  const [isThinkOpen, setIsThinkOpen] = useState<boolean>(false);
  const [isTraceOpen, setIsTraceOpen] = useState<boolean>(false);
  const [thinkElapsedSec, setThinkElapsedSec] = useState<number>(0);
  const thinkStartRef = useRef<number | null>(null);
  const [savedBlockKey, setSavedBlockKey] = useState<string | null>(null);
  const [selectedByGroup, setSelectedByGroup] = useState<Record<string, string[]>>({});
  const [customByGroup, setCustomByGroup] = useState<Record<string, string>>({});
  const [clarificationSubmitted, setClarificationSubmitted] = useState<boolean>(false);
  const savedTimerRef = useRef<number | null>(null);
  const clarificationSubmittingRef = useRef<boolean>(false);
  const statusPillRef = useRef<HTMLDivElement | null>(null);
  const reactMenuId = useId();
  const statusMenuId = `status-popover-${messageId || reactMenuId}`;

  useEffect(() => {
    setIsStatusPopoverOpen((prev) => (prev ? false : prev));
    setIsTraceOpen((prev) => (prev ? false : prev));
    setThinkElapsedSec((prev) => (prev === 0 ? prev : 0));
    thinkStartRef.current = null;
  }, [messageId]);

  useEffect(() => {
    setSelectedByGroup((prev) => (Object.keys(prev).length === 0 ? prev : {}));
    setCustomByGroup((prev) => (Object.keys(prev).length === 0 ? prev : {}));
    setClarificationSubmitted((prev) => (prev ? false : prev));
    clarificationSubmittingRef.current = false;
  }, [content]);

  useEffect(() => {
    return () => {
      if (savedTimerRef.current !== null) {
        window.clearTimeout(savedTimerRef.current);
      }
    };
  }, []);

  const hasAgentSteps = Boolean(agentSteps && agentSteps.length > 0);
  const fallbackStageFromPhase: StatusStageName | undefined =
    pipelinePhase === "routing"
      ? "reading"
      : pipelinePhase && PHASE_TO_STAGE_FALLBACK[pipelinePhase]
        ? PHASE_TO_STAGE_FALLBACK[pipelinePhase]
        : undefined;
  const activeRunningStep = agentSteps
    ? [...agentSteps].reverse().find((s) => s.status === "running") ||
      agentSteps[agentSteps.length - 1]
    : undefined;
  const hasErrorStep = Boolean(
    agentSteps?.some((s) => s.ok === false || s.status === "error" || s.ui_status === "Error"),
  );
  const resolvedStage: StatusStageName | undefined =
    statusStage ||
    fallbackStageFromPhase ||
    (activeRunningStep?.status === "running"
      ? activeRunningStep.ui_status === "Editing"
        ? "editing"
        : "reading"
      : hasErrorStep
        ? "error"
        : isStreaming
          ? "generating"
          : undefined);
  const showEmptyStreamingStatusOnly = !content && !hasAgentSteps && Boolean(isStreaming);
  const historyList = statusHistory || [];
  const hasPopoverContent =
    historyList.length > 0 || hasAgentSteps || Boolean(statusErrorMessage);
  const isStatusMenuActive = Boolean(hasPopoverContent && isStatusPopoverOpen);

  useEffect(() => {
    if (!isStatusMenuActive) return;
    const handleOutside = (event: MouseEvent) => {
      if (statusPillRef.current && !statusPillRef.current.contains(event.target as Node)) {
        setIsStatusPopoverOpen(false);
      }
    };
    document.addEventListener("mousedown", handleOutside);
    return () => document.removeEventListener("mousedown", handleOutside);
  }, [isStatusMenuActive]);

  useEscapeLayer(
    statusMenuId,
    isStatusMenuActive,
    UI_LAYER_PRIORITY.DROPDOWN,
    () => setIsStatusPopoverOpen(false),
  );

  useExclusiveMenu(statusMenuId, isStatusMenuActive, () =>
    setIsStatusPopoverOpen(false),
  );

  const handleRunCode = async (code: string, lang: string, key: string) => {
    setJsRunOutputs((prev) => ({
      ...prev,
      [key]: { ok: true, logs: ["Ishga tushirilmoqda..."], loading: true },
    }));
    try {
      const res = await fetch("/api/code/run", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ language: lang, code }),
      });
      if (res.ok) {
        const data = await res.json();
        const outLines = data.output
          ? String(data.output).split("\n").filter(Boolean)
          : data.ok
            ? ["(Kod xatosiz bajarildi, konsol chiqishi yo'q)"]
            : [];
        setJsRunOutputs((prev) => ({
          ...prev,
          [key]: {
            ok: Boolean(data.ok),
            logs: outLines,
            error: data.error,
            loading: false,
          },
        }));
        return;
      }
      let errMsg = "Backend sandbox so'rovni bajara olmadi.";
      try {
        const errData = await res.json();
        if (errData?.detail || errData?.error) {
          errMsg = String(errData.detail || errData.error);
        }
      } catch {
        // ignore JSON parse errors
      }
      setJsRunOutputs((prev) => ({
        ...prev,
        [key]: {
          ok: false,
          logs: [],
          error: errMsg,
          loading: false,
        },
      }));
      return;
    } catch {
      // Never execute untrusted JS directly inside the main browser window via new Function()
    }
    setJsRunOutputs((prev) => ({
      ...prev,
      [key]: {
        ok: false,
        logs: [],
        error: "Backend sandbox bilan aloqa uzildi — xavfsizlik sababli kod brauzer oynasida ishga tushirilmadi.",
        loading: false,
      },
    }));
  };

  const extractedThinkState = extractThinkAndMainContent(content, {
    isStreaming,
    statusMode,
  });
  let thinkContent: string | null = extractedThinkState.thinkContent;
  const isThinkingLive = extractedThinkState.isThinkingLive;
  let mainContent = extractedThinkState.mainContent;

  const thinkingStage = (() => {
    const stages = executionTrace?.stages;
    if (!stages || stages.length === 0) return undefined;
    for (let i = stages.length - 1; i >= 0; i -= 1) {
      if (stages[i].stage === "thinking") return stages[i];
    }
    return undefined;
  })();

  useEffect(() => {
    const traceStartEpoch =
      typeof thinkingStage?.startedEpochMs === "number" &&
      thinkingStage.startedEpochMs > 0 &&
      thinkingStage.startedEpochMs <= Date.now()
        ? thinkingStage.startedEpochMs
        : null;

    if (!isThinkingLive) {
      if (
        typeof thinkingStage?.durationMs === "number" &&
        thinkingStage.durationMs > 0
      ) {
        setThinkElapsedSec(
          Math.max(1, Math.round(thinkingStage.durationMs / 1000)),
        );
        thinkStartRef.current = null;
        return;
      }
      if (thinkStartRef.current !== null) {
        const finalSec = Math.max(
          1,
          Math.round((Date.now() - thinkStartRef.current) / 1000),
        );
        setThinkElapsedSec(finalSec);
        thinkStartRef.current = null;
      }
      return;
    }

    if (thinkStartRef.current === null) {
      thinkStartRef.current = traceStartEpoch ?? Date.now();
    } else if (
      traceStartEpoch !== null &&
      traceStartEpoch < thinkStartRef.current
    ) {
      thinkStartRef.current = traceStartEpoch;
    }
    setThinkElapsedSec(
      Math.max(1, Math.round((Date.now() - thinkStartRef.current) / 1000)),
    );
    const timer = window.setInterval(() => {
      if (thinkStartRef.current !== null) {
        setThinkElapsedSec(
          Math.max(1, Math.round((Date.now() - thinkStartRef.current) / 1000)),
        );
      }
    }, 500);
    return () => window.clearInterval(timer);
  }, [
    isThinkingLive,
    thinkingStage?.startedEpochMs,
    thinkingStage?.durationMs,
  ]);

  const formatToolTags = (raw: string) =>
    raw
      .replace(
        /<run_js>([\s\S]*?)<\/run_js>/gi,
        (_, c) => `\n\`\`\`javascript:sandbox\n${c.trim()}\n\`\`\`\n`,
      )
      .replace(
        /<run_py>([\s\S]*?)<\/run_py>/gi,
        (_, c) => `\n\`\`\`python:sandbox\n${c.trim()}\n\`\`\`\n`,
      )
      .replace(
        /<tool_result(?:\s+[^>]*)?>([\s\S]*?)<\/tool_result>/gi,
        (_, out) =>
          `\n**Sandbox natijasi:** \`${out.trim().replace(/\n+/g, " | ")}\`\n`,
      );

  if (thinkContent !== null) {
    thinkContent = formatToolTags(thinkContent);
  }
  mainContent = sanitizeInternalSystemMentions(formatToolTags(mainContent));

  const parseFenceHeader = (firstLine: string) => {
    const clean = firstLine.trim();
    const match = clean.match(/^([a-zA-Z0-9_+-]+)(?::([a-zA-Z0-9_./-]+))?$/);
    if (!match) {
      return {
        hasLang: false,
        lang: "javascript",
        targetFile: undefined as string | undefined,
      };
    }
    return {
      hasLang: true,
      lang: match[1].toLowerCase(),
      targetFile: match[2],
    };
  };

  const parseBlocks = (raw: string) => {
    const blocks: Array<{
      type: "code" | "text";
      content: string;
      lang?: string;
      targetFile?: string;
      isUnclosed?: boolean;
    }> = [];
    let remaining = raw;

    while (remaining.length > 0) {
      const fenceIdx = remaining.indexOf("```");
      if (fenceIdx === -1) {
        blocks.push({ type: "text", content: remaining });
        break;
      }

      if (fenceIdx > 0) {
        blocks.push({ type: "text", content: remaining.slice(0, fenceIdx) });
        remaining = remaining.slice(fenceIdx);
      }

      const afterFence = remaining.slice(3);
      const endFenceIdx = afterFence.indexOf("```");

      if (endFenceIdx === -1) {
        const lines = afterFence.split("\n");
        const firstLine = lines[0]?.trim() || "";
        const { hasLang, lang, targetFile } = parseFenceHeader(firstLine);
        const code = hasLang ? lines.slice(1).join("\n") : lines.join("\n");
        blocks.push({
          type: "code",
          content: code,
          lang,
          targetFile,
          isUnclosed: true,
        });
        break;
      } else {
        const blockBody = afterFence.slice(0, endFenceIdx);
        const lines = blockBody.split("\n");
        const firstLine = lines[0]?.trim() || "";
        const { hasLang, lang, targetFile } = parseFenceHeader(firstLine);
        const code = hasLang ? lines.slice(1).join("\n") : lines.join("\n");
        blocks.push({ type: "code", content: code, lang, targetFile });
        remaining = afterFence.slice(endFenceIdx + 3);
      }
    }

    return blocks;
  };

  const blocks = parseBlocks(mainContent);
  const hasUnclosedFence = (mainContent.match(/```/g) || []).length % 2 !== 0;
  const openFileTagCount = (mainContent.match(/<file\s+[^>]+>/gi) || []).length;
  const closeFileTagCount = (mainContent.match(/<\/file>/gi) || []).length;
  const hasUnclosedFileTag = openFileTagCount > closeFileTagCount;
  const hasIncompleteBlock = hasUnclosedFence || hasUnclosedFileTag;
  const hasContinueOffer = hasContinueOfferInText(mainContent);
  const useChatDavomEt =
    (hasContinueOffer || finishReason === "soft_limit") &&
    !hasIncompleteBlock &&
    Boolean(onQuickReply);
  const showContinueButton =
    !isStreaming &&
    ((useChatDavomEt && Boolean(isLatestAssistant)) ||
      (Boolean(onContinueResponse) &&
        (finishReason === "length" ||
          finishReason === "soft_limit" ||
          hasIncompleteBlock ||
          (hasContinueOffer && Boolean(isLatestAssistant)))));
  const clarificationGroups =
    !isStreaming && isLatestAssistant && onQuickReply && !showContinueButton
      ? extractClarificationQuestionGroups(mainContent)
      : [];
  const clarificationChoices =
    !isStreaming &&
    isLatestAssistant &&
    onQuickReply &&
    !showContinueButton &&
    clarificationGroups.length === 0
      ? extractClarificationChoices(mainContent)
      : [];

  const hasThinkDetails = Boolean(thinkContent && thinkContent.trim().length > 0);
  const showSeparateThinkBlock =
    statusMode !== "fast" && (hasThinkDetails || isThinkingLive);

  const showDynamicStatusPill = Boolean(
    resolvedStage &&
      (isStreaming ||
        resolvedStage === "error" ||
        statusStage !== undefined ||
        hasAgentSteps),
  );

  const activeStage: StatusStageName = resolvedStage || "generating";
  const stageMeta = STAGE_META[activeStage];
  const {
    label: primaryPillLabel,
    showAnimatedDots,
    errorReason: pillErrorReason,
  } = getCompactStatusPillPresentation({
    stage: activeStage,
    isStreaming,
    statusDetail,
    statusErrorMessage,
  });
  const isPillLive = Boolean(
    isStreaming && activeStage !== "done" && activeStage !== "error",
  );

  const renderStatusPillNode = () => {
    if (!showDynamicStatusPill) return null;
    return (
      <div ref={statusPillRef} className="relative space-y-1.5" data-status-pill="dynamic">
        <div className="flex flex-wrap items-center gap-1.5">
          <div
            className={`inline-flex items-center gap-1.5 max-w-full rounded-lg border px-2 py-1 text-xs leading-none transition-colors ${stageMeta.toneClass}`}
          >
            <button
              type="button"
              disabled={!hasPopoverContent}
              onClick={() => {
                if (hasPopoverContent) setIsStatusPopoverOpen((prev) => !prev);
              }}
              aria-expanded={hasPopoverContent ? isStatusPopoverOpen : undefined}
              className={`inline-flex items-center gap-1.5 min-w-0 ${
                hasPopoverContent ? "cursor-pointer" : "cursor-default"
              }`}
            >
              {renderStageIcon(activeStage, isPillLive)}
              <span className="inline-flex items-baseline font-medium shrink-0">
                <span>{primaryPillLabel}</span>
                {showAnimatedDots && (
                  <span className="status-dots" aria-hidden="true">
                    <span>.</span>
                    <span>.</span>
                    <span>.</span>
                  </span>
                )}
              </span>
              {activeStage === "error" && pillErrorReason && (
                <span className="truncate max-w-[220px] sm:max-w-[320px] opacity-90">
                  · {pillErrorReason}
                </span>
              )}
              {statusMode && (
                <span className="px-1.5 py-0.5 rounded bg-[#FFFFFF]/85 dark:bg-[#111214]/85 border border-[#E2E4E9] dark:border-[#272A30] text-[10px] font-medium leading-none text-[#52525B] dark:text-[#A1A7B3] shrink-0">
                  {MODE_BADGE_LABELS[statusMode]}
                </span>
              )}
              {hasPopoverContent &&
                (isStatusPopoverOpen ? (
                  <ChevronDown className="w-3 h-3 opacity-65 shrink-0" />
                ) : (
                  <ChevronRight className="w-3 h-3 opacity-65 shrink-0" />
                ))}
            </button>

            {activeStage === "error" && onRegenerate && (
              <button
                type="button"
                disabled={actionsDisabled}
                onClick={onRegenerate}
                className="inline-flex items-center gap-1 px-2 py-0.5 rounded-md bg-rose-600 hover:bg-rose-700 disabled:opacity-45 text-white text-[10.5px] font-medium transition-colors cursor-pointer shrink-0"
              >
                <RotateCcw className="w-3 h-3" />
                <span>Qayta urinish</span>
              </button>
            )}
          </div>
        </div>

        {hasPopoverContent && isStatusPopoverOpen && (
          <div
            data-status-popover="history"
            className="studio-popover-surface studio-popover-enter px-3 py-2.5 space-y-2 text-[12px]"
          >
            {historyList.length > 0 && (
              <div className="space-y-1.5">
                <div className="text-[11px] font-medium text-[#8A857C] dark:text-[#8E8A82]">
                  Jarayon bosqichlari
                </div>
                <div className="flex flex-wrap items-center gap-1.5">
                  {historyList.map((item, hIdx) => {
                    const meta = STAGE_META[item.stage] || STAGE_META.generating;
                    return (
                      <React.Fragment key={`${item.stage}-${hIdx}`}>
                        {hIdx > 0 && (
                          <span className="text-[#8A857C] dark:text-[#7D7971]">→</span>
                        )}
                        <span
                          className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-lg border text-[11px] ${
                            item.status === "error"
                              ? "border-rose-500/35 bg-rose-500/10 text-rose-700 dark:text-rose-300"
                              : "border-[#E2E4E9] dark:border-[#272A30] bg-[#FFFFFF] dark:bg-[#111214] text-[#4A4844] dark:text-[#C5C1B8]"
                          }`}
                          title={item.errorMessage || item.detail || meta.label}
                        >
                          {item.status === "running" ? (
                            <Loader2 className="w-3 h-3 animate-spin shrink-0" />
                          ) : item.status === "error" ? (
                            <AlertCircle className="w-3 h-3 text-rose-600 dark:text-rose-400 shrink-0" />
                          ) : (
                            <CheckCircle2 className="w-3 h-3 text-emerald-600 dark:text-emerald-400 shrink-0" />
                          )}
                          <span className="font-medium">{meta.label}</span>
                          {item.detail && (
                            <span className="text-[#6B7280] dark:text-[#9CA3AF] truncate max-w-[160px]">
                              ({item.detail})
                            </span>
                          )}
                        </span>
                      </React.Fragment>
                    );
                  })}
                </div>
              </div>
            )}

            {statusErrorMessage && (
              <div className="rounded-lg border border-rose-500/30 bg-rose-500/10 px-2.5 py-1.5 text-[11.5px] text-rose-700 dark:text-rose-300">
                {statusErrorMessage}
              </div>
            )}

            {hasAgentSteps && agentSteps && (
              <div className="space-y-1.5 font-mono text-[11.5px] pt-1 border-t border-[#E2E4E9] dark:border-[#272A30]">
                <div className="text-[11px] font-sans font-medium text-[#8A857C] dark:text-[#8E8A82]">
                  Ish muhiti amallari
                </div>
                {agentSteps.map((st, sIdx) => {
                  const mapped = mapToolOrPhaseToSimpleStatus(st.tool, {
                    status: st.status,
                    ok: st.ok,
                    argsPreview: st.args_preview,
                    output: st.output,
                    errorMessage: st.error_message,
                    uiStatus: st.ui_status,
                  });
                  const displayToolName = mapped.uiStatus;
                  const isErrorStep =
                    displayToolName === "Error" ||
                    st.ok === false ||
                    st.status === "error";
                  const singleLineDetail = isErrorStep
                    ? mapped.errorMessage ||
                      formatConciseErrorMessage(
                        st.error_message ||
                          st.output ||
                          "Amalni bajarishda xatolik yuz berdi.",
                      )
                    : st.output
                      ? st.output.split("\n")[0]
                      : "";
                  return (
                    <div
                      key={`${st.step}-${st.tool}-${sIdx}`}
                      className="flex items-start gap-2 text-[#18181B] dark:text-[#ECEEF0]"
                    >
                      {st.status === "running" ? (
                        <Loader2 className="w-3.5 h-3.5 animate-spin text-[#6B7280] dark:text-[#9CA3AF] shrink-0 mt-0.5" />
                      ) : isErrorStep ? (
                        <AlertTriangle className="w-3.5 h-3.5 text-amber-600 dark:text-amber-400 shrink-0 mt-0.5" />
                      ) : (
                        <CheckCircle2 className="w-3.5 h-3.5 text-emerald-600 dark:text-emerald-400 shrink-0 mt-0.5" />
                      )}
                      <div className="min-w-0 flex-1">
                        <div className="truncate flex items-center gap-1.5">
                          <span
                            className={`font-medium ${
                              displayToolName === "Error"
                                ? "text-amber-700 dark:text-amber-300"
                                : displayToolName === "Deleting"
                                  ? "text-rose-700 dark:text-rose-300"
                                  : displayToolName === "Editing"
                                    ? "text-sky-700 dark:text-sky-300"
                                    : displayToolName === "Checking"
                                      ? "text-emerald-700 dark:text-emerald-300"
                                      : "text-[#18181B] dark:text-[#ECEEF0]"
                            }`}
                          >
                            {displayToolName}
                          </span>
                          {st.args_preview && (
                            <span className="text-[#6B7280] dark:text-[#9CA3AF] truncate">
                              ({st.args_preview})
                            </span>
                          )}
                        </div>
                        {singleLineDetail && (
                          <div
                            className={`text-[11px] truncate ${
                              isErrorStep
                                ? "text-amber-700 dark:text-amber-300"
                                : "text-[#6B7280] dark:text-[#9CA3AF]"
                            }`}
                          >
                            {singleLineDetail}
                          </div>
                        )}
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        )}
      </div>
    );
  };

  const hasExecutionTrace = Boolean(
    executionTrace &&
      (executionTrace.routeMode ||
        executionTrace.knowledgeLane ||
        executionTrace.stages.length > 0 ||
        executionTrace.retrievals.length > 0 ||
        executionTrace.toolCalls.length > 0 ||
        executionTrace.permissions.length > 0 ||
        executionTrace.errors.length > 0 ||
        executionTrace.llm),
  );

  const renderExecutionTraceNode = () => {
    if (!hasExecutionTrace || !executionTrace) return null;
    const summaryBits: string[] = [];
    if (executionTrace.routeMode) summaryBits.push(executionTrace.routeMode);
    if (executionTrace.totalDurationMs !== undefined) {
      summaryBits.push(`${executionTrace.totalDurationMs} ms`);
    }
    if (executionTrace.toolCalls.length > 0) {
      summaryBits.push(`${executionTrace.toolCalls.length} tool`);
    }
    if (executionTrace.errors.length > 0) {
      summaryBits.push(`${executionTrace.errors.length} xato`);
    }

    return (
      <div className="pt-1.5">
        <button
          type="button"
          onClick={() => setIsTraceOpen((prev) => !prev)}
          aria-expanded={isTraceOpen}
          data-testid="execution-trace-toggle"
          className="inline-flex items-center gap-1.5 py-0.5 text-[12px] text-[#7A776F] dark:text-[#9CA3AF] hover:text-[#18181B] dark:hover:text-[#ECEEF0] transition-colors cursor-pointer"
        >
          <Activity className="w-3.5 h-3.5 shrink-0" />
          <span className="font-medium">Execution Trace</span>
          {summaryBits.length > 0 && (
            <span className="text-[11px] font-mono tabular-nums text-[#8A857C] dark:text-[#8E8A82]">
              · {summaryBits.join(" · ")}
            </span>
          )}
          {isTraceOpen ? (
            <ChevronDown className="w-3.5 h-3.5 shrink-0 opacity-75" />
          ) : (
            <ChevronRight className="w-3.5 h-3.5 shrink-0 opacity-75" />
          )}
        </button>

        {isTraceOpen && (
          <div
            data-testid="execution-trace-panel"
            className="mt-1.5 rounded-xl border border-[#E2E4E9] dark:border-[#272A30] bg-[#F1F3F5]/75 dark:bg-[#16181C] px-3.5 py-2.5 text-[12px] text-[#18181B] dark:text-[#ECEEF0] space-y-2.5"
          >
            <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-[11.5px] text-[#6B7280] dark:text-[#9CA3AF] border-b border-[#E2E4E9] dark:border-[#272A30] pb-2">
              {executionTrace.routeMode && (
                <span>
                  Yo'nalish:{" "}
                  <strong className="font-mono font-medium text-[#18181B] dark:text-[#ECEEF0]">
                    {executionTrace.routeMode}
                  </strong>
                </span>
              )}
              {executionTrace.knowledgeLane && (
                <span>
                  Oqim:{" "}
                  <strong className="font-mono font-medium text-[#18181B] dark:text-[#ECEEF0]">
                    {executionTrace.knowledgeLane}
                  </strong>
                </span>
              )}
              {executionTrace.routeTriggerSource && (
                <span>
                  Trigger:{" "}
                  <span className="font-mono">{executionTrace.routeTriggerSource}</span>
                </span>
              )}
              {executionTrace.totalDurationMs !== undefined && (
                <span className="font-mono tabular-nums">
                  Vaqt: {executionTrace.totalDurationMs} ms
                </span>
              )}
              {executionTrace.finishReason && (
                <span>
                  Yakun:{" "}
                  <span className="font-mono">{executionTrace.finishReason}</span>
                </span>
              )}
            </div>

            {executionTrace.stages.length > 0 && (
              <div className="space-y-1">
                <div className="text-[11px] font-medium text-[#8A857C] dark:text-[#8E8A82]">
                  Bosqichlar
                </div>
                <div className="space-y-1">
                  {executionTrace.stages.map((st, idx) => (
                    <div
                      key={`${st.stageId}-${idx}`}
                      className="flex items-start justify-between gap-2 text-[11.5px]"
                    >
                      <div className="flex items-start gap-1.5 min-w-0">
                        {st.status === "running" ? (
                          <Loader2 className="w-3.5 h-3.5 animate-spin text-[#6B7280] dark:text-[#9CA3AF] shrink-0 mt-0.5" />
                        ) : st.status === "error" ? (
                          <AlertCircle className="w-3.5 h-3.5 text-rose-600 dark:text-rose-400 shrink-0 mt-0.5" />
                        ) : (
                          <CheckCircle2 className="w-3.5 h-3.5 text-emerald-600 dark:text-emerald-400 shrink-0 mt-0.5" />
                        )}
                        <div className="min-w-0">
                          <span className="font-medium">
                            {st.label || st.stage}
                          </span>
                          {st.detail && (
                            <span className="text-[#6B7280] dark:text-[#9CA3AF] ml-1.5">
                              — {st.detail}
                            </span>
                          )}
                          {st.errorMessage && (
                            <div className="text-rose-700 dark:text-rose-300">
                              {st.errorMessage}
                            </div>
                          )}
                        </div>
                      </div>
                      {st.durationMs !== undefined && (
                        <span className="font-mono tabular-nums text-[#8A857C] dark:text-[#8E8A82] shrink-0">
                          {st.durationMs} ms
                        </span>
                      )}
                    </div>
                  ))}
                </div>
              </div>
            )}

            {executionTrace.retrievals.length > 0 && (
              <div className="space-y-1 pt-1 border-t border-[#E2E4E9] dark:border-[#272A30]">
                <div className="text-[11px] font-medium text-[#8A857C] dark:text-[#8E8A82]">
                  Qidiruv va xotira
                </div>
                <div className="space-y-1">
                  {executionTrace.retrievals.map((ret, rIdx) => (
                    <div
                      key={`${ret.source}-${rIdx}`}
                      className="flex items-start justify-between gap-2 text-[11.5px]"
                    >
                      <div className="min-w-0">
                        <span className="font-mono font-medium">{ret.source}</span>
                        <span className="text-[#6B7280] dark:text-[#9CA3AF] ml-1.5">
                          {ret.skipped
                            ? `o'tkazib yuborildi${ret.skipReason ? ` (${ret.skipReason})` : ""}`
                            : ret.hitsCount !== undefined
                              ? `${ret.hitsCount} ta natija`
                              : "tekshirilmoqda..."}
                        </span>
                        {ret.topTitles && ret.topTitles.length > 0 && (
                          <div className="text-[11px] text-[#6B7280] dark:text-[#9CA3AF] truncate">
                            {ret.topTitles.join(" · ")}
                          </div>
                        )}
                      </div>
                      {ret.durationMs !== undefined && (
                        <span className="font-mono tabular-nums text-[#8A857C] dark:text-[#8E8A82] shrink-0">
                          {ret.durationMs} ms
                        </span>
                      )}
                    </div>
                  ))}
                </div>
              </div>
            )}

            {executionTrace.toolCalls.length > 0 && (
              <div className="space-y-1 pt-1 border-t border-[#E2E4E9] dark:border-[#272A30]">
                <div className="text-[11px] font-medium text-[#8A857C] dark:text-[#8E8A82]">
                  Vosita chaqiruvlari
                </div>
                <div className="space-y-1 font-mono text-[11.5px]">
                  {executionTrace.toolCalls.map((tc, tIdx) => (
                    <div
                      key={`${tc.callId}-${tIdx}`}
                      className="flex items-start justify-between gap-2"
                    >
                      <div className="min-w-0">
                        <div className="flex flex-wrap items-center gap-1.5">
                          <span className="font-medium">
                            #{tc.step} {tc.tool}
                          </span>
                          {tc.scope && (
                            <span className="text-[10.5px] text-[#6B7280] dark:text-[#9CA3AF]">
                              [{tc.scope}]
                            </span>
                          )}
                          {tc.argsPreview && (
                            <span className="text-[#6B7280] dark:text-[#9CA3AF] truncate max-w-[320px]">
                              {tc.argsPreview}
                            </span>
                          )}
                        </div>
                        {(tc.errorMessage || tc.blockedReason || tc.outputPreview) && (
                          <div
                            className={`text-[11px] truncate ${
                              tc.status === "error" || tc.ok === false
                                ? "text-rose-700 dark:text-rose-300"
                                : "text-[#6B7280] dark:text-[#9CA3AF]"
                            }`}
                          >
                            {tc.errorMessage || tc.blockedReason || tc.outputPreview}
                          </div>
                        )}
                      </div>
                      {tc.durationMs !== undefined && (
                        <span className="tabular-nums text-[#8A857C] dark:text-[#8E8A82] shrink-0">
                          {tc.durationMs} ms
                        </span>
                      )}
                    </div>
                  ))}
                </div>
              </div>
            )}

            {executionTrace.permissions.length > 0 && (
              <div className="space-y-1 pt-1 border-t border-[#E2E4E9] dark:border-[#272A30]">
                <div className="text-[11px] font-medium text-[#8A857C] dark:text-[#8E8A82]">
                  Ruxsat so'rovlari
                </div>
                {executionTrace.permissions.map((perm, pIdx) => (
                  <div
                    key={`${perm.approvalId}-${pIdx}`}
                    className="text-[11.5px] text-[#6B7280] dark:text-[#9CA3AF]"
                  >
                    <span className="font-mono font-medium text-[#18181B] dark:text-[#ECEEF0]">
                      {perm.tool}
                    </span>{" "}
                    ({perm.scope})
                    {perm.reason ? ` — ${perm.reason}` : ""}
                  </div>
                ))}
              </div>
            )}

            {executionTrace.errors.length > 0 && (
              <div className="space-y-1 pt-1 border-t border-[#E2E4E9] dark:border-[#272A30]">
                <div className="text-[11px] font-medium text-rose-700 dark:text-rose-300">
                  Xatolar
                </div>
                {executionTrace.errors.map((err, eIdx) => (
                  <div
                    key={eIdx}
                    className="text-[11.5px] text-rose-700 dark:text-rose-300"
                  >
                    {err.stage ? `[${err.stage}] ` : ""}
                    {err.errorMessage}
                  </div>
                ))}
              </div>
            )}

            {executionTrace.llm && (
              <div className="pt-1 border-t border-[#E2E4E9] dark:border-[#272A30] flex flex-wrap items-center gap-x-4 gap-y-1 text-[11px] text-[#6B7280] dark:text-[#9CA3AF] font-mono tabular-nums">
                {executionTrace.llm.model && (
                  <span>Model: {executionTrace.llm.model}</span>
                )}
                {executionTrace.llm.promptTokens !== undefined && (
                  <span>Prompt: {executionTrace.llm.promptTokens} tok</span>
                )}
                {executionTrace.llm.budgetTotal !== undefined && (
                  <span>
                    Byudjet: {executionTrace.llm.budgetUsed ?? 0}/
                    {executionTrace.llm.budgetTotal}
                  </span>
                )}
                {executionTrace.llm.ttftMs !== undefined && (
                  <span>TTFT: {executionTrace.llm.ttftMs} ms</span>
                )}
                {executionTrace.llm.durationMs !== undefined && (
                  <span>Gen: {executionTrace.llm.durationMs} ms</span>
                )}
                {executionTrace.llm.outputChars !== undefined && (
                  <span>Chiqish: {executionTrace.llm.outputChars} belgi</span>
                )}
                {executionTrace.llm.droppedSections &&
                  executionTrace.llm.droppedSections.length > 0 && (
                    <span className="text-amber-700 dark:text-amber-300">
                      Qisqartirilgan: {executionTrace.llm.droppedSections.join(", ")}
                    </span>
                  )}
              </div>
            )}
          </div>
        )}
      </div>
    );
  };

  if (showEmptyStreamingStatusOnly) {
    return (
      <div className="space-y-2.5 text-[15px] leading-relaxed text-[#18181B] dark:text-[#ECEEF0]">
        {renderStatusPillNode()}
        {renderExecutionTraceNode()}
      </div>
    );
  }

  return (
    <div className="space-y-3.5 text-[15px] leading-relaxed text-[#18181B] dark:text-[#ECEEF0]">
      {renderStatusPillNode()}

      {showSeparateThinkBlock && (
        <div
          className="text-[13.5px]"
          data-thinking-block="separate"
        >
          <button
            type="button"
            disabled={!hasThinkDetails}
            onClick={() => {
              if (hasThinkDetails) setIsThinkOpen((prev) => !prev);
            }}
            aria-expanded={hasThinkDetails ? isThinkOpen : undefined}
            className={`inline-flex items-center gap-2 py-1 text-[13.5px] text-[#7A776F] dark:text-[#9CA3AF] transition-colors ${
              hasThinkDetails
                ? "hover:text-[#18181B] dark:hover:text-[#ECEEF0] cursor-pointer"
                : "cursor-default"
            }`}
          >
            {isThinkingLive ? (
              <span className="inline-flex items-center gap-0.5 text-[#C87D55] shrink-0" aria-hidden="true">
                <Loader2 className="w-3.5 h-3.5 animate-spin" />
              </span>
            ) : (
              <Brain className="w-3.5 h-3.5 text-[#71717A] dark:text-[#71717A] shrink-0" />
            )}
            <span className="truncate font-normal">
              {isThinkingLive ? "Fikrlash jarayoni davom etmoqda" : "Fikrlash jarayoni"}
            </span>
            {thinkElapsedSec > 0 && (
              <span className="text-[12.5px] tabular-nums text-[#71717A] dark:text-[#7D7B73] shrink-0">
                {thinkElapsedSec}s
              </span>
            )}
            {hasThinkDetails && (
              <span className="inline-flex items-center text-[#71717A] dark:text-[#7D7B73] shrink-0">
                {isThinkOpen ? (
                  <ChevronDown className="w-3.5 h-3.5" />
                ) : (
                  <ChevronRight className="w-3.5 h-3.5" />
                )}
              </span>
            )}
          </button>

          {hasThinkDetails && thinkContent && (
            <div
              className={`grid transition-[grid-template-rows,opacity] duration-200 ease-out ${
                isThinkOpen ? "grid-rows-[1fr] opacity-100 mt-1" : "grid-rows-[0fr] opacity-0"
              }`}
            >
              <div className="overflow-hidden">
                <div className="ml-1.5 pl-3.5 py-1.5 border-l border-[#DFDDD5] dark:border-[#2B2F36] text-[12.5px] text-[#6B7280] dark:text-[#9CA3AF] whitespace-pre-wrap leading-relaxed font-sans">
                  {formatCleanMath(thinkContent)}
                </div>
              </div>
            </div>
          )}
        </div>
      )}

      {!isStreaming && !mainContent.trim() && hasThinkDetails && (
        <p className="text-[13.5px] text-[#7A776F] dark:text-[#9CA3AF] italic">
          Javob yakunlanmadi — qayta urinib ko‘ring.
        </p>
      )}

      {blocks.map((block, idx) => {
        if (block.type === "code") {
          const lang = block.lang || "javascript";
          const codeContent = block.content;
          const blockKey = `code-${idx}`;
          const isProjectFile =
            Boolean(block.targetFile) && block.targetFile !== "sandbox";
          const isRunnable =
            !isProjectFile &&
            (lang === "js" ||
              lang === "javascript" ||
              lang === "ts" ||
              lang === "typescript" ||
              lang === "py" ||
              lang === "python" ||
              lang === "sql" ||
              lang === "sqlite" ||
              lang === "sqlite3");
          const highlightFile = getHighlightFilenameForLang(lang, block.targetFile);
          const runResult = jsRunOutputs[blockKey];

          return (
            <div
              key={idx}
              className="rounded-xl overflow-hidden border border-[#E2E4E9] dark:border-[#272A30] bg-[#F1F3F5]/75 dark:bg-[#16181C] my-3"
            >
              <div className="flex items-center justify-between px-3.5 py-2 bg-[#F1F3F5] dark:bg-[#16181C] border-b border-[#E2E4E9] dark:border-[#272A30] text-[11.5px] text-[#6B7280] dark:text-[#9CA3AF] font-mono">
                <div className="flex items-center gap-2 min-w-0">
                  <span className="lowercase">{lang}</span>
                  {block.targetFile && (
                    <span className="px-2 py-0.5 rounded-lg bg-[#FFFFFF] dark:bg-[#111214] border border-[#E2E4E9] dark:border-[#272A30] text-[#18181B] dark:text-[#ECEEF0] text-[10.5px] font-sans truncate">
                      {block.targetFile}
                    </span>
                  )}
                  {block.isUnclosed && isStreaming && (
                    <span className="text-[10.5px] text-[#6B7280] dark:text-[#9CA3AF] flex items-center gap-1">
                      <Loader2 className="w-2.5 h-2.5 animate-spin" />
                      <span>yozilmoqda...</span>
                    </span>
                  )}
                </div>
                <div className="flex items-center gap-1 shrink-0">
                  {onSaveCodeToWorkspace &&
                    !updatedProjectId &&
                    !block.isUnclosed &&
                    codeContent.trim().length > 0 &&
                    block.targetFile !== "sandbox" &&
                    !codeContent.includes("<<<<<<< SEARCH") && (
                      <button
                        type="button"
                        onClick={() => {
                          const inferredFile = inferFilenameFromCodeBlock(
                            lang,
                            block.targetFile,
                            codeContent,
                          );
                          onSaveCodeToWorkspace(inferredFile, codeContent);
                          setSavedBlockKey(blockKey);
                          if (savedTimerRef.current !== null) {
                            window.clearTimeout(savedTimerRef.current);
                          }
                          savedTimerRef.current = window.setTimeout(() => setSavedBlockKey(null), 1800);
                        }}
                        className="flex items-center gap-1 px-2 py-1 rounded-lg hover:bg-[#E7E4DC] dark:hover:bg-[#2C2B28] text-[#6B7280] dark:text-[#9CA3AF] hover:text-[#18181B] dark:hover:text-[#ECEEF0] transition-colors text-[11px] font-sans cursor-pointer"
                        title="Ushbu kodni ish muhiti fayliga ochish"
                      >
                        {savedBlockKey === blockKey ? (
                          <>
                            <Check className="w-3 h-3 text-emerald-600 dark:text-emerald-400" />
                            <span className="text-emerald-700 dark:text-emerald-300">Ochildi</span>
                          </>
                        ) : (
                          <>
                            <FolderInput className="w-3 h-3" />
                            <span>Ish muhitiga</span>
                          </>
                        )}
                      </button>
                    )}
                  {isRunnable && (
                    <button
                      type="button"
                      onClick={() => handleRunCode(codeContent, lang, blockKey)}
                      className="flex items-center gap-1 px-2 py-1 rounded-lg hover:bg-[#E7E4DC] dark:hover:bg-[#2C2B28] text-[#6B7280] dark:text-[#9CA3AF] hover:text-[#18181B] dark:hover:text-[#ECEEF0] transition-colors text-[11px] font-sans cursor-pointer"
                      title="Kodni sandboxda tekshirish"
                    >
                      <Play className="w-2.5 h-2.5 fill-current text-emerald-600 dark:text-emerald-400" />
                      <span>Sinab ko'rish</span>
                    </button>
                  )}
                  <button
                    type="button"
                    onClick={() => onCopyCode(codeContent, blockKey)}
                    className="flex items-center gap-1 px-2 py-1 rounded-lg hover:bg-[#E7E4DC] dark:hover:bg-[#2C2B28] text-[#6B7280] dark:text-[#9CA3AF] hover:text-[#18181B] dark:hover:text-[#ECEEF0] transition-colors text-[11px] font-sans cursor-pointer"
                  >
                    {copiedKey === blockKey ? (
                      <>
                        <Check className="w-3 h-3 text-emerald-600 dark:text-emerald-400" />
                        <span className="text-emerald-700 dark:text-emerald-300">Nusxalandi</span>
                      </>
                    ) : (
                      <>
                        <Copy className="w-3 h-3" />
                        <span>Nusxa</span>
                      </>
                    )}
                  </button>
                </div>
              </div>
              <pre className="p-4 overflow-x-auto text-[12.5px] font-mono bg-[#FFFFFF] dark:bg-[#1C1C1A] text-[#18181B] dark:text-[#ECEEF0] leading-[1.65]">
                <code>
                  {codeContent.split("\n").map((codeLine, clIdx) => (
                    <span key={clIdx} className="block">
                      {codeLine.length === 0 ? (
                        "\n"
                      ) : (
                        tokenizeCodeLine(codeLine, highlightFile).map((tok, tIdx) => (
                          <span key={tIdx} className={TOKEN_CLASS_MAP[tok.type]}>
                            {tok.value}
                          </span>
                        ))
                      )}
                    </span>
                  ))}
                </code>
              </pre>
              {runResult && (
                <div className="border-t border-[#E2E4E9] dark:border-[#272A30] bg-[#F1F3F5]/70 dark:bg-[#16181C] px-3.5 py-2.5 font-mono text-xs">
                  <div className="flex items-center justify-between text-[11px] text-[#6B7280] dark:text-[#9CA3AF] mb-1">
                    <span className="flex items-center gap-1.5">
                      <Terminal className="w-3 h-3 text-emerald-600 dark:text-emerald-400" />
                      <span>Natija</span>
                    </span>
                    <button
                      type="button"
                      onClick={() =>
                        setJsRunOutputs((prev) => {
                          const next = { ...prev };
                          delete next[blockKey];
                          return next;
                        })
                      }
                      className="text-[#6B7280] dark:text-[#9CA3AF] hover:text-[#18181B] dark:hover:text-[#ECEEF0] cursor-pointer"
                    >
                      Yopish
                    </button>
                  </div>
                  {runResult.logs.map((logLine, lIdx) => (
                    <div
                      key={lIdx}
                      className="text-emerald-700 dark:text-emerald-300 whitespace-pre-wrap"
                    >
                      {logLine}
                    </div>
                  ))}
                  {!runResult.ok && runResult.error && (
                    <div className="text-rose-600 dark:text-rose-400 mt-1">
                      Xato: {runResult.error}
                    </div>
                  )}
                </div>
              )}
            </div>
          );
        }

        const renderInline = (text: string): React.ReactNode[] =>
          text
            .split(/(\*\*[^*]+\*\*|~~[^~]+~~|`[^`]+`|\[[^\]]+\]\([^)]+\)|\*[^*\n]+\*)/g)
            .map((seg, sIdx) => {
              if (!seg) return null;
              if (seg.startsWith("**") && seg.endsWith("**") && seg.length > 4) {
                return (
                  <strong key={sIdx} className="font-semibold text-[#18181B] dark:text-[#ECEEF0]">
                    {formatCleanMath(seg.slice(2, -2))}
                  </strong>
                );
              }
              if (seg.startsWith("~~") && seg.endsWith("~~") && seg.length > 4) {
                return (
                  <del key={sIdx} className="text-[#8A857C] dark:text-[#7D7971] line-through">
                    {formatCleanMath(seg.slice(2, -2))}
                  </del>
                );
              }
              if (seg.startsWith("*") && seg.endsWith("*") && seg.length > 2 && !seg.startsWith("**")) {
                return (
                  <em key={sIdx} className="italic text-[#18181B] dark:text-[#ECEEF0]">
                    {formatCleanMath(seg.slice(1, -1))}
                  </em>
                );
              }
              if (seg.startsWith("`") && seg.endsWith("`") && seg.length > 2) {
                return (
                  <code
                    key={sIdx}
                    className="px-1.5 py-0.5 rounded-md bg-[#F1F3F5] dark:bg-[#16181C] border border-[#E2E4E9] dark:border-[#272A30] text-[#18181B] dark:text-[#ECEEF0] font-mono text-[12.5px]"
                  >
                    {seg.slice(1, -1)}
                  </code>
                );
              }
              const linkMatch = seg.match(/^\[([^\]]+)\]\(([^)]+)\)$/);
              if (linkMatch) {
                const label = linkMatch[1];
                const rawHref = linkMatch[2].trim();
                if (isSafeExternalUrl(rawHref)) {
                  return (
                    <a
                      key={sIdx}
                      href={rawHref}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="text-blue-700 dark:text-sky-300 hover:underline underline-offset-2"
                    >
                      {label}
                    </a>
                  );
                }
                return <span key={sIdx}>{label}</span>;
              }
              return formatCleanMath(seg);
            });

        const rawLines = block.content.split("\n");
        const renderedNodes: React.ReactNode[] = [];
        let lineIdx = 0;

        while (lineIdx < rawLines.length) {
          const line = rawLines[lineIdx];
          const trimmed = line.trim();
          if (!trimmed) {
            lineIdx += 1;
            continue;
          }

          const table = tryParseMarkdownTable(rawLines, lineIdx);
          if (table) {
            const tblKey = `tbl-${idx}-${lineIdx}`;
            const tsvText = [
              table.headers.join("\t"),
              ...table.rows.map((r) => r.join("\t")),
            ].join("\n");
            renderedNodes.push(
              <div
                key={`tbl-${lineIdx}`}
                className="relative group overflow-hidden rounded-xl border border-[#E2E4E9] dark:border-[#272A30] bg-[#FFFFFF] dark:bg-[#1C1C1A] my-2.5"
              >
                <button
                  type="button"
                  onClick={() => onCopyCode(tsvText, tblKey)}
                  title="Jadvalni nusxalash"
                  className="absolute top-1.5 right-1.5 z-10 inline-flex items-center gap-1 px-2 py-0.5 rounded-lg bg-[#F1F3F5]/90 dark:bg-[#16181C]/90 border border-[#E2E4E9] dark:border-[#272A30] text-[11px] text-[#6B7280] dark:text-[#9CA3AF] hover:text-[#18181B] dark:hover:text-[#ECEEF0] opacity-0 group-hover:opacity-100 focus:opacity-100 transition-opacity cursor-pointer"
                >
                  {copiedKey === tblKey ? (
                    <Check className="w-3 h-3 text-emerald-600 dark:text-emerald-400" />
                  ) : (
                    <Copy className="w-3 h-3" />
                  )}
                </button>
                <div className="overflow-x-auto">
                  <table className="w-full border-collapse text-left text-[13px]">
                    <thead className="bg-[#F1F3F5]/60 dark:bg-[#16181C]/70 border-b border-[#E2E4E9] dark:border-[#272A30] text-[#18181B] dark:text-[#ECEEF0]">
                      <tr>
                        {table.headers.map((h, hIdx) => (
                          <th key={hIdx} className="px-3 py-2 font-semibold whitespace-nowrap">
                            {renderInline(h)}
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#E2E4E9] dark:divide-[#272A30]">
                      {table.rows.map((row, rIdx) => (
                        <tr key={rIdx} className="hover:bg-[#F1F3F5]/50 dark:hover:bg-[#16181C]/60">
                          {row.map((cell, cIdx) => (
                            <td key={cIdx} className="px-3 py-2 text-[#18181B] dark:text-[#ECEEF0] align-top">
                              {renderInline(cell)}
                            </td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>,
            );
            lineIdx = table.nextIndex;
            continue;
          }

          if (/^[-*_]{3,}$/.test(trimmed)) {
            renderedNodes.push(
              <hr key={`hr-${lineIdx}`} className="border-t border-[#E2E4E9] dark:border-[#272A30] my-3" />,
            );
            lineIdx += 1;
            continue;
          }

          if (trimmed.startsWith("> ")) {
            const quoteLines: string[] = [];
            while (lineIdx < rawLines.length && rawLines[lineIdx].trim().startsWith("> ")) {
              quoteLines.push(rawLines[lineIdx].trim().slice(2));
              lineIdx += 1;
            }
            renderedNodes.push(
              <blockquote
                key={`bq-${lineIdx}`}
                className="rounded-xl bg-[#F1F3F5]/75 dark:bg-[#16181C] border border-[#E2E4E9] dark:border-[#272A30] px-4 py-2.5 text-[14px] text-[#4A4844] dark:text-[#C5C1B8] space-y-1 my-2"
              >
                {quoteLines.map((ql, qIdx) => (
                  <p key={qIdx}>{renderInline(ql)}</p>
                ))}
              </blockquote>,
            );
            continue;
          }

          if (trimmed.startsWith("### ")) {
            renderedNodes.push(
              <h4
                key={`h4-${lineIdx}`}
                className="text-[15.5px] font-semibold text-[#18181B] dark:text-[#ECEEF0] pt-2"
              >
                {renderInline(trimmed.slice(4))}
              </h4>,
            );
            lineIdx += 1;
            continue;
          }
          if (trimmed.startsWith("## ")) {
            renderedNodes.push(
              <h3
                key={`h3-${lineIdx}`}
                className="text-[16.5px] font-semibold text-[#18181B] dark:text-[#ECEEF0] pt-2"
              >
                {renderInline(trimmed.slice(3))}
              </h3>,
            );
            lineIdx += 1;
            continue;
          }
          if (trimmed.startsWith("# ")) {
            renderedNodes.push(
              <h2
                key={`h2-${lineIdx}`}
                className="text-[18px] font-semibold text-[#18181B] dark:text-[#ECEEF0] pt-2"
              >
                {renderInline(trimmed.slice(2))}
              </h2>,
            );
            lineIdx += 1;
            continue;
          }

          const taskMatch = trimmed.match(/^[-*]\s+\[([ xX])\]\s+([\s\S]+)$/);
          if (taskMatch) {
            const isChecked = taskMatch[1].toLowerCase() === "x";
            const leadingSpaces = line.length - line.trimStart().length;
            const indentClass = leadingSpaces >= 2 ? "pl-5" : "pl-1";
            renderedNodes.push(
              <div key={`chk-${lineIdx}`} className={`flex items-start gap-2.5 ${indentClass}`}>
                <span
                  className={`mt-1.5 w-3.5 h-3.5 rounded border flex items-center justify-center shrink-0 text-[10px] ${
                    isChecked
                      ? "bg-emerald-500/15 border-emerald-500/50 text-emerald-700 dark:text-emerald-300"
                      : "bg-[#FFFFFF] dark:bg-[#16181C] border-[#D3CFC7] dark:border-[#3E3D39] text-transparent"
                  }`}
                >
                  ✓
                </span>
                <span className={`flex-1 ${isChecked ? "text-[#8A857C] dark:text-[#7D7971] line-through" : ""}`}>
                  {renderInline(taskMatch[2])}
                </span>
              </div>,
            );
            lineIdx += 1;
            continue;
          }

          if (trimmed.startsWith("- ") || trimmed.startsWith("* ")) {
            const itemBody = trimmed.slice(2).trimStart();
            const leadingSpaces = line.length - line.trimStart().length;
            const indentClass = leadingSpaces >= 2 ? "pl-5" : "pl-1";
            renderedNodes.push(
              <div key={`ul-${lineIdx}`} className={`flex items-start gap-2.5 ${indentClass}`}>
                <span className="mt-2.5 w-1.5 h-1.5 rounded-full bg-[#8A857C] dark:bg-[#7D7971] shrink-0" />
                <span className="flex-1">{renderInline(itemBody)}</span>
              </div>,
            );
            lineIdx += 1;
            continue;
          }

          const numMatch = trimmed.match(/^(\d{1,2})\.\s+([\s\S]+)$/);
          if (numMatch) {
            renderedNodes.push(
              <div key={`ol-${lineIdx}`} className="flex items-start gap-2 pl-1">
                <span className="text-[#6B7280] dark:text-[#9CA3AF] font-semibold tabular-nums shrink-0 min-w-[1.25rem]">
                  {numMatch[1]}.
                </span>
                <span className="flex-1">{renderInline(numMatch[2])}</span>
              </div>,
            );
            lineIdx += 1;
            continue;
          }

          renderedNodes.push(
            <p key={`p-${lineIdx}`} className="whitespace-pre-wrap leading-relaxed">
              {renderInline(line)}
            </p>,
          );
          lineIdx += 1;
        }

        return (
          <div key={idx} className="space-y-2.5">
            {renderedNodes}
          </div>
        );
      })}

      {clarificationGroups.length > 0 && onQuickReply && (
        <div
          className="mt-3 rounded-2xl border border-[#E2E4E9] dark:border-[#272A30] bg-[#F1F3F5]/75 dark:bg-[#16181C] p-4 space-y-3"
          aria-label="Tezkor tanlov savollari"
        >
          <div className="flex items-center justify-between gap-2">
            <span className="text-[12.5px] font-semibold text-[#18181B] dark:text-[#ECEEF0]">
              Variantlarni belgilang
            </span>
            <span className="text-[11.5px] text-[#6B7280] dark:text-[#9CA3AF]">
              Bir nechta tanlash mumkin
            </span>
          </div>

          <div className="space-y-3">
            {clarificationGroups.map((group, gIdx) => {
              const selected = selectedByGroup[group.id] || [];
              const customVal = customByGroup[group.id] || "";
              return (
                <div key={group.id} className="space-y-1.5">
                  <div className="text-[13px] font-medium text-[#18181B] dark:text-[#ECEEF0]">
                    {clarificationGroups.length > 1 && !/^\d+[.)]\s/.test(group.question)
                      ? `${gIdx + 1}. ${group.question}`
                      : group.question}
                  </div>
                  {group.options.length > 0 && (
                    <div className="flex flex-wrap gap-1.5">
                      {group.options.map((opt) => {
                        const isChecked = selected.includes(opt);
                        return (
                          <label
                            key={opt}
                            className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl border text-[12.5px] cursor-pointer transition-colors select-none ${
                              isChecked
                                ? "bg-[#FFFFFF] dark:bg-[#111214] border-[#18181B] dark:border-[#ECEEF0] text-[#18181B] dark:text-[#ECEEF0] font-medium"
                                : "bg-[#FFFFFF] dark:bg-[#111214]/70 border-[#E2E4E9] dark:border-[#272A30] text-[#4A4844] dark:text-[#C5C1B8] hover:border-[#C9C4BA] dark:hover:border-[#3F3F46]"
                            }`}
                          >
                            <input
                              type="checkbox"
                              checked={isChecked}
                              disabled={clarificationSubmitted}
                              onChange={() => {
                                setSelectedByGroup((prev) => {
                                  const cur = prev[group.id] || [];
                                  const next = cur.includes(opt)
                                    ? cur.filter((item) => item !== opt)
                                    : [...cur, opt];
                                  return { ...prev, [group.id]: next };
                                });
                              }}
                              className="w-3.5 h-3.5 rounded border-[#D3CFC7] accent-[#18181B] dark:accent-[#ECEEF0] cursor-pointer"
                            />
                            <span>{opt}</span>
                          </label>
                        );
                      })}
                    </div>
                  )}
                  {(group.allowCustom || group.options.length === 0) && (
                    <input
                      type="text"
                      value={customVal}
                      disabled={clarificationSubmitted}
                      onChange={(e) =>
                        setCustomByGroup((prev) => ({
                          ...prev,
                          [group.id]: e.target.value,
                        }))
                      }
                      placeholder="Boshqa javob..."
                      aria-label={`${group.question} — boshqa javob`}
                      className="w-full sm:max-w-sm px-3 py-1.5 rounded-xl bg-[#FFFFFF] dark:bg-[#111214] border border-[#E2E4E9] dark:border-[#272A30] focus:border-[#C9C4BA] dark:focus:border-[#3F3F46] focus:outline-none text-[12.5px] text-[#18181B] dark:text-[#ECEEF0] placeholder:text-[#8A857C] dark:placeholder:text-[#7D7971]"
                    />
                  )}
                </div>
              );
            })}
          </div>

          <div className="pt-1 flex items-center justify-end">
            {(() => {
              const lines: string[] = [];
              clarificationGroups.forEach((group, gIdx) => {
                const picked = [
                  ...(selectedByGroup[group.id] || []),
                  (customByGroup[group.id] || "").trim(),
                ].filter(Boolean);
                if (picked.length > 0) {
                  if (clarificationGroups.length === 1) {
                    lines.push(picked.join(", "));
                  } else {
                    const cleanLabel = group.question
                      .replace(/^\d+[.)]\s*/, "")
                      .replace(/\?+$/, "")
                      .trim();
                    lines.push(`${gIdx + 1}. ${cleanLabel}: ${picked.join(", ")}`);
                  }
                }
              });
              const canSubmit = lines.length > 0 && !clarificationSubmitted;
              return (
                <button
                  type="button"
                  disabled={!canSubmit}
                  onClick={() => {
                    if (!canSubmit || clarificationSubmittingRef.current) return;
                    clarificationSubmittingRef.current = true;
                    setClarificationSubmitted(true);
                    onQuickReply(lines.join("\n"));
                  }}
                  className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-xl bg-[#18181B] dark:bg-[#ECEEF0] hover:bg-[#343330] dark:hover:bg-[#D5D9E0] disabled:opacity-40 disabled:cursor-not-allowed text-[#FFFFFF] dark:text-[#111214] text-xs font-medium transition-colors cursor-pointer"
                >
                  <Send className="w-3 h-3" />
                  <span>
                    {clarificationSubmitted
                      ? "Yuborildi"
                      : "Tanlanganlarni yuborish"}
                  </span>
                </button>
              );
            })()}
          </div>
        </div>
      )}

      {clarificationChoices.length >= 2 && onQuickReply && (
        <div
          className="pt-2 flex flex-wrap items-center gap-2"
          aria-label="Tezkor tanlov variantlari"
        >
          {clarificationChoices.map((choice, cIdx) => (
            <button
              key={`${choice}-${cIdx}`}
              type="button"
              disabled={clarificationSubmitted}
              onClick={() => {
                if (clarificationSubmittingRef.current || clarificationSubmitted) return;
                clarificationSubmittingRef.current = true;
                setClarificationSubmitted(true);
                onQuickReply(choice);
              }}
              className="px-3.5 py-1.5 rounded-xl bg-[#F1F3F5] dark:bg-[#16181C] hover:bg-[#EAE7DF] dark:hover:bg-[#1F2228] border border-[#E2E4E9] dark:border-[#272A30] disabled:opacity-50 disabled:cursor-not-allowed text-[#18181B] dark:text-[#ECEEF0] text-xs font-medium transition-colors cursor-pointer text-left"
              title={`Tanlash va yuborish: ${choice}`}
            >
              {choice}
            </button>
          ))}
        </div>
      )}

      {showContinueButton && (
        <div className="pt-2">
          <button
            type="button"
            onClick={() => {
              if (useChatDavomEt && onQuickReply) {
                onQuickReply("Davom et");
              } else {
                onContinueResponse?.();
              }
            }}
            className="px-3.5 py-1.5 rounded-xl bg-[#F1F3F5] dark:bg-[#16181C] hover:bg-[#EAE7DF] dark:hover:bg-[#1F2228] border border-[#E2E4E9] dark:border-[#272A30] text-[#18181B] dark:text-[#ECEEF0] text-xs font-medium transition-colors cursor-pointer inline-flex items-center gap-2"
            title={
              useChatDavomEt
                ? "To'xtagan joyidan takrorlashsiz davom ettirish"
                : "To'xtagan joyidan davom ettirish"
            }
          >
            <Play className="w-3 h-3 fill-current" />
            <span>
              {useChatDavomEt
                ? "Davom et"
                : "Davom ettirish (to'xtagan joyidan)"}
            </span>
          </button>
        </div>
      )}

      {selfVerification &&
        ((selfVerification.warnings?.length || 0) > 0 ||
          Boolean(selfVerification.correction) ||
          (selfVerification.runtime_outputs?.length || 0) > 0) && (
          <div className="pt-2.5 mt-2 border-t border-[#E2E4E9] dark:border-[#272A30] flex flex-wrap items-center gap-2 text-xs text-[#6B7280] dark:text-[#9CA3AF]">
            {(selfVerification.warnings?.length || 0) > 0 && (
              <span>{(selfVerification.warnings || []).join(" · ")}</span>
            )}
            {selfVerification.correction && (
              <span className="text-[#18181B] dark:text-[#ECEEF0] font-medium">
                {selfVerification.correction}
              </span>
            )}
            {selfVerification.runtime_outputs &&
              selfVerification.runtime_outputs.length > 0 && (
                <span className="font-mono text-emerald-700 dark:text-emerald-300">
                  Natija:{" "}
                  {selfVerification.runtime_outputs[0].replace(/\n+/g, " → ")}
                </span>
              )}
          </div>
        )}

      {ephemeralSources && ephemeralSources.length > 0 && (
        <div className="pt-2.5 mt-2 border-t border-[#E2E4E9] dark:border-[#272A30] flex flex-wrap items-center gap-x-2.5 gap-y-1 text-[12px] text-[#6B7280] dark:text-[#9CA3AF]">
          <span className="inline-flex items-center gap-1 text-[#18181B] dark:text-[#ECEEF0] font-medium">
            <Globe className="w-3.5 h-3.5 text-[#8A857C] dark:text-[#7D7971]" />
            <span>Manbalar:</span>
          </span>
          {ephemeralSources.map((src, sIdx) =>
            isSafeExternalUrl(src.url) ? (
              <a
                key={`${src.url}-${sIdx}`}
                href={src.url}
                target="_blank"
                rel="noopener noreferrer"
                className="text-blue-700 dark:text-sky-300 hover:underline underline-offset-2 truncate max-w-[220px]"
                title={src.title}
              >
                {src.title || src.source || "Manba"}
              </a>
            ) : (
              <span key={sIdx} className="text-[#6B7280] dark:text-[#9CA3AF]">
                {src.title}
              </span>
            ),
          )}
        </div>
      )}

      {updatedProjectId && (
        <div className="pt-3 mt-2 border-t border-[#E2E4E9] dark:border-[#272A30] space-y-1.5">
          <div className="flex items-center justify-between gap-2">
            <span className="text-xs text-[#52525B] dark:text-[#A1A7B3] flex items-center gap-1.5">
              <CheckCircle2 className="w-3.5 h-3.5 text-emerald-600 dark:text-emerald-400 shrink-0" />
              <span>Loyiha fayllari ish muhitiga joylandi</span>
            </span>
            <button
              type="button"
              onClick={onOpenArtifact}
              className="px-3 py-1 rounded-xl bg-[#F1F3F5] dark:bg-[#16181C] hover:bg-[#EAE7DF] dark:hover:bg-[#1F2228] border border-[#E2E4E9] dark:border-[#272A30] text-[#18181B] dark:text-[#ECEEF0] text-xs font-medium transition-colors cursor-pointer inline-flex items-center gap-1"
            >
              <span>Ko'rish</span>
              <ChevronRight className="w-3.5 h-3.5" />
            </button>
          </div>
          {verification?.missing_dom_ids &&
            verification.missing_dom_ids.length > 0 && (
              <div className="flex items-center gap-1.5 text-[11.5px] text-amber-700 dark:text-amber-300">
                <AlertTriangle className="w-3.5 h-3.5 shrink-0" />
                <span>
                  HTML &lt;-&gt; JS ID mosligi ogohlantirishi:{" "}
                  {verification.missing_dom_ids.map((id) => `#${id}`).join(", ")}{" "}
                  index.html da topilmadi.
                </span>
              </div>
            )}
        </div>
      )}

      {renderExecutionTraceNode()}

      {!isStreaming && mainContent.trim().length > 0 && (
        <div
          className="flex items-center gap-1 pt-1 text-[11.5px] text-[#8A857C] dark:text-[#8E8A82]"
          data-message-actions="assistant"
        >
          <button
            type="button"
            onClick={() =>
              onCopyCode(mainContent, `msg-${messageId || mainContent.slice(0, 24)}`)
            }
            className="inline-flex items-center gap-1 px-2 py-1 rounded-lg hover:bg-[#F1F3F5] dark:hover:bg-[#16181C] hover:text-[#18181B] dark:hover:text-[#ECEEF0] transition-colors cursor-pointer"
            title="Javobni nusxalash"
          >
            {copiedKey === `msg-${messageId || mainContent.slice(0, 24)}` ? (
              <>
                <Check className="w-3.5 h-3.5 text-emerald-600 dark:text-emerald-400" />
                <span>Nusxalandi</span>
              </>
            ) : (
              <>
                <Copy className="w-3.5 h-3.5" />
                <span>Nusxa</span>
              </>
            )}
          </button>

          {onRegenerate && (
            <button
              type="button"
              disabled={actionsDisabled}
              onClick={onRegenerate}
              className="inline-flex items-center gap-1 px-2 py-1 rounded-lg hover:bg-[#F1F3F5] dark:hover:bg-[#16181C] hover:text-[#18181B] dark:hover:text-[#ECEEF0] disabled:opacity-40 disabled:cursor-not-allowed transition-colors cursor-pointer"
              title="Eski javobni o'chirib, yangidan javob olish"
            >
              <RotateCcw className="w-3.5 h-3.5" />
              <span>Qayta urinish</span>
            </button>
          )}

          {onDeleteMessage && (
            <button
              type="button"
              disabled={actionsDisabled}
              onClick={onDeleteMessage}
              className="inline-flex items-center gap-1 px-2 py-1 rounded-lg hover:bg-[#F1F3F5] dark:hover:bg-[#16181C] hover:text-rose-700 dark:hover:text-rose-300 disabled:opacity-40 disabled:cursor-not-allowed transition-colors cursor-pointer"
              title="Ushbu javobni suhbat tarixidan o'chirish"
            >
              <Trash2 className="w-3.5 h-3.5" />
              <span>O'chirish</span>
            </button>
          )}
        </div>
      )}
    </div>
  );
}
