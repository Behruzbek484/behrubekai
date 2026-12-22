import { isValidWorkspacePath } from './fileFormats';
import type {
  AgentStepItem,
  ChatMessage,
  ChatRunMode,
  EphemeralSearchHit,
  ExecutionTrace,
  PermissionApprovalItem,
  PipelinePhase,
  SelfVerificationReport,
  StatusStageHistoryItem,
  StatusStageName,
  TraceErrorItem,
  TraceLlmMetrics,
  TracePermissionItem,
  TraceRetrievalItem,
  TraceStageItem,
  TraceToolCallItem,
} from '../types/studio';

export function addOrUpdateAgentStep(
  existingSteps: AgentStepItem[],
  incomingStep: AgentStepItem,
): AgentStepItem[] {
  const last = existingSteps[existingSteps.length - 1];
  const isEditing = incomingStep.ui_status === "Editing" || incomingStep.ui_label === "Editing";
  const lastIsEditing = last && (last.ui_status === "Editing" || last.ui_label === "Editing");

  if (isEditing && lastIsEditing) {
    const incPreview = (incomingStep.args_preview || "").toLowerCase();
    const lastPreview = (last.args_preview || "").toLowerCase();
    const getFile = (s: string) => {
      const m = s.match(/([a-zA-Z0-9_\-\./]+\.(?:html|css|js|ts|tsx|jsx|py|json|md|sql|svg))/i);
      return m ? m[1].toLowerCase() : s.split(" ")[0].toLowerCase();
    };
    const incFile = getFile(incPreview);
    const lastFile = getFile(lastPreview);

    if (
      (incFile && lastFile && incFile === lastFile) ||
      (incPreview.includes("index.html") && lastPreview.includes("index.html")) ||
      (!incFile && !lastFile)
    ) {
      const updated = [...existingSteps];
      updated[updated.length - 1] = {
        ...last,
        args_preview: incomingStep.args_preview || last.args_preview,
        output: incomingStep.output || last.output,
        status: incomingStep.status || last.status,
        ok: incomingStep.ok !== undefined ? incomingStep.ok : last.ok,
        ui_status: incomingStep.ui_status || last.ui_status,
        ui_label: incomingStep.ui_label || last.ui_label,
      };
      return updated;
    }
  }

  return [...existingSteps, incomingStep];
}

export interface ParsedSseEvent {
  type?: string;
  text?: string;
  content?: string;
  finish_reason?: string;
  [key: string]: unknown;
}

export interface ParseSseResult {
  events: ParsedSseEvent[];
  remainingBuffer: string;
}

/**
 * Splits an incoming SSE chunk buffer on newlines, parses `data: {...}` JSON lines,
 * and returns parsed payloads along with any incomplete trailing fragment.
 * When `flushRemaining` is true (after reader.read() reaches `done`), also parses
 * any final trailing `data: {...}` line that lacked a terminating newline.
 */
export function parseSseBuffer(
  buffer: string,
  flushRemaining = false
): ParseSseResult {
  const normalized = buffer.replace(/\r\n/g, '\n');
  const rawLines = normalized.split('\n');
  const remainingBuffer = flushRemaining ? '' : (rawLines.pop() ?? '');
  const events: ParsedSseEvent[] = [];

  for (const rawLine of rawLines) {
    const trimmed = rawLine.trim();
    if (!trimmed.startsWith('data:')) continue;
    const jsonStr = trimmed.slice(5).trim();
    if (!jsonStr || jsonStr === '[DONE]') continue;
    try {
      const parsed = JSON.parse(jsonStr);
      if (parsed && typeof parsed === 'object') {
        events.push(parsed as ParsedSseEvent);
      }
    } catch {
      // Ignore malformed partial frame
    }
  }

  return { events, remainingBuffer };
}

export interface StreamTerminalNotice {
  isTransientFailure: boolean;
  noticeText: string;
  shouldRestoreInput: boolean;
}

/**
 * Classifies SSE terminal finish reasons (`busy`, `loading`, `error`, `cancelled`, etc.)
 * so transient failures surface in the error banner instead of polluting chat history.
 */
export function classifyStreamFinishReason(
  finishReason: string | undefined,
  accumulatedContent: string,
  hasRealTokens: boolean
): StreamTerminalNotice | null {
  const reason = (finishReason || '').trim().toLowerCase();
  if (!reason) return null;

  const trimmed = (accumulatedContent || '').trim();
  const isTransientReason =
    reason === 'busy' ||
    reason === 'loading' ||
    reason === 'error' ||
    reason === 'timeout';

  if (!isTransientReason) return null;

  const looksLikeSystemNotice =
    !hasRealTokens ||
    trimmed.length === 0 ||
    trimmed.startsWith('⏳') ||
    trimmed.startsWith('⚠️') ||
    /tizim band|ishga tushmoqda|xatolik/i.test(trimmed);

  if (reason === 'busy') {
    return {
      isTransientFailure: true,
      noticeText:
        trimmed ||
        "Model boshqa so'rovni bajarmoqda. Biroz kutib, qayta urinib ko'ring.",
      shouldRestoreInput: looksLikeSystemNotice,
    };
  }

  if (reason === 'loading') {
    return {
      isTransientFailure: true,
      noticeText:
        trimmed ||
        "Qwen3.5-2B modeli ishga tushmoqda, iltimos bir necha soniyadan so'ng qayta yozing.",
      shouldRestoreInput: looksLikeSystemNotice,
    };
  }

  if (reason === 'error' || reason === 'timeout') {
    return {
      isTransientFailure: true,
      noticeText:
        trimmed || "Javob yaratishda xatolik yuz berdi. Qayta urinib ko'ring.",
      shouldRestoreInput: looksLikeSystemNotice,
    };
  }

  return null;
}

export function normalizeUploadedFileLimit(
  fileSizeBytes: number,
  maxBytes = 200 * 1024
): { ok: boolean; error?: string } {
  if (fileSizeBytes > maxBytes) {
    const kbLimit = Math.round(maxBytes / 1024);
    const kbActual = Math.round(fileSizeBytes / 1024);
    return {
      ok: false,
      error: `Fayl hajmi juda katta (${kbActual} KB). Maksimal ruxsat etilgan hajm: ${kbLimit} KB.`,
    };
  }
  return { ok: true };
}

export type SimpleUiStatusName =
  | "Reading"
  | "Editing"
  | "Checking"
  | "Deleting"
  | "Error";

export function formatConciseErrorMessage(
  rawError: unknown,
  maxChars = 160
): string {
  const raw = String(rawError ?? "").trim();
  if (!raw) return "Amalni bajarishda xatolik yuz berdi.";
  const lines = raw
    .replace(/\r\n/g, "\n")
    .replace(/\r/g, "\n")
    .split("\n")
    .map((l) => l.trim())
    .filter(Boolean);
  if (lines.length === 0) return "Amalni bajarishda xatolik yuz berdi.";

  let chosen = lines[0];
  if (
    lines.some(
      (l) =>
        l.startsWith("Traceback (most recent call last)") ||
        l.startsWith('File "')
    )
  ) {
    for (let i = lines.length - 1; i >= 0; i--) {
      if (
        !lines[i].startsWith('File "') &&
        !lines[i].startsWith("Traceback")
      ) {
        chosen = lines[i];
        break;
      }
    }
  }
  chosen = chosen
    .replace(/^\[?\s*(?:Xatolik|Error|Exception)\s*:\s*/i, "")
    .replace(/\]$/, "")
    .replace(/\s+/g, " ")
    .trim();
  if (!chosen) chosen = "Amalni bajarishda xatolik yuz berdi.";
  if (chosen.length > maxChars) {
    chosen = chosen.slice(0, Math.max(24, maxChars - 3)).trimEnd() + "...";
  }
  return chosen;
}

export function mapToolOrPhaseToSimpleStatus(
  toolOrPhase: string,
  options?: {
    status?: string;
    ok?: boolean;
    argsPreview?: string;
    output?: string;
    errorMessage?: string;
    uiStatus?: string;
  }
): { uiStatus: SimpleUiStatusName; errorMessage?: string } {
  const rawName = (toolOrPhase || "").trim().toLowerCase();
  const rawStatus = (options?.status || "").trim().toLowerCase();
  const explicitUi = (options?.uiStatus || "").trim();
  const isError =
    options?.ok === false ||
    rawStatus === "error" ||
    rawName === "error" ||
    rawName === "exception" ||
    explicitUi === "Error" ||
    Boolean((options?.errorMessage || "").trim());

  if (isError) {
    const errText = formatConciseErrorMessage(
      options?.errorMessage ||
        options?.output ||
        options?.argsPreview ||
        "Amalni bajarishda xatolik yuz berdi."
    );
    return { uiStatus: "Error", errorMessage: errText };
  }

  if (
    explicitUi === "Reading" ||
    explicitUi === "Editing" ||
    explicitUi === "Checking" ||
    explicitUi === "Deleting"
  ) {
    return { uiStatus: explicitUi };
  }

  if (
    rawName === "deleting" ||
    rawName === "delete" ||
    rawName === "delete_file" ||
    rawName === "delete_folder" ||
    rawName === "clear_chat" ||
    rawName === "clear_history" ||
    rawName === "clear_cache" ||
    rawName === "delete_session" ||
    rawName === "delete_project" ||
    rawName === "purge"
  ) {
    return { uiStatus: "Deleting" };
  }

  if (
    rawName === "editing" ||
    rawName === "write_or_patch_file" ||
    rawName === "write_file" ||
    rawName === "edit_file" ||
    rawName === "patch_file" ||
    rawName === "write_files" ||
    rawName === "multi_edit" ||
    rawName === "multi_patch" ||
    rawName === "append_file" ||
    rawName === "create_file" ||
    rawName === "create_folder" ||
    rawName === "rename_file" ||
    rawName === "rename_folder" ||
    rawName === "rollback_snapshot" ||
    rawName === "workspace_action" ||
    rawName === "workspace_edit" ||
    rawName === "patch" ||
    rawName === "write"
  ) {
    return { uiStatus: "Editing" };
  }

  if (
    rawName === "checking" ||
    rawName === "check" ||
    rawName === "run_terminal" ||
    rawName === "verify_project" ||
    rawName === "check_syntax" ||
    rawName === "run_ephemeral_code" ||
    rawName === "verifying" ||
    rawName === "tools_check" ||
    rawName === "self_verification"
  ) {
    return { uiStatus: "Checking" };
  }

  return { uiStatus: "Reading" };
}

/**
 * Assistant xabari noaniq vaziyatni aniqlashtirish savoli bilan tugab, ichida tanlash uchun
 * qisqa variantlar keltirilgan bo'lsa, foydalanuvchi bir bosishda yuborishi uchun tugmalarni ajratadi.
 * Qattiq shablon yoki majburiy JSON talab qilmaydi; uzun kodli javoblarda soxta tugma chiqarmaydi.
 */
export function extractClarificationChoices(content: string): string[] {
  const raw = String(content || "");
  if (!raw.trim()) return [];

  const withoutThink = raw
    .replace(/<think>[\s\S]*?(?:<\/think>|$)/gi, "")
    .trim();
  if (!withoutThink) return [];

  // Agar xabarda katta kod bloki bo'lsa, bu aniqlashtiruvchi savol emas — tugma chiqarmaymiz
  const fenceMatches = withoutThink.match(/```[\s\S]*?(?:```|$)/g) || [];
  if (fenceMatches.some((blk) => blk.length >= 120)) {
    return [];
  }

  const plain = withoutThink
    .replace(/```[\s\S]*?(?:```|$)/g, "")
    .replace(/\r\n/g, "\n")
    .trim();

  if (!plain.includes("?")) return [];

  const cleanChoiceText = (s: string): string => {
    let out = s
      .replace(/^\s*(?:[-*•–—]\s+|(?:\d{1,2}|[a-zA-Z])[.)]\s+)/, "")
      .replace(/\*\*([^*]+)\*\*/g, "$1")
      .replace(/`([^`]+)`/g, "$1")
      .replace(/__([^_]+)__/g, "$1")
      .replace(/\s+/g, " ")
      .trim();
    // "Variant nomi — qisqa izoh" ko'rinishida tugma nomi ixcham bo'lishi uchun
    if (out.length > 64) {
      const splitDash = out.split(/\s+[—–-]\s+|\s*:\s*/);
      if (splitDash[0] && splitDash[0].length >= 2 && splitDash[0].length <= 48) {
        out = splitDash[0].trim();
      }
    }
    out = out.replace(/[.,;:]+$/, "").trim();
    return out;
  };

  const isValidChoice = (item: string): boolean => {
    if (item.length < 2 || item.length > 68) return false;
    if (item.includes("?") || item.includes("\n")) return false;
    if (/^https?:\/\//i.test(item)) return false;
    return true;
  };

  const lines = plain
    .split("\n")
    .map((l) => l.trim())
    .filter(Boolean);

  // 1) Ro'yxat ko'rinishidagi qisqa variantlar (- ..., * ..., 1. ..., a) ...)
  // Muhim: oxiri `?` bilan tugaydigan savollar ro'yxati (masalan "1. Maqsad nima?") tugma bo'lib qolmaydi.
  const listGroups: string[][] = [];
  let currentGroup: string[] = [];
  for (const line of lines) {
    const isListLine = /^(?:[-*•–—]\s+|(?:\d{1,2}|[a-zA-Z])[.)]\s+)/.test(line);
    if (isListLine) {
      if (line.endsWith("?")) {
        if (currentGroup.length >= 2) listGroups.push(currentGroup);
        currentGroup = [];
        continue;
      }
      const cleaned = cleanChoiceText(line);
      if (isValidChoice(cleaned)) {
        currentGroup.push(cleaned);
      } else {
        if (currentGroup.length >= 2) listGroups.push(currentGroup);
        currentGroup = [];
      }
    } else {
      if (currentGroup.length >= 2) listGroups.push(currentGroup);
      currentGroup = [];
    }
  }
  if (currentGroup.length >= 2) listGroups.push(currentGroup);

  if (listGroups.length > 0) {
    const picked = listGroups[listGroups.length - 1];
    const unique: string[] = [];
    const seen = new Set<string>();
    for (const item of picked) {
      const key = item.toLowerCase();
      if (!seen.has(key)) {
        seen.add(key);
        unique.push(item);
      }
    }
    if (unique.length >= 2 && unique.length <= 6) {
      return unique;
    }
  }

  // 2) Qavs ichidagi qisqa inline variantlar: masalan "(Oddiy / O'rta / Murakkab)" yoki "(HTML | React)"
  const tailText = lines.slice(-6).join("\n");
  const parenRegex = /\(([^()\n]{5,120})\)/g;
  const inlineCandidates: string[] = [];
  let m: RegExpExecArray | null = null;
  while ((m = parenRegex.exec(tailText)) !== null) {
    const inner = m[1].trim();
    if (!inner.includes("/") && !inner.includes("|")) continue;
    const parts = inner
      .split(/\s*[\/|]\s*/)
      .map((p) => cleanChoiceText(p))
      .filter((p) => isValidChoice(p) && p.length <= 36);
    if (parts.length >= 2 && parts.length <= 5) {
      inlineCandidates.push(...parts);
    }
  }

  if (inlineCandidates.length >= 2 && inlineCandidates.length <= 6) {
    const unique: string[] = [];
    const seen = new Set<string>();
    for (const item of inlineCandidates) {
      const key = item.toLowerCase();
      if (!seen.has(key)) {
        seen.add(key);
        unique.push(item);
      }
    }
    if (unique.length >= 2 && unique.length <= 6) {
      return unique;
    }
  }

  return [];
}

export interface ClarificationQuestionGroup {
  id: string;
  question: string;
  options: string[];
  allowCustom: boolean;
}

const COMPOUND_SLASH_WHITELIST = /^(?:html\/css(?:\/js)?|css\/js|ui\/ux|js\/ts|ci\/cd|b2b\/b2c|24\/7|i\/o)$/i;

function _cleanGroupText(raw: string): string {
  return raw
    .replace(/\*\*([^*]+)\*\*/g, "$1")
    .replace(/__([^_]+)__/g, "$1")
    .replace(/`([^`]+)`/g, "$1")
    .replace(/\s+/g, " ")
    .trim();
}

function _parseInlineOptionsString(rawInner: string): {
  options: string[];
  allowCustom: boolean;
} {
  let inner = _cleanGroupText(rawInner);
  if (!inner) return { options: [], allowCustom: false };

  let allowCustom = false;
  if (
    /(?:yoki\s+boshqa|va\s+boshqa|boshqalar|shu\s+kabi|va\s+h\.k\.|h\.k\.|or\s+other|etc\.?)/i.test(
      inner
    )
  ) {
    allowCustom = true;
  }
  if (/^(?:masalan|misol\s+uchun|jumladan)\s*[:,]?\s+/i.test(inner)) {
    allowCustom = true;
    inner = inner.replace(/^(?:masalan|misol\s+uchun|jumladan)\s*[:,]?\s+/i, "").trim();
  }

  // Oxiridagi "yoki boshqa ...?" qismini variantlarga qo'shmaymiz (alohida "Boshqa..." maydoni bo'ladi)
  inner = inner
    .replace(
      /(?:,\s*|\s+)(?:yoki|or)\s+(?:boshqa(?:\s+[a-zA-Z0-9'ʻ’`_-]+){0,3}|other(?:\s+[a-zA-Z0-9_-]+){0,2}|h\.k\.|shu\s+kabi\w*)\??$/i,
      ""
    )
    .replace(/(?:,\s*|\s+)(?:va\s+h\.k\.|va\s+boshqalar?|etc\.?)\??$/i, "")
    .replace(/\?+$/, "")
    .trim();

  if (!inner) return { options: [], allowCustom };

  let rawParts: string[] = [];
  if (inner.includes(",")) {
    for (const chunk of inner.split(",")) {
      const c = chunk.trim();
      if (!c) continue;
      if (/\s+(?:yoki|or)\s+/i.test(c)) {
        rawParts.push(...c.split(/\s+(?:yoki|or)\s+/i));
      } else {
        rawParts.push(c);
      }
    }
  } else if (inner.includes("|")) {
    rawParts = inner.split(/\s*\|\s*/);
  } else if (/\s+\/\s+/.test(inner)) {
    rawParts = inner.split(/\s+\/\s+/);
  } else if (inner.includes("/") && !COMPOUND_SLASH_WHITELIST.test(inner)) {
    rawParts = inner.split(/\s*\/\s*/);
  } else if (/\s+(?:yoki|or)\s+/i.test(inner)) {
    rawParts = inner.split(/\s+(?:yoki|or)\s+/i);
  } else {
    return { options: [], allowCustom };
  }

  const options: string[] = [];
  const seen = new Set<string>();
  for (const part of rawParts) {
    const cleaned = part
      .replace(/^[•\-–—*]\s+/, "")
      .replace(/[.,;:?!]+$/, "")
      .trim();
    if (cleaned.length < 2 || cleaned.length > 48) continue;
    if (/^\d+(?:[-–—]\d+)?$/.test(cleaned)) continue;
    if (!/[a-zA-Zа-яА-ЯёЁўқғҳЎҚҒҲ]/.test(cleaned)) continue;
    const key = cleaned.toLowerCase();
    if (seen.has(key)) continue;
    seen.add(key);
    options.push(cleaned);
    if (options.length >= 7) break;
  }

  return { options, allowCustom };
}

/**
 * Model 1-4 ta aniqlashtiruvchi savol va ularning qavs ichidagi yoki ro'yxatdagi variantlarini
 * berganda, UI da har bir savol uchun qulay checkbox tanlov kartasini chiqarish uchun ajratib beradi.
 * Maqola, tarixiy javob va uzun kodli xabarlarda soxta ijobiy natija bermaydi.
 */
export function extractClarificationQuestionGroups(
  content: string
): ClarificationQuestionGroup[] {
  const raw = String(content || "");
  if (!raw.trim()) return [];

  const withoutThink = raw
    .replace(/<think>[\s\S]*?(?:<\/think>|$)/gi, "")
    .trim();
  if (!withoutThink) return [];

  const fenceMatches = withoutThink.match(/```[\s\S]*?(?:```|$)/g) || [];
  if (fenceMatches.some((blk) => blk.length >= 120)) {
    return [];
  }

  const plain = withoutThink
    .replace(/```[\s\S]*?(?:```|$)/g, "")
    .replace(/\r\n/g, "\n")
    .trim();

  if (!plain.includes("?")) return [];
  if (plain.length > 1600) return [];

  const lines = plain
    .split("\n")
    .map((l) => l.trim())
    .filter(Boolean);
  if (lines.length === 0 || lines.length > 18) return [];

  // Maqola/hikoya javoblarda tasodifiy savol bo'lsa checkbox chiqarmaymiz
  let proseLines = 0;
  let proseChars = 0;
  for (const line of lines) {
    const isList = /^(?:[-*•–—]\s+|(?:\d{1,2}|[a-zA-Z])[.)]\s+)/.test(line);
    if (!isList && !line.includes("?")) {
      proseLines += 1;
      proseChars += line.length;
    }
  }
  if (proseLines > 3 || proseChars > 360) {
    return [];
  }

  const groups: ClarificationQuestionGroup[] = [];
  let i = 0;
  while (i < lines.length) {
    const line = lines[i];
    const numMatch = line.match(/^(?:[-*•–—]\s+|(\d{1,2})[.)]\s+)([\s\S]+)$/);
    const body = numMatch ? numMatch[2].trim() : line;
    const isQuestionLine = body.includes("?") && (Boolean(numMatch) || lines.length <= 6);

    if (!isQuestionLine) {
      i += 1;
      continue;
    }

    // Savol satri oxiridagi yoki ichidagi qavs variantlarini ajratamiz
    let questionText = body;
    let extractedOptions: string[] = [];
    let allowCustom = false;

    const parenMatch = body.match(/\(([^()\n]{4,180})\)\s*[?.!]*$/);
    if (parenMatch) {
      const parsed = _parseInlineOptionsString(parenMatch[1]);
      if (parsed.options.length >= 2) {
        extractedOptions = parsed.options;
        allowCustom = parsed.allowCustom;
        questionText = body
          .slice(0, parenMatch.index)
          .trim();
        if (!questionText.endsWith("?")) {
          questionText = questionText.replace(/[.:;]+$/, "") + "?";
        }
      }
    }

    // Agar qavs ichida variant topilmasa, savol ostidagi sub-bullet/numbered variantlarni tekshiramiz
    let nextIdx = i + 1;
    if (extractedOptions.length < 2) {
      const subOptions: string[] = [];
      const seenSub = new Set<string>();
      while (nextIdx < lines.length) {
        const subLine = lines[nextIdx];
        const subMatch = subLine.match(/^(?:[-*•–—]\s+|(?:\d{1,2}|[a-zA-Z])[.)]\s+)([\s\S]+)$/);
        if (!subMatch) break;
        const subBody = _cleanGroupText(subMatch[1]);
        if (subBody.includes("?")) break; // Bu keyingi savol
        let opt = subBody;
        if (opt.length > 56) {
          const splitDash = opt.split(/\s+[—–-]\s+|\s*:\s*/);
          if (splitDash[0] && splitDash[0].length >= 2 && splitDash[0].length <= 44) {
            opt = splitDash[0].trim();
          }
        }
        opt = opt.replace(/[.,;:]+$/, "").trim();
        if (opt.length >= 2 && opt.length <= 48 && !/^https?:\/\//i.test(opt)) {
          const k = opt.toLowerCase();
          if (!seenSub.has(k)) {
            seenSub.add(k);
            subOptions.push(opt);
          }
        }
        nextIdx += 1;
      }
      if (subOptions.length >= 2) {
        extractedOptions = subOptions.slice(0, 7);
      } else {
        nextIdx = i + 1;
      }
    }

    const cleanQ = _cleanGroupText(questionText).replace(/\?+$/, "?");
    if (cleanQ.length >= 4) {
      groups.push({
        id: `q-${groups.length + 1}`,
        question: cleanQ,
        options: extractedOptions,
        allowCustom: allowCustom || extractedOptions.length === 0,
      });
    }

    i = nextIdx;
    if (groups.length >= 5) break;
  }

  if (groups.length === 0 || groups.length > 4) return [];
  const hasAnyOptions = groups.some((g) => g.options.length >= 2);
  if (!hasAnyOptions) return [];

  return groups;
}


/**
 * Assistant xabari "Davom et desangiz qolganini ham yozaman" kabi yumshoq to'xtash taklifi
 * bilan tugaganini aniqlaydi (tezkor "Davom et" tugmasini ko'rsatish uchun).
 */
export function hasContinueOfferInText(content: string): boolean {
  const raw = String(content || "");
  if (!raw.trim()) return false;
  const cleaned = raw
    .replace(/<think>[\s\S]*?(?:<\/think>|$)/gi, "")
    .trim();
  if (!cleaned) return false;
  const tail = cleaned
    .slice(-280)
    .toLowerCase()
    .replace(/[ʻ’‘`´ʼ]/g, "'");
  return (
    /davom\s+et(?:tir)?\w*[\s\S]{0,60}(?:yozaman|davom|qolgan|beraman|desangiz|xohlasangiz|istaysizmi|\?)/.test(
      tail
    ) ||
    /qolgan(?:ini| qismini)[\s\S]{0,40}(?:yozaman|davom|beraman|yozib)/.test(
      tail
    ) ||
    /davom\s+ettiraymi|say\s+['"]?continue['"]?/.test(tail)
  );
}

/**
 * Fetch / SSE stream o'qishda Stop yoki tab yopilishi tufayli yuz bergan
 * bekor qilish xatolarini (AbortError, signal.aborted, BodyStream aborted) aniqlaydi.
 */
export function isAbortLikeError(
  err: unknown,
  signal?: AbortSignal | null
): boolean {
  if (signal?.aborted) return true;
  if (!err || typeof err !== "object") return false;
  const anyErr = err as { name?: unknown; message?: unknown; code?: unknown };
  const name = typeof anyErr.name === "string" ? anyErr.name.toLowerCase() : "";
  if (name === "aborterror") return true;
  if (anyErr.code === 20) return true;
  const msg = typeof anyErr.message === "string" ? anyErr.message.toLowerCase() : "";
  return (
    msg.includes("aborted") ||
    msg.includes("user aborted") ||
    msg.includes("body stream") ||
    msg.includes("operation was aborted") ||
    msg.includes("the user aborted a request")
  );
}

export interface UploadEntryCandidate {
  name: string;
  size: number;
}

export function validateWorkspaceUploadEntries(
  entries: UploadEntryCandidate[],
  options?: {
    maxFiles?: number;
    maxFileBytes?: number;
    maxZipBytes?: number;
  }
): {
  validIndices: number[];
  rejected: Array<{ name: string; reason: string }>;
} {
  const maxFiles = options?.maxFiles ?? 80;
  const maxFileBytes = options?.maxFileBytes ?? 256 * 1024;
  const maxZipBytes = options?.maxZipBytes ?? 8 * 1024 * 1024;
  const validIndices: number[] = [];
  const rejected: Array<{ name: string; reason: string }> = [];

  for (let i = 0; i < entries.length; i += 1) {
    const entry = entries[i];
    const cleanName = String(entry?.name || "").trim().replace(/\\/g, "/");
    if (!cleanName) {
      rejected.push({ name: "(nomsiz)", reason: "Fayl nomi bo'sh" });
      continue;
    }
    const isZip = cleanName.toLowerCase().endsWith(".zip");
    if (isZip) {
      if (cleanName.includes("..") || cleanName.startsWith("/")) {
        rejected.push({ name: cleanName, reason: "Xavfsiz bo'lmagan ZIP fayl yo'li" });
        continue;
      }
      if (entry.size > maxZipBytes) {
        rejected.push({ name: cleanName, reason: "ZIP hajmi 8 MB limitidan oshdi" });
        continue;
      }
      validIndices.push(i);
      continue;
    }
    if (!isValidWorkspacePath(cleanName)) {
      rejected.push({ name: cleanName, reason: "Ruxsat etilmagan kengaytma yoki yo'l" });
      continue;
    }
    if (entry.size > maxFileBytes) {
      rejected.push({ name: cleanName, reason: `Fayl hajmi ${Math.round(maxFileBytes / 1024)} KB dan oshdi` });
      continue;
    }
    if (validIndices.length >= maxFiles) {
      rejected.push({ name: cleanName, reason: `Bir martalik yuklash limiti (${maxFiles} fayl) to'ldi` });
      continue;
    }
    validIndices.push(i);
  }

  return { validIndices, rejected };
}

export type ChatRunModeValue = "fast" | "standard" | "think";

export function normalizeChatRunMode(raw: unknown): ChatRunModeValue {
  if (typeof raw === "string") {
    const cleaned = raw.trim().toLowerCase();
    if (cleaned === "fast" || cleaned === "standard" || cleaned === "think") {
      return cleaned;
    }
  }
  return "standard";
}

export function chatModeToThinkMode(mode: ChatRunModeValue): "off" | "auto" | "on" {
  if (mode === "fast") return "off";
  if (mode === "think") return "on";
  return "auto";
}

export function thinkModeToChatMode(thinkMode: "off" | "auto" | "on"): ChatRunModeValue {
  if (thinkMode === "off") return "fast";
  if (thinkMode === "on") return "think";
  return "standard";
}

export interface StatusStageState {
  statusStage?: StatusStageName;
  statusMode?: ChatRunMode;
  statusDetail?: string;
  statusErrorMessage?: string;
  statusHistory?: StatusStageHistoryItem[];
}

export interface IncomingStatusStagePayload {
  stage?: unknown;
  mode?: unknown;
  detail?: unknown;
  error_message?: unknown;
  errorMessage?: unknown;
  [key: string]: unknown;
}

const VALID_STATUS_STAGES = new Set<StatusStageName>([
  "reading",
  "searching",
  "editing",
  "generating",
  "error",
  "done",
]);

export function normalizeStatusStageName(raw: unknown): StatusStageName | undefined {
  if (typeof raw !== "string") return undefined;
  const cleaned = raw.trim().toLowerCase() as StatusStageName;
  return VALID_STATUS_STAGES.has(cleaned) ? cleaned : undefined;
}

export function reduceStatusStageEvent(
  prev: StatusStageState,
  incoming: IncomingStatusStagePayload,
): StatusStageState {
  const nextStage = normalizeStatusStageName(incoming.stage);
  if (!nextStage) return prev;

  const resolvedMode: ChatRunMode | undefined =
    typeof incoming.mode === "string" && incoming.mode.trim()
      ? normalizeChatRunMode(incoming.mode)
      : prev.statusMode;

  const rawDetail = typeof incoming.detail === "string" ? incoming.detail.trim() : "";
  const rawErr =
    typeof incoming.error_message === "string"
      ? incoming.error_message.trim()
      : typeof incoming.errorMessage === "string"
        ? incoming.errorMessage.trim()
        : "";

  const prevHistory = Array.isArray(prev.statusHistory) ? prev.statusHistory : [];
  const settledHistory: StatusStageHistoryItem[] = prevHistory.map((item) =>
    item.status === "running"
      ? { ...item, status: "done" }
      : item,
  );

  // Preserve an explicit error state if a trailing done arrives
  if (nextStage === "done" && prev.statusStage === "error") {
    return {
      ...prev,
      statusMode: resolvedMode,
      statusHistory: settledHistory,
    };
  }

  if (nextStage === "done") {
    return {
      statusStage: "done",
      statusMode: resolvedMode,
      statusDetail: rawDetail || prev.statusDetail,
      statusErrorMessage: undefined,
      statusHistory: settledHistory,
    };
  }

  const nextStatus: "running" | "error" = nextStage === "error" ? "error" : "running";
  const nextItem: StatusStageHistoryItem = {
    stage: nextStage,
    mode: resolvedMode,
    detail: rawDetail || undefined,
    errorMessage: rawErr || undefined,
    status: nextStatus,
  };

  const lastIdx = settledHistory.length - 1;
  let updatedHistory: StatusStageHistoryItem[];
  if (
    lastIdx >= 0 &&
    settledHistory[lastIdx].stage === nextStage &&
    (settledHistory[lastIdx].detail === nextItem.detail || !nextItem.detail || prevHistory[lastIdx]?.status === "running")
  ) {
    updatedHistory = [...settledHistory];
    updatedHistory[lastIdx] = {
      ...settledHistory[lastIdx],
      ...nextItem,
      detail: nextItem.detail || settledHistory[lastIdx].detail,
    };
  } else {
    updatedHistory = [...settledHistory, nextItem];
  }

  return {
    statusStage: nextStage,
    statusMode: resolvedMode,
    statusDetail: rawDetail || (nextStage === prev.statusStage ? prev.statusDetail : undefined),
    statusErrorMessage:
      nextStage === "error"
        ? rawErr || rawDetail || prev.statusErrorMessage || "Xatolik yuz berdi"
        : undefined,
    statusHistory: updatedHistory,
  };
}

export function extractThinkAndMainContent(
  content: string,
  options?: { isStreaming?: boolean; statusMode?: ChatRunMode },
): {
  thinkContent: string | null;
  isThinkingLive: boolean;
  mainContent: string;
} {
  const isStreaming = Boolean(options?.isStreaming);
  const statusMode = options?.statusMode;
  const raw = content || "";

  // Normalize alternative model thought wrappers into canonical <think> / </think>
  const normalized = raw
    .replace(/<\|thought\|>/gi, "<think>")
    .replace(/<\|\/thought\|>/gi, "</think>")
    .replace(/<thought>/gi, "<think>")
    .replace(/<\/thought>/gi, "</think>");

  if (statusMode === "fast") {
    let stripped = normalized.replace(/<think>[\s\S]*?<\/think>/gi, "");
    // If an opening <think> is unclosed, drop everything from it onward
    stripped = stripped.replace(/<think>[\s\S]*$/gi, "");
    // If a stray closing </think> exists without an opening tag, everything before it was thinking
    const strayCloseIdx = stripped.toLowerCase().lastIndexOf("</think>");
    if (strayCloseIdx !== -1) {
      stripped = stripped.slice(strayCloseIdx + 8);
    }
    return {
      thinkContent: null,
      isThinkingLive: false,
      mainContent: stripped.trim(),
    };
  }

  const thinkParts: string[] = [];
  let isThinkingLive = false;
  let working = normalized;

  // 1. Extract ALL closed <think>...</think> blocks
  const closedThinkRe = /<think>([\s\S]*?)<\/think>/gi;
  let match: RegExpExecArray | null;
  while ((match = closedThinkRe.exec(working)) !== null) {
    const part = (match[1] || "").trim();
    if (part) thinkParts.push(part);
  }
  working = working.replace(closedThinkRe, "\n");

  // 2. Handle any stray closing </think> (model started thinking without opening <think>)
  const strayCloseIdx = working.toLowerCase().lastIndexOf("</think>");
  if (strayCloseIdx !== -1) {
    const beforeClose = working.slice(0, strayCloseIdx).replace(/<\/?think>/gi, "").trim();
    if (beforeClose) thinkParts.push(beforeClose);
    working = working.slice(strayCloseIdx + 8);
  }

  // 3. Handle any unclosed opening <think> (NEVER promote into mainContent even after stream stops!)
  const unclosedOpenIdx = working.toLowerCase().indexOf("<think>");
  if (unclosedOpenIdx !== -1) {
    const liveOrTruncatedThink = working.slice(unclosedOpenIdx + 7).replace(/<\/?think>/gi, "").trim();
    if (liveOrTruncatedThink) thinkParts.push(liveOrTruncatedThink);
    working = working.slice(0, unclosedOpenIdx);
    if (isStreaming) {
      isThinkingLive = true;
    }
  }

  let mainContent = working.replace(/<\/?think>/gi, "").trim();

  // 4. Safeguard against untagged 2B meta-monologue leaking when an explicit answer separator is present
  if (mainContent) {
    const untaggedHeaderMatch = mainContent.match(
      /^(?:\s*(?:Thinking Process|Fikrlash jarayoni|Ichki tahlil|Tahlil jarayoni)\s*:[\s\S]*?)\n+(?:Final Answer|Yakuniy javob|Asosiy javob)\s*:\s*([\s\S]+)$/i,
    );
    if (untaggedHeaderMatch) {
      const fullPre = mainContent.slice(0, mainContent.length - untaggedHeaderMatch[1].length);
      const cleanThink = fullPre
        .replace(/^\s*(?:Thinking Process|Fikrlash jarayoni|Ichki tahlil|Tahlil jarayoni)\s*:\s*/i, "")
        .replace(/\n*(?:Final Answer|Yakuniy javob|Asosiy javob)\s*:\s*$/i, "")
        .trim();
      if (cleanThink) thinkParts.push(cleanThink);
      mainContent = untaggedHeaderMatch[1].trim();
    }
  }

  const thinkContent = thinkParts.length > 0 ? thinkParts.join("\n\n") : null;
  return { thinkContent, isThinkingLive, mainContent };
}

const COMPACT_STAGE_LABELS: Record<StatusStageName, string> = {
  reading: "Reading",
  searching: "Searching",
  editing: "Editing",
  generating: "Generating",
  error: "Error",
  done: "Tayyor",
};

export function getCompactStatusPillPresentation(options: {
  stage: StatusStageName;
  isStreaming?: boolean;
  statusDetail?: string;
  statusErrorMessage?: string;
}): {
  label: string;
  showAnimatedDots: boolean;
  errorReason?: string;
} {
  const { stage, isStreaming, statusDetail, statusErrorMessage } = options;
  const isCancelled = stage === "done" && statusDetail === "To'xtatildi";
  const label = isCancelled ? "To'xtatildi" : COMPACT_STAGE_LABELS[stage] || "Generating";
  const showAnimatedDots = Boolean(
    isStreaming && stage !== "done" && stage !== "error",
  );
  const errorReason =
    stage === "error"
      ? formatConciseErrorMessage(
          statusErrorMessage || statusDetail || "Xatolik yuz berdi.",
          96,
        )
      : undefined;
  return { label, showAnimatedDots, errorReason };
}

const INTERNAL_PROTECTED_SPAN_RE = /(<think>[\s\S]*?(?:<\/think>|$)|```[\s\S]*?(?:```|$))/gi;
const CLOSING_INTERNAL_TAG_RE = /`?<\/(?:context|web_context|chat_memory|conversation_memory)>`?/gi;
const BACKTICKED_INTERNAL_MENTION_RE =
  /`(<context>|<web_context>|<chat_memory>|<conversation_memory>|web_context|chat_memory|conversation_memory)(?:['’`]?(dagi|dan|da|ga|ning|ni))?`(?:(?:['’`]|\s+)?(dagi|dan|da|ga|ning|ni)(?![a-zA-Z0-9_]))?/gi;
const PLAIN_INTERNAL_MENTION_RE =
  /(?<![a-zA-Z0-9_`])(<context>|<web_context>|<chat_memory>|<conversation_memory>|web_context|chat_memory|conversation_memory)(?:(?:['’`]|\s+)?(dagi|dan|da|ga|ning|ni))?(?![a-zA-Z0-9_])/gi;
const BACKTICKED_UZ_CLEAN_RE =
  /`(bilim bazasi|manbalar)(?:['’`]?(dagi|dan|da|ga|ning|ni))?`(?:(?:['’`]|\s+)?(dagi|dan|da|ga|ning|ni)(?![a-zA-Z0-9_]))?/gi;
const DETACHED_UZ_SUFFIX_RE =
  /(?<![a-zA-Z0-9_])(bilim bazasi|manbalar)(?:\s+|['’`])(dagi|dan|da|ga|ning|ni)(?![a-zA-Z0-9_])/gi;
const DUP_SAME_MENTION_RE =
  /(?<![a-zA-Z0-9_])(manbalar|bilim bazasi)(dagi|dan|da|ga|ning|ni)?(?:\s*(?:,|\/|va|yoki|hamda)\s*\1(dagi|dan|da|ga|ning|ni)?)+(?![a-zA-Z0-9_])/gi;
const PAREN_ECHO_MENTION_RE =
  /(?<![a-zA-Z0-9_])(manbalar|bilim bazasi)\s*\(\s*\1\s*\)/gi;

function isSentenceStartPrefix(prefixText: string): boolean {
  if (!prefixText) return true;
  const stripped = prefixText.replace(/[ \t]+$/, "");
  if (!stripped) return true;
  if (
    stripped.endsWith("\n") ||
    stripped.endsWith("\r") ||
    stripped.endsWith(".") ||
    stripped.endsWith("!") ||
    stripped.endsWith("?")
  ) {
    return true;
  }
  return /(?:^|\n)\s*(?:[-*•–—]|\d{1,2}[.)])\s*$/.test(prefixText);
}

function sanitizeInternalProseSegment(segment: string, isDocStart: boolean): string {
  if (!segment) return segment;
  let out = segment.replace(CLOSING_INTERNAL_TAG_RE, "");

  const mapTag = (
    rawTag: string,
    suffix: string,
    offset: number,
    fullText: string,
  ): string => {
    const lowTag = rawTag.toLowerCase();
    let base = lowTag === "<context>" ? "bilim bazasi" : "manbalar";
    const before = fullText.slice(0, offset);
    const shouldCap =
      offset > 0 || isDocStart ? isSentenceStartPrefix(before) : false;
    if (shouldCap) {
      base = base[0].toUpperCase() + base.slice(1);
    }
    return suffix ? `${base}${suffix.toLowerCase()}` : base;
  };

  out = out.replace(
    BACKTICKED_INTERNAL_MENTION_RE,
    (_m, tag: string, inSuf: string | undefined, outSuf: string | undefined, offset: number, str: string) =>
      mapTag(tag, inSuf || outSuf || "", offset, str),
  );
  out = out.replace(
    PLAIN_INTERNAL_MENTION_RE,
    (_m, tag: string, suf: string | undefined, offset: number, str: string) =>
      mapTag(tag, suf || "", offset, str),
  );
  out = out.replace(
    BACKTICKED_UZ_CLEAN_RE,
    (_m, stem: string, inSuf: string | undefined, outSuf: string | undefined) =>
      `${stem}${(inSuf || outSuf || "").toLowerCase()}`,
  );
  out = out.replace(
    DETACHED_UZ_SUFFIX_RE,
    (_m, stem: string, suf: string) => `${stem}${suf.toLowerCase()}`,
  );
  out = out.replace(
    DUP_SAME_MENTION_RE,
    (_m, stem: string, firstSuf: string | undefined, tailSuf: string | undefined) =>
      `${stem}${(tailSuf || firstSuf || "").toLowerCase()}`,
  );
  out = out.replace(PAREN_ECHO_MENTION_RE, (_m, stem: string) => stem);
  out = out.replace(/[ \t]{2,}/g, " ");
  out = out.replace(/ +([,.;:!?])/g, "$1");
  return out;
}

export function sanitizeInternalSystemMentions(text: string): string {
  if (!text) return text;
  const low = text.toLowerCase();
  if (
    !low.includes("context") &&
    !low.includes("chat_memory") &&
    !low.includes("conversation_memory") &&
    !low.includes("bilim bazasi") &&
    !low.includes("manbalar")
  ) {
    return text;
  }

  const parts = text.split(INTERNAL_PROTECTED_SPAN_RE);
  if (parts.length === 1) {
    return sanitizeInternalProseSegment(text, true);
  }

  const rebuilt: string[] = [];
  for (let i = 0; i < parts.length; i += 1) {
    const part = parts[i];
    if (!part) continue;
    if (i % 2 === 1) {
      rebuilt.push(part);
    } else {
      const prevText = rebuilt.join("");
      const isDocStart = i === 0 || isSentenceStartPrefix(prevText);
      rebuilt.push(sanitizeInternalProseSegment(part, isDocStart));
    }
  }
  return rebuilt.join("");
}

export function initExecutionTrace(traceId?: string): ExecutionTrace {
  return {
    ...(traceId ? { traceId } : {}),
    stages: [],
    retrievals: [],
    toolCalls: [],
    permissions: [],
    errors: [],
  };
}

function finalizeRunningStepsInReducer(
  steps: AgentStepItem[] | undefined,
): AgentStepItem[] | undefined {
  if (!steps || steps.length === 0) return steps;
  let changed = false;
  const next = steps.map((s) => {
    if (s.status === "running") {
      changed = true;
      return { ...s, status: "done" as const, ok: true };
    }
    return s;
  });
  return changed ? next : steps;
}

function isContentInsideThinkPhase(fullText: string): boolean {
  const low = (fullText || "").toLowerCase();
  const lastOpen = low.lastIndexOf("<think>");
  if (lastOpen === -1) return false;
  const lastClose = low.lastIndexOf("</think>");
  return lastOpen > lastClose;
}

export interface SseReducerOptions {
  chatMode?: ChatRunMode;
  nextContent?: string;
}

export interface SseReducerResult {
  message: ChatMessage;
  duplicate: boolean;
  streamDone?: boolean;
  errorText?: string;
}

export function reduceSseStreamEvent(
  prev: ChatMessage,
  ev: ParsedSseEvent,
  options?: SseReducerOptions,
): SseReducerResult {
  const seq = typeof ev._seq === "number" ? ev._seq : undefined;
  if (seq !== undefined && prev.lastSseSeq !== undefined && seq <= prev.lastSseSeq) {
    return { message: prev, duplicate: true };
  }

  const baseMsg: ChatMessage =
    seq !== undefined ? { ...prev, lastSseSeq: seq } : { ...prev };
  const evType = typeof ev.type === "string" ? ev.type : "";
  const chatMode = options?.chatMode ?? baseMsg.statusMode;

  const ensureTrace = (): ExecutionTrace => {
    const existing = baseMsg.executionTrace;
    const incomingTraceId =
      typeof ev.trace_id === "string" && ev.trace_id.trim()
        ? ev.trace_id.trim()
        : existing?.traceId;
    if (!existing) {
      return initExecutionTrace(incomingTraceId);
    }
    return {
      ...existing,
      ...(incomingTraceId ? { traceId: incomingTraceId } : {}),
      stages: [...(existing.stages || [])],
      retrievals: [...(existing.retrievals || [])],
      toolCalls: [...(existing.toolCalls || [])],
      permissions: [...(existing.permissions || [])],
      errors: [...(existing.errors || [])],
    };
  };

  if (evType === "status_stage" && typeof ev.stage === "string") {
    return {
      duplicate: false,
      message: {
        ...baseMsg,
        ...reduceStatusStageEvent(baseMsg, ev as IncomingStatusStagePayload),
        isStreaming: true,
      },
    };
  }

  if (evType === "phase" && typeof ev.phase === "string") {
    const rawPhase = String(ev.phase);
    const mappedPhase: PipelinePhase | undefined =
      rawPhase === "tools_check"
        ? "verifying"
        : rawPhase === "routing" ||
            rawPhase === "searching" ||
            rawPhase === "thinking" ||
            rawPhase === "workspace_action" ||
            rawPhase === "verifying" ||
            rawPhase === "deleting" ||
            rawPhase === "error" ||
            rawPhase === "done"
          ? (rawPhase as PipelinePhase)
          : undefined;
    const nextMode =
      typeof ev.mode === "string" && ev.mode.trim()
        ? ev.mode.trim()
        : undefined;
    return {
      duplicate: false,
      message: {
        ...baseMsg,
        pipelinePhase:
          !mappedPhase || mappedPhase === "done" ? undefined : mappedPhase,
        pipelineMode:
          mappedPhase === "done" ? undefined : nextMode ?? baseMsg.pipelineMode,
        agentSteps: finalizeRunningStepsInReducer(baseMsg.agentSteps),
      },
    };
  }

  if (evType === "token" && ev.text !== undefined) {
    const nextText =
      options?.nextContent !== undefined
        ? options.nextContent
        : `${baseMsg.content}${String(ev.text)}`;
    const insideThink = isContentInsideThinkPhase(nextText);
    const chunkStr = String(ev.text);
    const lastCloseInChunk = chunkStr.toLowerCase().lastIndexOf("</think>");
    const chunkPostThink = (
      lastCloseInChunk !== -1
        ? chunkStr.slice(lastCloseInChunk + 8)
        : chunkStr.replace(/<\/?think>/gi, "")
    ).trim();
    let stagePatch: StatusStageState = {};
    if (baseMsg.statusStage === "reading" || baseMsg.statusStage === "searching") {
      stagePatch = reduceStatusStageEvent(baseMsg, {
        stage: "generating",
        mode: chatMode,
        detail: insideThink || (lastCloseInChunk !== -1 && chunkPostThink.length === 0)
          ? "Fikrlash jarayoni..."
          : "Javob yozilmoqda...",
      });
    } else if (
      baseMsg.statusStage === "generating" &&
      baseMsg.statusDetail === "Fikrlash jarayoni..." &&
      !insideThink &&
      chunkPostThink.length > 0
    ) {
      stagePatch = reduceStatusStageEvent(baseMsg, {
        stage: "generating",
        mode: chatMode,
        detail: "Javob yozilmoqda...",
      });
    }
    return {
      duplicate: false,
      message: {
        ...baseMsg,
        ...stagePatch,
        content: nextText,
        isStreaming: true,
        pipelinePhase: undefined,
        agentSteps: finalizeRunningStepsInReducer(baseMsg.agentSteps),
      },
    };
  }

  if (evType === "replace_text" && typeof ev.text === "string") {
    const nextText =
      options?.nextContent !== undefined ? options.nextContent : ev.text;
    return {
      duplicate: false,
      message: {
        ...baseMsg,
        content: nextText,
        isStreaming: true,
        pipelinePhase: undefined,
        agentSteps: finalizeRunningStepsInReducer(baseMsg.agentSteps),
      },
    };
  }

  if (evType === "agent_step" && ev.tool) {
    const rawStatus = typeof ev.status === "string" ? ev.status : "";
    const stepStatus: "running" | "done" | "error" =
      rawStatus === "running" || rawStatus === "done" || rawStatus === "error"
        ? rawStatus
        : ev.ok
          ? "done"
          : "error";
    const mappedStep = mapToolOrPhaseToSimpleStatus(String(ev.tool), {
      status: stepStatus,
      ok: ev.ok !== undefined ? Boolean(ev.ok) : true,
      argsPreview: ev.args_preview ? String(ev.args_preview) : undefined,
      output: ev.output ? String(ev.output) : undefined,
      errorMessage: ev.error_message ? String(ev.error_message) : undefined,
      uiStatus: ev.ui_status ? String(ev.ui_status) : undefined,
    });
    const incomingStep: AgentStepItem = {
      step: Number(ev.step || 1),
      tool: String(ev.tool),
      ui_status: mappedStep.uiStatus,
      ui_label: mappedStep.uiStatus,
      error_message: mappedStep.errorMessage,
      args_preview: ev.args_preview ? String(ev.args_preview) : undefined,
      status: stepStatus,
      ok: ev.ok !== undefined ? Boolean(ev.ok) : true,
      output: ev.output ? String(ev.output) : undefined,
    };
    const existingSteps = baseMsg.agentSteps || [];
    const last = existingSteps[existingSteps.length - 1];
    let nextSteps: AgentStepItem[];
    if (
      last &&
      last.status === "running" &&
      last.step === incomingStep.step &&
      (last.tool === incomingStep.tool ||
        last.tool === "analyze" ||
        last.tool === "think")
    ) {
      const settledPrior =
        finalizeRunningStepsInReducer(existingSteps.slice(0, -1)) || [];
      nextSteps = addOrUpdateAgentStep(settledPrior, incomingStep);
    } else {
      const settledAll = finalizeRunningStepsInReducer(existingSteps) || [];
      nextSteps = addOrUpdateAgentStep(settledAll, incomingStep);
    }
    return {
      duplicate: false,
      message: {
        ...baseMsg,
        isStreaming: true,
        pipelinePhase: undefined,
        agentSteps: nextSteps,
      },
    };
  }

  if (
    evType === "permission_required" &&
    ev.approval &&
    typeof ev.approval === "object"
  ) {
    const incomingApproval = ev.approval as PermissionApprovalItem;
    if (!incomingApproval.approval_id) {
      return { duplicate: false, message: baseMsg };
    }
    const existing = baseMsg.permissionApprovals || [];
    const idxFound = existing.findIndex(
      (item) => item.approval_id === incomingApproval.approval_id,
    );
    const nextList =
      idxFound >= 0
        ? existing.map((item, i) =>
            i === idxFound ? { ...item, ...incomingApproval } : item,
          )
        : [...existing, incomingApproval];
    return {
      duplicate: false,
      message: {
        ...baseMsg,
        permissionApprovals: nextList,
      },
    };
  }

  if (evType === "workspace_status" && ev.stage) {
    const isReadingStage = ev.stage === "reading";
    const stageLabel = isReadingStage
      ? "Loyiha fayllari o'qilmoqda..."
      : "Ish muhiti tayyorlanmoqda...";
    const existingSteps = baseMsg.agentSteps || [];
    if (existingSteps.length > 0) {
      return { duplicate: false, message: baseMsg };
    }
    return {
      duplicate: false,
      message: {
        ...baseMsg,
        agentSteps: [
          {
            step: 1,
            tool: "analyze",
            ui_status: "Reading",
            ui_label: "Reading",
            args_preview: stageLabel,
            status: "running",
            ok: true,
          },
        ],
      },
    };
  }

  if (evType === "ephemeral_search_info" && Array.isArray(ev.hits)) {
    return {
      duplicate: false,
      message: {
        ...baseMsg,
        ephemeralSources: ev.hits as EphemeralSearchHit[],
      },
    };
  }

  if (evType === "ocr_info" && Array.isArray(ev.images)) {
    const imgs = ev.images as Array<{ ok?: boolean }>;
    const okCount = imgs.filter((it) => Boolean(it?.ok)).length;
    const ocrDetail =
      okCount > 0
        ? `${okCount} ta rasmdan matn o'qildi`
        : "Rasmda o'qiladigan matn topilmadi";
    return {
      duplicate: false,
      message: {
        ...baseMsg,
        ...reduceStatusStageEvent(baseMsg, {
          stage: "reading",
          mode: chatMode,
          detail: ocrDetail,
        }),
      },
    };
  }

  if (evType === "self_verification" && ev.report) {
    return {
      duplicate: false,
      message: {
        ...baseMsg,
        selfVerification: ev.report as SelfVerificationReport,
      },
    };
  }

  // --- Phase 3.2: Live Execution Trace events ---
  if (evType === "agent_stage_started") {
    const trace = ensureTrace();
    const stageId = String(ev.stage_id || ev.stage || "stage");
    const stageName = String(ev.stage || stageId);
    const triggerSource =
      typeof ev.trigger_source === "string" ? ev.trigger_source : undefined;
    if (stageName === "reading" && triggerSource) {
      trace.routeTriggerSource = triggerSource;
    }
    const item: TraceStageItem = {
      stageId,
      stage: stageName,
      label: typeof ev.label === "string" ? ev.label : undefined,
      detail: typeof ev.detail === "string" ? ev.detail : undefined,
      triggerSource,
      status: "running",
      startedAtMs:
        typeof ev.started_at_ms === "number"
          ? ev.started_at_ms
          : typeof ev.ts_ms === "number"
            ? ev.ts_ms
            : undefined,
      startedEpochMs:
        typeof ev.started_epoch_ms === "number"
          ? ev.started_epoch_ms
          : undefined,
    };
    const existIdx = trace.stages.findIndex(
      (s) => s.stageId === stageId && s.status === "running",
    );
    if (existIdx >= 0) {
      trace.stages[existIdx] = { ...trace.stages[existIdx], ...item };
    } else {
      trace.stages.push(item);
    }
    return {
      duplicate: false,
      message: { ...baseMsg, executionTrace: trace },
    };
  }

  if (evType === "agent_stage_completed" || evType === "agent_stage_failed") {
    const trace = ensureTrace();
    const stageId = String(ev.stage_id || ev.stage || "stage");
    const nextStatus: "done" | "error" =
      evType === "agent_stage_failed" ? "error" : "done";
    const dur =
      typeof ev.duration_ms === "number" ? ev.duration_ms : undefined;
    const detail = typeof ev.detail === "string" ? ev.detail : undefined;
    const errMsg =
      typeof ev.error_message === "string" ? ev.error_message : undefined;
    let updatedIdx = -1;
    for (let i = trace.stages.length - 1; i >= 0; i -= 1) {
      if (trace.stages[i].stageId === stageId || trace.stages[i].stage === stageId) {
        updatedIdx = i;
        break;
      }
    }
    if (updatedIdx >= 0) {
      trace.stages[updatedIdx] = {
        ...trace.stages[updatedIdx],
        status: nextStatus,
        durationMs: dur ?? trace.stages[updatedIdx].durationMs,
        detail: detail ?? trace.stages[updatedIdx].detail,
        errorMessage: errMsg ?? trace.stages[updatedIdx].errorMessage,
      };
    } else {
      trace.stages.push({
        stageId,
        stage: String(ev.stage || stageId),
        status: nextStatus,
        durationMs: dur,
        detail,
        errorMessage: errMsg,
      });
    }
    return {
      duplicate: false,
      message: { ...baseMsg, executionTrace: trace },
    };
  }

  if (evType === "agent_retrieval_started") {
    const trace = ensureTrace();
    const source = String(ev.source || "retrieval");
    const skipped = Boolean(ev.skipped);
    const entry: TraceRetrievalItem = {
      source,
      query: typeof ev.query === "string" ? ev.query : undefined,
      skipped,
      skipReason:
        typeof ev.skip_reason === "string" ? ev.skip_reason : undefined,
      status: skipped ? "skipped" : "running",
    };
    trace.retrievals.push(entry);
    return {
      duplicate: false,
      message: { ...baseMsg, executionTrace: trace },
    };
  }

  if (evType === "agent_retrieval_completed") {
    const trace = ensureTrace();
    const source = String(ev.source || "retrieval");
    const skipped = Boolean(ev.skipped);
    const hitsCount =
      typeof ev.hits_count === "number" ? ev.hits_count : undefined;
    const durationMs =
      typeof ev.duration_ms === "number" ? ev.duration_ms : undefined;
    const skipReason =
      typeof ev.skip_reason === "string" ? ev.skip_reason : undefined;
    const topTitles = Array.isArray(ev.top_titles)
      ? ev.top_titles.map((t) => String(t))
      : undefined;
    let foundIdx = -1;
    for (let i = trace.retrievals.length - 1; i >= 0; i -= 1) {
      if (trace.retrievals[i].source === source) {
        foundIdx = i;
        break;
      }
    }
    const patch: TraceRetrievalItem = {
      source,
      skipped,
      skipReason,
      status: skipped ? "skipped" : "done",
      hitsCount,
      durationMs,
      topTitles,
    };
    if (foundIdx >= 0) {
      trace.retrievals[foundIdx] = { ...trace.retrievals[foundIdx], ...patch };
    } else {
      trace.retrievals.push(patch);
    }
    return {
      duplicate: false,
      message: { ...baseMsg, executionTrace: trace },
    };
  }

  if (evType === "agent_tool_call") {
    const trace = ensureTrace();
    const callId = String(ev.call_id || `${ev.tool || "tool"}-${trace.toolCalls.length + 1}`);
    const tc: TraceToolCallItem = {
      callId,
      step: Number(ev.step || 1),
      tool: String(ev.tool || "tool"),
      argsPreview:
        typeof ev.args_preview === "string" ? ev.args_preview : undefined,
      scope: typeof ev.scope === "string" ? ev.scope : undefined,
      triggerSource:
        typeof ev.trigger_source === "string" ? ev.trigger_source : undefined,
      status: "running",
    };
    trace.toolCalls.push(tc);
    return {
      duplicate: false,
      message: { ...baseMsg, executionTrace: trace },
    };
  }

  if (evType === "agent_tool_result") {
    const trace = ensureTrace();
    const callId = typeof ev.call_id === "string" ? ev.call_id : "";
    const toolName = String(ev.tool || "tool");
    const ok = ev.ok !== undefined ? Boolean(ev.ok) : true;
    let foundIdx = -1;
    for (let i = trace.toolCalls.length - 1; i >= 0; i -= 1) {
      if (
        (callId && trace.toolCalls[i].callId === callId) ||
        (!callId && trace.toolCalls[i].tool === toolName && trace.toolCalls[i].status === "running")
      ) {
        foundIdx = i;
        break;
      }
    }
    const resPatch: Partial<TraceToolCallItem> = {
      status: ok ? "done" : "error",
      ok,
      durationMs:
        typeof ev.duration_ms === "number" ? ev.duration_ms : undefined,
      outputPreview:
        typeof ev.output_preview === "string" ? ev.output_preview : undefined,
      errorMessage:
        typeof ev.error_message === "string" ? ev.error_message : undefined,
      blockedReason:
        typeof ev.blocked_reason === "string" ? ev.blocked_reason : undefined,
      mutatedPaths: Array.isArray(ev.mutated_paths)
        ? ev.mutated_paths.map((p) => String(p))
        : undefined,
    };
    if (foundIdx >= 0) {
      trace.toolCalls[foundIdx] = { ...trace.toolCalls[foundIdx], ...resPatch };
    } else {
      trace.toolCalls.push({
        callId: callId || `${toolName}-${trace.toolCalls.length + 1}`,
        step: Number(ev.step || 1),
        tool: toolName,
        status: ok ? "done" : "error",
        ...resPatch,
      });
    }
    return {
      duplicate: false,
      message: { ...baseMsg, executionTrace: trace },
    };
  }

  if (evType === "agent_permission_required") {
    const trace = ensureTrace();
    const perm: TracePermissionItem = {
      approvalId: String(ev.approval_id || ""),
      scope: String(ev.scope || "host_repo"),
      tool: String(ev.tool || "host_repo_read"),
      reason: typeof ev.reason === "string" ? ev.reason : undefined,
      tsMs: typeof ev.ts_ms === "number" ? ev.ts_ms : undefined,
    };
    trace.permissions.push(perm);
    return {
      duplicate: false,
      message: { ...baseMsg, executionTrace: trace },
    };
  }

  if (evType === "agent_llm_started") {
    const trace = ensureTrace();
    const nextLlm: TraceLlmMetrics = {
      ...(trace.llm || {}),
      model: typeof ev.model === "string" ? ev.model : trace.llm?.model,
      mode: typeof ev.mode === "string" ? ev.mode : trace.llm?.mode,
      routeMode:
        typeof ev.route_mode === "string" ? ev.route_mode : trace.llm?.routeMode,
      knowledgeLane:
        typeof ev.knowledge_lane === "string"
          ? ev.knowledge_lane
          : trace.llm?.knowledgeLane,
      promptTokens:
        typeof ev.prompt_tokens === "number"
          ? ev.prompt_tokens
          : trace.llm?.promptTokens,
      budgetTotal:
        typeof ev.budget_total === "number"
          ? ev.budget_total
          : trace.llm?.budgetTotal,
      budgetUsed:
        typeof ev.budget_used === "number"
          ? ev.budget_used
          : trace.llm?.budgetUsed,
      thinkingEnabled:
        typeof ev.thinking_enabled === "boolean"
          ? ev.thinking_enabled
          : trace.llm?.thinkingEnabled,
      droppedSections: Array.isArray(ev.dropped_sections)
        ? ev.dropped_sections.map((s) => String(s))
        : trace.llm?.droppedSections,
      sectionTokens:
        ev.section_tokens && typeof ev.section_tokens === "object"
          ? (ev.section_tokens as Record<string, number>)
          : trace.llm?.sectionTokens,
      status: "running",
    };
    trace.llm = nextLlm;
    if (nextLlm.routeMode) trace.routeMode = nextLlm.routeMode;
    if (nextLlm.knowledgeLane) trace.knowledgeLane = nextLlm.knowledgeLane;
    return {
      duplicate: false,
      message: { ...baseMsg, executionTrace: trace },
    };
  }

  if (evType === "agent_llm_completed") {
    const trace = ensureTrace();
    const ttftVal =
      typeof ev.ttft_ms === "number"
        ? ev.ttft_ms
        : typeof ev.first_token_ms === "number"
          ? ev.first_token_ms
          : trace.llm?.ttftMs;
    const finalPromptVal =
      typeof ev.final_prompt === "string" ? ev.final_prompt : trace.finalPrompt;
    const rawOutputVal =
      typeof ev.raw_output === "string" ? ev.raw_output : trace.rawOutput;
    const samplingVal =
      ev.sampling && typeof ev.sampling === "object"
        ? (ev.sampling as Record<string, unknown>)
        : trace.sampling;
    trace.llm = {
      ...(trace.llm || {}),
      status: "done",
      finishReason:
        typeof ev.finish_reason === "string" ? ev.finish_reason : undefined,
      promptTokens:
        typeof ev.prompt_tokens === "number"
          ? ev.prompt_tokens
          : trace.llm?.promptTokens,
      completionTokens:
        typeof ev.completion_tokens === "number"
          ? ev.completion_tokens
          : trace.llm?.completionTokens,
      maxNewTokens:
        typeof ev.max_new_tokens === "number"
          ? ev.max_new_tokens
          : trace.llm?.maxNewTokens,
      contextSize:
        typeof ev.context_size === "number"
          ? ev.context_size
          : trace.llm?.contextSize,
      ttftMs: ttftVal,
      durationMs:
        typeof ev.duration_ms === "number" ? ev.duration_ms : undefined,
      outputChars:
        typeof ev.output_chars === "number" ? ev.output_chars : undefined,
      finalPrompt: finalPromptVal,
      rawOutput: rawOutputVal,
      sampling: samplingVal,
    };
    if (finalPromptVal) trace.finalPrompt = finalPromptVal;
    if (rawOutputVal) trace.rawOutput = rawOutputVal;
    if (samplingVal) trace.sampling = samplingVal;
    return {
      duplicate: false,
      message: { ...baseMsg, executionTrace: trace },
    };
  }

  if (evType === "agent_finished") {
    const trace = ensureTrace();
    if (typeof ev.route_mode === "string") trace.routeMode = ev.route_mode;
    if (typeof ev.knowledge_lane === "string")
      trace.knowledgeLane = ev.knowledge_lane;
    if (typeof ev.destination === "string") trace.destination = ev.destination;
    if (typeof ev.total_duration_ms === "number")
      trace.totalDurationMs = ev.total_duration_ms;
    if (typeof ev.finish_reason === "string")
      trace.finishReason = ev.finish_reason;
    if (typeof ev.prompt_tokens === "number")
      trace.promptTokens = ev.prompt_tokens;
    if (typeof ev.completion_tokens === "number")
      trace.completionTokens = ev.completion_tokens;
    if (typeof ev.max_new_tokens === "number")
      trace.maxNewTokens = ev.max_new_tokens;
    if (typeof ev.context_size === "number")
      trace.contextSize = ev.context_size;
    if (typeof ev.final_prompt === "string")
      trace.finalPrompt = ev.final_prompt;
    if (typeof ev.raw_output === "string") trace.rawOutput = ev.raw_output;
    if (ev.sampling && typeof ev.sampling === "object") {
      trace.sampling = ev.sampling as Record<string, unknown>;
    }
    if (Array.isArray(ev.mutated_paths)) {
      trace.mutatedPaths = ev.mutated_paths.map((p) => String(p));
    }
    if (Array.isArray(ev.chunks)) {
      trace.chunks = ev.chunks
        .filter((c): c is Record<string, unknown> => Boolean(c && typeof c === "object"))
        .map((c) => ({
          title: typeof c.title === "string" ? c.title : undefined,
          source: typeof c.source === "string" ? c.source : undefined,
          score: typeof c.score === "number" ? c.score : null,
          path: typeof c.path === "string" ? c.path : undefined,
          symbol: typeof c.symbol === "string" ? c.symbol : undefined,
        }));
    }
    if (ev.retrieval_summary && typeof ev.retrieval_summary === "object") {
      const rs = ev.retrieval_summary as Record<string, unknown>;
      trace.retrievalSummary = {
        ragHits: typeof rs.rag_hits === "number" ? rs.rag_hits : undefined,
        webHits: typeof rs.web_hits === "number" ? rs.web_hits : undefined,
        chatHistoryHits:
          typeof rs.chat_history_hits === "number"
            ? rs.chat_history_hits
            : undefined,
        projectMemoryHits:
          typeof rs.project_memory_hits === "number"
            ? rs.project_memory_hits
            : undefined,
      };
    }
    trace.stages = trace.stages.map((s) =>
      s.status === "running" ? { ...s, status: "done" } : s,
    );
    trace.retrievals = trace.retrievals.map((r) =>
      r.status === "running" ? { ...r, status: r.skipped ? "skipped" : "done" } : r,
    );
    trace.toolCalls = trace.toolCalls.map((t) =>
      t.status === "running" ? { ...t, status: "done", ok: true } : t,
    );
    if (trace.llm && trace.llm.status === "running") {
      trace.llm = { ...trace.llm, status: "done" };
    }
    return {
      duplicate: false,
      message: { ...baseMsg, executionTrace: trace },
    };
  }

  if (evType === "agent_error") {
    const trace = ensureTrace();
    const errMessage = formatConciseErrorMessage(
      ev.error_message || "Amalni bajarishda xatolik yuz berdi.",
    );
    const errItem: TraceErrorItem = {
      stage: typeof ev.stage === "string" ? ev.stage : undefined,
      errorMessage: errMessage,
      recoverable:
        typeof ev.recoverable === "boolean" ? ev.recoverable : undefined,
      tsMs: typeof ev.ts_ms === "number" ? ev.ts_ms : undefined,
    };
    trace.errors.push(errItem);
    return {
      duplicate: false,
      errorText: errMessage,
      message: {
        ...baseMsg,
        executionTrace: trace,
        ...reduceStatusStageEvent(baseMsg, {
          stage: "error",
          detail: "Xatolik",
          error_message: errMessage,
        }),
      },
    };
  }

  if (evType === "error") {
    const errText = String(ev.text || ev.error || "Xatolik yuz berdi");
    return {
      duplicate: false,
      streamDone: true,
      errorText: errText,
      message: {
        ...baseMsg,
        ...reduceStatusStageEvent(baseMsg, {
          stage: "error",
          detail: "Xatolik",
          error_message: errText,
        }),
        content: baseMsg.content
          ? `${baseMsg.content}\n\n[Xato: ${errText}]`
          : errText,
        isStreaming: false,
        pipelinePhase: undefined,
        pipelineMode: undefined,
      },
    };
  }

  if (evType === "done") {
    const finishReason =
      typeof ev.finish_reason === "string" ? ev.finish_reason : undefined;
    const doneStage: StatusStageName =
      finishReason === "error" || finishReason === "busy" ? "error" : "done";
    const doneDetail =
      finishReason === "cancelled"
        ? "To'xtatildi"
        : finishReason === "error"
          ? "Xatolik"
          : "Tayyor";
    const doneAsstDbId =
      typeof ev.assistant_db_id === "number" ? ev.assistant_db_id : undefined;
    return {
      duplicate: false,
      streamDone: true,
      message: {
        ...baseMsg,
        ...reduceStatusStageEvent(baseMsg, {
          stage: doneStage,
          detail: doneDetail,
          error_message:
            doneStage === "error" ? baseMsg.statusErrorMessage : undefined,
        }),
        dbId: doneAsstDbId ?? baseMsg.dbId,
        isStreaming: false,
        pipelinePhase: undefined,
        pipelineMode: undefined,
        agentSteps: finalizeRunningStepsInReducer(baseMsg.agentSteps),
        finishReason,
      },
    };
  }

  return { duplicate: false, message: baseMsg };
}


