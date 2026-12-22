import React, { useCallback, useEffect, useMemo, useState } from "react";
import {
  AlertTriangle,
  Bug,
  Check,
  Copy,
  Database,
  FileCode2,
  FlaskConical,
  Sliders,
  Trash2,
  Upload,
  X,
} from "lucide-react";
import type { ChatMessage } from "../types/studio";

interface DebugPanelProps {
  isOpen: boolean;
  onClose: () => void;
  messages: ChatMessage[];
}

type DebugTab = "prompt" | "raw" | "params" | "trace" | "rag";

interface LocalRagFileMeta {
  path: string;
  language: string;
  content_hash: string;
  size_bytes: number;
  chunk_count: number;
  updated_at: number;
}

interface LocalRagStats {
  files_count: number;
  source_bytes: number;
  chunks_count: number;
  total_tokens: number;
  verified_examples: number;
  db_size_bytes: number;
  files: LocalRagFileMeta[];
}

interface EvalSuiteResult {
  ok: boolean;
  retrieval: {
    total_questions: number;
    indexed_files: number;
    chunks_indexed: number;
    uz_direct_top3_hits: number;
    uz_expanded_top3_hits: number;
    en_direct_top3_hits: number;
    duration_ms: number;
    results: Array<{
      id: number;
      uz_query: string;
      expected: string;
      uz_direct_hit: boolean;
      uz_expanded_hit: boolean;
      en_direct_hit: boolean;
    }>;
  };
  coding_sandbox: {
    mode: string;
    total_tasks: number;
    passed_tasks: number;
    duration_ms: number;
    results: Array<{
      id: number;
      title: string;
      ok: boolean;
      duration_ms: number;
      error: string;
    }>;
  };
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function DebugPanel({ isOpen, onClose, messages }: DebugPanelProps) {
  const traceableMessages = useMemo(
    () =>
      messages
        .map((m, idx) => ({ msg: m, idx }))
        .filter((item) => item.msg.role === "assistant" && item.msg.executionTrace),
    [messages],
  );

  const [selectedId, setSelectedId] = useState<string>("");
  const [activeTab, setActiveTab] = useState<DebugTab>("prompt");
  const [copiedTab, setCopiedTab] = useState<string | null>(null);

  const [ragStats, setRagStats] = useState<LocalRagStats | null>(null);
  const [ragBusy, setRagBusy] = useState(false);
  const [ragStatus, setRagStatus] = useState<string>("");
  const [ragError, setRagError] = useState<string>("");
  const [evalResult, setEvalResult] = useState<EvalSuiteResult | null>(null);
  const [evalBusy, setEvalBusy] = useState(false);

  const fetchRagStats = useCallback(async () => {
    try {
      const resp = await fetch("/api/local-rag/stats");
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const data = (await resp.json()) as LocalRagStats & { ok?: boolean };
      setRagStats(data);
      setRagError("");
    } catch (e) {
      setRagError(e instanceof Error ? e.message : "Statistika olinmadi");
    }
  }, []);

  useEffect(() => {
    if (!isOpen) return;
    if (activeTab === "rag") {
      void fetchRagStats();
    }
  }, [isOpen, activeTab, fetchRagStats]);

  useEffect(() => {
    if (!isOpen) return;
    if (traceableMessages.length === 0) {
      setSelectedId("");
      return;
    }
    const exists = traceableMessages.some((t) => t.msg.id === selectedId);
    if (!exists) {
      setSelectedId(traceableMessages[traceableMessages.length - 1].msg.id);
    }
  }, [isOpen, traceableMessages, selectedId]);

  useEffect(() => {
    if (!isOpen) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [isOpen, onClose]);

  if (!isOpen) return null;

  const selectedEntry =
    traceableMessages.find((t) => t.msg.id === selectedId) ||
    traceableMessages[traceableMessages.length - 1] ||
    null;

  const trace = selectedEntry?.msg.executionTrace;
  const finalPrompt = trace?.finalPrompt || trace?.llm?.finalPrompt || "";
  const rawOutput = trace?.rawOutput || trace?.llm?.rawOutput || "";
  const sampling = trace?.sampling || trace?.llm?.sampling;
  const errorCount = trace?.errors?.length || 0;
  const promptTok = trace?.promptTokens ?? trace?.llm?.promptTokens;
  const compTok = trace?.completionTokens ?? trace?.llm?.completionTokens;
  const maxNewTok = trace?.maxNewTokens ?? trace?.llm?.maxNewTokens;
  const ctxSize = trace?.contextSize ?? trace?.llm?.contextSize;

  const handleCopy = (text: string, key: string) => {
    if (!text) return;
    const mark = () => {
      setCopiedTab(key);
      window.setTimeout(() => setCopiedTab((prev) => (prev === key ? null : prev)), 1600);
    };
    if (navigator.clipboard?.writeText) {
      navigator.clipboard.writeText(text).then(mark).catch(() => {
        try {
          const ta = document.createElement("textarea");
          ta.value = text;
          ta.style.position = "fixed";
          ta.style.opacity = "0";
          document.body.appendChild(ta);
          ta.select();
          document.execCommand("copy");
          document.body.removeChild(ta);
          mark();
        } catch {
          // ignore
        }
      });
      return;
    }
    try {
      const ta = document.createElement("textarea");
      ta.value = text;
      ta.style.position = "fixed";
      ta.style.opacity = "0";
      document.body.appendChild(ta);
      ta.select();
      document.execCommand("copy");
      document.body.removeChild(ta);
      mark();
    } catch {
      // ignore
    }
  };

  const handleImportFiles = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const fileList = e.target.files;
    if (!fileList || fileList.length === 0) return;
    setRagBusy(true);
    setRagError("");
    setRagStatus(`${fileList.length} ta fayl o'qilmoqda...`);
    try {
      const payloadFiles: Array<{ path: string; content: string }> = [];
      for (const file of Array.from(fileList)) {
        if (file.size > 512 * 1024) continue;
        const text = await file.text();
        const relPath =
          (file as File & { webkitRelativePath?: string }).webkitRelativePath || file.name;
        payloadFiles.push({ path: relPath, content: text });
      }
      if (payloadFiles.length === 0) {
        setRagError("Yaroqli UTF-8 matn/kod fayli topilmadi (har biri ≤ 512 KB).");
        setRagStatus("");
        return;
      }
      setRagStatus(`${payloadFiles.length} ta fayl indekslanmoqda...`);
      const resp = await fetch("/api/local-rag/import", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ files: payloadFiles, prune_missing: false }),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data?.detail || `HTTP ${resp.status}`);
      if (data?.stats) setRagStats(data.stats);
      setRagStatus(
        `Indekslandi: ${data.indexed_files}, o'tkazib yuborildi (o'zgarmagan): ${data.skipped_files}, kesimlar: ${data.chunks_written} (${data.duration_ms} ms)`,
      );
    } catch (err) {
      setRagError(err instanceof Error ? err.message : "Import xatosi");
      setRagStatus("");
    } finally {
      setRagBusy(false);
      e.target.value = "";
    }
  };

  const handleDeleteFile = async (filePath: string) => {
    setRagBusy(true);
    setRagError("");
    try {
      const resp = await fetch(`/api/local-rag/file?path=${encodeURIComponent(filePath)}`, {
        method: "DELETE",
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data?.detail || `HTTP ${resp.status}`);
      if (data?.stats) setRagStats(data.stats);
      setRagStatus(`O'chirildi: ${filePath} (${data.deleted_chunks} kesim)`);
    } catch (err) {
      setRagError(err instanceof Error ? err.message : "O'chirishda xato");
    } finally {
      setRagBusy(false);
    }
  };

  const handleRunEval = async () => {
    setEvalBusy(true);
    setRagError("");
    try {
      const resp = await fetch("/api/local-rag/eval", { method: "POST" });
      const data = (await resp.json()) as EvalSuiteResult;
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      setEvalResult(data);
    } catch (err) {
      setRagError(err instanceof Error ? err.message : "Testlarni ishga tushirishda xato");
    } finally {
      setEvalBusy(false);
    }
  };

  const tabs: Array<{ id: DebugTab; label: string; icon: React.ReactNode }> = [
    { id: "prompt", label: "Final Prompt", icon: <FileCode2 className="w-3.5 h-3.5" /> },
    { id: "raw", label: "Xom javob", icon: <Bug className="w-3.5 h-3.5" /> },
    { id: "params", label: "Sozlamalar", icon: <Sliders className="w-3.5 h-3.5" /> },
    {
      id: "trace",
      label: errorCount > 0 ? `Iz / Xatolar (${errorCount})` : "Iz / Xatolar",
      icon:
        errorCount > 0 ? (
          <AlertTriangle className="w-3.5 h-3.5 text-rose-500" />
        ) : (
          <Database className="w-3.5 h-3.5" />
        ),
    },
    { id: "rag", label: "Local RAG & Test", icon: <FlaskConical className="w-3.5 h-3.5" /> },
  ];

  return (
    <div
      className="fixed inset-0 z-50 flex justify-end bg-black/35 dark:bg-black/60 backdrop-blur-[1px]"
      onClick={onClose}
      role="dialog"
      aria-modal="true"
      aria-label="Debug paneli"
    >
      <div
        className="w-full max-w-2xl h-full bg-[#F8F9FA] dark:bg-[#111214] border-l border-[#E2E4E9] dark:border-[#272A30] shadow-2xl flex flex-col text-[#18181B] dark:text-[#ECEEF0]"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="h-12 px-4 border-b border-[#E2E4E9] dark:border-[#272A30] flex items-center justify-between gap-3 shrink-0 bg-white dark:bg-[#16181C]">
          <div className="flex items-center gap-2 min-w-0">
            <Bug className="w-4 h-4 text-[#52525B] dark:text-[#9CA3AF] shrink-0" />
            <span className="text-[13.5px] font-semibold truncate">Debug panel</span>
            {trace?.routeMode && (
              <span className="text-[11px] font-mono px-1.5 py-0.5 rounded bg-[#ECEEF1] dark:bg-[#23262D] text-[#52525B] dark:text-[#A1A7B3]">
                {trace.routeMode}
              </span>
            )}
            {trace?.destination && (
              <span className="text-[11px] font-mono px-1.5 py-0.5 rounded bg-emerald-50 dark:bg-emerald-950/50 text-emerald-700 dark:text-emerald-300">
                → {trace.destination}
              </span>
            )}
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Debug panelni yopish"
            className="h-8 w-8 rounded-lg flex items-center justify-center text-[#6B7280] dark:text-[#9CA3AF] hover:bg-[#ECEEF1] dark:hover:bg-[#1F2228] hover:text-[#18181B] dark:hover:text-[#ECEEF0] cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="px-3 pt-2 border-b border-[#E2E4E9] dark:border-[#272A30] flex items-center gap-1 overflow-x-auto bg-white dark:bg-[#16181C] shrink-0">
          {tabs.map((tab) => {
            const isActive = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                onClick={() => setActiveTab(tab.id)}
                className={`px-3 py-2 text-[12px] font-medium border-b-2 transition-colors flex items-center gap-1.5 whitespace-nowrap cursor-pointer ${
                  isActive
                    ? "border-[#18181B] dark:border-[#ECEEF0] text-[#18181B] dark:text-[#ECEEF0]"
                    : "border-transparent text-[#6B7280] dark:text-[#9CA3AF] hover:text-[#18181B] dark:hover:text-[#ECEEF0]"
                }`}
              >
                {tab.icon}
                <span>{tab.label}</span>
              </button>
            );
          })}
        </div>

        {activeTab !== "rag" && traceableMessages.length > 0 && (
          <div className="px-4 py-2.5 border-b border-[#E2E4E9] dark:border-[#272A30] bg-white/70 dark:bg-[#16181C]/60 flex flex-col sm:flex-row sm:items-center gap-2 shrink-0">
            <label className="flex items-center gap-2 text-[12px] text-[#52525B] dark:text-[#9CA3AF] flex-1 min-w-0">
              <span className="shrink-0">Xabar:</span>
              <select
                value={selectedEntry?.msg.id || ""}
                onChange={(e) => setSelectedId(e.target.value)}
                className="flex-1 min-w-0 px-2.5 py-1 rounded-lg bg-white dark:bg-[#111214] border border-[#E2E4E9] dark:border-[#272A30] text-[12px] text-[#18181B] dark:text-[#ECEEF0] focus:outline-none"
              >
                {traceableMessages.map(({ msg, idx }) => {
                  const prevUser = messages
                    .slice(0, idx)
                    .reverse()
                    .find((m) => m.role === "user");
                  const label = (prevUser?.content || msg.content || "Javob")
                    .replace(/\s+/g, " ")
                    .slice(0, 60);
                  return (
                    <option key={msg.id} value={msg.id}>
                      #{idx + 1} — {label}
                    </option>
                  );
                })}
              </select>
            </label>
            {trace?.totalDurationMs !== undefined && (
              <span className="text-[11.5px] font-mono text-[#6B7280] dark:text-[#9CA3AF] tabular-nums shrink-0">
                {trace.totalDurationMs} ms
              </span>
            )}
          </div>
        )}

        <div className="flex-1 overflow-y-auto p-4 space-y-3">
          {activeTab !== "rag" && traceableMessages.length === 0 ? (
            <div className="h-full flex flex-col items-center justify-center p-8 text-center text-[#6B7280] dark:text-[#9CA3AF] gap-2">
              <Bug className="w-7 h-7 opacity-50" />
              <p className="text-[13.5px] font-medium text-[#18181B] dark:text-[#ECEEF0]">
                Hozircha trace ma&apos;lumotlari yo&apos;q
              </p>
              <p className="text-[12px] max-w-sm">
                Savol yuboring — bu yerda modelga ketgan yakuniy ChatML prompt, xom model javobi,
                token hisoblari, chunk baholari va barcha xatolar ko&apos;rinadi.
              </p>
            </div>
          ) : null}

          {activeTab === "prompt" && traceableMessages.length > 0 && (
            <div className="space-y-2">
              <div className="flex items-center justify-between gap-2">
                <div className="text-[12px] text-[#6B7280] dark:text-[#9CA3AF] flex flex-wrap items-center gap-x-3 gap-y-1 font-mono">
                  <span>{finalPrompt.length} belgi</span>
                  {promptTok !== undefined && <span>Prompt: {promptTok} tok</span>}
                  {compTok !== undefined && <span>Output: {compTok} tok</span>}
                  {ctxSize !== undefined && <span>Ctx: {ctxSize}</span>}
                </div>
                <button
                  type="button"
                  disabled={!finalPrompt}
                  onClick={() => handleCopy(finalPrompt, "prompt")}
                  className="px-2.5 py-1 rounded-lg border border-[#E2E4E9] dark:border-[#272A30] bg-white dark:bg-[#16181C] text-[11.5px] flex items-center gap-1 hover:bg-[#ECEEF1] dark:hover:bg-[#1F2228] disabled:opacity-40 cursor-pointer"
                >
                  {copiedTab === "prompt" ? (
                    <>
                      <Check className="w-3 h-3 text-emerald-600" />
                      <span>Nusxalandi</span>
                    </>
                  ) : (
                    <>
                      <Copy className="w-3 h-3" />
                      <span>Nusxalash</span>
                    </>
                  )}
                </button>
              </div>
              {finalPrompt ? (
                <pre className="p-3 rounded-xl bg-white dark:bg-[#0D0E10] border border-[#E2E4E9] dark:border-[#272A30] text-[11.5px] leading-relaxed font-mono whitespace-pre-wrap break-words overflow-x-auto">
                  {finalPrompt}
                </pre>
              ) : (
                <div className="p-4 rounded-xl bg-white dark:bg-[#16181C] border border-[#E2E4E9] dark:border-[#272A30] text-[12px] text-[#6B7280] dark:text-[#9CA3AF]">
                  Bu javob uchun yakuniy prompt saqlanmagan (eski xabar yoki stream yakunlanmagan).
                </div>
              )}
            </div>
          )}

          {activeTab === "raw" && traceableMessages.length > 0 && (
            <div className="space-y-2">
              <div className="flex items-center justify-between gap-2">
                <span className="text-[12px] text-[#6B7280] dark:text-[#9CA3AF] font-mono">
                  {rawOutput.length} belgi
                </span>
                <button
                  type="button"
                  disabled={!rawOutput}
                  onClick={() => handleCopy(rawOutput, "raw")}
                  className="px-2.5 py-1 rounded-lg border border-[#E2E4E9] dark:border-[#272A30] bg-white dark:bg-[#16181C] text-[11.5px] flex items-center gap-1 hover:bg-[#ECEEF1] dark:hover:bg-[#1F2228] disabled:opacity-40 cursor-pointer"
                >
                  {copiedTab === "raw" ? (
                    <>
                      <Check className="w-3 h-3 text-emerald-600" />
                      <span>Nusxalandi</span>
                    </>
                  ) : (
                    <>
                      <Copy className="w-3 h-3" />
                      <span>Nusxalash</span>
                    </>
                  )}
                </button>
              </div>
              {rawOutput ? (
                <pre className="p-3 rounded-xl bg-white dark:bg-[#0D0E10] border border-[#E2E4E9] dark:border-[#272A30] text-[11.5px] leading-relaxed font-mono whitespace-pre-wrap break-words overflow-x-auto">
                  {rawOutput}
                </pre>
              ) : (
                <div className="p-4 rounded-xl bg-white dark:bg-[#16181C] border border-[#E2E4E9] dark:border-[#272A30] text-[12px] text-[#6B7280] dark:text-[#9CA3AF]">
                  Xom model chiqishi hali kelmagan.
                </div>
              )}
            </div>
          )}

          {activeTab === "params" && traceableMessages.length > 0 && (
            <div className="space-y-3">
              <div className="grid grid-cols-2 sm:grid-cols-3 gap-2">
                {[
                  ["Model", trace?.llm?.model || "Qwen/Qwen3.5-2B"],
                  ["Rejim", sampling?.mode || trace?.llm?.mode || "-"],
                  ["Route", trace?.routeMode || "-"],
                  ["Manzil", trace?.destination || "chat"],
                  ["Finish", trace?.finishReason || trace?.llm?.finishReason || "-"],
                  ["Think", sampling?.thinking_enabled ?? trace?.llm?.thinkingEnabled ? "Yoqiq" : "O'chiq"],
                  ["Prompt tok", promptTok !== undefined ? String(promptTok) : "-"],
                  ["Output tok", compTok !== undefined ? String(compTok) : "-"],
                  ["Max new tok", maxNewTok !== undefined ? String(maxNewTok) : (sampling?.max_tokens !== undefined ? String(sampling.max_tokens) : "-")],
                  ["Context size", ctxSize !== undefined ? String(ctxSize) : "4096"],
                  ["TTFT", trace?.llm?.ttftMs !== undefined ? `${trace.llm.ttftMs} ms` : "-"],
                  ["Jami vaqt", trace?.totalDurationMs !== undefined ? `${trace.totalDurationMs} ms` : "-"],
                  ["Temperature", sampling?.temperature !== undefined ? String(sampling.temperature) : "-"],
                  ["Top-P / Min-P", sampling ? `${sampling.top_p ?? "-"} / ${sampling.min_p ?? "-"}` : "-"],
                  ["Repeat penalty", sampling?.repeat_penalty !== undefined ? String(sampling.repeat_penalty) : "-"],
                ].map(([k, v]) => (
                  <div
                    key={k}
                    className="p-2.5 rounded-xl bg-white dark:bg-[#16181C] border border-[#E2E4E9] dark:border-[#272A30]"
                  >
                    <div className="text-[10.5px] text-[#6B7280] dark:text-[#9CA3AF]">{k}</div>
                    <div className="text-[12px] font-mono font-medium mt-0.5 break-all">{v}</div>
                  </div>
                ))}
              </div>
              {sampling?.stop && sampling.stop.length > 0 && (
                <div className="p-3 rounded-xl bg-white dark:bg-[#16181C] border border-[#E2E4E9] dark:border-[#272A30]">
                  <div className="text-[11px] text-[#6B7280] dark:text-[#9CA3AF] mb-1">
                    Stop tokenlar
                  </div>
                  <div className="font-mono text-[11.5px] break-all">
                    {JSON.stringify(sampling.stop)}
                  </div>
                </div>
              )}
              {trace?.llm?.droppedSections && trace.llm.droppedSections.length > 0 && (
                <div className="p-3 rounded-xl bg-amber-50 dark:bg-amber-950/30 border border-amber-200 dark:border-amber-900/50 text-[12px] text-amber-800 dark:text-amber-300">
                  Kontekst sig&apos;imi tufayli qisqartirilgan bo&apos;limlar:{" "}
                  <span className="font-mono">{trace.llm.droppedSections.join(", ")}</span>
                </div>
              )}
            </div>
          )}

          {activeTab === "trace" && traceableMessages.length > 0 && (
            <div className="space-y-3">
              {trace?.errors && trace.errors.length > 0 && (
                <div className="p-3 rounded-xl bg-rose-50 dark:bg-rose-950/30 border border-rose-200 dark:border-rose-900/50 space-y-1.5">
                  <div className="text-[12px] font-semibold text-rose-700 dark:text-rose-300 flex items-center gap-1.5">
                    <AlertTriangle className="w-3.5 h-3.5" />
                    <span>Xatolar ({trace.errors.length})</span>
                  </div>
                  {trace.errors.map((err, i) => (
                    <div key={i} className="text-[11.5px] font-mono text-rose-700 dark:text-rose-300">
                      {err.stage ? `[${err.stage}] ` : ""}
                      {err.errorMessage}
                    </div>
                  ))}
                </div>
              )}

              {trace?.chunks && trace.chunks.length > 0 && (
                <div className="p-3 rounded-xl bg-white dark:bg-[#16181C] border border-[#E2E4E9] dark:border-[#272A30] space-y-2">
                  <div className="text-[12px] font-semibold">
                    Olingan bo&apos;laklar va baholar ({trace.chunks.length})
                  </div>
                  {trace.chunks.map((ch, i) => (
                    <div
                      key={i}
                      className="text-[11.5px] font-mono border-t first:border-t-0 border-[#E2E4E9] dark:border-[#272A30] pt-2 first:pt-0 space-y-0.5"
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="font-medium truncate">
                          {ch.title || ch.path || "Manba"}
                        </span>
                        {ch.score !== null && ch.score !== undefined && (
                          <span className="text-emerald-700 dark:text-emerald-300 shrink-0">
                            {ch.score}
                          </span>
                        )}
                      </div>
                      <div className="text-[#6B7280] dark:text-[#9CA3AF] truncate">
                        {ch.source || ""} {ch.symbol ? `· ${ch.symbol}` : ""}
                      </div>
                    </div>
                  ))}
                </div>
              )}

              {trace?.retrievals && trace.retrievals.length > 0 && (
                <div className="p-3 rounded-xl bg-white dark:bg-[#16181C] border border-[#E2E4E9] dark:border-[#272A30] space-y-1.5">
                  <div className="text-[12px] font-semibold">Qidiruv / RAG / Xotira</div>
                  {trace.retrievals.map((ret, i) => (
                    <div
                      key={i}
                      className="text-[11.5px] font-mono flex flex-wrap items-center gap-x-2 gap-y-0.5 text-[#52525B] dark:text-[#A1A7B3]"
                    >
                      <span className="text-[#18181B] dark:text-[#ECEEF0] font-medium">
                        {ret.source}
                      </span>
                      <span>
                        {ret.skipped
                          ? `skip (${ret.skipReason || "-"})`
                          : `${ret.hitsCount ?? 0} natija`}
                      </span>
                      {ret.durationMs !== undefined && <span>{ret.durationMs} ms</span>}
                    </div>
                  ))}
                </div>
              )}

              {trace?.toolCalls && trace.toolCalls.length > 0 && (
                <div className="p-3 rounded-xl bg-white dark:bg-[#16181C] border border-[#E2E4E9] dark:border-[#272A30] space-y-2">
                  <div className="text-[12px] font-semibold">Vosita chaqiruvlari</div>
                  {trace.toolCalls.map((tc, i) => (
                    <div
                      key={tc.callId || i}
                      className="text-[11.5px] font-mono border-t first:border-t-0 border-[#E2E4E9] dark:border-[#272A30] pt-2 first:pt-0 space-y-0.5"
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="font-medium text-[#18181B] dark:text-[#ECEEF0]">
                          {tc.tool}
                        </span>
                        <span className={tc.ok === false ? "text-rose-600" : "text-emerald-600"}>
                          {tc.status}
                        </span>
                      </div>
                      {tc.argsPreview && (
                        <div className="text-[#6B7280] dark:text-[#9CA3AF] truncate">
                          {tc.argsPreview}
                        </div>
                      )}
                      {tc.outputPreview && (
                        <div className="text-[#52525B] dark:text-[#A1A7B3] break-words">
                          {tc.outputPreview}
                        </div>
                      )}
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}

          {activeTab === "rag" && (
            <div className="space-y-4">
              <div className="p-3.5 rounded-xl bg-white dark:bg-[#16181C] border border-[#E2E4E9] dark:border-[#272A30] space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <div className="text-[13px] font-semibold">Diskdagi Local RAG (SQLite FTS5)</div>
                    <div className="text-[11.5px] text-[#6B7280] dark:text-[#9CA3AF]">
                      Kod (funksiya/klass bo&apos;yicha) va hujjat (kod blokini buzmasdan) inkremental indeksatsiyasi.
                    </div>
                  </div>
                  <label className="px-3 py-1.5 rounded-lg bg-[#18181B] dark:bg-[#ECEEF0] text-white dark:text-[#111214] text-[12px] font-medium inline-flex items-center gap-1.5 cursor-pointer hover:opacity-90">
                    <Upload className="w-3.5 h-3.5" />
                    <span>Fayl import</span>
                    <input
                      type="file"
                      multiple
                      accept=".py,.js,.mjs,.ts,.tsx,.jsx,.md,.txt,.html,.css,.sql,.json,.sh,.go,.rs"
                      onChange={handleImportFiles}
                      disabled={ragBusy}
                      className="hidden"
                    />
                  </label>
                </div>

                {ragStats && (
                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-[11.5px] font-mono">
                    <div className="p-2 rounded-lg bg-[#F4F5F7] dark:bg-[#111214]">
                      <div className="text-[#6B7280] dark:text-[#9CA3AF]">Fayllar</div>
                      <div className="font-semibold">{ragStats.files_count}</div>
                    </div>
                    <div className="p-2 rounded-lg bg-[#F4F5F7] dark:bg-[#111214]">
                      <div className="text-[#6B7280] dark:text-[#9CA3AF]">Kesimlar</div>
                      <div className="font-semibold">{ragStats.chunks_count}</div>
                    </div>
                    <div className="p-2 rounded-lg bg-[#F4F5F7] dark:bg-[#111214]">
                      <div className="text-[#6B7280] dark:text-[#9CA3AF]">Tokenlar</div>
                      <div className="font-semibold">{ragStats.total_tokens}</div>
                    </div>
                    <div className="p-2 rounded-lg bg-[#F4F5F7] dark:bg-[#111214]">
                      <div className="text-[#6B7280] dark:text-[#9CA3AF]">DB hajmi</div>
                      <div className="font-semibold">{formatBytes(ragStats.db_size_bytes)}</div>
                    </div>
                  </div>
                )}

                {ragStatus && (
                  <div className="text-[11.5px] text-emerald-700 dark:text-emerald-300 font-mono">
                    {ragStatus}
                  </div>
                )}
                {ragError && (
                  <div className="text-[11.5px] text-rose-600 dark:text-rose-400 font-mono">
                    {ragError}
                  </div>
                )}

                {ragStats && ragStats.files.length > 0 && (
                  <div className="max-h-40 overflow-y-auto divide-y divide-[#E2E4E9] dark:divide-[#272A30] border-t border-[#E2E4E9] dark:border-[#272A30] pt-1">
                    {ragStats.files.map((f) => (
                      <div
                        key={f.path}
                        className="py-1.5 flex items-center justify-between gap-2 text-[11.5px] font-mono"
                      >
                        <div className="min-w-0">
                          <div className="truncate font-medium">{f.path}</div>
                          <div className="text-[#6B7280] dark:text-[#9CA3AF]">
                            {f.language} · {f.chunk_count} kesim · {formatBytes(f.size_bytes)} · #{f.content_hash}
                          </div>
                        </div>
                        <button
                          type="button"
                          onClick={() => handleDeleteFile(f.path)}
                          disabled={ragBusy}
                          title="Indeksdan o'chirish"
                          className="p-1.5 rounded hover:bg-rose-50 dark:hover:bg-rose-950/40 text-[#6B7280] hover:text-rose-600 cursor-pointer shrink-0"
                        >
                          <Trash2 className="w-3.5 h-3.5" />
                        </button>
                      </div>
                    ))}
                  </div>
                )}
              </div>

              <div className="p-3.5 rounded-xl bg-white dark:bg-[#16181C] border border-[#E2E4E9] dark:border-[#272A30] space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <div className="text-[13px] font-semibold">Baholash (15 Qidiruv + 10 Kod Sandbox)</div>
                    <div className="text-[11.5px] text-[#6B7280] dark:text-[#9CA3AF]">
                      O&apos;zbekcha to&apos;g&apos;ridan-to&apos;g&apos;ri, inglizchaga kengaytirilgan va inglizcha top-3 natijalarni haqiqatda tekshiradi.
                    </div>
                  </div>
                  <button
                    type="button"
                    onClick={handleRunEval}
                    disabled={evalBusy}
                    className="px-3 py-1.5 rounded-lg bg-[#18181B] dark:bg-[#ECEEF0] text-white dark:text-[#111214] text-[12px] font-medium inline-flex items-center gap-1.5 cursor-pointer hover:opacity-90 disabled:opacity-50"
                  >
                    <FlaskConical className="w-3.5 h-3.5" />
                    <span>{evalBusy ? "Tekshirilmoqda..." : "Testlarni qayta ishlatish"}</span>
                  </button>
                </div>

                {evalResult && (
                  <div className="space-y-3">
                    <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-[11.5px] font-mono">
                      <div className="p-2 rounded-lg bg-[#F4F5F7] dark:bg-[#111214]">
                        <div className="text-[#6B7280]">UZ direct</div>
                        <div className="font-semibold">
                          {evalResult.retrieval.uz_direct_top3_hits}/{evalResult.retrieval.total_questions}
                        </div>
                      </div>
                      <div className="p-2 rounded-lg bg-[#F4F5F7] dark:bg-[#111214]">
                        <div className="text-[#6B7280]">UZ → EN</div>
                        <div className="font-semibold">
                          {evalResult.retrieval.uz_expanded_top3_hits}/{evalResult.retrieval.total_questions}
                        </div>
                      </div>
                      <div className="p-2 rounded-lg bg-[#F4F5F7] dark:bg-[#111214]">
                        <div className="text-[#6B7280]">EN direct</div>
                        <div className="font-semibold">
                          {evalResult.retrieval.en_direct_top3_hits}/{evalResult.retrieval.total_questions}
                        </div>
                      </div>
                      <div className="p-2 rounded-lg bg-[#F4F5F7] dark:bg-[#111214]">
                        <div className="text-[#6B7280]">JS Sandbox</div>
                        <div className="font-semibold">
                          {evalResult.coding_sandbox.passed_tasks}/{evalResult.coding_sandbox.total_tasks}
                        </div>
                      </div>
                    </div>

                    <div className="max-h-44 overflow-y-auto border-t border-[#E2E4E9] dark:border-[#272A30] pt-2 space-y-1 text-[11px] font-mono">
                      {evalResult.retrieval.results.map((r) => (
                        <div key={r.id} className="flex items-center justify-between gap-2">
                          <span className="truncate">
                            #{r.id} {r.expected}
                          </span>
                          <span className="shrink-0 flex items-center gap-1.5">
                            <span className={r.uz_direct_hit ? "text-emerald-600" : "text-rose-500"}>
                              UZ:{r.uz_direct_hit ? "OK" : "X"}
                            </span>
                            <span className={r.uz_expanded_hit ? "text-emerald-600" : "text-rose-500"}>
                              EX:{r.uz_expanded_hit ? "OK" : "X"}
                            </span>
                            <span className={r.en_direct_hit ? "text-emerald-600" : "text-rose-500"}>
                              EN:{r.en_direct_hit ? "OK" : "X"}
                            </span>
                          </span>
                        </div>
                      ))}
                    </div>

                    <div className="text-[11px] text-[#6B7280] dark:text-[#9CA3AF]">
                      Kod sandbox rejimi: <span className="font-mono">{evalResult.coding_sandbox.mode}</span> ·
                      Qidiruv: {evalResult.retrieval.duration_ms} ms · Sandbox: {evalResult.coding_sandbox.duration_ms} ms
                    </div>
                  </div>
                )}
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
