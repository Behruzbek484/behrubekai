import React, { useState, useRef, useEffect } from "react";
import {
  Terminal,
  X,
  Maximize2,
  Minimize2,
  Play,
  ShieldCheck,
  Package,
  Trash2,
  AlertCircle,
  AlertTriangle,
  Wrench,
  Loader2,
} from "lucide-react";
import type { DiagnosticItem, TerminalEntry } from "../types/studio";
import { useAnimatedPresence } from "../utils/useUiLayerHooks";

interface UnifiedTerminalProps {
  entries: TerminalEntry[];
  diagnostics: DiagnosticItem[];
  isOpen: boolean;
  onToggleOpen: (open: boolean) => void;
  isBusy: boolean;
  isGenerating: boolean;
  activeRunnableFile: string | null;
  onRunCommand: (command: string) => void;
  onClear: () => void;
  onJumpToFileLine: (file: string, line: number) => void;
  onFixWithAI: (issueText: string, file?: string, line?: number) => void;
}

export function UnifiedTerminal({
  entries,
  diagnostics,
  isOpen,
  onToggleOpen,
  isBusy,
  isGenerating,
  activeRunnableFile,
  onRunCommand,
  onClear,
  onJumpToFileLine,
  onFixWithAI,
}: UnifiedTerminalProps) {
  const [cmdInput, setCmdInput] = useState("");
  const [isTall, setIsTall] = useState(false);
  const [cmdHistory, setCmdHistory] = useState<string[]>([]);
  const [historyIdx, setHistoryIdx] = useState(-1);
  const outputEndRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLInputElement>(null);
  const { shouldRender, phase } = useAnimatedPresence(isOpen, 170);

  useEffect(() => {
    if (isOpen && outputEndRef.current) {
      outputEndRef.current.scrollIntoView({ behavior: "auto" });
    }
  }, [entries, isOpen]);

  if (!shouldRender) return null;

  const diagErrors = diagnostics.filter((d) => d.severity === "error").length;
  const diagWarnings = diagnostics.filter((d) => d.severity === "warning").length;
  const runtimeErrors = entries.filter((e) => e.kind === "error").length;
  const previewRuntimeErrors = entries.filter(
    (e) => e.kind === "error" && (e.source || "").toLowerCase().includes("preview"),
  ).length;
  const totalErrors = diagErrors + runtimeErrors;

  const firstErrorTarget = (() => {
    const firstDiag = diagnostics.find((d) => d.severity === "error");
    if (firstDiag) {
      return {
        text: `[${firstDiag.source}] ${firstDiag.message}`,
        file: firstDiag.file,
        line: firstDiag.line,
      };
    }
    const firstRuntime = entries.find((e) => e.kind === "error");
    if (firstRuntime) {
      return {
        text: firstRuntime.text,
        file: firstRuntime.file,
        line: firstRuntime.line,
      };
    }
    return null;
  })();

  const handleFixAllErrors = () => {
    if (!firstErrorTarget || isGenerating) return;
    const summaryParts: string[] = [];
    for (const d of diagnostics.filter((item) => item.severity === "error").slice(0, 4)) {
      summaryParts.push(`[${d.source}] ${d.file}:${d.line} — ${d.message}`);
    }
    for (const e of entries.filter((item) => item.kind === "error").slice(-3)) {
      const loc = e.file ? `${e.file}${e.line ? `:${e.line}` : ""} — ` : e.line ? `qator ${e.line} — ` : "";
      summaryParts.push(`[${e.source || "Terminal"}] ${loc}${e.text.slice(0, 200)}`);
    }
    const combinedText = summaryParts.join("\n") || firstErrorTarget.text;
    onFixWithAI(combinedText, firstErrorTarget.file, firstErrorTarget.line);
  };

  const submitCommand = (raw: string) => {
    const trimmed = raw.trim();
    if (!trimmed || isBusy) return;
    setCmdHistory((prev) => [trimmed, ...prev.filter((c) => c !== trimmed)].slice(0, 30));
    setHistoryIdx(-1);
    setCmdInput("");
    onRunCommand(trimmed);
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLInputElement>) => {
    if (e.key === "Enter") {
      e.preventDefault();
      submitCommand(cmdInput);
    } else if (e.key === "ArrowUp") {
      if (cmdHistory.length === 0) return;
      e.preventDefault();
      const nextIdx = Math.min(historyIdx + 1, cmdHistory.length - 1);
      setHistoryIdx(nextIdx);
      setCmdInput(cmdHistory[nextIdx]);
    } else if (e.key === "ArrowDown") {
      if (historyIdx <= 0) {
        setHistoryIdx(-1);
        setCmdInput("");
        return;
      }
      e.preventDefault();
      const nextIdx = historyIdx - 1;
      setHistoryIdx(nextIdx);
      setCmdInput(cmdHistory[nextIdx]);
    }
  };

  return (
    <div
      data-phase={phase}
      className={`studio-collapse-grid shrink-0 ${
        phase === "exiting" ? "pointer-events-none" : ""
      }`}
    >
      <div className="studio-collapse-grid-inner">
        <div
          id="unified-terminal"
          className="border-t border-[#E2E4E9] dark:border-[#272A30] bg-[#F1F3F5] dark:bg-[#16181C] text-[#18181B] dark:text-[#ECEEF0] flex flex-col"
        >
      {/* TERMINAL SARLAVHASI */}
      <div className="h-10 px-3 flex items-center justify-between gap-2 text-xs select-none">
        <div className="flex items-center gap-2 text-[#18181B] dark:text-[#ECEEF0] min-w-0">
          <Terminal className="w-3.5 h-3.5 text-[#6B7280] dark:text-[#9CA3AF] shrink-0" />
          <span className="text-[12px] font-semibold tracking-tight whitespace-nowrap">
            Terminal
          </span>
          {isBusy && (
            <Loader2 className="w-3.5 h-3.5 animate-spin text-[#6B7280] dark:text-[#9CA3AF] shrink-0" />
          )}
          {totalErrors > 0 && (
            <span
              id="terminal-error-badge"
              className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded-md bg-rose-500/10 border border-rose-500/25 text-[10.5px] font-mono text-rose-700 dark:text-rose-300 font-semibold tabular-nums"
            >
              <AlertCircle className="w-3 h-3" />
              <span>{totalErrors}</span>
            </span>
          )}
          {previewRuntimeErrors > 0 && (
            <span
              id="terminal-preview-error-badge"
              className="hidden sm:inline-flex px-1.5 py-0.5 rounded-md bg-rose-50 dark:bg-rose-950/40 border border-rose-200 dark:border-rose-900/50 text-[10.5px] font-medium text-rose-700 dark:text-rose-300 whitespace-nowrap tabular-nums"
            >
              Preview: {previewRuntimeErrors}
            </span>
          )}
          {diagWarnings > 0 && (
            <span className="inline-flex items-center gap-1 text-[10.5px] font-mono text-amber-600 dark:text-amber-400 tabular-nums">
              <AlertTriangle className="w-3 h-3" />
              <span>{diagWarnings}</span>
            </span>
          )}
        </div>

        <div className="flex items-center gap-1.5 shrink-0">
          {totalErrors > 0 && !isGenerating && firstErrorTarget && (
            <button
              id="terminal-fix-all-btn"
              type="button"
              onClick={handleFixAllErrors}
              title="Topilgan xatolarni model yordamida tuzatish"
              className="h-7 inline-flex items-center gap-1 px-2.5 rounded-lg bg-[#18181B] dark:bg-[#ECEEF0] hover:bg-[#343330] dark:hover:bg-[#D5D9E0] text-[#FFFFFF] dark:text-[#111214] text-[11px] font-medium focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#18181B]/25 transition-colors cursor-pointer whitespace-nowrap"
            >
              <Wrench className="w-3 h-3" />
              <span>Tuzatish</span>
            </button>
          )}

          {activeRunnableFile && (
            <button
              id="terminal-quick-run-btn"
              type="button"
              disabled={isBusy}
              onClick={() => onRunCommand(`run ${activeRunnableFile}`)}
              title={`${activeRunnableFile} faylini ishga tushirish (Ctrl+Enter)`}
              className="h-7 inline-flex items-center gap-1 px-2 rounded-lg bg-white dark:bg-[#111214] hover:bg-[#ECEEF1] dark:hover:bg-[#1F2228] border border-[#E2E4E9] dark:border-[#272A30] text-[11px] font-medium text-[#18181B] dark:text-[#ECEEF0] disabled:opacity-40 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#D4CFC7] dark:focus-visible:ring-[#45433E] transition-colors cursor-pointer whitespace-nowrap"
            >
              <Play className="w-3 h-3" />
              <span className="hidden sm:inline">Ishga tushirish</span>
            </button>
          )}

          <button
            id="terminal-quick-check-btn"
            type="button"
            disabled={isBusy}
            onClick={() => onRunCommand("check")}
            title="Xatolar va sintaksis tekshiruvi (check)"
            className="h-7 inline-flex items-center gap-1 px-2 rounded-lg bg-white dark:bg-[#111214] hover:bg-[#ECEEF1] dark:hover:bg-[#1F2228] border border-[#E2E4E9] dark:border-[#272A30] text-[11px] font-medium text-emerald-700 dark:text-emerald-400 disabled:opacity-40 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#D4CFC7] dark:focus-visible:ring-[#45433E] transition-colors cursor-pointer whitespace-nowrap"
          >
            <ShieldCheck className="w-3 h-3" />
            <span className="hidden sm:inline">Tekshirish</span>
          </button>

          <button
            id="terminal-quick-deps-btn"
            type="button"
            disabled={isBusy}
            onClick={() => onRunCommand("deps")}
            title="O'rnatilgan va yetishmayotgan paketlar (deps)"
            className="h-7 inline-flex items-center gap-1 px-2 rounded-lg border border-transparent hover:border-[#E2E4E9] dark:hover:border-[#272A30] hover:bg-[#ECEEF1] dark:hover:bg-[#1F2228] text-[11px] text-[#6B7280] dark:text-[#9CA3AF] hover:text-[#18181B] dark:hover:text-[#ECEEF0] disabled:opacity-40 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#D4CFC7] dark:focus-visible:ring-[#45433E] transition-colors cursor-pointer whitespace-nowrap"
          >
            <Package className="w-3 h-3" />
            <span className="hidden xl:inline">Paketlar</span>
          </button>

          {entries.length > 0 && (
            <button
              type="button"
              onClick={onClear}
              title="Terminalni tozalash"
              aria-label="Terminalni tozalash"
              className="h-7 w-7 inline-flex items-center justify-center rounded-lg hover:bg-[#ECEEF1] dark:hover:bg-[#1F2228] text-[#6B7280] dark:text-[#9CA3AF] hover:text-[#18181B] dark:hover:text-[#ECEEF0] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#D4CFC7] dark:focus-visible:ring-[#45433E] transition-colors cursor-pointer"
            >
              <Trash2 className="w-3.5 h-3.5" />
            </button>
          )}

          <button
            type="button"
            onClick={() => setIsTall((prev) => !prev)}
            title={isTall ? "Standart balandlik" : "Terminalni kengaytirish"}
            aria-label="Terminal balandligini o'zgartirish"
            className="h-7 w-7 inline-flex items-center justify-center rounded-lg hover:bg-[#ECEEF1] dark:hover:bg-[#1F2228] text-[#6B7280] dark:text-[#9CA3AF] hover:text-[#18181B] dark:hover:text-[#ECEEF0] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#D4CFC7] dark:focus-visible:ring-[#45433E] transition-colors cursor-pointer"
          >
            {isTall ? (
              <Minimize2 className="w-3.5 h-3.5" />
            ) : (
              <Maximize2 className="w-3.5 h-3.5" />
            )}
          </button>

          <button
            id="toggle-terminal-btn"
            type="button"
            onClick={() => onToggleOpen(false)}
            title="Terminalni yopish"
            aria-label="Terminalni yopish"
            className="h-7 w-7 inline-flex items-center justify-center rounded-lg hover:bg-[#ECEEF1] dark:hover:bg-[#1F2228] text-[#6B7280] dark:text-[#9CA3AF] hover:text-[#18181B] dark:hover:text-[#ECEEF0] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#D4CFC7] dark:focus-visible:ring-[#45433E] transition-colors cursor-pointer"
          >
            <X className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>

      {/* TERMINAL TANA VA BUYRUQ SATRI */}
      <div
        className={`border-t border-[#E2E4E9] dark:border-[#272A30] bg-[#FFFFFF] dark:bg-[#111214] flex flex-col transition-[height] duration-150 ${
          isTall
            ? "h-[clamp(200px,40dvh,320px)]"
            : "h-[clamp(140px,24dvh,200px)]"
        }`}
        onClick={(e) => {
          const target = e.target as HTMLElement | null;
          if (target?.closest("button, a, input, textarea")) return;
          const sel = window.getSelection()?.toString();
          if (sel && sel.length > 0) return;
          inputRef.current?.focus();
        }}
      >
        <div className="flex-1 overflow-y-auto px-3 py-2 font-mono text-[11.5px] leading-relaxed space-y-1.5">
          {entries.length === 0 ? (
            <div className="text-[#6B7280] dark:text-[#9CA3AF] py-1 space-y-1">
              <div>
                Tekshiruv natijalari va xatolar shu yerda ko'rinadi.
              </div>
              <div className="text-[#8A857C] dark:text-[#7E7A72]">
                Buyruqlar:{" "}
                <span className="text-[#18181B] dark:text-[#ECEEF0]">check</span>,{" "}
                <span className="text-[#18181B] dark:text-[#ECEEF0]">run app.js</span>,{" "}
                <span className="text-[#18181B] dark:text-[#ECEEF0]">deps</span>,{" "}
                <span className="text-[#18181B] dark:text-[#ECEEF0]">ls</span>,{" "}
                <span className="text-[#18181B] dark:text-[#ECEEF0]">help</span>
              </div>
            </div>
          ) : (
            entries.map((entry) => {
              if (entry.kind === "command") {
                return (
                  <div
                    key={entry.id}
                    className="flex items-center justify-between gap-2 pt-1 text-[#18181B] dark:text-[#ECEEF0]"
                  >
                    <div className="flex items-center gap-1.5 min-w-0">
                      <span className="text-emerald-600 dark:text-emerald-400 select-none font-semibold">$</span>
                      <span className="font-medium break-all">{entry.text}</span>
                    </div>
                    <span className="text-[10px] text-[#8A857C] dark:text-[#7E7A72] shrink-0 tabular-nums">
                      {entry.timestamp}
                    </span>
                  </div>
                );
              }

              if (
                entry.kind === "diagnostic" &&
                entry.diagnostics &&
                entry.diagnostics.length > 0
              ) {
                return (
                  <div
                    key={entry.id}
                    className="rounded-xl border border-[#E2E4E9] dark:border-[#272A30] bg-[#F1F3F5] dark:bg-[#16181C] divide-y divide-[#E2E4E9] dark:divide-[#272A30] my-1 overflow-hidden"
                  >
                    {entry.diagnostics.map((d, idx) => (
                      <div
                        key={`${entry.id}-d-${idx}`}
                        className="px-2.5 py-1.5 hover:bg-[#ECEEF1]/60 dark:hover:bg-[#1F2228]/70 flex items-start justify-between gap-2"
                      >
                        <button
                          type="button"
                          onClick={() => onJumpToFileLine(d.file, d.line || 1)}
                          className="flex-1 min-w-0 flex items-start gap-2 text-left cursor-pointer"
                        >
                          {d.severity === "error" ? (
                            <AlertCircle className="w-3.5 h-3.5 text-rose-600 dark:text-rose-400 shrink-0 mt-0.5" />
                          ) : (
                            <AlertTriangle className="w-3.5 h-3.5 text-amber-600 dark:text-amber-400 shrink-0 mt-0.5" />
                          )}
                          <div className="min-w-0">
                            <div className="text-[#18181B] dark:text-[#ECEEF0] break-words">
                              {d.message}
                            </div>
                            <div className="text-[10.5px] text-[#6B7280] dark:text-[#9CA3AF] tabular-nums">
                              {d.file}:{d.line}:{d.column} · {d.source}
                            </div>
                          </div>
                        </button>
                        {!isGenerating && (
                          <button
                            type="button"
                            onClick={() =>
                              onFixWithAI(
                                `[${d.source}] ${d.message}`,
                                d.file,
                                d.line,
                              )
                            }
                            className="h-7 inline-flex items-center gap-1 px-2.5 rounded-lg bg-white dark:bg-[#111214] hover:bg-[#ECEEF1] dark:hover:bg-[#1F2228] border border-[#E2E4E9] dark:border-[#272A30] text-[11px] font-sans font-medium text-[#18181B] dark:text-[#ECEEF0] shrink-0 cursor-pointer whitespace-nowrap"
                          >
                            <Wrench className="w-3 h-3" />
                            <span>Tuzatish</span>
                          </button>
                        )}
                      </div>
                    ))}
                  </div>
                );
              }

              if (entry.kind === "error") {
                return (
                  <div
                    key={entry.id}
                    className="flex items-start justify-between gap-2 text-rose-700 dark:text-rose-300 bg-rose-50 dark:bg-rose-950/30 border border-rose-200 dark:border-rose-900/50 rounded-xl px-2.5 py-1.5"
                  >
                    <div className="min-w-0 flex-1">
                      <div className="flex items-center gap-2 text-[10.5px] text-rose-600 dark:text-rose-400 mb-0.5 tabular-nums">
                        {entry.source && <span className="font-medium">[{entry.source}]</span>}
                        {entry.file ? (
                          <button
                            type="button"
                            onClick={() =>
                              onJumpToFileLine(entry.file!, entry.line || 1)
                            }
                            className="underline hover:text-rose-800 dark:hover:text-rose-200 cursor-pointer"
                          >
                            {entry.file}
                            {entry.line ? `:${entry.line}` : ""}
                          </button>
                        ) : entry.line ? (
                          <span className="font-mono text-rose-600 dark:text-rose-400">qator {entry.line}</span>
                        ) : null}
                        {entry.elapsed_ms !== undefined && (
                          <span className="text-[#6B7280] dark:text-[#9CA3AF]">{entry.elapsed_ms} ms</span>
                        )}
                        <span className="text-[#8A857C] dark:text-[#7E7A72]">{entry.timestamp}</span>
                      </div>
                      <pre className="whitespace-pre-wrap break-words font-mono text-[11.5px] text-rose-800 dark:text-rose-200">
                        {entry.text}
                      </pre>
                    </div>
                    {!isGenerating && (
                      <button
                        type="button"
                        onClick={() =>
                          onFixWithAI(entry.text, entry.file, entry.line)
                        }
                        className="h-7 inline-flex items-center gap-1 px-2.5 rounded-lg bg-white dark:bg-[#16181C] hover:bg-rose-100 dark:hover:bg-rose-900/40 border border-rose-200 dark:border-rose-900/50 text-[11px] font-sans font-medium text-rose-700 dark:text-rose-300 shrink-0 cursor-pointer whitespace-nowrap mt-0.5"
                      >
                        <Wrench className="w-3 h-3" />
                        <span>Tuzatish</span>
                      </button>
                    )}
                  </div>
                );
              }

              return (
                <div
                  key={entry.id}
                  className={`flex items-start justify-between gap-2 ${
                    entry.kind === "warn"
                      ? "text-amber-700 dark:text-amber-400"
                      : entry.kind === "info"
                        ? "text-emerald-700 dark:text-emerald-400"
                        : "text-[#3D3B37] dark:text-[#D5D1C8]"
                  }`}
                >
                  <pre className="whitespace-pre-wrap break-words font-mono text-[11.5px] flex-1 min-w-0">
                    {entry.source && (
                      <span className="text-[#8A857C] dark:text-[#7E7A72] mr-1.5">[{entry.source}]</span>
                    )}
                    {entry.text}
                  </pre>
                  {(entry.elapsed_ms !== undefined || entry.source === "Preview") && (
                    <span className="text-[10px] text-[#8A857C] dark:text-[#7E7A72] shrink-0 tabular-nums pt-0.5">
                      {entry.elapsed_ms !== undefined
                        ? `${entry.elapsed_ms} ms`
                        : entry.timestamp}
                    </span>
                  )}
                </div>
              );
            })
          )}
          <div ref={outputEndRef} />
        </div>

        {/* BUYRUQ KIRITISH SATRI */}
        <div className="h-9 px-3 border-t border-[#E2E4E9] dark:border-[#272A30] bg-[#F1F3F5] dark:bg-[#16181C] flex items-center gap-2 shrink-0">
          <span className="font-mono text-xs text-emerald-600 dark:text-emerald-400 font-semibold select-none">$</span>
          <input
            ref={inputRef}
            id="terminal-command-input"
            type="text"
            value={cmdInput}
            disabled={isBusy}
            onChange={(e) => setCmdInput(e.target.value)}
            onKeyDown={handleKeyDown}
            placeholder="check | run app.js | deps | ls | help"
            className="flex-1 bg-transparent font-mono text-[11.5px] text-[#18181B] dark:text-[#ECEEF0] placeholder:text-[#8A857C] dark:placeholder:text-[#7E7A72] focus:outline-none disabled:opacity-50"
            autoComplete="off"
            spellCheck={false}
          />
        </div>
      </div>
        </div>
      </div>
    </div>
  );
}
