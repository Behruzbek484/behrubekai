import React, { useEffect, useMemo, useRef, useState } from "react";
import type { DiagnosticItem } from "../types/studio";
import { TOKEN_CLASS_MAP, tokenizeCodeLine } from "../utils/syntaxHighlight";

interface CodeEditorProps {
  fileName: string;
  value: string;
  diagnostics: DiagnosticItem[];
  jumpToLine?: { line: number; seq: number } | null;
  isLiveStreaming?: boolean;
  textareaRef: React.RefObject<HTMLTextAreaElement | null>;
  onChange: (newValue: string) => void;
  onKeyDown: (e: React.KeyboardEvent<HTMLTextAreaElement>) => void;
  onExplicitSave?: () => void;
  onFormat?: () => void;
  onRunFile?: () => void;
}

const LINE_HEIGHT_PX = 21;

export function CodeEditor({
  fileName,
  value,
  diagnostics,
  jumpToLine,
  isLiveStreaming = false,
  textareaRef,
  onChange,
  onKeyDown,
  onExplicitSave,
  onFormat,
  onRunFile,
}: CodeEditorProps) {
  const preRef = useRef<HTMLDivElement>(null);
  const gutterRef = useRef<HTMLDivElement>(null);
  const [activeLine, setActiveLine] = useState<number>(1);
  const [cursorCol, setCursorCol] = useState<number>(1);

  const lines = useMemo(() => (value || "").split("\n"), [value]);

  const diagByLine = useMemo(() => {
    const map = new Map<number, DiagnosticItem[]>();
    for (const d of diagnostics) {
      if (d.file !== fileName) continue;
      const ln = Math.max(1, d.line || 1);
      const list = map.get(ln) || [];
      list.push(d);
      map.set(ln, list);
    }
    return map;
  }, [diagnostics, fileName]);

  const syncScroll = () => {
    const ta = textareaRef.current;
    if (!ta) return;
    if (preRef.current) {
      preRef.current.scrollTop = ta.scrollTop;
      preRef.current.scrollLeft = ta.scrollLeft;
    }
    if (gutterRef.current) {
      gutterRef.current.scrollTop = ta.scrollTop;
    }
  };

  const updateCursorMeta = () => {
    const ta = textareaRef.current;
    if (!ta) return;
    const pos = ta.selectionStart ?? 0;
    const before = ta.value.slice(0, pos);
    const split = before.split("\n");
    setActiveLine(split.length);
    setCursorCol((split[split.length - 1]?.length ?? 0) + 1);
  };

  useEffect(() => {
    if (!isLiveStreaming || !textareaRef.current) return;
    const ta = textareaRef.current;
    ta.scrollTop = ta.scrollHeight;
    syncScroll();
    const nextLine = Math.max(1, lines.length);
    setActiveLine((prev) => (prev === nextLine ? prev : nextLine));
  }, [isLiveStreaming, value, fileName, lines.length]);

  useEffect(() => {
    if (!jumpToLine || !textareaRef.current) return;
    const targetLine = Math.max(1, Math.min(jumpToLine.line, lines.length));
    let charOffset = 0;
    for (let i = 0; i < targetLine - 1; i++) {
      charOffset += lines[i].length + 1;
    }
    const ta = textareaRef.current;
    ta.focus();
    ta.selectionStart = charOffset;
    ta.selectionEnd = charOffset + (lines[targetLine - 1]?.length || 0);
    setActiveLine(targetLine);
    setCursorCol(1);
    const targetScrollTop = Math.max(0, (targetLine - 5) * LINE_HEIGHT_PX);
    ta.scrollTop = targetScrollTop;
    syncScroll();
  }, [jumpToLine, fileName]);

  const handleLocalKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    const isMod = e.ctrlKey || e.metaKey;
    if (isMod && e.key.toLowerCase() === "s") {
      e.preventDefault();
      onExplicitSave?.();
      return;
    }
    if (isMod && e.shiftKey && e.key.toLowerCase() === "f") {
      e.preventDefault();
      onFormat?.();
      return;
    }
    if (isMod && e.key === "Enter") {
      e.preventDefault();
      onRunFile?.();
      return;
    }
    if (e.key === "Tab" && e.shiftKey && !e.ctrlKey && !e.metaKey) {
      e.preventDefault();
      const ta = e.currentTarget;
      const start = ta.selectionStart ?? 0;
      const end = ta.selectionEnd ?? 0;
      const val = ta.value;
      const blockStart = val.lastIndexOf("\n", start - 1) + 1;
      const blockEndIdx = val.indexOf("\n", end);
      const blockEnd = blockEndIdx === -1 ? val.length : blockEndIdx;
      const selectedBlock = val.slice(blockStart, blockEnd);
      const blockLines = selectedBlock.split("\n");
      let firstLineRemoved = 0;
      let totalRemoved = 0;
      const unindented = blockLines.map((ln, idx) => {
        let removed = 0;
        if (ln.startsWith("  ")) removed = 2;
        else if (ln.startsWith("\t") || ln.startsWith(" ")) removed = 1;
        if (idx === 0) firstLineRemoved = removed;
        totalRemoved += removed;
        return ln.slice(removed);
      });
      if (totalRemoved > 0) {
        const nextVal =
          val.slice(0, blockStart) + unindented.join("\n") + val.slice(blockEnd);
        onChange(nextVal);
        window.requestAnimationFrame(() => {
          if (textareaRef.current) {
            const nextStart = Math.max(blockStart, start - firstLineRemoved);
            const nextEnd = Math.max(nextStart, end - totalRemoved);
            textareaRef.current.selectionStart = nextStart;
            textareaRef.current.selectionEnd = nextEnd;
          }
        });
      }
      return;
    }
    onKeyDown(e);
  };

  return (
    <div className="@container flex-1 flex flex-col min-h-0 min-w-0 bg-[#FFFFFF] dark:bg-[#111214] overflow-hidden">
      <div className="flex-1 flex min-h-0 overflow-hidden relative">
        {/* Qator raqamlari ustuni */}
        <div
          ref={gutterRef}
          aria-hidden="true"
          className="w-12 shrink-0 bg-[#F1F3F5] dark:bg-[#16181C] border-r border-[#E2E4E9] dark:border-[#272A30] py-3 select-none overflow-hidden text-right font-mono text-[11.5px] tabular-nums"
        >
          {lines.map((_, idx) => {
            const lineNum = idx + 1;
            const lineDiags = diagByLine.get(lineNum);
            const hasErr = lineDiags?.some((d) => d.severity === "error");
            const hasWarn = !hasErr && Boolean(lineDiags?.length);
            const isCurrent = lineNum === activeLine;
            return (
              <div
                key={lineNum}
                style={{ height: `${LINE_HEIGHT_PX}px`, lineHeight: `${LINE_HEIGHT_PX}px` }}
                title={lineDiags?.map((d) => `${d.source}: ${d.message}`).join("\n")}
                className={`px-2 flex items-center justify-end gap-1 ${
                  hasErr
                    ? "text-rose-600 dark:text-rose-400 bg-rose-500/10 font-semibold"
                    : hasWarn
                      ? "text-amber-600 dark:text-amber-400 bg-amber-500/10"
                      : isCurrent
                        ? "text-[#18181B] dark:text-[#ECEEF0] bg-[#EAE7DF] dark:bg-[#1F2228] font-medium"
                        : "text-[#8A857C] dark:text-[#737069]"
                }`}
              >
                {hasErr && <span className="w-1.5 h-1.5 rounded-full bg-rose-500 shrink-0" />}
                {hasWarn && <span className="w-1.5 h-1.5 rounded-full bg-amber-500 shrink-0" />}
                <span>{lineNum}</span>
              </div>
            );
          })}
        </div>

        {/* Sintaksisli overlay + shaffof kursorli textarea */}
        <div className="flex-1 relative min-w-0 overflow-hidden">
          <div
            ref={preRef}
            aria-hidden="true"
            style={{
              lineHeight: `${LINE_HEIGHT_PX}px`,
              tabSize: 2,
              fontVariantLigatures: "none",
              letterSpacing: "normal",
            }}
            className="absolute inset-0 py-3 px-3.5 overflow-hidden pointer-events-none font-mono text-[12.5px] whitespace-pre text-[#18181B] dark:text-[#ECEEF0]"
          >
            {lines.map((lineText, idx) => {
              const lineNum = idx + 1;
              const lineDiags = diagByLine.get(lineNum);
              const hasErr = lineDiags?.some((d) => d.severity === "error");
              const hasWarn = !hasErr && Boolean(lineDiags?.length);
              const isCurrent = lineNum === activeLine;
              const tokens = tokenizeCodeLine(lineText, fileName);
              return (
                <div
                  key={lineNum}
                  style={{ height: `${LINE_HEIGHT_PX}px`, lineHeight: `${LINE_HEIGHT_PX}px` }}
                  className={
                    hasErr
                      ? "bg-rose-500/10 -mx-3.5 px-3.5"
                      : hasWarn
                        ? "bg-amber-500/10 -mx-3.5 px-3.5"
                        : isCurrent
                          ? "bg-[#F1F3F5] dark:bg-[#16181C] -mx-3.5 px-3.5"
                          : ""
                  }
                >
                  {lineText.length === 0 ? (
                    "\u200B"
                  ) : (
                    tokens.map((tok, tIdx) => (
                      <span key={tIdx} className={TOKEN_CLASS_MAP[tok.type]}>
                        {tok.value}
                      </span>
                    ))
                  )}
                </div>
              );
            })}
          </div>

          <textarea
            ref={textareaRef}
            id="workspace-code-editor"
            value={value}
            onChange={(e) => {
              onChange(e.target.value);
              updateCursorMeta();
            }}
            onKeyDown={handleLocalKeyDown}
            onKeyUp={updateCursorMeta}
            onClick={updateCursorMeta}
            onScroll={syncScroll}
            spellCheck={false}
            autoCapitalize="off"
            autoComplete="off"
            autoCorrect="off"
            wrap="off"
            style={{
              lineHeight: `${LINE_HEIGHT_PX}px`,
              tabSize: 2,
              fontVariantLigatures: "none",
              letterSpacing: "normal",
            }}
            className="absolute inset-0 w-full h-full py-3 px-3.5 bg-transparent text-transparent caret-[#18181B] dark:caret-[#ECEEF0] selection:bg-[#18181B]/15 dark:selection:bg-[#ECEEF0]/20 font-mono text-[12.5px] focus:outline-none resize-none overflow-auto whitespace-pre"
          />
        </div>
      </div>

      {/* Minimal holat satri */}
      <div className="h-6 px-3 border-t border-[#E2E4E9] dark:border-[#272A30] bg-[#F1F3F5] dark:bg-[#16181C] flex items-center justify-between gap-3 text-[10.5px] font-mono text-[#6B7280] dark:text-[#9CA3AF] tabular-nums shrink-0 overflow-hidden">
        <div className="flex items-center gap-2 min-w-0 truncate whitespace-nowrap">
          <span>
            Qator {activeLine}, Ustun {cursorCol}
          </span>
          <span className="hidden @[240px]:inline text-[#C9C4BA] dark:text-[#3F3F46]">·</span>
          <span className="hidden @[240px]:inline">{lines.length} qator</span>
        </div>
        <div className="hidden @[440px]:flex items-center gap-3 text-[#8A857C] dark:text-[#7D7971] shrink-0 whitespace-nowrap">
          <span>Ctrl+S: Saqlash</span>
          <span className="hidden @[560px]:inline">Ctrl+Enter: Ishga tushirish</span>
        </div>
      </div>
    </div>
  );
}
