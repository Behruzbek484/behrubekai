export function formatCleanMath(raw: string): string {
  if (!raw) return raw;

  const convertExpr = (expr: string): string => {
    let s = expr.trim();
    const superMap: Record<string, string> = {
      "0": "⁰",
      "1": "¹",
      "2": "²",
      "3": "³",
      "4": "⁴",
      "5": "⁵",
      "6": "⁶",
      "7": "⁷",
      "8": "⁸",
      "9": "⁹",
      "-": "⁻",
      "+": "⁺",
      n: "ⁿ",
    };

    s = s
      .replace(/\\left\s*([(\[{|])/g, "$1")
      .replace(/\\right\s*([)\]}|])/g, "$1")
      .replace(/\\text\{([^}]*)\}/g, "$1")
      .replace(/\\mathrm\{([^}]*)\}/g, "$1")
      .replace(/\\mathbf\{([^}]*)\}/g, "$1");

    // Nested-safe simple fractions (up to 2 passes)
    for (let i = 0; i < 2; i++) {
      s = s.replace(
        /\\d?frac\{([^{}]+)\}\{([^{}]+)\}/g,
        (_, num: string, den: string) => {
          const n = num.trim();
          const d = den.trim();
          const nWrapped = /[+\-\s*/]/.test(n) ? `(${n})` : n;
          const dWrapped = /[+\-\s*/]/.test(d) ? `(${d})` : d;
          return `${nWrapped}/${dWrapped}`;
        },
      );
    }

    s = s
      .replace(/\\sqrt\{([^{}]+)\}/g, "√($1)")
      .replace(/\\times\b/g, "×")
      .replace(/\\div\b/g, "÷")
      .replace(/\\cdot\b/g, "·")
      .replace(/\\pm\b/g, "±")
      .replace(/\\approx\b/g, "≈")
      .replace(/\\neq\b/g, "≠")
      .replace(/\\leq?\b/g, "≤")
      .replace(/\\geq?\b/g, "≥")
      .replace(/\\infty\b/g, "∞")
      .replace(/\\pi\b/g, "π")
      .replace(/\\alpha\b/g, "α")
      .replace(/\\beta\b/g, "β")
      .replace(/\\theta\b/g, "θ")
      .replace(/\\lambda\b/g, "λ")
      .replace(/\\sigma\b/g, "σ")
      .replace(/\\Delta\b/g, "Δ")
      .replace(/\\sum\b/g, "∑")
      .replace(/\\prod\b/g, "∏")
      .replace(/\\rightarrow\b|\\to\b/g, "→")
      .replace(/\\leftarrow\b/g, "←")
      .replace(/\\Rightarrow\b/g, "⇒")
      .replace(/\\forall\b/g, "∀")
      .replace(/\\exists\b/g, "∃")
      .replace(/\\in\b/g, "∈")
      .replace(/\^\{([^{}]+)\}/g, (_, exp: string) => {
        if ([...exp].every((ch) => ch in superMap)) {
          return [...exp].map((ch) => superMap[ch]).join("");
        }
        return `^(${exp})`;
      })
      .replace(/\^([0-9n])/g, (_, ch: string) => superMap[ch] || `^${ch}`)
      .replace(/_\{([^{}]+)\}/g, "_$1")
      .replace(/\\[,;! ]/g, " ")
      .replace(/\s{2,}/g, " ");

    return s.trim();
  };

  // Protect inline backtick code spans (e.g. `$PATH` or `a + b`) from LaTeX rewriting
  const codeSpans: string[] = [];
  let out = raw.replace(/`[^`\n]+`/g, (match) => {
    const idx = codeSpans.push(match) - 1;
    return `\u0000CODE_SPAN_${idx}\u0000`;
  });

  // Display math: $$ ... $$ and \[ ... \]
  out = out.replace(/\$\$([\s\S]+?)\$\$/g, (_, inner) => convertExpr(inner));
  out = out.replace(/\\\[([\s\S]+?)\\\]/g, (_, inner) => convertExpr(inner));
  // Inline \( ... \)
  out = out.replace(/\\\(([\s\S]+?)\\\)/g, (_, inner) => convertExpr(inner));
  // Inline $...$ (avoid currency like $50 or $100 and multiline leaks)
  out = out.replace(
    /(?<!\\)\$([^\n$]{1,120}?)(?<!\\)\$/g,
    (full, inner: string) => {
      const trimmed = inner.trim();
      if (!trimmed) return full;
      // If it starts with a digit and contains no math operator/backslash/caret, likely currency range
      if (/^\d+(?:[.,]\d+)?(?:\s|$)/.test(trimmed) && !/[\\^=+\-*/<>×÷]/.test(trimmed)) {
        return full;
      }
      return convertExpr(trimmed);
    },
  );

  if (codeSpans.length > 0) {
    out = out.replace(/\u0000CODE_SPAN_(\d+)\u0000/g, (_, iStr: string) => codeSpans[Number(iStr)] ?? "");
  }

  return out;
}

export interface ParsedMarkdownTable {
  headers: string[];
  rows: string[][];
  nextIndex: number;
}

const isTableRowLine = (line: string): boolean => {
  const t = line.trim();
  return t.startsWith("|") && t.endsWith("|") && !t.endsWith("\\|") && t.length >= 3;
};

const splitTableCells = (line: string): string[] => {
  const inner = line.trim().replace(/^\|/, "").replace(/\|$/, "");
  const cells: string[] = [];
  let current = "";
  for (let i = 0; i < inner.length; i++) {
    if (inner[i] === "\\" && inner[i + 1] === "|") {
      current += "|";
      i++;
    } else if (inner[i] === "|") {
      cells.push(current.trim());
      current = "";
    } else {
      current += inner[i];
    }
  }
  cells.push(current.trim());
  return cells;
};

const isTableSeparatorLine = (line: string): boolean => {
  const t = line.trim();
  if (!t.includes("-")) return false;
  const cells = splitTableCells(t);
  return cells.length > 0 && cells.every((c) => /^:?-{2,}:?$/.test(c));
};

export function tryParseMarkdownTable(
  lines: string[],
  startIndex: number,
): ParsedMarkdownTable | null {
  if (startIndex + 1 >= lines.length) return null;
  const headerLine = lines[startIndex];
  const sepLine = lines[startIndex + 1];
  if (!isTableRowLine(headerLine) || !isTableSeparatorLine(sepLine)) {
    return null;
  }

  const headers = splitTableCells(headerLine);
  const rows: string[][] = [];
  let idx = startIndex + 2;
  while (idx < lines.length && isTableRowLine(lines[idx])) {
    const rowCells = splitTableCells(lines[idx]);
    while (rowCells.length < headers.length) rowCells.push("");
    rows.push(rowCells.slice(0, headers.length));
    idx += 1;
  }

  return { headers, rows, nextIndex: idx };
}
