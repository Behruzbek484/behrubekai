export type SyntaxTokenType =
  | "plain"
  | "keyword"
  | "string"
  | "number"
  | "comment"
  | "function"
  | "tag"
  | "attr"
  | "property"
  | "operator";

export interface SyntaxToken {
  type: SyntaxTokenType;
  value: string;
}

const JS_KEYWORDS = new Set([
  "const", "let", "var", "function", "return", "if", "else", "for", "while", "do",
  "switch", "case", "default", "break", "continue", "try", "catch", "finally",
  "throw", "new", "class", "extends", "super", "this", "import", "export", "from",
  "as", "async", "await", "yield", "typeof", "instanceof", "in", "of", "void",
  "delete", "true", "false", "null", "undefined", "NaN", "Infinity", "interface",
  "type", "enum", "implements", "private", "public", "protected", "readonly",
]);

const PY_KEYWORDS = new Set([
  "def", "class", "return", "if", "elif", "else", "for", "while", "break", "continue",
  "try", "except", "finally", "raise", "with", "as", "import", "from", "pass", "yield",
  "lambda", "and", "or", "not", "in", "is", "True", "False", "None", "async", "await",
  "global", "nonlocal", "assert", "del",
]);

const SQL_KEYWORDS = new Set([
  "SELECT", "FROM", "WHERE", "INSERT", "INTO", "VALUES", "UPDATE", "SET", "DELETE",
  "CREATE", "TABLE", "INDEX", "VIEW", "DROP", "ALTER", "ADD", "JOIN", "INNER",
  "LEFT", "RIGHT", "OUTER", "ON", "GROUP", "BY", "ORDER", "ASC", "DESC", "LIMIT",
  "OFFSET", "HAVING", "AS", "AND", "OR", "NOT", "NULL", "IS", "IN", "BETWEEN",
  "LIKE", "DISTINCT", "COUNT", "SUM", "AVG", "MIN", "MAX", "PRIMARY", "KEY",
  "FOREIGN", "REFERENCES", "INTEGER", "TEXT", "REAL", "NUMERIC", "BOOLEAN", "CASE",
  "WHEN", "THEN", "ELSE", "END", "UNION", "ALL", "EXISTS", "WITH",
]);

function detectLanguage(fileName: string): "js" | "py" | "html" | "css" | "json" | "sql" | "yaml" | "md" | "plain" {
  const low = (fileName || "").toLowerCase();
  if (
    low.endsWith(".js") ||
    low.endsWith(".mjs") ||
    low.endsWith(".cjs") ||
    low.endsWith(".ts") ||
    low.endsWith(".jsx") ||
    low.endsWith(".tsx")
  ) {
    return "js";
  }
  if (low.endsWith(".py") || low.endsWith(".sh")) return "py";
  if (low.endsWith(".html") || low.endsWith(".htm") || low.endsWith(".svg") || low.endsWith(".xml")) return "html";
  if (low.endsWith(".css") || low.endsWith(".scss")) return "css";
  if (low.endsWith(".json")) return "json";
  if (low.endsWith(".sql")) return "sql";
  if (low.endsWith(".yaml") || low.endsWith(".yml") || low.endsWith(".toml")) return "yaml";
  if (low.endsWith(".md") || low.endsWith(".markdown")) return "md";
  return "plain";
}

function tokenizeJsLike(line: string, isPython: boolean): SyntaxToken[] {
  const tokens: SyntaxToken[] = [];
  const keywords = isPython ? PY_KEYWORDS : JS_KEYWORDS;
  let i = 0;
  const len = line.length;

  const push = (type: SyntaxTokenType, value: string) => {
    if (!value) return;
    const prev = tokens[tokens.length - 1];
    if (prev && prev.type === type) {
      prev.value += value;
    } else {
      tokens.push({ type, value });
    }
  };

  while (i < len) {
    const ch = line[i];

    // Comments
    if (!isPython && ch === "/" && line[i + 1] === "/") {
      push("comment", line.slice(i));
      break;
    }
    if (!isPython && ch === "/" && line[i + 1] === "*") {
      const endIdx = line.indexOf("*/", i + 2);
      const end = endIdx === -1 ? len : endIdx + 2;
      push("comment", line.slice(i, end));
      i = end;
      continue;
    }
    if (isPython && ch === "#") {
      push("comment", line.slice(i));
      break;
    }

    // Strings
    if (ch === '"' || ch === "'" || (!isPython && ch === "`")) {
      const quote = ch;
      let j = i + 1;
      while (j < len) {
        if (line[j] === "\\" && j + 1 < len) {
          j += 2;
          continue;
        }
        if (line[j] === quote) {
          j++;
          break;
        }
        j++;
      }
      push("string", line.slice(i, j));
      i = j;
      continue;
    }

    // Numbers
    if (/[0-9]/.test(ch) && (i === 0 || !/[a-zA-Z0-9_$]/.test(line[i - 1]))) {
      let j = i + 1;
      while (j < len && /[0-9a-fA-FxXoObB._n]/.test(line[j])) j++;
      push("number", line.slice(i, j));
      i = j;
      continue;
    }

    // Identifiers / keywords / function calls
    if (/[a-zA-Z_$]/.test(ch)) {
      let j = i + 1;
      while (j < len && /[a-zA-Z0-9_$]/.test(line[j])) j++;
      const word = line.slice(i, j);
      if (keywords.has(word)) {
        push("keyword", word);
      } else if (line[j] === "(") {
        push("function", word);
      } else {
        push("plain", word);
      }
      i = j;
      continue;
    }

    push("plain", ch);
    i++;
  }

  return tokens;
}

function tokenizeHtmlLine(line: string): SyntaxToken[] {
  const tokens: SyntaxToken[] = [];
  let i = 0;
  const len = line.length;

  while (i < len) {
    if (line.startsWith("<!--", i)) {
      const endIdx = line.indexOf("-->", i + 4);
      const end = endIdx === -1 ? len : endIdx + 3;
      tokens.push({ type: "comment", value: line.slice(i, end) });
      i = end;
      continue;
    }

    const lt = line.indexOf("<", i);
    if (lt === -1) {
      tokens.push({ type: "plain", value: line.slice(i) });
      break;
    }
    if (lt > i) {
      tokens.push({ type: "plain", value: line.slice(i, lt) });
    }
    const gt = line.indexOf(">", lt + 1);
    const tagEnd = gt === -1 ? len : gt + 1;
    const tagStr = line.slice(lt, tagEnd);

    // Tokenize inside tag: <tag attr="val">
    const tagRe = /(<\/?!?[a-zA-Z0-9-]+)|(\s+[a-zA-Z0-9_:-]+)(?==)|("[^"]*"|'[^']*')|(\/?>)|([^"'<>]+)/g;
    let m: RegExpExecArray | null;
    while ((m = tagRe.exec(tagStr)) !== null) {
      if (m[1]) tokens.push({ type: "tag", value: m[1] });
      else if (m[2]) tokens.push({ type: "attr", value: m[2] });
      else if (m[3]) tokens.push({ type: "string", value: m[3] });
      else if (m[4]) tokens.push({ type: "tag", value: m[4] });
      else tokens.push({ type: "plain", value: m[0] });
    }
    i = tagEnd;
  }

  return tokens;
}

function tokenizeCssCodeSegment(segment: string): SyntaxToken[] {
  const trimmed = segment.trim();
  if (!trimmed) return [{ type: "plain", value: segment }];

  const colonIdx = segment.indexOf(":");
  if (colonIdx !== -1 && !trimmed.startsWith("@") && !segment.includes("{")) {
    const prop = segment.slice(0, colonIdx);
    const rest = segment.slice(colonIdx + 1);
    return [
      { type: "property", value: prop },
      { type: "plain", value: ":" },
      ...tokenizeCssValue(rest),
    ];
  }

  // Selector or at-rule
  const tokens: SyntaxToken[] = [];
  const re = /(@[a-zA-Z-]+)|([.#][a-zA-Z0-9_-]+)|("[^"]*"|'[^']*')|([{}();,])|([^@.#"'{}();,]+)/g;
  let m: RegExpExecArray | null;
  while ((m = re.exec(segment)) !== null) {
    if (m[1]) tokens.push({ type: "keyword", value: m[1] });
    else if (m[2]) tokens.push({ type: "function", value: m[2] });
    else if (m[3]) tokens.push({ type: "string", value: m[3] });
    else tokens.push({ type: "plain", value: m[0] });
  }
  return tokens;
}

function tokenizeCssLine(line: string): SyntaxToken[] {
  const trimmed = line.trim();
  if (trimmed.startsWith("/*") && !trimmed.includes("*/")) {
    return [{ type: "comment", value: line }];
  }
  if (trimmed.startsWith("*") && !trimmed.startsWith("*{") && !trimmed.startsWith("* {")) {
    return [{ type: "comment", value: line }];
  }

  const tokens: SyntaxToken[] = [];
  let i = 0;
  const len = line.length;
  let codeStart = 0;

  while (i < len) {
    if (line[i] === '"' || line[i] === "'") {
      const q = line[i];
      i++;
      while (i < len) {
        if (line[i] === "\\" && i + 1 < len) {
          i += 2;
          continue;
        }
        if (line[i] === q) {
          i++;
          break;
        }
        i++;
      }
      continue;
    }
    if (line[i] === "/" && line[i + 1] === "/") {
      if (i > codeStart) tokens.push(...tokenizeCssCodeSegment(line.slice(codeStart, i)));
      tokens.push({ type: "comment", value: line.slice(i) });
      return tokens;
    }
    if (line[i] === "/" && line[i + 1] === "*") {
      if (i > codeStart) tokens.push(...tokenizeCssCodeSegment(line.slice(codeStart, i)));
      const endIdx = line.indexOf("*/", i + 2);
      const end = endIdx === -1 ? len : endIdx + 2;
      tokens.push({ type: "comment", value: line.slice(i, end) });
      i = end;
      codeStart = end;
      continue;
    }
    i++;
  }

  if (codeStart < len) {
    tokens.push(...tokenizeCssCodeSegment(line.slice(codeStart)));
  }
  return tokens;
}

function tokenizeCssValue(val: string): SyntaxToken[] {
  const tokens: SyntaxToken[] = [];
  const re = /(#[0-9a-fA-F]{3,8}\b)|(\b\d+(?:\.\d+)?(?:px|rem|em|%|vh|vw|ms|s|deg|fr)?\b)|("[^"]*"|'[^']*')|([a-zA-Z-]+(?=\())|([^#"'\d]+)/g;
  let m: RegExpExecArray | null;
  while ((m = re.exec(val)) !== null) {
    if (m[1]) tokens.push({ type: "number", value: m[1] });
    else if (m[2]) tokens.push({ type: "number", value: m[2] });
    else if (m[3]) tokens.push({ type: "string", value: m[3] });
    else if (m[4]) tokens.push({ type: "function", value: m[4] });
    else tokens.push({ type: "plain", value: m[0] });
  }
  return tokens;
}

function tokenizeJsonLine(line: string): SyntaxToken[] {
  const tokens: SyntaxToken[] = [];
  const re = /("(?:\\.|[^"\\])*")(\s*:)?|(\b(?:true|false|null)\b)|(-?\b\d+(?:\.\d+)?(?:[eE][+-]?\d+)?\b)|([^"a-zA-Z0-9-]+)/g;
  let m: RegExpExecArray | null;
  while ((m = re.exec(line)) !== null) {
    if (m[1] && m[2]) {
      tokens.push({ type: "property", value: m[1] });
      tokens.push({ type: "plain", value: m[2] });
    } else if (m[1]) {
      tokens.push({ type: "string", value: m[1] });
    } else if (m[3]) {
      tokens.push({ type: "keyword", value: m[3] });
    } else if (m[4]) {
      tokens.push({ type: "number", value: m[4] });
    } else {
      tokens.push({ type: "plain", value: m[0] });
    }
  }
  return tokens;
}

function tokenizeSqlLine(line: string): SyntaxToken[] {
  const tokens: SyntaxToken[] = [];
  let i = 0;
  const len = line.length;
  while (i < len) {
    const ch = line[i];
    if (ch === "-" && line[i + 1] === "-") {
      tokens.push({ type: "comment", value: line.slice(i) });
      break;
    }
    if (ch === "'" || ch === '"') {
      const q = ch;
      let j = i + 1;
      while (j < len) {
        if (line[j] === q && line[j + 1] === q) {
          j += 2;
          continue;
        }
        if (line[j] === q) {
          j++;
          break;
        }
        j++;
      }
      tokens.push({ type: "string", value: line.slice(i, j) });
      i = j;
      continue;
    }
    if (/[0-9]/.test(ch) && (i === 0 || !/[a-zA-Z0-9_]/.test(line[i - 1]))) {
      let j = i + 1;
      while (j < len && /[0-9.]/.test(line[j])) j++;
      tokens.push({ type: "number", value: line.slice(i, j) });
      i = j;
      continue;
    }
    if (/[a-zA-Z_]/.test(ch)) {
      let j = i + 1;
      while (j < len && /[a-zA-Z0-9_]/.test(line[j])) j++;
      const word = line.slice(i, j);
      if (SQL_KEYWORDS.has(word.toUpperCase())) {
        tokens.push({ type: "keyword", value: word });
      } else if (line[j] === "(") {
        tokens.push({ type: "function", value: word });
      } else {
        tokens.push({ type: "plain", value: word });
      }
      i = j;
      continue;
    }
    tokens.push({ type: "plain", value: ch });
    i++;
  }
  return tokens;
}

function tokenizeYamlLine(line: string): SyntaxToken[] {
  const trimmed = line.trim();
  if (trimmed.startsWith("#")) return [{ type: "comment", value: line }];
  const m = line.match(/^(\s*-?\s*)([a-zA-Z0-9_.-]+)(\s*[:=]\s*)(.*)$/);
  if (!m) return [{ type: "plain", value: line }];
  const [, indent, key, sep, val] = m;
  const valTrim = val.trim();
  let valType: SyntaxTokenType = "string";
  if (/^(true|false|null|~)$/i.test(valTrim)) valType = "keyword";
  else if (/^-?\d+(?:\.\d+)?$/.test(valTrim)) valType = "number";
  return [
    { type: "plain", value: indent },
    { type: "property", value: key },
    { type: "plain", value: sep },
    { type: valType, value: val },
  ];
}

function tokenizeMarkdownLine(line: string): SyntaxToken[] {
  if (/^\s*#{1,6}\s+/.test(line)) {
    return [{ type: "keyword", value: line }];
  }
  if (/^\s*```/.test(line)) {
    return [{ type: "comment", value: line }];
  }
  if (/^\s*>\s?/.test(line)) {
    return [{ type: "comment", value: line }];
  }
  const tokens: SyntaxToken[] = [];
  const re = /(`[^`]+`)|(\*\*[^*]+\*\*)|(\[[^\]]+\]\([^)]+\))|(\s*[-*+]\s+)|([^`*\[\]\n]+)/g;
  let m: RegExpExecArray | null;
  while ((m = re.exec(line)) !== null) {
    if (m[1]) tokens.push({ type: "string", value: m[1] });
    else if (m[2]) tokens.push({ type: "property", value: m[2] });
    else if (m[3]) tokens.push({ type: "function", value: m[3] });
    else if (m[4]) tokens.push({ type: "operator", value: m[4] });
    else tokens.push({ type: "plain", value: m[0] });
  }
  return tokens.length > 0 ? tokens : [{ type: "plain", value: line }];
}

export function tokenizeCodeLine(line: string, fileName: string): SyntaxToken[] {
  if (!line) return [{ type: "plain", value: "" }];
  const lang = detectLanguage(fileName);
  if (lang === "js") return tokenizeJsLike(line, false);
  if (lang === "py") return tokenizeJsLike(line, true);
  if (lang === "html") return tokenizeHtmlLine(line);
  if (lang === "css") return tokenizeCssLine(line);
  if (lang === "json") return tokenizeJsonLine(line);
  if (lang === "sql") return tokenizeSqlLine(line);
  if (lang === "yaml") return tokenizeYamlLine(line);
  if (lang === "md") return tokenizeMarkdownLine(line);
  return [{ type: "plain", value: line }];
}

export const TOKEN_CLASS_MAP: Record<SyntaxTokenType, string> = {
  plain: "text-[#18181B] dark:text-[#ECEEF0]",
  keyword: "text-violet-700 dark:text-violet-300 font-medium",
  string: "text-emerald-700 dark:text-emerald-300",
  number: "text-amber-700 dark:text-amber-300",
  comment: "text-[#8A857C] dark:text-[#7D7971] italic",
  function: "text-blue-700 dark:text-sky-300",
  tag: "text-rose-700 dark:text-rose-300",
  attr: "text-amber-700 dark:text-amber-300",
  property: "text-sky-700 dark:text-cyan-300",
  operator: "text-[#6B7280] dark:text-[#9CA3AF]",
};
