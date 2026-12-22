/**
 * Unified 24-format workspace & security helpers (matches backend sandbox.py & workspace_context.py).
 */

export const ALLOWED_WORKSPACE_EXTENSIONS = [
  "html",
  "htm",
  "css",
  "scss",
  "js",
  "mjs",
  "cjs",
  "ts",
  "tsx",
  "jsx",
  "json",
  "py",
  "md",
  "txt",
  "svg",
  "xml",
  "yaml",
  "yml",
  "toml",
  "csv",
  "sql",
  "sh",
  "graphql",
] as const;

export const WORKSPACE_EXT_PATTERN = ALLOWED_WORKSPACE_EXTENSIONS.join("|");

export const VALID_WORKSPACE_PATH_RE = new RegExp(
  `^(?:[a-zA-Z0-9_.-]+/){0,5}[a-zA-Z0-9_.-]+\\.(?:${WORKSPACE_EXT_PATTERN})$`,
  "i",
);

export const FILE_ATTACH_ACCEPT = ALLOWED_WORKSPACE_EXTENSIONS.map(
  (ext) => `.${ext}`,
).join(",");

export const FILE_UPLOAD_ACCEPT = `${FILE_ATTACH_ACCEPT},.zip`;

const ALLOWED_EXT_SET = new Set<string>(ALLOWED_WORKSPACE_EXTENSIONS);
const FORBIDDEN_WORKSPACE_SEGMENTS = new Set([
  ".env",
  ".git",
  ".htaccess",
  ".ds_store",
  "__macosx",
]);

function normalizeRawWorkspaceRelpath(rawPath: string): string {
  return (rawPath || "")
    .trim()
    .replace(/\\/g, "/")
    .replace(/^(?:\.\/)+/, "")
    .replace(/^\/+/, "")
    .replace(/\/+$/, "");
}

export function isValidWorkspaceFolderPath(rawPath: string): boolean {
  const cleaned = normalizeRawWorkspaceRelpath(rawPath);
  if (!cleaned || cleaned.includes("..") || cleaned.includes("//")) return false;
  const parts = cleaned.split("/");
  if (parts.length < 1 || parts.length > 5) return false;
  for (const seg of parts) {
    if (!seg || seg === "." || seg === ".." || seg.startsWith(".")) return false;
    if (FORBIDDEN_WORKSPACE_SEGMENTS.has(seg.toLowerCase())) return false;
    if (!/^[a-zA-Z0-9_.-]+$/.test(seg)) return false;
  }
  return true;
}

export function isValidWorkspacePath(rawPath: string): boolean {
  const cleaned = normalizeRawWorkspaceRelpath(rawPath);
  if (!cleaned || cleaned.includes("..") || cleaned.includes("//")) return false;
  const parts = cleaned.split("/");
  if (parts.length < 1 || parts.length > 6) return false;
  for (const seg of parts) {
    if (!seg || seg === "." || seg === ".." || seg.startsWith(".")) return false;
    if (FORBIDDEN_WORKSPACE_SEGMENTS.has(seg.toLowerCase())) return false;
    if (!/^[a-zA-Z0-9_.-]+$/.test(seg)) return false;
  }
  const fileName = parts[parts.length - 1];
  const dotIdx = fileName.lastIndexOf(".");
  if (dotIdx <= 0 || dotIdx === fileName.length - 1) return false;
  const ext = fileName.slice(dotIdx + 1).toLowerCase();
  return ALLOWED_EXT_SET.has(ext);
}

const RUNNABLE_EXTS = new Set([
  ".js",
  ".mjs",
  ".cjs",
  ".ts",
  ".py",
  ".sql",
  ".csv",
  ".json",
  ".xml",
  ".yaml",
  ".yml",
]);

export function isRunnableWorkspaceFile(fileName: string): boolean {
  const low = (fileName || "").trim().toLowerCase();
  const dot = low.lastIndexOf(".");
  if (dot === -1) return false;
  return RUNNABLE_EXTS.has(low.slice(dot));
}

export type WorkspacePreviewMode = "html" | "svg" | "markdown" | "csv" | "json";

export function getWorkspacePreviewMode(
  activeFileName: string,
  projectFiles: Record<string, string>,
): WorkspacePreviewMode {
  const low = (activeFileName || "").trim().toLowerCase();
  if (low.endsWith(".svg")) return "svg";
  if (low.endsWith(".md")) return "markdown";
  if (low.endsWith(".csv")) return "csv";
  if (low.endsWith(".json")) return "json";
  if (low.endsWith(".html") || low.endsWith(".htm")) return "html";
  if (projectFiles["index.html"] && projectFiles["index.html"].trim()) {
    return "html";
  }
  return "html";
}

/**
 * Only allows safe http:// or https:// external links; rejects javascript:, data:, vbscript:, etc.
 */
export function isSafeExternalUrl(rawUrl: string): boolean {
  const trimmed = (rawUrl || "").trim();
  if (!trimmed) return false;
  try {
    const parsed = new URL(trimmed);
    return parsed.protocol === "https:" || parsed.protocol === "http:";
  } catch {
    return false;
  }
}

/**
 * Parses CSV content (handles quoted fields & escaped quotes) into headers and rows for preview.
 */
export function parseCsvForPreview(
  rawCsv: string,
  maxRows = 120,
): { headers: string[]; rows: string[][]; truncated: boolean } {
  const text = (rawCsv || "").replace(/\r\n/g, "\n").replace(/\r/g, "\n").trim();
  if (!text) return { headers: [], rows: [], truncated: false };

  const parsedRows: string[][] = [];
  let row: string[] = [];
  let cell = "";
  let inQuotes = false;

  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (inQuotes) {
      if (ch === '"') {
        if (text[i + 1] === '"') {
          cell += '"';
          i++;
        } else {
          inQuotes = false;
        }
      } else {
        cell += ch;
      }
      continue;
    }

    if (ch === '"') {
      inQuotes = true;
    } else if (ch === ",") {
      row.push(cell.trim());
      cell = "";
    } else if (ch === "\n") {
      row.push(cell.trim());
      if (row.some((c) => c.length > 0)) {
        parsedRows.push(row);
      }
      row = [];
      cell = "";
      if (parsedRows.length > maxRows + 1) break;
    } else {
      cell += ch;
    }
  }

  row.push(cell.trim());
  if (row.some((c) => c.length > 0)) {
    parsedRows.push(row);
  }

  if (parsedRows.length === 0) {
    return { headers: [], rows: [], truncated: false };
  }

  const headers = parsedRows[0];
  const dataRows = parsedRows.slice(1, maxRows + 1);
  const truncated = parsedRows.length - 1 > maxRows;
  return { headers, rows: dataRows, truncated };
}

export function getHighlightFilenameForLang(
  lang: string,
  targetFile?: string,
): string {
  if (targetFile && targetFile.includes(".")) return targetFile;
  const low = (lang || "").trim().toLowerCase();
  if (["js", "javascript", "jsx", "mjs", "cjs"].includes(low)) return "code.js";
  if (["ts", "typescript", "tsx"].includes(low)) return "code.ts";
  if (["py", "python"].includes(low)) return "code.py";
  if (["html", "htm", "xml", "svg"].includes(low)) return "code.html";
  if (["css", "scss"].includes(low)) return "code.css";
  if (low === "json") return "code.json";
  if (["sql", "sqlite", "sqlite3", "postgres", "postgresql"].includes(low)) {
    return "code.sql";
  }
  if (["yaml", "yml"].includes(low)) return "code.yaml";
  if (["sh", "bash", "shell"].includes(low)) return "code.sh";
  return "code.txt";
}
