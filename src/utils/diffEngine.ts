export interface DiffLine {
  type: "unchanged" | "added" | "removed";
  oldLine: number | null;
  newLine: number | null;
  text: string;
}

export interface FileDiffSummary {
  path: string;
  status: "added" | "modified" | "deleted" | "unchanged";
  addedCount: number;
  removedCount: number;
  lines: DiffLine[];
}

export interface FileTreeNode {
  name: string;
  path: string;
  type: "folder" | "file";
  children?: FileTreeNode[];
}

/**
 * Pure Longest Common Subsequence (LCS) line-by-line diff engine.
 * Handles up to large workspace files smoothly by trimming common prefix/suffix first.
 */
export function computeLineDiff(oldText: string, newText: string): DiffLine[] {
  const oldNorm = (oldText || "").replace(/\r\n/g, "\n");
  const newNorm = (newText || "").replace(/\r\n/g, "\n");

  if (oldNorm === newNorm) {
    if (!oldNorm) return [];
    return oldNorm.split("\n").map((text, idx) => ({
      type: "unchanged",
      oldLine: idx + 1,
      newLine: idx + 1,
      text,
    }));
  }

  const a = oldNorm === "" ? [] : oldNorm.split("\n");
  const b = newNorm === "" ? [] : newNorm.split("\n");

  let start = 0;
  while (start < a.length && start < b.length && a[start] === b[start]) {
    start++;
  }

  let endA = a.length - 1;
  let endB = b.length - 1;
  while (endA >= start && endB >= start && a[endA] === b[endB]) {
    endA--;
    endB--;
  }

  const prefix: DiffLine[] = [];
  for (let i = 0; i < start; i++) {
    prefix.push({
      type: "unchanged",
      oldLine: i + 1,
      newLine: i + 1,
      text: a[i],
    });
  }

  const midA = a.slice(start, endA + 1);
  const midB = b.slice(start, endB + 1);
  const m = midA.length;
  const n = midB.length;

  const midLines: DiffLine[] = [];

  if (m === 0) {
    for (let j = 0; j < n; j++) {
      midLines.push({
        type: "added",
        oldLine: null,
        newLine: start + j + 1,
        text: midB[j],
      });
    }
  } else if (n === 0) {
    for (let i = 0; i < m; i++) {
      midLines.push({
        type: "removed",
        oldLine: start + i + 1,
        newLine: null,
        text: midA[i],
      });
    }
  } else if (m * n <= 250000) {
    // Full exact LCS DP table
    const dp: Uint32Array[] = Array.from({ length: m + 1 }, () => new Uint32Array(n + 1));
    for (let i = m - 1; i >= 0; i--) {
      const row = dp[i];
      const nextRow = dp[i + 1];
      for (let j = n - 1; j >= 0; j--) {
        if (midA[i] === midB[j]) {
          row[j] = nextRow[j + 1] + 1;
        } else {
          row[j] = nextRow[j] >= row[j + 1] ? nextRow[j] : row[j + 1];
        }
      }
    }

    let i = 0;
    let j = 0;
    while (i < m && j < n) {
      if (midA[i] === midB[j]) {
        midLines.push({
          type: "unchanged",
          oldLine: start + i + 1,
          newLine: start + j + 1,
          text: midA[i],
        });
        i++;
        j++;
      } else if (dp[i + 1][j] >= dp[i][j + 1]) {
        midLines.push({
          type: "removed",
          oldLine: start + i + 1,
          newLine: null,
          text: midA[i],
        });
        i++;
      } else {
        midLines.push({
          type: "added",
          oldLine: null,
          newLine: start + j + 1,
          text: midB[j],
        });
        j++;
      }
    }
    while (i < m) {
      midLines.push({
        type: "removed",
        oldLine: start + i + 1,
        newLine: null,
        text: midA[i],
      });
      i++;
    }
    while (j < n) {
      midLines.push({
        type: "added",
        oldLine: null,
        newLine: start + j + 1,
        text: midB[j],
      });
      j++;
    }
  } else {
    // Safety fallback for extremely large files (>500x500 changed middle)
    for (let i = 0; i < m; i++) {
      midLines.push({
        type: "removed",
        oldLine: start + i + 1,
        newLine: null,
        text: midA[i],
      });
    }
    for (let j = 0; j < n; j++) {
      midLines.push({
        type: "added",
        oldLine: null,
        newLine: start + j + 1,
        text: midB[j],
      });
    }
  }

  const suffix: DiffLine[] = [];
  const suffixCount = a.length - (endA + 1);
  for (let k = 0; k < suffixCount; k++) {
    suffix.push({
      type: "unchanged",
      oldLine: endA + 2 + k,
      newLine: endB + 2 + k,
      text: a[endA + 1 + k],
    });
  }

  return [...prefix, ...midLines, ...suffix];
}

export function computeWorkspaceDiff(
  baselineFiles: Record<string, string>,
  currentFiles: Record<string, string>,
): FileDiffSummary[] {
  const allPaths = Array.from(
    new Set([...Object.keys(baselineFiles || {}), ...Object.keys(currentFiles || {})]),
  ).sort((x, y) => x.localeCompare(y));

  const summaries: FileDiffSummary[] = [];

  for (const path of allPaths) {
    const hasOld = Object.prototype.hasOwnProperty.call(baselineFiles || {}, path);
    const hasNew = Object.prototype.hasOwnProperty.call(currentFiles || {}, path);
    const oldContent = hasOld ? baselineFiles[path] ?? "" : "";
    const newContent = hasNew ? currentFiles[path] ?? "" : "";

    if (!hasOld && hasNew) {
      const lines = computeLineDiff("", newContent);
      summaries.push({
        path,
        status: "added",
        addedCount: lines.filter((l) => l.type === "added").length,
        removedCount: 0,
        lines,
      });
    } else if (hasOld && !hasNew) {
      const lines = computeLineDiff(oldContent, "");
      summaries.push({
        path,
        status: "deleted",
        addedCount: 0,
        removedCount: lines.filter((l) => l.type === "removed").length,
        lines,
      });
    } else if (oldContent !== newContent) {
      const lines = computeLineDiff(oldContent, newContent);
      summaries.push({
        path,
        status: "modified",
        addedCount: lines.filter((l) => l.type === "added").length,
        removedCount: lines.filter((l) => l.type === "removed").length,
        lines,
      });
    }
  }

  return summaries;
}

/**
 * Converts flat relative paths ("index.html", "src/utils.js", "tests/math.test.js")
 * into a sorted hierarchical folder/file tree.
 */
export function buildFileTree(
  filePaths: string[],
  extraFolders: string[] = [],
): FileTreeNode[] {
  const root: FileTreeNode[] = [];

  for (const rawPath of filePaths) {
    const parts = rawPath.split("/").filter(Boolean);
    if (parts.length === 0) continue;

    let currentLevel = root;
    let builtPath = "";

    for (let i = 0; i < parts.length; i++) {
      const seg = parts[i];
      builtPath = builtPath ? `${builtPath}/${seg}` : seg;
      const isFile = i === parts.length - 1;

      let existing = currentLevel.find(
        (n) => n.name === seg && n.type === (isFile ? "file" : "folder"),
      );
      if (!existing) {
        existing = isFile
          ? { name: seg, path: builtPath, type: "file" }
          : { name: seg, path: builtPath, type: "folder", children: [] };
        currentLevel.push(existing);
      }
      if (!isFile && existing.children) {
        currentLevel = existing.children;
      }
    }
  }

  for (const rawFolder of extraFolders) {
    const parts = rawFolder.split("/").filter(Boolean);
    if (parts.length === 0) continue;
    let currentLevel = root;
    let builtPath = "";
    for (let i = 0; i < parts.length; i++) {
      const seg = parts[i];
      builtPath = builtPath ? `${builtPath}/${seg}` : seg;
      let existing = currentLevel.find(
        (n) => n.name === seg && n.type === "folder",
      );
      if (!existing) {
        existing = { name: seg, path: builtPath, type: "folder", children: [] };
        currentLevel.push(existing);
      }
      if (existing.children) {
        currentLevel = existing.children;
      }
    }
  }

  const coreOrder: Record<string, number> = {
    "index.html": 0,
    "style.css": 1,
    "app.js": 2,
  };

  const sortNodes = (nodes: FileTreeNode[]): FileTreeNode[] => {
    nodes.sort((a, b) => {
      if (a.type !== b.type) return a.type === "folder" ? -1 : 1;
      const ao = coreOrder[a.path] ?? 99;
      const bo = coreOrder[b.path] ?? 99;
      if (ao !== bo) return ao - bo;
      return a.name.localeCompare(b.name);
    });
    for (const node of nodes) {
      if (node.children) sortNodes(node.children);
    }
    return nodes;
  };

  return sortNodes(root);
}
