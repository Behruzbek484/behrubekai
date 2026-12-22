import assert from "node:assert/strict";
import {
  buildFileTree,
  computeLineDiff,
  computeWorkspaceDiff,
} from "./diffEngine";

// 1. LCS line diff: unchanged, added, removed
{
  const lines = computeLineDiff(
    "const a = 1;\nconst b = 2;\nconsole.log(a + b);",
    "const a = 1;\nconst b = 20;\nconst c = 3;\nconsole.log(a + b);",
  );
  assert.equal(lines.filter((l) => l.type === "unchanged").length, 2);
  assert.equal(lines.filter((l) => l.type === "removed").length, 1);
  assert.equal(lines.filter((l) => l.type === "added").length, 2);
  assert.equal(lines.find((l) => l.type === "removed")?.text, "const b = 2;");
}

// 2. Workspace diff summaries: added, modified, deleted, unchanged omitted
{
  const diffs = computeWorkspaceDiff(
    {
      "index.html": "<h1>Old</h1>",
      "style.css": "body { color: red; }",
      "old.js": "console.log('old');",
    },
    {
      "index.html": "<h1>Old</h1>",
      "style.css": "body { color: blue; }",
      "src/utils.js": "export const add = (a, b) => a + b;",
    },
  );
  assert.equal(diffs.length, 3);
  assert.equal(diffs.find((d) => d.path === "style.css")?.status, "modified");
  assert.equal(diffs.find((d) => d.path === "src/utils.js")?.status, "added");
  assert.equal(diffs.find((d) => d.path === "old.js")?.status, "deleted");
}

// 3. Hierarchical File Tree: folders before files, core files ordered
{
  const tree = buildFileTree([
    "app.js",
    "src/utils.js",
    "src/math.test.js",
    "index.html",
    "style.css",
    "scripts/calc.py",
  ]);
  assert.equal(tree[0].type, "folder");
  assert.equal(tree[0].name, "scripts");
  assert.equal(tree[1].type, "folder");
  assert.equal(tree[1].name, "src");
  assert.equal(tree[1].children?.length, 2);
  assert.equal(tree[2].path, "index.html");
  assert.equal(tree[3].path, "style.css");
  assert.equal(tree[4].path, "app.js");
}

console.log("diffEngine tests passed!");
