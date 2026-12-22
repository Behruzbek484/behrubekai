import { describe, it } from "node:test";
import assert from "node:assert/strict";
import {
  ALLOWED_WORKSPACE_EXTENSIONS,
  isValidWorkspacePath,
  isRunnableWorkspaceFile,
  getWorkspacePreviewMode,
  isSafeExternalUrl,
  parseCsvForPreview,
  getHighlightFilenameForLang,
} from "./fileFormats";
import { tokenizeCodeLine } from "./syntaxHighlight";

describe("fileFormats unified 24-format support", () => {
  it("validates all supported workspace extensions and rejects traversal", () => {
    assert.ok(ALLOWED_WORKSPACE_EXTENSIONS.length >= 23);
    assert.equal(isValidWorkspacePath("schema.sql"), true);
    assert.equal(isValidWorkspacePath("data/sales.csv"), true);
    assert.equal(isValidWorkspacePath("assets/logo.svg"), true);
    assert.equal(isValidWorkspacePath("config/app.yaml"), true);
    assert.equal(isValidWorkspacePath("src/components/Card.tsx"), true);
    assert.equal(isValidWorkspacePath("../secret.py"), false);
    assert.equal(isValidWorkspacePath("binary.exe"), false);
  });

  it("classifies runnable files including sql, csv, json, ts, py", () => {
    assert.equal(isRunnableWorkspaceFile("query.sql"), true);
    assert.equal(isRunnableWorkspaceFile("report.csv"), true);
    assert.equal(isRunnableWorkspaceFile("config.json"), true);
    assert.equal(isRunnableWorkspaceFile("utils.ts"), true);
    assert.equal(isRunnableWorkspaceFile("script.py"), true);
    assert.equal(isRunnableWorkspaceFile("index.html"), false);
  });

  it("picks multi-format preview mode for svg, md, csv, json, html", () => {
    const files = { "index.html": "<h1>Hi</h1>", "icon.svg": "<svg></svg>" };
    assert.equal(getWorkspacePreviewMode("icon.svg", files), "svg");
    assert.equal(getWorkspacePreviewMode("README.md", files), "markdown");
    assert.equal(getWorkspacePreviewMode("data.csv", files), "csv");
    assert.equal(getWorkspacePreviewMode("data.json", files), "json");
    assert.equal(getWorkspacePreviewMode("app.js", files), "html");
  });

  it("blocks unsafe markdown links while allowing https/http", () => {
    assert.equal(isSafeExternalUrl("https://en.wikipedia.org/wiki/SQLite"), true);
    assert.equal(isSafeExternalUrl("http://example.com/docs"), true);
    assert.equal(isSafeExternalUrl("javascript:alert(1)"), false);
    assert.equal(isSafeExternalUrl("data:text/html,<script>alert(1)</script>"), false);
    assert.equal(isSafeExternalUrl("vbscript:msgbox(1)"), false);
    assert.equal(isSafeExternalUrl(""), false);
  });

  it("parses quoted CSV fields cleanly", () => {
    const res = parseCsvForPreview('name,city,score\n"Ali, B.",Toshkent,98\nVali,"Samarqand",91');
    assert.deepEqual(res.headers, ["name", "city", "score"]);
    assert.equal(res.rows.length, 2);
    assert.deepEqual(res.rows[0], ["Ali, B.", "Toshkent", "98"]);
    assert.equal(res.truncated, false);
  });

  it("highlights SQL and YAML lines via syntaxHighlight", () => {
    const sqlTokens = tokenizeCodeLine(
      "SELECT name, COUNT(*) FROM users WHERE active = 1; -- note",
      getHighlightFilenameForLang("sql"),
    );
    assert.ok(sqlTokens.some((t) => t.type === "keyword" && t.value === "SELECT"));
    assert.ok(sqlTokens.some((t) => t.type === "comment"));

    const yamlTokens = tokenizeCodeLine("server_port: 8765", getHighlightFilenameForLang("yaml"));
    assert.ok(yamlTokens.some((t) => t.type === "property"));
    assert.ok(yamlTokens.some((t) => t.type === "number"));
  });

  it("highlights inline CSS/SCSS comments and Markdown lines accurately", () => {
    const cssTokens = tokenizeCodeLine("  color: #38bdf8; /* accent: blue */", "style.css");
    assert.ok(cssTokens.some((t) => t.type === "property" && t.value.includes("color")));
    assert.ok(cssTokens.some((t) => t.type === "comment" && t.value === "/* accent: blue */"));

    const scssTokens = tokenizeCodeLine("  $gap: 12px; // inline: note", "theme.scss");
    assert.ok(scssTokens.some((t) => t.type === "comment" && t.value === "// inline: note"));

    const mdHeading = tokenizeCodeLine("## Reja", "README.md");
    assert.equal(mdHeading[0]?.type, "keyword");
    const mdInline = tokenizeCodeLine("- `app.js` **muhim**", "README.md");
    assert.ok(mdInline.some((t) => t.type === "string" && t.value === "`app.js`"));
    assert.ok(mdInline.some((t) => t.type === "property" && t.value === "**muhim**"));
  });
});
