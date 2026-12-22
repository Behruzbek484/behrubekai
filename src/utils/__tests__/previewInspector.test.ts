import test from "node:test";
import assert from "node:assert/strict";
import {
  formatPreviewReportForLlm,
  injectPreviewInspectorBridge,
  mergePreviewIssues,
  normalizePreviewDomReport,
} from "../previewInspector";
import { generatePreviewHtml } from "../codeHelpers";

test("injectPreviewInspectorBridge injects both runtime and DOM inspector idempotently", () => {
  const baseHtml = "<!doctype html><html><head><title>Demo</title></head><body><h1>Salom</h1></body></html>";
  const once = injectPreviewInspectorBridge(baseHtml);
  assert.match(once, /data-studio-runtime-bridge="1"/);
  assert.match(once, /data-studio-dom-inspector="1"/);

  const twice = injectPreviewInspectorBridge(once);
  assert.equal(twice, once);
});

test("injectPreviewInspectorBridge still adds DOM inspector when generatePreviewHtml already added runtime bridge", () => {
  const generated = generatePreviewHtml(
    { "index.html": "<!doctype html><html><head></head><body><main>Hello</main></body></html>" },
    "Test",
  );
  assert.match(generated, /preview_runtime_error/);
  const bridged = injectPreviewInspectorBridge(generated);
  assert.match(bridged, /data-studio-dom-inspector="1"/);
  assert.equal(
    (bridged.match(/data-studio-dom-inspector="1"/g) || []).length,
    1,
  );
});

test("normalizePreviewDomReport validates payloads and caps issue list", () => {
  assert.equal(normalizePreviewDomReport(null), null);
  assert.equal(normalizePreviewDomReport("bad"), null);

  const rawIssues = Array.from({ length: 14 }, (_, idx) => ({
    kind: idx === 0 ? "broken_image" : "overflow",
    severity: idx === 0 ? "error" : "warning",
    selector: `#el-${idx}`,
    message: `Issue ${idx}`,
  }));

  const normalized = normalizePreviewDomReport({
    ok: false,
    viewportWidth: 390,
    viewportHeight: 844,
    scrollWidth: 460,
    scrollHeight: 900,
    textLength: 42,
    visibleElementCount: 8,
    brokenImages: 1,
    issues: rawIssues,
  });

  assert.ok(normalized);
  assert.equal(normalized.ok, false);
  assert.equal(normalized.viewportWidth, 390);
  assert.equal(normalized.issues.length, 10);
  assert.equal(normalized.issues[0].kind, "broken_image");
  assert.equal(normalized.issues[0].severity, "error");
});

test("mergePreviewIssues deduplicates runtime and DOM findings and formats compact LLM summary", () => {
  const domReport = normalizePreviewDomReport({
    ok: false,
    viewportWidth: 1280,
    viewportHeight: 720,
    scrollWidth: 1420,
    scrollHeight: 720,
    textLength: 120,
    visibleElementCount: 15,
    brokenImages: 1,
    issues: [
      {
        kind: "overflow",
        severity: "error",
        selector: "div.hero-card",
        message: "Gorizontal toshish: 1420px > 1280px (+140px)",
      },
      {
        kind: "broken_image",
        severity: "error",
        selector: "img.logo",
        message: "Rasm yuklanmadi (img.logo)",
      },
    ],
  });

  const merged = mergePreviewIssues(domReport, [
    { text: "ReferenceError: calcTotal is not defined", line: 18 },
    { text: "ReferenceError: calcTotal is not defined", line: 18 },
  ]);

  assert.equal(merged.length, 3);
  assert.equal(merged[0].kind, "runtime");
  assert.match(merged[0].message, /qator 18/);

  const summary = formatPreviewReportForLlm(merged, domReport, 600);
  assert.match(summary, /Viewport: 1280x720px/);
  assert.match(summary, /ReferenceError: calcTotal is not defined/);
  assert.match(summary, /Gorizontal toshish/);
  assert.ok(summary.length <= 600);
});
