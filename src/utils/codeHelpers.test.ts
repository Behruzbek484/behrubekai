import test from 'node:test';
import assert from 'node:assert/strict';
import {
  extractThinkAndBody,
  parseMessageSegments,
  runJavaScriptSnippet,
  generatePreviewHtml,
  extractLiveWorkspaceFilesFromStream,
} from './codeHelpers';

test('extractThinkAndBody separates <think> block from final answer cleanly', () => {
  const sample = '<think>\n- Masala shartini tekshiramiz\n- O(n) yechim tuzamiz\n</think>\nMana yakuniy javob.';
  const parsed = extractThinkAndBody(sample);
  assert.equal(parsed.isThinkingOpen, false);
  assert.ok(parsed.thinkContent?.includes('Masala shartini tekshiramiz'));
  assert.equal(parsed.bodyContent, 'Mana yakuniy javob.');

  const streamingSample = '<think>\n- Hozir o\'ylayapman...';
  const openParsed = extractThinkAndBody(streamingSample);
  assert.equal(openParsed.isThinkingOpen, true);
  assert.ok(openParsed.thinkContent?.includes('Hozir'));
  assert.equal(openParsed.bodyContent, '');
});

test('parseMessageSegments splits text and fenced code blocks accurately', () => {
  const raw = 'Mana yechim:\n```javascript\nconst a = [1, 2, 3].map(x => x * 2);\nconsole.log(a);\n```\nNatija tayyor.';
  const segments = parseMessageSegments(raw);
  assert.equal(segments.length, 3);
  assert.equal(segments[0].type, 'text');
  assert.equal(segments[1].type, 'code');
  assert.equal(segments[1].language, 'javascript');
  assert.ok(segments[1].content.includes('const a = [1, 2, 3]'));
  assert.equal(segments[2].type, 'text');
});

test('runJavaScriptSnippet executes JS code and captures console.log output', () => {
  const code = `
    const nums = [10, 25, 30, 45];
    const filtered = nums.filter(n => n > 20);
    console.log("Natija:", filtered);
  `;
  const res = runJavaScriptSnippet(code);
  assert.equal(res.ok, true);
  assert.equal(res.logs.length, 1);
  assert.ok(res.logs[0].includes('25'));
  assert.ok(res.logs[0].includes('45'));
});

test('runJavaScriptSnippet catches syntax or runtime errors gracefully', () => {
  const badCode = `throw new Error("Maxsus test xatosi");`;
  const res = runJavaScriptSnippet(badCode);
  assert.equal(res.ok, false);
  assert.ok(res.error?.includes('Maxsus test xatosi'));
});

test('runJavaScriptSnippet preserves NaN/undefined and supports CommonJS module.exports', () => {
  const tricky = `
    console.log(['1', '2', '3'].map(parseInt));
    function add(a, b) { return a + b; }
    module.exports = { add };
    console.log(module.exports.add(2, 3));
  `;
  const res = runJavaScriptSnippet(tricky);
  assert.equal(res.ok, true);
  assert.equal(res.logs[0], '[1, NaN, NaN]');
  assert.equal(res.logs[1], '5');
});

test('generatePreviewHtml merges index.html, style.css, and app.js cleanly', () => {
  const files = {
    'index.html': '<!DOCTYPE html><html><head><link rel="stylesheet" href="style.css"><link rel="stylesheet" href="theme.css"></head><body><h1 id="t">Salom</h1><script src="utils.js"></script><script src="app.js"></script></body></html>',
    'style.css': 'body { background: #111; }',
    'theme.css': 'h1 { color: #38bdf8; }',
    'utils.js': 'function greet(){ return "Salom"; }',
    'app.js': 'document.getElementById("t").textContent = "Ishladi";',
  };
  const merged = generatePreviewHtml(files, 'Test Loyiha');
  assert.ok(merged.includes('body { background: #111; }'));
  assert.ok(merged.includes('h1 { color: #38bdf8; }'));
  assert.ok(merged.includes('function greet(){ return "Salom"; }'));
  assert.ok(merged.includes('document.getElementById("t").textContent = "Ishladi";'));
  assert.ok(merged.includes("preview_console"));
  assert.ok(merged.includes("preview_runtime_error"));
  assert.ok(!merged.includes('href="style.css"'));
  assert.ok(!merged.includes('href="theme.css"'));
  assert.ok(!merged.includes('src="utils.js"'));
  assert.ok(!merged.includes('src="app.js"'));
});

test('extractLiveWorkspaceFilesFromStream extracts extra files and handles SEARCH/REPLACE patch blocks', () => {
  const withExtra = '```javascript:utils.js\nfunction sum(a, b) { return a + b; }\n```';
  const ext = extractLiveWorkspaceFilesFromStream(withExtra, true);
  assert.ok(ext);
  assert.equal(ext['utils.js'], 'function sum(a, b) { return a + b; }');

  const withPatch = '```patch:app.js\n<<<<<<< SEARCH\nreturn a - b;\n=======\nreturn a + b;\n>>>>>>> REPLACE\n```';
  const patchExtNoExisting = extractLiveWorkspaceFilesFromStream(withPatch, true);
  assert.equal(patchExtNoExisting, null);

  const patchExtLive = extractLiveWorkspaceFilesFromStream(withPatch, true, {
    'app.js': 'function calc(a, b) {\n  return a - b;\n}',
  });
  assert.ok(patchExtLive);
  assert.equal(patchExtLive['app.js'], 'function calc(a, b) {\n  return a + b;\n}');
});

test('generatePreviewHtml escapes HTML title, prevents </script>/<style> breakout, and supports .mjs modules', () => {
  const emptyDoc = generatePreviewHtml(
    { 'index.html': '<main id="app"></main>', 'style.css': '', 'app.js': '' },
    '<img src=x onerror=alert(1)>',
  );
  assert.ok(emptyDoc.includes('&lt;img src=x onerror=alert(1)&gt;'));
  assert.ok(!emptyDoc.includes('<img src=x onerror=alert(1)>'));

  const bundle = generatePreviewHtml(
    {
      'index.html': '<div id="out"></div>',
      'style.css': '/* </style><script>bad()</script> */\nbody { color: #fff; }',
      'helpers.mjs': 'export const factor = 3;\nexport default factor;',
      'app.js': 'import { factor } from "./helpers.mjs";\nconst tag = "</script>";\nconsole.log(factor, tag);',
    },
    'Loyiha & "Test"',
  );
  assert.ok(bundle.includes('<title>Loyiha &amp; &quot;Test&quot;</title>'));
  assert.ok(bundle.includes('const factor = 3;'));
  assert.ok(!bundle.includes('export default factor;'));
  assert.ok(!bundle.includes('const tag = "</script>";'));
  assert.ok(bundle.includes('const tag = "<\\/script>";'));
  assert.ok(!bundle.includes('/* </style>'));
  assert.ok(bundle.includes('/* <\\/style>'));
});

test('runJavaScriptSnippet blocks browser DOM, network, and Function constructor escapes', () => {
  for (const payload of [
    'console.log(window.location.href)',
    'document.body.innerHTML = "pwn"',
    'fetch("/api/terminal/exec", { method: "POST" })',
    'const f = (function(){}).constructor("return this")(); console.log(f)',
    'localStorage.getItem("token")',
  ]) {
    const res = runJavaScriptSnippet(payload);
    assert.equal(res.ok, false, `Payload should be blocked: ${payload}`);
    assert.ok(res.error && res.error.includes('Xavfsizlik'));
  }
});

