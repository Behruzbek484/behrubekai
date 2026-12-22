import test from "node:test";
import assert from "node:assert/strict";
import {
  isValidWorkspacePath,
  isValidWorkspaceFolderPath,
} from "../fileFormats";
import { buildFileTree } from "../diffEngine";
import {
  extractClarificationChoices,
  extractClarificationQuestionGroups,
  hasContinueOfferInText,
  mapToolOrPhaseToSimpleStatus,
  validateWorkspaceUploadEntries,
  addOrUpdateAgentStep,
  normalizeChatRunMode,
  chatModeToThinkMode,
  thinkModeToChatMode,
  reduceStatusStageEvent,
  extractThinkAndMainContent,
  getCompactStatusPillPresentation,
} from "../chatStreamHelpers";
import type { AgentStepItem } from "../../types/studio";

test("isValidWorkspacePath and isValidWorkspaceFolderPath handle nested folders and block unsafe paths", () => {
  assert.equal(isValidWorkspacePath("masalalar/1-qism.js"), true);
  assert.equal(isValidWorkspacePath("tekshirilgan/2026/natija.md"), true);
  assert.equal(isValidWorkspaceFolderPath("masalalar"), true);
  assert.equal(isValidWorkspaceFolderPath("masalalar/1-bosqich"), true);

  assert.equal(isValidWorkspacePath("../evil.js"), false);
  assert.equal(isValidWorkspacePath(".env"), false);
  assert.equal(isValidWorkspacePath(".git/config.json"), false);
  assert.equal(isValidWorkspacePath("a/b/c/d/e/f/g.js"), false);
  assert.equal(isValidWorkspacePath("masalalar//1.js"), false);
});

test("buildFileTree renders emptyFolders alongside files cleanly", () => {
  const tree = buildFileTree(
    ["masalalar/1-qism.js", "index.html"],
    ["tekshirilgan", "masalalar/arxiv"],
  );
  const rootNames = tree.map((n) => `${n.type}:${n.name}`);
  assert.ok(rootNames.includes("folder:masalalar"));
  assert.ok(rootNames.includes("folder:tekshirilgan"));
  assert.ok(rootNames.includes("file:index.html"));

  const masalalar = tree.find((n) => n.path === "masalalar");
  assert.ok(masalalar?.children?.some((c) => c.path === "masalalar/arxiv" && c.type === "folder"));
  assert.ok(masalalar?.children?.some((c) => c.path === "masalalar/1-qism.js" && c.type === "file"));
});

test("mapToolOrPhaseToSimpleStatus maps delete_file and delete_folder to Deleting and write/edit tools to Editing", () => {
  assert.equal(mapToolOrPhaseToSimpleStatus("delete_file").uiStatus, "Deleting");
  assert.equal(mapToolOrPhaseToSimpleStatus("delete_folder").uiStatus, "Deleting");
  assert.equal(mapToolOrPhaseToSimpleStatus("write_file").uiStatus, "Editing");
  assert.equal(mapToolOrPhaseToSimpleStatus("edit_file").uiStatus, "Editing");
  assert.equal(mapToolOrPhaseToSimpleStatus("patch_file").uiStatus, "Editing");
  assert.equal(mapToolOrPhaseToSimpleStatus("write_files").uiStatus, "Editing");
  assert.equal(mapToolOrPhaseToSimpleStatus("multi_patch").uiStatus, "Editing");
  assert.equal(mapToolOrPhaseToSimpleStatus("append_file").uiStatus, "Editing");
  assert.equal(mapToolOrPhaseToSimpleStatus("create_folder").uiStatus, "Editing");
  assert.equal(mapToolOrPhaseToSimpleStatus("rename_file").uiStatus, "Editing");
  assert.equal(mapToolOrPhaseToSimpleStatus("rename_folder").uiStatus, "Editing");
  assert.equal(mapToolOrPhaseToSimpleStatus("read_file").uiStatus, "Reading");
  assert.equal(mapToolOrPhaseToSimpleStatus("verify_project").uiStatus, "Checking");
  assert.equal(
    mapToolOrPhaseToSimpleStatus("write_or_patch_file", { ok: false, errorMessage: "Disk full" }).uiStatus,
    "Error",
  );
});

test("validateWorkspaceUploadEntries accepts valid files & zip, rejects unsupported/oversized/traversal", () => {
  const res = validateWorkspaceUploadEntries([
    { name: "masalalar/1-qism.js", size: 512 },
    { name: "archive.zip", size: 2048 },
    { name: "malware.exe", size: 100 },
    { name: "../secret.py", size: 100 },
    { name: "huge.js", size: 512 * 1024 },
  ]);
  assert.deepEqual(res.validIndices, [0, 1]);
  assert.equal(res.rejected.length, 3);

  const many = Array.from({ length: 85 }, (_, i) => ({
    name: `masalalar/task_${i}.js`,
    size: 64,
  }));
  const limitRes = validateWorkspaceUploadEntries(many);
  assert.equal(limitRes.validIndices.length, 80);
  assert.equal(limitRes.rejected.length, 5);
});

test("extractClarificationChoices and hasContinueOfferInText detect choices and continue prompts", () => {
  const choices = extractClarificationChoices(
    "Qaysi uslubda sahifa yaratay?\n1. Minimalist oq\n2. Qora dark mode\n3. Klassik ko'k",
  );
  assert.deepEqual(choices, ["Minimalist oq", "Qora dark mode", "Klassik ko'k"]);
  assert.equal(
    hasContinueOfferInText("Birinchi qism tayyor. Davom et desangiz qolganini ham yozaman."),
    true,
  );
});

test("extractClarificationQuestionGroups parses multi-question checkboxes accurately and rejects prose/code", () => {
  const storefrontPrompt = `Loyihangiz hozircha bo'sh. Aniqroq natija berishim uchun quyidagilarni aniqlashtiring:
1. **Saytni qanday xil qilmoqchisiz?** (Masalan, shaxsiy portfel, blog, do'kon, landing page yoki boshqa?)
2. **Qaysi texnologiyalar ishlatilsin?** (HTML/CSS/JS, React, Vue yoki boshqa frameworklarmi?)
3. **Dizayn uslubi va ranglari qanday bo'lsin?** (Masalan: minimalist oq, dark mode, zamonaviy ko'k)`;

  const groups = extractClarificationQuestionGroups(storefrontPrompt);
  assert.equal(groups.length, 3);
  assert.equal(groups[0].question, "Saytni qanday xil qilmoqchisiz?");
  assert.deepEqual(groups[0].options, ["shaxsiy portfel", "blog", "do'kon", "landing page"]);
  assert.equal(groups[0].allowCustom, true);

  // HTML/CSS/JS must stay intact as a single option instead of splitting on `/`
  assert.equal(groups[1].question, "Qaysi texnologiyalar ishlatilsin?");
  assert.deepEqual(groups[1].options, ["HTML/CSS/JS", "React", "Vue"]);
  assert.equal(groups[1].allowCustom, true);

  assert.equal(groups[2].question, "Dizayn uslubi va ranglari qanday bo'lsin?");
  assert.deepEqual(groups[2].options, ["minimalist oq", "dark mode", "zamonaviy ko'k"]);

  // Sub-bulleted and slash-separated questions
  const mixedGroups = extractClarificationQuestionGroups(`Quyidagilarni tanlang:
1. Rang sxemasi qaysi bo'lsin? (Oq / Qora / Ko'k)
2. Qaysi bo'limlar kerak?
- Qahramon banneri
- Narxlar jadvali
- Aloqa formasi`);
  assert.equal(mixedGroups.length, 2);
  assert.deepEqual(mixedGroups[0].options, ["Oq", "Qora", "Ko'k"]);
  assert.deepEqual(mixedGroups[1].options, ["Qahramon banneri", "Narxlar jadvali", "Aloqa formasi"]);

  // Anti-false-positive guards: articles, long code blocks, and non-question lists must return []
  const historicalArticle = `Sulton Mehmed II Fotih (1432–1481) Usmonli imperiyasining buyuk sultoni bo'lgan.
U 1453-yilda Konstantinopolni fath qilgan va yangi davrni boshlab bergan.
Uning davrida ilm-fan, adabiyot va me'morchilik jadal rivojlangan.
Qonunnoma majmuasi davlat boshqaruvini mustahkamlagan.
Boshqa tarixiy shaxslar haqida ham ma'lumot kerakmi?`;
  assert.deepEqual(extractClarificationQuestionGroups(historicalArticle), []);

  const longCode = `Mana kod:\n\`\`\`js\n${"const item = 1234567890;\n".repeat(10)}\`\`\`\nShu kodni tushundingizmi?`;
  assert.deepEqual(extractClarificationQuestionGroups(longCode), []);
});

test("extractLiveWorkspaceFilesFromStream extracts <file path='...'>...</file> raw artifact blocks and applies SEARCH/REPLACE patches", async () => {
  const { extractLiveWorkspaceFilesFromStream } = await import("../codeHelpers");
  const rawStream = `<file path="index.html">
<!DOCTYPE html>
<html><body><h1>Salom</h1></body></html>
</file>
<file path="style.css">
body { background: #111; color: #fff; }
</file>`;
  const extracted = extractLiveWorkspaceFilesFromStream(rawStream, false, {});
  assert.ok(extracted);
  assert.equal(extracted["index.html"], "<!DOCTYPE html>\n<html><body><h1>Salom</h1></body></html>");
  assert.equal(extracted["style.css"], "body { background: #111; color: #fff; }");

  const patchStream = `<file path="style.css">
<<<<<<< SEARCH
body { background: #111; color: #fff; }
=======
body { background: #0f172a; color: #38bdf8; }
>>>>>>> REPLACE
</file>`;
  const patched = extractLiveWorkspaceFilesFromStream(patchStream, false, extracted);
  assert.ok(patched);
  assert.equal(patched["style.css"], "body { background: #0f172a; color: #38bdf8; }");

  const brokenFenceAfterStop = `Loyiha papkasi hozirda bo'sh.

\`\`\`

*(To'xtatildi)***Muhim:** Quyida kod:

\`\`\`html
<!DOCTYPE html>
<html lang="uz">
<head><title>Portfel</title></head>
<body><main><h1>Mening Ishlarim</h1></main></body>
</html>`;
  const notHijacked = extractLiveWorkspaceFilesFromStream(brokenFenceAfterStop, false, {});
  assert.equal(notHijacked, null);
  const rescued = extractLiveWorkspaceFilesFromStream(brokenFenceAfterStop, true, {});
  assert.ok(rescued);
  assert.ok(rescued["index.html"]?.includes("<h1>Mening Ishlarim</h1>"));
});

test("addOrUpdateAgentStep updates in-place when consecutive Editing steps arrive for the same file", () => {
  const step1: AgentStepItem = {
    step: 1,
    tool: "write_or_patch_file",
    ui_status: "Editing",
    ui_label: "Editing",
    args_preview: "index.html (2 qator yozilmoqda...)",
    status: "running",
    ok: true,
  };
  const step2: AgentStepItem = {
    step: 1,
    tool: "write_or_patch_file",
    ui_status: "Editing",
    ui_label: "Editing",
    args_preview: "index.html (6 qator yozilmoqda...)",
    status: "running",
    ok: true,
  };

  let steps = addOrUpdateAgentStep([], step1);
  assert.equal(steps.length, 1);
  assert.equal(steps[0].args_preview, "index.html (2 qator yozilmoqda...)");

  steps = addOrUpdateAgentStep(steps, step2);
  assert.equal(steps.length, 1);
  assert.equal(steps[0].args_preview, "index.html (6 qator yozilmoqda...)");
});

test("generatePreviewHtml never duplicates app.js for single-file HTML and inlines external app.js/style.css for 3-file projects", async () => {
  const { generatePreviewHtml } = await import("../codeHelpers");

  // 1) Single-file index.html with inline <style> and <script> (even if stale app.js exists)
  const singleHtml = `<!DOCTYPE html><html><head><style>body{color:red;}</style></head><body><div id="c"></div><script>const container = document.getElementById('c');</script></body></html>`;
  const previewSingle = generatePreviewHtml(
    {
      "index.html": singleHtml,
      "app.js": "const container = document.getElementById('c');",
    },
    "Single File",
  );
  const singleMatches = previewSingle.match(/const container =/g) || [];
  assert.equal(singleMatches.length, 1, "Single-file inline script must appear exactly once");

  // 2) Explicit 3-file project with <link href="style.css"> and <script src="app.js">
  const threeFileHtml = `<!DOCTYPE html><html><head><link rel="stylesheet" href="style.css"></head><body><div id="app"></div><script src="app.js"></script></body></html>`;
  const previewThree = generatePreviewHtml(
    {
      "index.html": threeFileHtml,
      "style.css": "body { background: #123456; }",
      "app.js": "const container = document.getElementById('app');",
    },
    "Three Files",
  );
  assert.ok(previewThree.includes("background: #123456"), "style.css must be inlined for 3-file project");
  const threeMatches = previewThree.match(/const container =/g) || [];
  assert.equal(threeMatches.length, 1, "app.js must be inlined exactly once for 3-file project");
  assert.ok(!previewThree.includes('src="app.js"'), "External script src tag should be stripped after inlining");
});

test("Fast / Standard / Think mode helpers normalize defaults and sync with ThinkMode", () => {
  assert.equal(normalizeChatRunMode(undefined), "standard");
  assert.equal(normalizeChatRunMode(null), "standard");
  assert.equal(normalizeChatRunMode("unknown"), "standard");
  assert.equal(normalizeChatRunMode("FAST"), "fast");
  assert.equal(normalizeChatRunMode("standard"), "standard");
  assert.equal(normalizeChatRunMode("think"), "think");

  assert.equal(chatModeToThinkMode("fast"), "off");
  assert.equal(chatModeToThinkMode("standard"), "auto");
  assert.equal(chatModeToThinkMode("think"), "on");

  assert.equal(thinkModeToChatMode("off"), "fast");
  assert.equal(thinkModeToChatMode("auto"), "standard");
  assert.equal(thinkModeToChatMode("on"), "think");
});

test("reduceStatusStageEvent transitions live stages, preserves history and error state, and hides <think> in Fast mode", () => {
  let state = reduceStatusStageEvent({}, { stage: "reading", mode: "fast", detail: "Bilim bazasi" });
  assert.equal(state.statusStage, "reading");
  assert.equal(state.statusMode, "fast");
  assert.equal(state.statusHistory?.length, 1);
  assert.equal(state.statusHistory?.[0].status, "running");

  state = reduceStatusStageEvent(state, { stage: "searching", mode: "fast", detail: "15 ta OAV" });
  assert.equal(state.statusStage, "searching");
  assert.equal(state.statusHistory?.length, 2);
  assert.equal(state.statusHistory?.[0].status, "done");
  assert.equal(state.statusHistory?.[1].status, "running");

  state = reduceStatusStageEvent(state, { stage: "generating", mode: "fast", detail: "Javob yozilmoqda..." });
  state = reduceStatusStageEvent(state, { stage: "done", mode: "fast", detail: "Tayyor" });
  assert.equal(state.statusStage, "done");
  assert.equal(state.statusHistory?.length, 3);
  assert.ok(state.statusHistory?.every((h) => h.status === "done"));

  // Error state must survive a trailing done event
  let errState = reduceStatusStageEvent(
    { statusStage: "generating", statusMode: "standard" },
    { stage: "error", detail: "Model xatosi", error_message: "Inference failed" },
  );
  errState = reduceStatusStageEvent(errState, { stage: "done", detail: "Tayyor" });
  assert.equal(errState.statusStage, "error");
  assert.equal(errState.statusErrorMessage, "Inference failed");

  // Fast mode hides <think> completely; Standard/Think preserves it separately
  const fastExtracted = extractThinkAndMainContent("<think>ichki tahlil</think>\nSalom dunyo", {
    isStreaming: false,
    statusMode: "fast",
  });
  assert.equal(fastExtracted.thinkContent, null);
  assert.equal(fastExtracted.isThinkingLive, false);
  assert.equal(fastExtracted.mainContent, "Salom dunyo");

  const thinkExtracted = extractThinkAndMainContent("<think>ichki tahlil</think>\nSalom dunyo", {
    isStreaming: false,
    statusMode: "think",
  });
  assert.equal(thinkExtracted.thinkContent, "ichki tahlil");
  assert.equal(thinkExtracted.mainContent, "Salom dunyo");
});

test("getCompactStatusPillPresentation omits verbose inline status details except concise Error reason", () => {
  for (const [stage, expected] of [
    ["reading", "Reading"],
    ["searching", "Searching"],
    ["editing", "Editing"],
    ["generating", "Generating"],
  ] as const) {
    const live = getCompactStatusPillPresentation({
      stage,
      isStreaming: true,
      statusDetail: "Bilim bazasi tekshirilmoqda...",
    });
    assert.equal(live.label, expected);
    assert.equal(live.showAnimatedDots, true);
    assert.equal(live.errorReason, undefined);
  }

  const settled = getCompactStatusPillPresentation({
    stage: "done",
    isStreaming: false,
    statusDetail: "Tayyor",
  });
  assert.equal(settled.label, "Tayyor");
  assert.equal(settled.showAnimatedDots, false);
  assert.equal(settled.errorReason, undefined);

  const cancelled = getCompactStatusPillPresentation({
    stage: "done",
    isStreaming: false,
    statusDetail: "To'xtatildi",
  });
  assert.equal(cancelled.label, "To'xtatildi");
  assert.equal(cancelled.showAnimatedDots, false);
  assert.equal(cancelled.errorReason, undefined);

  const err = getCompactStatusPillPresentation({
    stage: "error",
    isStreaming: false,
    statusDetail: "Model xatosi",
    statusErrorMessage: "Traceback (most recent call last):\n  File \"app.py\"\nRuntimeError: Timeout",
  });
  assert.equal(err.label, "Error");
  assert.equal(err.showAnimatedDots, false);
  assert.equal(err.errorReason, "RuntimeError: Timeout");
});

test("Stage 11 runtime backend settings helpers clamp timeouts, validate extensions, and detect dirty state", async () => {
  const {
    DEFAULT_RUNTIME_BACKEND_SETTINGS,
    normalizeWebSearchTimeout,
    validateRuntimeSettingsDraft,
    isRuntimeSettingsDirty,
  } = await import("../profileHelpers");

  assert.equal(normalizeWebSearchTimeout(0.5), 2.0);
  assert.equal(normalizeWebSearchTimeout(12.0), 8.0);
  assert.equal(normalizeWebSearchTimeout(5.5), 5.5);
  assert.equal(normalizeWebSearchTimeout("invalid"), 3.0);

  const badModel = validateRuntimeSettingsDraft({
    ...DEFAULT_RUNTIME_BACKEND_SETTINGS,
    model_path: "/tmp/model.bin",
  });
  assert.equal(badModel.ok, false);

  const badRag = validateRuntimeSettingsDraft({
    ...DEFAULT_RUNTIME_BACKEND_SETTINGS,
    rag_db_path: "/tmp/rag.json",
  });
  assert.equal(badRag.ok, false);

  const valid = validateRuntimeSettingsDraft({
    web_search_enabled: false,
    web_search_timeout_sec: 6.5,
    model_path: "  C:\\Models\\qwen35.gguf  ",
    rag_db_path: "backend/offline_rag.db",
  });
  assert.equal(valid.ok, true);
  if (valid.ok) {
    assert.equal(valid.payload.web_search_enabled, false);
    assert.equal(valid.payload.web_search_timeout_sec, 6.5);
    assert.equal(valid.payload.model_path, "C:\\Models\\qwen35.gguf");
    assert.equal(valid.payload.rag_db_path, "backend/offline_rag.db");
  }

  assert.equal(
    isRuntimeSettingsDirty(DEFAULT_RUNTIME_BACKEND_SETTINGS, DEFAULT_RUNTIME_BACKEND_SETTINGS),
    false,
  );
  assert.equal(
    isRuntimeSettingsDirty(
      { ...DEFAULT_RUNTIME_BACKEND_SETTINGS, web_search_timeout_sec: 5.0 },
      DEFAULT_RUNTIME_BACKEND_SETTINGS,
    ),
    true,
  );
});

test("extractLiveWorkspaceFilesFromStream strips stray outer markdown fences inside <file> tags", async () => {
  const { extractLiveWorkspaceFilesFromStream } = await import("../codeHelpers");
  const withBothFences = `<file path="index.html">
\`\`\`html
<!DOCTYPE html><html><body><h1>Test</h1></body></html>
\`\`\`
</file>`;
  const out1 = extractLiveWorkspaceFilesFromStream(withBothFences, false);
  assert.ok(out1);
  assert.equal(out1["index.html"], "<!DOCTYPE html><html><body><h1>Test</h1></body></html>");

  const withTrailingFence = `<file path="index.html">
<!DOCTYPE html><html><body><footer>2026</footer></body></html> \`\`\` 
</file>`;
  const out2 = extractLiveWorkspaceFilesFromStream(withTrailingFence, false);
  assert.ok(out2);
  assert.equal(out2["index.html"], "<!DOCTYPE html><html><body><footer>2026</footer></body></html>");
});

test("sanitizeInternalSystemMentions replaces leaked tags outside <think> and code blocks smoothly", async () => {
  const { sanitizeInternalSystemMentions } = await import("../chatStreamHelpers");
  const raw =
    `<think>\n<context> va chat_memory ni ko'raman.\n</think>\n` +
    `<context> ichida topilmadi. \`<web_context>\`, \`chat_memory\` va \`conversation_memory\` da ham yo'q.\n` +
    "```python\nx = chat_memory + '<context>'\n```\n" +
    "In this context, `chat_memory = []` va get_chat_memory() o'zgarmaydi.";

  const cleaned = sanitizeInternalSystemMentions(raw);
  assert.ok(cleaned.includes("<think>\n<context> va chat_memory ni ko'raman.\n</think>"));
  assert.ok(cleaned.includes("```python\nx = chat_memory + '<context>'\n```"));
  assert.ok(cleaned.includes("In this context, `chat_memory = []` va get_chat_memory() o'zgarmaydi."));

  const prosePart = cleaned.split("</think>")[1].split("```python")[0];
  assert.ok(!prosePart.includes("<context>"));
  assert.ok(!prosePart.includes("<web_context>"));
  assert.ok(!prosePart.includes("chat_memory"));
  assert.ok(!prosePart.includes("conversation_memory"));
  assert.ok(prosePart.includes("Bilim bazasi ichida topilmadi."));
  assert.ok(prosePart.includes("Manbalarda ham yo'q."));
});

test("generatePreviewHtml inlines custom linked styles.css and main.js even with minor inline scripts", async () => {
  const { generatePreviewHtml } = await import("../codeHelpers");

  const customMultiHtml = `<!DOCTYPE html><html><head><link rel="stylesheet" href="./styles.css?v=2"></head><body><div id="products-container"></div><script>window.__APP_READY__ = true;</script><script src="./main.js"></script></body></html>`;
  const previewCustom = generatePreviewHtml(
    {
      "index.html": customMultiHtml,
      "styles.css": ".product-card { border: 1px solid #334155; }",
      "main.js": "const list = document.getElementById('products-container');",
      "app.js": "const stale = document.getElementById('stale-id');",
    },
    "Custom Multi-File",
  );
  assert.ok(previewCustom.includes(".product-card"), "Linked styles.css must be inlined");
  assert.ok(previewCustom.includes("products-container"), "Linked main.js must be inlined");
  assert.ok(!previewCustom.includes("stale-id"), "Unlinked stale app.js must not be injected alongside inline script");
  assert.ok(!previewCustom.includes('src="./main.js"'), "External main.js script tag should be stripped");
  assert.ok(!previewCustom.includes('href="./styles.css?v=2"'), "External styles.css link tag should be stripped");

  // Also ensure <main id="app"></main> with non-empty main.js is NOT treated as initial empty placeholder
  const nonEmptyMainPreview = generatePreviewHtml(
    {
      "index.html": '<!DOCTYPE html><html><body><main id="app"></main><script src="main.js"></script></body></html>',
      "main.js": "document.getElementById('app').innerHTML = '<h1>Tayyor</h1>'; // long enough script",
    },
    "Main JS App",
  );
  assert.ok(!nonEmptyMainPreview.includes("Loyiha karkasi"), "Should not render empty boilerplate screen");
  assert.ok(nonEmptyMainPreview.includes("Tayyor"));
});

test("extractThinkAndMainContent never leaks thinking content into mainContent across edge cases", () => {
  const onlyThink = extractThinkAndMainContent("<think>Foydalanuvchi savol bermoqda...</think>", {
    isStreaming: false,
    statusMode: "think",
  });
  assert.equal(onlyThink.thinkContent, "Foydalanuvchi savol bermoqda...");
  assert.equal(onlyThink.mainContent, "");

  const unclosedStopped = extractThinkAndMainContent("<think>Ichki tahlil tugamadi", {
    isStreaming: false,
    statusMode: "think",
  });
  assert.equal(unclosedStopped.thinkContent, "Ichki tahlil tugamadi");
  assert.equal(unclosedStopped.mainContent, "");
  assert.equal(unclosedStopped.isThinkingLive, false);

  const strayClose = extractThinkAndMainContent("Ichki mulohaza\n</think>\nAsosiy aniq javob.", {
    isStreaming: false,
    statusMode: "standard",
  });
  assert.equal(strayClose.thinkContent, "Ichki mulohaza");
  assert.equal(strayClose.mainContent, "Asosiy aniq javob.");

  const multiBlocks = extractThinkAndMainContent(
    "<thought>1-fikr</thought>Salom <|thought|>2-fikr<|/thought|>dunyo!",
    { isStreaming: false, statusMode: "think" },
  );
  assert.equal(multiBlocks.thinkContent, "1-fikr\n\n2-fikr");
  assert.equal(multiBlocks.mainContent, "Salom \ndunyo!");

  const fastStray = extractThinkAndMainContent("Yashirin fikr</think>\nTezkor javob", {
    isStreaming: false,
    statusMode: "fast",
  });
  assert.equal(fastStray.thinkContent, null);
  assert.equal(fastStray.mainContent, "Tezkor javob");
});



