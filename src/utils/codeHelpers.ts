import { WORKSPACE_EXT_PATTERN } from './fileFormats';

export interface CodeBlockSegment {
  type: 'text' | 'code';
  content: string;
  language?: string;
}

/**
 * Javob ichidagi <think>...</think> fikrlash blokini asosiy javob matnidan ajratadi.
 */
export function extractThinkAndBody(content: string): {
  thinkContent: string | null;
  bodyContent: string;
  isThinkingOpen: boolean;
} {
  if (!content) {
    return { thinkContent: null, bodyContent: '', isThinkingOpen: false };
  }

  const closedMatch = content.match(/<think>([\s\S]*?)<\/think>/i);
  if (closedMatch) {
    const thinkContent = closedMatch[1].trim();
    const bodyContent = content.replace(/<think>[\s\S]*?<\/think>/i, '').trim();
    return {
      thinkContent: thinkContent || null,
      bodyContent,
      isThinkingOpen: false,
    };
  }

  const openIdx = content.toLowerCase().indexOf('<think>');
  if (openIdx !== -1) {
    const before = content.slice(0, openIdx).trim();
    const thinkPart = content.slice(openIdx + 7).trim();
    return {
      thinkContent: thinkPart,
      bodyContent: before,
      isThinkingOpen: true,
    };
  }

  return { thinkContent: null, bodyContent: content, isThinkingOpen: false };
}

/**
 * Xabar matnini oddiy matn va ```kod``` bloklariga ajratadi.
 */
export function parseMessageSegments(content: string): CodeBlockSegment[] {
  if (!content) return [];
  const parts = content.split(/(```[\s\S]*?```)/g);
  const result: CodeBlockSegment[] = [];

  for (const part of parts) {
    if (!part) continue;
    if (part.startsWith('```') && part.endsWith('```')) {
      const lines = part.slice(3, -3).trim().split('\n');
      const firstLine = lines[0]?.trim() || '';
      const hasLang = /^[a-zA-Z0-9_+-]+(?::[a-zA-Z0-9_.-]+)?$/.test(firstLine);
      const language = hasLang ? firstLine.split(':')[0].toLowerCase() : 'javascript';
      const codeContent = hasLang ? lines.slice(1).join('\n') : lines.join('\n');
      result.push({
        type: 'code',
        language,
        content: codeContent,
      });
    } else if (part.trim().length > 0) {
      result.push({
        type: 'text',
        content: part,
      });
    }
  }

  return result;
}

/**
 * JavaScript kod blokini xavfsiz lokal muhitda ishga tushirib, console.log natijalarini qaytaradi.
 */
export function runJavaScriptSnippet(code: string): { ok: boolean; logs: string[]; error?: string } {
  const logs: string[] = [];
  const formatVal = (v: unknown, seen = new WeakSet<object>()): string => {
    if (v === undefined) return 'undefined';
    if (v === null) return 'null';
    if (typeof v === 'number') {
      if (Object.is(v, -0)) return '-0';
      if (Number.isNaN(v)) return 'NaN';
      if (!Number.isFinite(v)) return String(v);
      return String(v);
    }
    if (typeof v === 'bigint') return `${v.toString()}n`;
    if (typeof v === 'function') return v.name ? `[Function: ${v.name}]` : '[Function]';
    if (v instanceof Error) return `${v.name}: ${v.message}`;
    if (v instanceof RegExp || v instanceof Date) return String(v);
    if (Array.isArray(v)) {
      if (seen.has(v)) return '[Circular]';
      seen.add(v);
      return `[${v.map((item) => formatVal(item, seen)).join(', ')}]`;
    }
    if (typeof v === 'object') {
      if (seen.has(v)) return '[Circular]';
      seen.add(v);
      try {
        const entries = Object.entries(v as Record<string, unknown>).map(
          ([k, val]) => `${k}: ${formatVal(val, seen)}`,
        );
        return `{ ${entries.join(', ')} }`;
      } catch {
        return String(v);
      }
    }
    return String(v);
  };

  const customConsole = {
    log: (...args: unknown[]) => logs.push(args.map((a) => (typeof a === 'string' ? a : formatVal(a))).join(' ')),
    info: (...args: unknown[]) => logs.push(args.map((a) => (typeof a === 'string' ? a : formatVal(a))).join(' ')),
    warn: (...args: unknown[]) => logs.push('[Ogohlantirish] ' + args.map((a) => (typeof a === 'string' ? a : formatVal(a))).join(' ')),
    error: (...args: unknown[]) => logs.push('[Xato] ' + args.map((a) => (typeof a === 'string' ? a : formatVal(a))).join(' ')),
  };

  const cjsModule: { exports: Record<string, unknown> } = { exports: {} };

  const FORBIDDEN_SNIPPET_RE = /\b(?:window|document|globalThis|self|top|parent|frames|fetch|XMLHttpRequest|WebSocket|localStorage|sessionStorage|indexedDB|cookie|navigator|location|history|eval|Function|constructor|__proto__|prototype|importScripts|postMessage)\b/;
  if (FORBIDDEN_SNIPPET_RE.test(code || '')) {
    return {
      ok: false,
      logs,
      error: "Xavfsizlik cheklovi: brauzer/tarmoq obyektlariga murojaat qiluvchi kod faqat server sandboxida bajariladi.",
    };
  }

  try {
    let runnableCode = code;
    const shadowedGlobals = [
      'window', 'document', 'globalThis', 'self', 'top', 'parent', 'fetch',
      'XMLHttpRequest', 'WebSocket', 'localStorage', 'sessionStorage', 'navigator', 'location',
    ];
    const strictSource = (src: string) => `"use strict";\n${src}`;
    try {
      new Function('console', 'module', 'exports', ...shadowedGlobals, strictSource(runnableCode));
    } catch {
      // Agar funksiya nomida o'zbekcha tutuq belgisi (masalan juftSonlarKo'paytir) ishlatilgan bo'lsa, uni xavfsiz identifikatorga tekislash
      runnableCode = code.replace(/([a-zA-Z0-9_])['‘’`ʻʼ]([a-zA-Z0-9_])/g, '$1$2');
    }
    const fn = new Function('console', 'module', 'exports', ...shadowedGlobals, strictSource(runnableCode));
    const returnVal = fn(customConsole, cjsModule, cjsModule.exports);
    if (returnVal !== undefined && logs.length === 0) {
      logs.push(typeof returnVal === 'string' ? returnVal : formatVal(returnVal));
    }
    if (logs.length === 0) {
      logs.push('(Kod xatosiz bajarildi, console.log natijasi yo\'q)');
    }
    return { ok: true, logs };
  } catch (err: any) {
    return {
      ok: false,
      logs,
      error: err?.message || String(err),
    };
  }
}

function escapeHtml(text: string): string {
  return (text || '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

/**
 * Loyiha fayllaridan (index.html, style.css, app.js) jonli preview HTML hosil qiladi.
 */
export function generatePreviewHtml(files: Record<string, string>, title: string, isDark = false): string {
  const html = files['index.html'] || '';
  const css = files['style.css'] || '';
  const js = files['app.js'] || '';
  const safeTitle = escapeHtml(title || 'Web Loyiha');

  const extraCssEntries = Object.entries(files).filter(
    ([name]) => name.toLowerCase().endsWith('.css') && name !== 'style.css'
  );
  const extraCss = extraCssEntries.map(([, content]) => content).join('\n');

  const localJsFiles = Object.entries(files).filter(([name]) => {
    const low = name.toLowerCase();
    return (
      (low.endsWith('.js') || low.endsWith('.mjs')) &&
      name !== 'app.js' &&
      !low.endsWith('.test.js') &&
      !low.endsWith('.spec.js') &&
      !low.endsWith('.test.mjs') &&
      !low.endsWith('.spec.mjs')
    );
  });

  // Ko'p faylli loyihada lokal `./utils.js` import/export sintaksisini oddiy <script> ichida xatosiz ishlashga moslash
  const sanitizeLocalModuleSyntax = (src: string): string => {
    if (!src) return '';
    return src
      .replace(/^\s*import\s+[\s\S]*?from\s+["']\.\/?[^"']+["']\s*;?\s*$/gm, '')
      .replace(/^\s*import\s+["']\.\/?[^"']+["']\s*;?\s*$/gm, '')
      .replace(/^\s*export\s+\*?\s*(?:\{[^}]*\}|\*)\s+from\s+["']\.\/?[^"']+["']\s*;?\s*$/gm, '')
      .replace(/^\s*export\s+default\s+(?=(?:async\s+)?function\b|class\b)/gm, '')
      .replace(/^\s*export\s+default\s+[a-zA-Z_$][a-zA-Z0-9_$]*\s*;?\s*$/gm, '')
      .replace(/^\s*export\s+(?=(?:async\s+)?function\b|class\b|const\b|let\b|var\b)/gm, '')
      .replace(/^\s*export\s*\{[^}]*\}\s*;?\s*$/gm, '');
  };

  const extraJs = localJsFiles
    .map(([, content]) => sanitizeLocalModuleSyntax(content))
    .join('\n');

  const cleanMainJs = sanitizeLocalModuleSyntax(js);

  const totalCssLength = css.trim().length + extraCss.trim().length;
  const totalJsLength = js.trim().length + extraJs.trim().length;

  const isInitialEmpty =
    (!html.trim() && totalCssLength === 0 && totalJsLength === 0) ||
    (html.includes('<main id="app"></main>') && totalJsLength < 60) ||
    (html.includes('Loyiha karkasi tayyor') && totalJsLength < 160);

  if (isInitialEmpty) {
    const bg = isDark ? '#141619' : '#f8f9fa';
    const fg = isDark ? '#8b93a1' : '#5f6672';
    const heading = isDark ? '#eceef0' : '#18181b';
    return `<!DOCTYPE html>
<html lang="uz">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <style>
    * { box-sizing: border-box; }
    body {
      background: ${bg};
      color: ${fg};
      font-family: 'Plus Jakarta Sans', system-ui, -apple-system, sans-serif;
      display: flex;
      align-items: center;
      justify-content: center;
      height: 100vh;
      margin: 0;
      padding: 32px;
      text-align: center;
    }
    .wrap { max-width: 340px; }
    h3 { color: ${heading}; font-size: 15px; font-weight: 600; margin: 0 0 8px 0; letter-spacing: -0.01em; }
    p { font-size: 13px; line-height: 1.6; margin: 0; }
  </style>
</head>
<body>
  <div class="wrap">
    <h3>${safeTitle}</h3>
    <p>Bu yerda loyiha fayllari yaratilgach jonli ko'rinish ochiladi. Chatda vazifa yozing yoki fayl yuklang.</p>
  </div>
</body>
</html>`;
  }

  const hasInlineStyleInHtml = /<style\b[^>]*>[\s\S]*?\S[\s\S]*?<\/style>/i.test(html);
  const hasInlineScriptInHtml = /<script(?![^>]*\bsrc\s*=)[^>]*>[\s\S]*?\S[\s\S]*?<\/script>/i.test(html);

  const escRegExp = (s: string) => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  const linkedCssFiles = Object.keys(files).filter((fname) => {
    if (!fname.toLowerCase().endsWith('.css')) return false;
    return new RegExp(`<link[^>]*href=["'](?:\\.\\/|\\/)?${escRegExp(fname)}(?:\\?[^"']*)?["'][^>]*>`, 'i').test(html);
  });
  const linkedJsFiles = Object.keys(files).filter((fname) => {
    const low = fname.toLowerCase();
    if (!low.endsWith('.js') && !low.endsWith('.mjs')) return false;
    return new RegExp(`<script[^>]*src=["'](?:\\.\\/|\\/)?${escRegExp(fname)}(?:\\?[^"']*)?["'][^>]*>`, 'i').test(html);
  });

  const linksExternalStyle = linkedCssFiles.length > 0;
  const linksExternalJs = linkedJsFiles.length > 0;

  const shouldInjectCss = !hasInlineStyleInHtml || linksExternalStyle;
  const shouldInjectJs = !hasInlineScriptInHtml || linksExternalJs;

  const cssParts = shouldInjectCss
    ? hasInlineStyleInHtml && linksExternalStyle
      ? linkedCssFiles.map((fn) => files[fn] || '')
      : [css, extraCss]
    : [];

  const jsParts = shouldInjectJs
    ? hasInlineScriptInHtml && linksExternalJs
      ? Object.entries(files)
          .filter(([fn]) => linkedJsFiles.includes(fn) || (fn !== 'app.js' && localJsFiles.some(([lfn]) => lfn === fn)))
          .map(([, content]) => sanitizeLocalModuleSyntax(content))
      : [extraJs, cleanMainJs]
    : [];

  const fullCss = cssParts.filter((s) => s.trim().length > 0).join('\n');
  const fullJs = jsParts.filter((s) => s.trim().length > 0).join('\n');
  const safeCss = fullCss.replace(/<\/style/gi, '<\\/style');
  const safeJs = fullJs.replace(/<\/script/gi, '<\\/script');

  let combined = html;
  for (const fname of Object.keys(files)) {
    const esc = escRegExp(fname);
    const low = fname.toLowerCase();
    if (low.endsWith('.css')) {
      combined = combined.replace(new RegExp(`<link[^>]*href=["'](?:\\.\\/|\\/)?${esc}(?:\\?[^"']*)?["'][^>]*>`, 'gi'), '');
    } else if (low.endsWith('.js') || low.endsWith('.mjs')) {
      combined = combined.replace(new RegExp(`<script[^>]*src=["'](?:\\.\\/|\\/)?${esc}(?:\\?[^"']*)?["'][^>]*>\\s*<\\/script>`, 'gi'), '');
    }
  }

  const runtimeBridgeScript = `<script>
(function(){
  function fmtArg(a) {
    if (a === undefined) return 'undefined';
    if (a === null) return 'null';
    if (typeof a === 'object') {
      try { return JSON.stringify(a); } catch (_) { return String(a); }
    }
    return String(a);
  }
  ['log', 'info', 'warn', 'error'].forEach(function(lvl) {
    var orig = console[lvl];
    console[lvl] = function() {
      try {
        var parts = [];
        for (var i = 0; i < arguments.length; i++) parts.push(fmtArg(arguments[i]));
        window.parent.postMessage({ type: 'preview_console', level: lvl, text: parts.join(' ') }, '*');
      } catch (_) {}
      if (typeof orig === 'function') return orig.apply(console, arguments);
    };
  });
  window.addEventListener('error', function(ev) {
    try {
      var msg = (ev && ev.message) ? String(ev.message) : 'Runtime xatolik';
      var line = (ev && ev.lineno) ? Number(ev.lineno) : null;
      window.parent.postMessage({ type: 'preview_runtime_error', message: msg, line: line }, '*');
    } catch (_) {}
  });
  window.addEventListener('unhandledrejection', function(ev) {
    try {
      var reason = ev && ev.reason ? (ev.reason.message || String(ev.reason)) : 'Promise xatoligi';
      window.parent.postMessage({ type: 'preview_runtime_error', message: String(reason), line: null }, '*');
    } catch (_) {}
  });
})();
</script>`;

  if (!/<html[\s>]/i.test(combined)) {
    const bodyInner = combined
      .replace(/<\/?body[^>]*>/gi, '')
      .trim();
    return `<!DOCTYPE html>
<html lang="uz">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>${safeTitle}</title>
  ${runtimeBridgeScript}
  <style>
${safeCss}
  </style>
</head>
<body>
${bodyInner}
  <script>
${safeJs}
  </script>
</body>
</html>`;
  }

  const styleBlock = safeCss.trim() ? `\n<style>\n${safeCss}\n</style>` : '';
  const scriptBlock = safeJs.trim() ? `\n<script>\n${safeJs}\n</script>` : '';

  if (/<\/head>/i.test(combined)) {
    combined = combined.replace(/<\/head>/i, `${runtimeBridgeScript}${styleBlock}\n</head>`);
  } else {
    combined = `${runtimeBridgeScript}${styleBlock}\n` + combined;
  }

  if (scriptBlock) {
    if (/<\/body>/i.test(combined)) {
      combined = combined.replace(/<\/body>/i, `${scriptBlock}\n</body>`);
    } else {
      combined = combined + scriptBlock;
    }
  }

  return combined;
}

export function applySearchReplacePatchesTs(original: string, patchText: string): string | null {
  if (!original || !patchText) return null;
  const blockRe = /<{5,9}\s*SEARCH\s*\n([\s\S]*?)\n={5,9}\s*\n([\s\S]*?)\n>{5,9}\s*REPLACE/gm;
  let current = original;
  let applied = 0;
  let m: RegExpExecArray | null;

  while ((m = blockRe.exec(patchText)) !== null) {
    const searchChunk = m[1];
    const replaceChunk = m[2];
    if (current.includes(searchChunk)) {
      current = current.replace(searchChunk, replaceChunk);
      applied++;
      continue;
    }
    const origLines = current.split('\n');
    const searchLines = searchChunk.split('\n').map((l) => l.trim());
    if (searchLines.some(Boolean)) {
      let foundIdx = -1;
      const n = searchLines.length;
      for (let i = 0; i <= origLines.length - n; i++) {
        let allMatch = true;
        for (let k = 0; k < n; k++) {
          if (origLines[i + k].trim() !== searchLines[k]) {
            allMatch = false;
            break;
          }
        }
        if (allMatch) {
          foundIdx = i;
          break;
        }
      }
      if (foundIdx !== -1) {
        const wsMatch = origLines[foundIdx].match(/^(\s*)/);
        const leadingWs = wsMatch ? wsMatch[1] : '';
        const repLines = replaceChunk.split('\n').map((rl) =>
          leadingWs && rl.trim() && !rl.startsWith(' ') && !rl.startsWith('\t') ? leadingWs + rl : rl,
        );
        const updated = [...origLines.slice(0, foundIdx), ...repLines, ...origLines.slice(foundIdx + n)];
        current = updated.join('\n');
        applied++;
      }
    }
  }

  return applied > 0 ? current : null;
}

const INLINE_FILE_TOKEN_RE = new RegExp(
  `(?:^|[\\s\`"'*(\\[\\:])([a-zA-Z0-9_./-]+\\.(?:${WORKSPACE_EXT_PATTERN}))(?=$|[\\s\`"'*)\\]:,;])`,
  'i',
);
const SAFE_EXT_TAIL_RE = new RegExp(`\\.(?:${WORKSPACE_EXT_PATTERN})$`, 'i');

function normalizeSafeFileName(raw: string): string | null {
  const cleaned = (raw || '').trim().replace(/\\/g, '/').replace(/^(?:\.\/)+/, '').replace(/^\/+/, '');
  if (!cleaned || cleaned.includes('..') || cleaned.includes('//')) return null;
  const parts = cleaned.split('/');
  if (parts.length > 6) return null;
  if (!SAFE_EXT_TAIL_RE.test(parts[parts.length - 1])) return null;
  return parts.join('/');
}

/**
 * Kod bloki sarlavhasi, 1-qator izohi (// utils.js, # main.py) yoki tilidan fayl nomini aniqlaydi.
 */
export function inferFilenameFromCodeBlock(
  lang: string,
  targetFile: string | undefined,
  codeBody: string,
): string {
  if (targetFile && targetFile !== 'sandbox') {
    const norm = normalizeSafeFileName(targetFile);
    if (norm) return norm;
  }
  const firstLine = (codeBody || '').split('\n')[0]?.trim() || '';
  if (firstLine && /^(\/\/|\/\*|#|<!--|--)/.test(firstLine)) {
    const m = firstLine.match(INLINE_FILE_TOKEN_RE);
    if (m && m[1]) {
      const norm = normalizeSafeFileName(m[1]);
      if (norm) return norm;
    }
  }
  const low = (lang || '').toLowerCase();
  if (low === 'html' || low === 'htm') return 'index.html';
  if (low === 'css' || low === 'scss') return 'style.css';
  if (low === 'ts' || low === 'typescript') return 'script.ts';
  if (low === 'tsx') return 'App.tsx';
  if (low === 'jsx') return 'App.jsx';
  if (low === 'py' || low === 'python') return 'main.py';
  if (low === 'json') return 'data.json';
  if (low === 'md' || low === 'markdown') return 'README.md';
  if (low === 'sql' || low === 'sqlite' || low === 'sqlite3') return 'query.sql';
  if (low === 'csv') return 'data.csv';
  if (low === 'svg') return 'icon.svg';
  if (low === 'yaml' || low === 'yml') return 'config.yaml';
  if (low === 'xml') return 'data.xml';
  if (low === 'sh' || low === 'bash') return 'script.sh';
  return 'app.js';
}

function inferFilenameFromContext(precedingText: string, codeBody: string): string | null {
  const firstLine = (codeBody || '').split('\n')[0]?.trim() || '';
  if (firstLine && /^(\/\/|\/\*|#|<!--)/.test(firstLine)) {
    const m = firstLine.match(INLINE_FILE_TOKEN_RE);
    if (m && m[1]) {
      const norm = normalizeSafeFileName(m[1]);
      if (norm) return norm;
    }
  }
  if (precedingText) {
    const tail = precedingText
      .split('\n')
      .map((l) => l.trim())
      .filter(Boolean)
      .slice(-2)
      .reverse();
    for (const ln of tail) {
      if (ln.length <= 120) {
        const m = ln.match(INLINE_FILE_TOKEN_RE);
        if (m && m[1]) {
          const norm = normalizeSafeFileName(m[1]);
          if (norm) return norm;
        }
      }
    }
  }
  return null;
}

/**
 * Model javob yozayotgan vaqtda (streaming) yoki yakunlanganda matn ichidagi
 * index.html, style.css, app.js va qo'shimcha fayl kod bloklarini jonli ajratib oladi.
 */
function stripOuterMarkdownFences(code: string, filename = ''): string {
  let text = (code || '').replace(/^[\r\n]+|[\r\n]+$/g, '');
  if (!text) return '';
  if (filename.toLowerCase().endsWith('.md')) return text.trim();
  let strippedLeading = false;
  const openMatch = text.match(/^[ \t]*```[a-zA-Z0-9_+-.:/]*[ \t]*\r?\n/);
  if (openMatch) {
    text = text.slice(openMatch[0].length);
    strippedLeading = true;
  }
  const fenceMatches = text.match(/```/g);
  const fenceCount = fenceMatches ? fenceMatches.length : 0;
  if (strippedLeading) {
    text = text.replace(/\s*```[ \t]*$/, '');
  } else if (fenceCount % 2 === 1 && /(?:\r?\n[ \t]*```[ \t]*$|[ \t]+```[ \t]*$|(?<=[\}>;])\s*```[ \t]*$)/.test(text)) {
    text = text.replace(/(?:\r?\n[ \t]*```[ \t]*$|[ \t]+```[ \t]*$|(?<=[\}>;])\s*```[ \t]*$)/, '');
  }
  return text.trim();
}

export interface ExtractWorkspaceOptions {
  /** If true, only closed <file>...</file> and closed ```...``` blocks are extracted. */
  requireClosed?: boolean;
  /** If false, filenames are never guessed from plain prose lines above a code fence. */
  allowInference?: boolean;
}

export function extractLiveWorkspaceFilesFromStream(
  rawReply: string,
  allowGeneralBlocks = false,
  existingFiles?: Record<string, string>,
  options?: ExtractWorkspaceOptions,
): Record<string, string> | null {
  if (!rawReply) return null;
  if (/\[Error:\s/i.test(rawReply) && !/<file\s+[^>]+>/i.test(rawReply)) {
    return null;
  }
  const requireClosed = Boolean(options?.requireClosed);
  const allowInference = options?.allowInference !== false && !requireClosed;
  const visible = rawReply
    .replace(/<think>[\s\S]*?(?:<\/think>|$)/gi, '')
    .replace(/\n?```[a-zA-Z0-9_+-]*\s*\*\((?:Javob\s+)?[Tt]o['’`]?xtatildi\)\*/g, '\n')
    .replace(/\*\((?:Javob\s+)?[Tt]o['’`]?xtatildi\)\*/g, '');

  const result: Record<string, string> = {};
  let foundAny = false;

  const fileTagRe = requireClosed
    ? /<file\s+([^>]+?)>([\s\S]*?)<\/file>/gi
    : /<file\s+([^>]+?)>([\s\S]*?)(?:<\/file>|$)/gi;
  let fMatch: RegExpExecArray | null;
  while ((fMatch = fileTagRe.exec(visible)) !== null) {
    const attrStr = fMatch[1] || '';
    const pAttr = attrStr.match(/(?:path|file|filename)\s*=\s*["']([^"']+)["']/i);
    if (!pAttr || !pAttr[1]) continue;
    const fName = normalizeSafeFileName(pAttr[1]);
    if (!fName) continue;
    const fBody = stripOuterMarkdownFences(fMatch[2] || '', fName);
    if (!fBody) continue;
    if (fBody.includes('<<<<<<< SEARCH') && existingFiles && typeof existingFiles[fName] === 'string') {
      const baseContent = result[fName] ?? existingFiles[fName];
      const patched = applySearchReplacePatchesTs(baseContent, fBody);
      if (patched !== null) {
        result[fName] = patched;
        foundAny = true;
      }
    } else if (!fBody.includes('<<<<<<< SEARCH')) {
      result[fName] = fBody;
      foundAny = true;
    }
  }

  if (existingFiles) {
    const patchRe = new RegExp(
      `\`\`\`(?:patch|diff)?\\s*:\\s*([a-zA-Z0-9_./-]+\\.(?:${WORKSPACE_EXT_PATTERN}))\\s*\\n([\\s\\S]*?)\`\`\``,
      'gi',
    );
    let pMatch: RegExpExecArray | null;
    while ((pMatch = patchRe.exec(visible)) !== null) {
      const pName = normalizeSafeFileName(pMatch[1] || '');
      const pBody = pMatch[2] || '';
      if (pName && pBody.includes('<<<<<<< SEARCH') && typeof existingFiles[pName] === 'string') {
        const baseContent = result[pName] ?? existingFiles[pName];
        const patched = applySearchReplacePatchesTs(baseContent, pBody);
        if (patched !== null) {
          result[pName] = patched;
          foundAny = true;
        }
      }
    }
  }

  const visibleForFences = visible.replace(/<file\s+[^>]+?>[\s\S]*?(?:<\/file>|$)/gi, '');

  const namedFenceRe = new RegExp(
    `^(?:[a-zA-Z0-9_+-]+\\s*[:\\s]\\s*)?([a-zA-Z0-9_./-]+\\.(?:${WORKSPACE_EXT_PATTERN}))$`,
    'i',
  );
  const fenceRe = requireClosed
    ? /```([^\n`]*)\n([\s\S]*?)```/gi
    : /```([^\n`]*)\n([\s\S]*?)(?:```|$)/gi;
  let match: RegExpExecArray | null;
  while ((match = fenceRe.exec(visibleForFences)) !== null) {
    const headerRaw = (match[1] || '').trim();
    const body = (match[2] || '').trim();
    if (!body || body.includes('<<<<<<< SEARCH')) continue;

    const namedMatch = headerRaw.match(namedFenceRe);
    if (namedMatch && namedMatch[1]) {
      const fname = normalizeSafeFileName(namedMatch[1]);
      if (fname) {
        result[fname] = body;
        foundAny = true;
        continue;
      }
    }

    if (allowInference) {
      const preceding = visibleForFences.slice(Math.max(0, match.index - 180), match.index);
      const inferred = inferFilenameFromContext(preceding, body);
      if (inferred) {
        result[inferred] = body;
        foundAny = true;
      }
    }
  }

  if (allowGeneralBlocks) {
    // Only fenced code blocks are extracted — never unfenced raw HTML from plain prose text.
    if (!result['index.html']) {
      const genHtmlRe = requireClosed
        ? /```html\s*\n([\s\S]*?)```/i
        : /```html\s*\n([\s\S]*?)(?:```|$)/i;
      const genHtml = visibleForFences.match(genHtmlRe);
      if (genHtml && genHtml[1]?.trim() && !genHtml[1].includes('<<<<<<< SEARCH')) {
        result['index.html'] = genHtml[1].trim();
        foundAny = true;
      }
    }
    const htmlBody = result['index.html'] || '';
    const htmlHasInlineStyle = /<style\b[^>]*>[\s\S]*?\S[\s\S]*?<\/style>/i.test(htmlBody);
    const htmlHasInlineScript = /<script(?![^>]*\bsrc\s*=)[^>]*>[\s\S]*?\S[\s\S]*?<\/script>/i.test(htmlBody);
    const hasExplicitCssBlock = /```css\b/i.test(visibleForFences);
    const hasExplicitJsBlock = /```(?:javascript|js)\b/i.test(visibleForFences);

    if (!result['style.css'] && hasExplicitCssBlock && !htmlHasInlineStyle) {
      const genCssRe = requireClosed
        ? /```css\s*\n([\s\S]*?)```/i
        : /```css\s*\n([\s\S]*?)(?:```|$)/i;
      const genCss = visibleForFences.match(genCssRe);
      if (genCss && genCss[1]?.trim() && !genCss[1].includes('<<<<<<< SEARCH')) {
        result['style.css'] = genCss[1].trim();
        foundAny = true;
      }
    }
    if (!result['app.js'] && hasExplicitJsBlock && !htmlHasInlineScript) {
      const genJsRe = requireClosed
        ? /```(?:javascript|js)\s*\n([\s\S]*?)```/i
        : /```(?:javascript|js)\s*\n([\s\S]*?)(?:```|$)/i;
      const genJs = visibleForFences.match(genJsRe);
      if (genJs && genJs[1]?.trim() && !genJs[1].includes('<<<<<<< SEARCH')) {
        const candidate = genJs[1].trim();
        result['app.js'] = candidate;
        foundAny = true;
      }
    }
  }

  return foundAny ? result : null;
}

