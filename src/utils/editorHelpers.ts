export interface EditorEditResult {
  value: string;
  selectionStart: number;
  selectionEnd: number;
}

const VOID_HTML_TAGS = new Set([
  'area',
  'base',
  'br',
  'col',
  'embed',
  'hr',
  'img',
  'input',
  'link',
  'meta',
  'param',
  'source',
  'track',
  'wbr',
]);

export function buildHtml5Starter(title = 'Web Loyiha'): string {
  const safeTitle = (title || 'Web Loyiha').trim() || 'Web Loyiha';
  return [
    '<!DOCTYPE html>',
    '<html lang="uz">',
    '<head>',
    '  <meta charset="UTF-8" />',
    '  <meta name="viewport" content="width=device-width, initial-scale=1.0" />',
    `  <title>${safeTitle}</title>`,
    '  <link rel="stylesheet" href="style.css" />',
    '</head>',
    '<body>',
    '  <main id="app">',
    '    ',
    '  </main>',
    '  <script src="app.js" defer></script>',
    '</body>',
    '</html>',
  ].join('\n');
}

function expandEmmetToken(token: string, projectTitle: string): { snippet: string; cursorOffset: number } | null {
  if (token === '!') {
    const html = buildHtml5Starter(projectTitle);
    const marker = '<main id="app">\n    ';
    const idx = html.indexOf(marker);
    const cursorOffset = idx !== -1 ? idx + marker.length : html.length;
    return { snippet: html, cursorOffset };
  }

  const shortcutSnippets: Record<string, { snippet: string; cursorOffset: number }> = {
    'link:css': {
      snippet: '<link rel="stylesheet" href="style.css" />',
      cursorOffset: '<link rel="stylesheet" href="style.css" />'.length,
    },
    'script:src': {
      snippet: '<script src="app.js" defer></script>',
      cursorOffset: '<script src="app.js" defer></script>'.length,
    },
    'meta:vp': {
      snippet: '<meta name="viewport" content="width=device-width, initial-scale=1.0" />',
      cursorOffset: '<meta name="viewport" content="width=device-width, initial-scale=1.0" />'.length,
    },
    btn: {
      snippet: '<button type="button"></button>',
      cursorOffset: '<button type="button">'.length,
    },
    inp: {
      snippet: '<input type="text" placeholder="" />',
      cursorOffset: '<input type="text" placeholder="'.length,
    },
    img: {
      snippet: '<img src="" alt="" />',
      cursorOffset: '<img src="'.length,
    },
    a: {
      snippet: '<a href="#"></a>',
      cursorOffset: '<a href="#">'.length,
    },
    'ul>li': {
      snippet: '<ul>\n  <li></li>\n</ul>',
      cursorOffset: '<ul>\n  <li>'.length,
    },
    'ol>li': {
      snippet: '<ol>\n  <li></li>\n</ol>',
      cursorOffset: '<ol>\n  <li>'.length,
    },
  };

  if (shortcutSnippets[token]) {
    return shortcutSnippets[token];
  }

  // Emmet ko'paytirish, qo'shni (+) va ota>bola (masalan: ul>li*3, div.card>h2{Title}+p+button.btn)
  if (token.includes('>') || token.includes('*') || token.includes('+') || token.includes('{') || token.includes('[')) {
    const buildSingleTag = (rawSeg: string): { open: string; text: string; close: string; isVoid: boolean; count: number } | null => {
      let rest = rawSeg;
      let count = 1;
      const multM = rest.match(/^(.*)\*(\d+)$/);
      if (multM) {
        rest = multM[1];
        count = Math.min(20, Math.max(1, parseInt(multM[2], 10)));
      }

      let innerText = '';
      const textM = rest.match(/^(.*)\{([^{}]*)\}$/);
      if (textM) {
        rest = textM[1];
        innerText = textM[2];
      }

      const escapeAttrVal = (val: string) =>
        val.replace(/&/g, '&amp;').replace(/"/g, '&quot;').replace(/</g, '&lt;').replace(/>/g, '&gt;');

      const extraAttrs: string[] = [];
      const attrM = rest.match(/^(.*)\[([^\[\]]+)\]$/);
      if (attrM) {
        rest = attrM[1];
        for (const pair of attrM[2].trim().split(/\s+/)) {
          const eqIdx = pair.indexOf('=');
          if (eqIdx > 0) {
            const k = pair.slice(0, eqIdx).trim();
            const v = escapeAttrVal(pair.slice(eqIdx + 1).trim().replace(/^["']|["']$/g, ''));
            if (/^[a-zA-Z0-9_-]+$/.test(k)) {
              extraAttrs.push(`${k}="${v}"`);
            }
          } else if (/^[a-zA-Z0-9_-]+$/.test(pair)) {
            extraAttrs.push(pair);
          }
        }
      }

      const m = rest.match(/^([a-zA-Z][a-zA-Z0-9]*)?(#[a-zA-Z0-9_-]+)?((?:\.[a-zA-Z0-9_-]+)+)?$/);
      if (!m) return null;
      const rTag = m[1]?.toLowerCase() || '';
      const rId = m[2]?.slice(1) || '';
      const rClasses = m[3] ? m[3].slice(1).split('.').filter(Boolean) : [];
      if (!rTag && !rId && rClasses.length === 0 && extraAttrs.length === 0 && !innerText) return null;
      const tagName = rTag || 'div';
      if (!/^[a-z][a-z0-9-]*$/.test(tagName)) return null;

      const attrs: string[] = [];
      if (rId) attrs.push(`id="${escapeAttrVal(rId)}"`);
      if (rClasses.length > 0) attrs.push(`class="${escapeAttrVal(rClasses.join(' '))}"`);
      attrs.push(...extraAttrs);
      const attrStr = attrs.length > 0 ? ' ' + attrs.join(' ') : '';

      if (VOID_HTML_TAGS.has(tagName)) {
        return { open: `<${tagName}${attrStr} />`, text: '', close: '', isVoid: true, count };
      }
      return { open: `<${tagName}${attrStr}>`, text: innerText, close: `</${tagName}>`, isVoid: false, count };
    };

    const parts = token.split('>').filter(Boolean);
    if (parts.length >= 1) {
      type BuiltTag = NonNullable<ReturnType<typeof buildSingleTag>>;
      const levels: BuiltTag[][] = [];
      let valid = true;
      for (const part of parts) {
        const siblings = part.split('+').filter(Boolean);
        const built = siblings.map(buildSingleTag);
        if (built.length === 0 || !built.every((x): x is BuiltTag => Boolean(x))) {
          valid = false;
          break;
        }
        levels.push(built);
      }

      if (valid && levels.length > 0) {
        let firstCursor = -1;
        const renderLevel = (levelIdx: number, depth: number): string | null => {
          const items = levels[levelIdx];
          const indentStr = '  '.repeat(depth);
          const isLastLevel = levelIdx === levels.length - 1;
          const outLines: string[] = [];

          for (let itemIdx = 0; itemIdx < items.length; itemIdx++) {
            const item = items[itemIdx];
            const shouldNestHere = !isLastLevel && itemIdx === items.length - 1;
            if (shouldNestHere && item.isVoid) {
              return null;
            }
            for (let c = 0; c < item.count; c++) {
              if (!shouldNestHere) {
                const lineStr = `${indentStr}${item.open}${item.text}${item.close}`;
                if (firstCursor === -1 && isLastLevel) {
                  const prefixLen = outLines.length > 0 ? outLines.join('\n').length + 1 : 0;
                  firstCursor =
                    prefixLen +
                    indentStr.length +
                    (item.isVoid ? item.open.length : item.open.length + item.text.length);
                }
                outLines.push(lineStr);
              } else {
                const innerBlock = renderLevel(levelIdx + 1, depth + 1);
                if (innerBlock === null) return null;
                const beforeLen = outLines.length > 0 ? outLines.join('\n').length + 1 : 0;
                const openLine = `${indentStr}${item.open}`;
                const innerOffset = beforeLen + openLine.length + 1;
                if (firstCursor !== -1 && c === 0 && itemIdx === items.length - 1) {
                  firstCursor += innerOffset;
                }
                outLines.push(openLine);
                outLines.push(innerBlock);
                outLines.push(`${indentStr}${item.close}`);
              }
            }
          }
          return outLines.join('\n');
        };

        const rendered = renderLevel(0, 0);
        if (rendered) {
          return {
            snippet: rendered,
            cursorOffset: firstCursor >= 0 ? firstCursor : rendered.length,
          };
        }
      }
    }
  }

  // Emmet-style selector: tag#id.class1.class2 or .card or #main
  const emmetMatch = token.match(/^([a-zA-Z][a-zA-Z0-9]*)?(#[a-zA-Z0-9_-]+)?((?:\.[a-zA-Z0-9_-]+)+)?$/);
  if (!emmetMatch) return null;

  const rawTag = emmetMatch[1]?.toLowerCase() || '';
  const rawId = emmetMatch[2]?.slice(1) || '';
  const rawClasses = emmetMatch[3] ? emmetMatch[3].slice(1).split('.').filter(Boolean) : [];

  if (!rawTag && !rawId && rawClasses.length === 0) return null;

  const allowedBareTags = new Set([
    'div', 'span', 'p', 'h1', 'h2', 'h3', 'h4', 'main', 'section', 'header',
    'footer', 'nav', 'article', 'aside', 'ul', 'ol', 'li', 'form', 'label',
    'button', 'input', 'select', 'option', 'textarea', 'table', 'thead', 'tbody',
    'tr', 'th', 'td', 'script', 'style', 'link', 'meta', 'br', 'hr',
  ]);

  // Agar faqat bitta so'z bo'lsa (id/class yo'q), faqat haqiqiy HTML teg bo'lgandagina kengaytirish
  if (rawTag && !rawId && rawClasses.length === 0 && !allowedBareTags.has(rawTag)) {
    return null;
  }

  const tag = rawTag || 'div';
  const attrs: string[] = [];
  if (rawId) attrs.push(`id="${rawId}"`);
  if (rawClasses.length > 0) attrs.push(`class="${rawClasses.join(' ')}"`);
  const attrStr = attrs.length > 0 ? ' ' + attrs.join(' ') : '';

  if (VOID_HTML_TAGS.has(tag)) {
    const snippet = `<${tag}${attrStr} />`;
    return { snippet, cursorOffset: snippet.length };
  }

  const openTag = `<${tag}${attrStr}>`;
  const snippet = `${openTag}</${tag}>`;
  return { snippet, cursorOffset: openTag.length };
}

function expandJsShortcut(token: string): { snippet: string; cursorOffset: number } | null {
  const jsMap: Record<string, { snippet: string; cursorOffset: number }> = {
    clg: {
      snippet: 'console.log();',
      cursorOffset: 'console.log('.length,
    },
    dom: {
      snippet: "document.addEventListener('DOMContentLoaded', () => {\n  \n});",
      cursorOffset: "document.addEventListener('DOMContentLoaded', () => {\n  ".length,
    },
    gebi: {
      snippet: "document.getElementById('')",
      cursorOffset: "document.getElementById('".length,
    },
    qs: {
      snippet: "document.querySelector('')",
      cursorOffset: "document.querySelector('".length,
    },
    qsa: {
      snippet: "document.querySelectorAll('')",
      cursorOffset: "document.querySelectorAll('".length,
    },
    ael: {
      snippet: "addEventListener('click', (e) => {\n  \n});",
      cursorOffset: "addEventListener('click', (e) => {\n  ".length,
    },
    fn: {
      snippet: 'function name() {\n  \n}',
      cursorOffset: 'function '.length,
    },
    afn: {
      snippet: 'async function name() {\n  \n}',
      cursorOffset: 'async function '.length,
    },
    tryc: {
      snippet: 'try {\n  \n} catch (err) {\n  console.error(err);\n}',
      cursorOffset: 'try {\n  '.length,
    },
    forof: {
      snippet: 'for (const item of items) {\n  \n}',
      cursorOffset: 'for (const item of items) {\n  '.length,
    },
    fetchj: {
      snippet: "const res = await fetch('');\nconst data = await res.json();",
      cursorOffset: "const res = await fetch('".length,
    },
    lsget: {
      snippet: "JSON.parse(localStorage.getItem('') || 'null')",
      cursorOffset: "JSON.parse(localStorage.getItem('".length,
    },
    lsset: {
      snippet: "localStorage.setItem('', JSON.stringify());",
      cursorOffset: "localStorage.setItem('".length,
    },
    map: {
      snippet: '.map((item) => )',
      cursorOffset: '.map((item) => '.length,
    },
    filter: {
      snippet: '.filter((item) => )',
      cursorOffset: '.filter((item) => '.length,
    },
  };
  return jsMap[token] || null;
}

function expandCssShortcut(token: string): { snippet: string; cursorOffset: number } | null {
  const cssMap: Record<string, { snippet: string; cursorOffset: number }> = {
    flexc: {
      snippet: 'display: flex;\n  align-items: center;\n  justify-content: center;',
      cursorOffset: 'display: flex;\n  align-items: center;\n  justify-content: center;'.length,
    },
    grid2: {
      snippet: 'display: grid;\n  grid-template-columns: repeat(2, 1fr);\n  gap: 16px;',
      cursorOffset: 'display: grid;\n  grid-template-columns: repeat(2, 1fr);\n  gap: 16px;'.length,
    },
    reset: {
      snippet: '* {\n  box-sizing: border-box;\n  margin: 0;\n  padding: 0;\n}',
      cursorOffset: '* {\n  box-sizing: border-box;\n  margin: 0;\n  padding: 0;\n}'.length,
    },
    card: {
      snippet: 'background: rgba(255, 255, 255, 0.04);\n  border: 1px solid rgba(255, 255, 255, 0.09);\n  border-radius: 14px;\n  padding: 20px;',
      cursorOffset: 'background: rgba(255, 255, 255, 0.04);\n  border: 1px solid rgba(255, 255, 255, 0.09);\n  border-radius: 14px;\n  padding: 20px;'.length,
    },
    media: {
      snippet: '@media (max-width: 768px) {\n  \n}',
      cursorOffset: '@media (max-width: 768px) {\n  '.length,
    },
    vars: {
      snippet: ':root {\n  --bg: #090d16;\n  --surface: #111827;\n  --accent: #6366f1;\n  --text: #f8fafc;\n}',
      cursorOffset: ':root {\n  --bg: #090d16;\n  --surface: #111827;\n  --accent: #6366f1;\n  --text: #f8fafc;\n}'.length,
    },
  };
  return cssMap[token] || null;
}

/**
 * Tab bosilganda Emmet / JS / CSS qisqartmalarini kengaytiradi; mos kelmasa 2 ta probel qo'shadi.
 */
export function expandEditorTabShortcut(
  value: string,
  selectionStart: number,
  selectionEnd: number,
  fileName: string,
  projectTitle = 'Web Loyiha',
): EditorEditResult {
  if (selectionStart !== selectionEnd) {
    const nextVal = value.slice(0, selectionStart) + '  ' + value.slice(selectionEnd);
    return {
      value: nextVal,
      selectionStart: selectionStart + 2,
      selectionEnd: selectionStart + 2,
    };
  }

  const before = value.slice(0, selectionStart);
  const after = value.slice(selectionEnd);

  const lineStart = before.lastIndexOf('\n') + 1;
  const currentLineBefore = before.slice(lineStart);
  const indentMatch = currentLineBefore.match(/^(\s*)/);
  const indent = indentMatch ? indentMatch[1] : '';

  const tokenMatch = currentLineBefore.match(/(?:^|\s)(!|[a-zA-Z#.][a-zA-Z0-9_.:#>*+\[\]={}&/?%"'-]*)$/);
  if (tokenMatch) {
    const token = tokenMatch[1];
    const tokenStart = selectionStart - token.length;
    const ext = fileName.toLowerCase();

    let expanded: { snippet: string; cursorOffset: number } | null = null;
    if (ext.endsWith('.html') || ext.endsWith('.htm')) {
      expanded = expandEmmetToken(token, projectTitle);
    } else if (
      ext.endsWith('.js') ||
      ext.endsWith('.mjs') ||
      ext.endsWith('.cjs') ||
      ext.endsWith('.ts') ||
      ext.endsWith('.jsx') ||
      ext.endsWith('.tsx')
    ) {
      expanded = expandJsShortcut(token);
    } else if (ext.endsWith('.css') || ext.endsWith('.scss')) {
      expanded = expandCssShortcut(token);
    }

    if (expanded) {
      // Ko'p qatorli snippetlarda joriy satr boshidagi indentni keyingi qatorlarga ham qo'llash
      const lines = expanded.snippet.split('\n');
      const indentedSnippet = lines
        .map((ln, idx) => (idx === 0 ? ln : indent + ln))
        .join('\n');

      // Kursorni indented snippet bo'yicha hisoblash
      const prefixUpToCursor = expanded.snippet.slice(0, expanded.cursorOffset);
      const newlineCountBeforeCursor = (prefixUpToCursor.match(/\n/g) || []).length;
      const adjustedCursor = tokenStart + expanded.cursorOffset + newlineCountBeforeCursor * indent.length;

      const nextVal = value.slice(0, tokenStart) + indentedSnippet + after;
      return {
        value: nextVal,
        selectionStart: adjustedCursor,
        selectionEnd: adjustedCursor,
      };
    }
  }

  const nextVal = before + '  ' + after;
  return {
    value: nextVal,
    selectionStart: selectionStart + 2,
    selectionEnd: selectionStart + 2,
  };
}

/**
 * HTML da '>' yozilganda tegni avtomatik yopadi hamda (), {}, [], "", '' juftliklarini boshqaradi.
 */
export function handleEditorAutoCloseKey(
  value: string,
  selectionStart: number,
  selectionEnd: number,
  key: string,
  fileName: string,
): EditorEditResult | null {
  if (selectionStart !== selectionEnd) {
    return null;
  }

  const before = value.slice(0, selectionStart);
  const after = value.slice(selectionEnd);
  const ext = fileName.toLowerCase();

  const isHtmlLike = ext.endsWith('.html') || ext.endsWith('.htm');

  // HTML ochilgan tegni '>' bosilganda avtomatik yopish: <div class="a"> -> <div class="a"></div>
  if (key === '>' && isHtmlLike) {
    const openTagMatch = before.match(/<([a-zA-Z][a-zA-Z0-9-]*)(?:\s[^<>]*)?$/);
    if (openTagMatch && !before.endsWith('/')) {
      const tagName = openTagMatch[1].toLowerCase();
      if (!VOID_HTML_TAGS.has(tagName) && !before.endsWith('</' + tagName)) {
        const closing = `</${openTagMatch[1]}>`;
        const nextVal = before + '>' + closing + after;
        return {
          value: nextVal,
          selectionStart: selectionStart + 1,
          selectionEnd: selectionStart + 1,
        };
      }
    }
    return null;
  }

  // Juft qavs va qo'shtirnoqlarni boshqarish
  const pairs: Record<string, string> = {
    '(': ')',
    '{': '}',
    '[': ']',
    '"': '"',
    "'": "'",
  };

  if (pairs[key]) {
    if (key === '{' && isHtmlLike && /[a-zA-Z0-9_.\-#>*\]]$/.test(before)) {
      return null;
    }
    // Agar foydalanuvchi allaqachon o'sha yopuvchi qo'shtirnoq ustida bo'lsa, ustidan sakrab o'tish
    if ((key === '"' || key === "'") && after.startsWith(key)) {
      return {
        value,
        selectionStart: selectionStart + 1,
        selectionEnd: selectionStart + 1,
      };
    }
    // So'z ichida (masalan o'zbekcha tutuq belgisi o'g'il) apostrof bo'lsa, juftlamaslik
    if (key === "'" && /[a-zA-Z0-9_]$/.test(before)) {
      return null;
    }
    if (after === '' || /^[\s)\]},;>]/.test(after)) {
      const closeChar = pairs[key];
      const nextVal = before + key + closeChar + after;
      return {
        value: nextVal,
        selectionStart: selectionStart + 1,
        selectionEnd: selectionStart + 1,
      };
    }
  }

  if ((key === ')' || key === '}' || key === ']') && after.startsWith(key)) {
    return {
      value,
      selectionStart: selectionStart + 1,
      selectionEnd: selectionStart + 1,
    };
  }

  return null;
}

/**
 * Enter bosilganda >|< yoki {|} orasini aqlli indentatsiya qiladi hamda joriy satr indentini saqlaydi.
 */
export function handleEditorEnterKey(
  value: string,
  selectionStart: number,
  selectionEnd: number,
): EditorEditResult {
  const before = value.slice(0, selectionStart);
  const after = value.slice(selectionEnd);

  const lineStart = before.lastIndexOf('\n') + 1;
  const currentLineBefore = before.slice(lineStart);
  const indentMatch = currentLineBefore.match(/^(\s*)/);
  const indent = indentMatch ? indentMatch[1] : '';

  const betweenHtmlTags = /<[a-zA-Z][^>]*>\s*$/.test(currentLineBefore) && /^\s*<\/[a-zA-Z][^>]*>/.test(after);
  const betweenBraces = /\{\s*$/.test(currentLineBefore) && /^\s*\}/.test(after);

  if (betweenHtmlTags || betweenBraces) {
    const innerIndent = indent + '  ';
    const insertion = `\n${innerIndent}\n${indent}`;
    const cursorPos = selectionStart + 1 + innerIndent.length;
    return {
      value: before + insertion + after,
      selectionStart: cursorPos,
      selectionEnd: cursorPos,
    };
  }

  const extraIndent = /\{\s*$/.test(currentLineBefore) ? '  ' : '';
  const insertion = `\n${indent}${extraIndent}`;
  const cursorPos = selectionStart + insertion.length;
  return {
    value: before + insertion + after,
    selectionStart: cursorPos,
    selectionEnd: cursorPos,
  };
}

/**
 * Kod muharriridagi HTML, CSS, JS yoki JSON faylni toza 2-probel indentatsiyaga keltiradi.
 */
export function formatWorkspaceCode(code: string, fileName: string): string {
  const raw = code || '';
  if (!raw.trim()) return raw;
  const ext = fileName.toLowerCase();

  if (ext.endsWith('.json')) {
    try {
      return JSON.stringify(JSON.parse(raw), null, 2) + '\n';
    } catch {
      return raw;
    }
  }

  if (ext.endsWith('.html') || ext.endsWith('.htm')) {
    const lines = raw.split('\n').map((l) => l.trim()).filter((l, i, arr) => l !== '' || (i > 0 && arr[i - 1] !== ''));
    let depth = 0;
    const out: string[] = [];
    for (const ln of lines) {
      if (!ln) {
        out.push('');
        continue;
      }
      const isCloseFirst = /^<\/[a-zA-Z]/.test(ln);
      if (isCloseFirst) {
        depth = Math.max(0, depth - 1);
      }
      out.push('  '.repeat(depth) + ln);

      const openMatches = ln.match(/<([a-zA-Z][a-zA-Z0-9-]*)(\s[^>]*)?>/g) || [];
      const closeMatches = ln.match(/<\/([a-zA-Z][a-zA-Z0-9-]*)\s*>/g) || [];
      let net = 0;
      for (const om of openMatches) {
        const tagM = om.match(/^<([a-zA-Z][a-zA-Z0-9-]*)/);
        const tag = tagM ? tagM[1].toLowerCase() : '';
        if (!om.endsWith('/>') && tag && !VOID_HTML_TAGS.has(tag)) {
          net += 1;
        }
      }
      net -= closeMatches.length;
      if (isCloseFirst) {
        depth = Math.max(0, depth + net + 1);
      } else {
        depth = Math.max(0, depth + net);
      }
    }
    return out.join('\n');
  }

  if (
    ext.endsWith('.css') ||
    ext.endsWith('.scss') ||
    ext.endsWith('.js') ||
    ext.endsWith('.mjs') ||
    ext.endsWith('.cjs') ||
    ext.endsWith('.ts') ||
    ext.endsWith('.jsx') ||
    ext.endsWith('.tsx')
  ) {
    const lines = raw.split('\n').map((l) => l.trim());
    let depth = 0;
    let inBlockComment = false;
    const out: string[] = [];
    for (let i = 0; i < lines.length; i++) {
      const ln = lines[i];
      if (!ln) {
        if (out.length > 0 && out[out.length - 1] !== '') out.push('');
        continue;
      }
      const leadingClose = !inBlockComment && /^[}\])]/.test(ln);
      if (leadingClose) {
        depth = Math.max(0, depth - 1);
      }
      out.push('  '.repeat(depth) + ln);

      // Strip strings, // comments, and multi-line /* ... */ comments before counting braces
      let codePart = '';
      let k = 0;
      while (k < ln.length) {
        if (inBlockComment) {
          const endIdx = ln.indexOf('*/', k);
          if (endIdx === -1) {
            k = ln.length;
          } else {
            inBlockComment = false;
            k = endIdx + 2;
          }
          continue;
        }
        const ch = ln[k];
        if (ch === '/' && ln[k + 1] === '/') {
          break;
        }
        if (ch === '/' && ln[k + 1] === '*') {
          const endIdx = ln.indexOf('*/', k + 2);
          if (endIdx === -1) {
            inBlockComment = true;
            break;
          }
          k = endIdx + 2;
          continue;
        }
        if (ch === '"' || ch === "'" || ch === '`') {
          const q = ch;
          k++;
          while (k < ln.length) {
            if (ln[k] === '\\' && k + 1 < ln.length) {
              k += 2;
              continue;
            }
            if (ln[k] === q) {
              k++;
              break;
            }
            k++;
          }
          continue;
        }
        codePart += ch;
        k++;
      }

      const opens = (codePart.match(/\{/g) || []).length;
      const closes = (codePart.match(/\}/g) || []).length;
      const delta = opens - closes;
      if (leadingClose) {
        depth = Math.max(0, depth + delta + 1);
      } else {
        depth = Math.max(0, depth + delta);
      }
    }
    return out.join('\n').replace(/\n+$/, '\n');
  }

  return raw;
}
