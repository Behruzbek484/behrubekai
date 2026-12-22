"""
Loyihalar ish muhiti uchun modulli kontekst, patch va DOM sinxronizatsiya dvigateli.
Qwen3.5-4B model CPU da tezroq va aniqroq ishlashi uchun:
1. Selektiv fayl konteksti (faqat so'rovga tegishli fayllarni to'liq beradi, qolganlarining xaritasini beradi).
2. SEARCH/REPLACE patch qo'llash (katta fayllarni to'liq qayta yozmasdan tahrirlash).
3. Ko'p faylli qo'llab-quvvatlash (HTML, CSS/SCSS, JS/TS/JSX/TSX, Python, SQL, CSV, JSON, YAML, SVG va h.k.).
4. HTML <-> JS/TS/JSX DOM ID va inline onclick + JS sintaksis tekshiruvi.
"""

from __future__ import annotations

import difflib
import os
import py_compile
import re
import shutil
import subprocess
import tempfile
from typing import Any, Dict, List, Optional, Tuple


SAFE_PROJECT_SEGMENT_RE = re.compile(r"^[a-zA-Z0-9_\-\.]+$")
SAFE_PROJECT_EXT_PATTERN = (
    r"html|htm|css|scss|js|mjs|cjs|ts|tsx|jsx|json|py|md|txt|svg|xml|yaml|yml|toml|csv|sql|sh|graphql"
)
SAFE_PROJECT_EXT_RE = re.compile(rf"\.(?:{SAFE_PROJECT_EXT_PATTERN})$", re.IGNORECASE)

LARGE_EXISTING_FILE_LINES = 80
LARGE_EXISTING_FILE_CHARS = 2800


def is_large_existing_file(body: Optional[str]) -> bool:
    """Mavjud fayl to'liq overwrite himoyasiga tushishini aniqlaydi (>=80 qator yoki >=2800 belgi)."""
    if not isinstance(body, str) or not body.strip():
        return False
    return len(body.splitlines()) >= LARGE_EXISTING_FILE_LINES or len(body) >= LARGE_EXISTING_FILE_CHARS



def normalize_project_filename(raw_name: str) -> Optional[str]:
    cleaned = (raw_name or "").strip().replace("\\", "/")
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    cleaned = cleaned.lstrip("/")
    if not cleaned or "//" in cleaned or ".." in cleaned:
        return None
    parts = cleaned.split("/")
    if len(parts) > 5:
        return None
    for part in parts:
        if not part or part in (".", "..") or part.startswith(".") or not SAFE_PROJECT_SEGMENT_RE.match(part):
            return None
    if not SAFE_PROJECT_EXT_RE.search(parts[-1]):
        return None
    return "/".join(parts)


_LEADING_FENCE_LINE_RE = re.compile(r"^[ \t]*```[a-zA-Z0-9_+-.:/]*[ \t]*\r?\n")
_TRAILING_FENCE_LINE_RE = re.compile(r"(?:\r?\n[ \t]*```[ \t]*$|[ \t]+```[ \t]*$|(?<=[\}>;])\s*```[ \t]*$)")


def strip_outer_markdown_fences(
    code: str,
    *,
    filename: str = "",
    final: bool = True,
) -> str:
    """
    `<file path="...">...</file>` ichida model tasodifan yozib yuborgan tashqi markdown
    kod blok belgilarini (` ```html `, oxiridagi `</html> ``` ` yoki ` ``` `) tozalaydi.
    """
    text = (code or "").strip("\r\n")
    if not text:
        return ""
    if filename.lower().endswith(".md"):
        return text.strip()

    stripped_leading = False
    m_open = _LEADING_FENCE_LINE_RE.match(text)
    if m_open:
        text = text[m_open.end():]
        stripped_leading = True

    if final:
        if stripped_leading:
            text = re.sub(r"\s*```[ \t]*$", "", text)
        elif text.count("```") % 2 == 1 and _TRAILING_FENCE_LINE_RE.search(text):
            text = _TRAILING_FENCE_LINE_RE.sub("", text)

    return text.strip()


_FILE_TOKEN_RE = re.compile(
    rf"(?:^|[\s`\"'*(\[:])([a-zA-Z0-9_\-\./]+\.(?:{SAFE_PROJECT_EXT_PATTERN}))(?=$|[\s`\"'*)\]:,;])",
    re.IGNORECASE,
)


def extract_filename_from_context(preceding_text: str, code_body: str) -> Optional[str]:
    """
    Kod blokining 1-qatoridagi izohdan (// app.js, # main.py, /* style.css */, <!-- index.html -->)
    yoki blokdan darhol oldingi sarlavha satridan (`src/utils.js`, **app.js**:) fayl nomini aniqlaydi.
    """
    first_line = (code_body.splitlines()[0].strip() if code_body else "")
    if first_line and first_line.startswith(("//", "/*", "#", "<!--")):
        m_comment = _FILE_TOKEN_RE.search(first_line)
        if m_comment:
            norm = normalize_project_filename(m_comment.group(1))
            if norm:
                return norm

    if preceding_text:
        tail_lines = [ln.strip() for ln in preceding_text.splitlines() if ln.strip()][-2:]
        for ln in reversed(tail_lines):
            if len(ln) <= 120:
                m_head = _FILE_TOKEN_RE.search(ln)
                if m_head:
                    norm = normalize_project_filename(m_head.group(1))
                    if norm:
                        return norm
    return None


def _strip_html_comments(html_text: str) -> str:
    return re.sub(r"<!--[\s\S]*?-->", "", html_text or "")


def _strip_js_comments(js_text: str) -> str:
    if not js_text:
        return ""
    pattern = re.compile(
        r"(\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*'|`(?:\\.|[^`\\])*`)|(/\*[\s\S]*?\*/|//[^\n]*)",
        re.MULTILINE,
    )
    return pattern.sub(lambda m: m.group(1) if m.group(1) is not None else "", js_text)


def validate_html_js_dom_sync(files_map: Dict[str, str]) -> Dict[str, Any]:
    """
    HTML fayllaridagi id="..." atributlari bilan barcha JS/MJS/TS/TSX/JSX fayllaridagi
    getElementById / querySelector('#...') murojaatlarini izohlarni tozalagan holda solishtiradi.
    JS/JSX ichida dinamik yaratilgan id='...' elementlarini yolg'on xato (false positive) deb olmaydi.
    Test fayllari (*.test.* / *.spec.*) DOM tekshiruvidan chiqarib tashlanadi.
    """
    html_texts = [
        _strip_html_comments(content)
        for fname, content in files_map.items()
        if fname.lower().endswith((".html", ".htm")) and isinstance(content, str) and content.strip()
    ]
    html_text = "\n".join(html_texts)

    script_exts = (".js", ".mjs", ".cjs", ".ts", ".tsx", ".jsx")
    test_suffixes = tuple(f".test{ext}" for ext in script_exts) + tuple(f".spec{ext}" for ext in script_exts)

    js_texts = [
        _strip_js_comments(content)
        for fname, content in files_map.items()
        if fname.lower().endswith(script_exts)
        and not fname.lower().endswith(test_suffixes)
        and isinstance(content, str)
        and content.strip()
    ]
    combined_js = "\n".join(js_texts)

    html_ids = set(re.findall(r"""\bid\s*=\s*["']([a-zA-Z0-9_\-]+)["']""", html_text))

    # JS/JSX/TSX ichida dinamik HTML string, JSX prop yoki DOM API orqali yaratilgan ID lar
    dynamic_js_ids = set(re.findall(r"""\bid\s*=\s*(?:\{\s*)?["'`]([a-zA-Z0-9_\-]+)["'`]""", combined_js))
    dynamic_js_ids.update(
        re.findall(r"""\.id\s*=\s*["']([a-zA-Z0-9_\-]+)["']""", combined_js)
    )
    dynamic_js_ids.update(
        re.findall(r"""setAttribute\(\s*["']id["']\s*,\s*["']([a-zA-Z0-9_\-]+)["']\s*\)""", combined_js)
    )

    referenced_ids: List[str] = []
    for pat in (
        r"""getElementById\(\s*["']([a-zA-Z0-9_\-]+)["']\s*\)""",
        r"""querySelector(?:All)?\(\s*["']#([a-zA-Z0-9_\-]+)["']\s*\)""",
    ):
        for found_id in re.findall(pat, combined_js):
            if found_id not in referenced_ids:
                referenced_ids.append(found_id)

    known_ids = html_ids | dynamic_js_ids
    missing_ids = [rid for rid in referenced_ids if rid not in known_ids]

    return {
        "ok": len(missing_ids) == 0,
        "html_ids": sorted(html_ids),
        "js_ids": referenced_ids,
        "missing_ids": missing_ids,
    }


_INLINE_JS_BUILTINS = frozenset({
    "if", "for", "while", "switch", "catch", "function", "return", "typeof", "void",
    "delete", "new", "throw", "try", "await", "yield", "import", "super", "this",
    "alert", "confirm", "prompt", "console", "math", "number", "string", "boolean",
    "array", "object", "json", "date", "parseint", "parsefloat", "isnan", "isfinite",
    "settimeout", "cleartimeout", "setinterval", "clearinterval", "requestanimationframe",
    "fetch", "eval", "encodeuricomponent", "decodeuricomponent", "encodeuri", "decodeuri",
    "event", "window", "document", "history", "location", "navigator", "localstorage",
    "sessionstorage", "preventdefault", "stoppropagation",
})

_HTML_INLINE_EVENT_RE = re.compile(
    r"""\bon(?:click|dblclick|change|input|submit|keydown|keyup|keypress|mousedown|mouseup|mouseover|mouseout|focus|blur|load|reset|select)\s*=\s*(?:"([^"]*)"|'([^']*)')""",
    re.IGNORECASE,
)
_INLINE_SCRIPT_BLOCK_RE = re.compile(
    r"<script\b([^>]*)>([\s\S]*?)</script>",
    re.IGNORECASE,
)


def _check_js_snippet_syntax_with_line(js_code: str, is_module: bool = False) -> Tuple[Optional[str], int]:
    """Node.js mavjud bo'lsa, JS kodi sintaksisini tekshirib (xato matni, nisbiy qator) qaytaradi."""
    if not js_code or not js_code.strip():
        return None, 1
    node_bin = shutil.which("node")
    if not node_bin:
        return None, 1
    suffix = ".mjs" if is_module else ".js"
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile("w", suffix=suffix, encoding="utf-8", delete=False) as tmp:
            tmp.write(js_code)
            tmp_path = tmp.name
        proc = subprocess.run(
            [node_bin, "--check", tmp_path],
            capture_output=True,
            text=True,
            timeout=3,
        )
        if proc.returncode != 0:
            raw_err = proc.stderr or proc.stdout or ""
            rel_line = 1
            m_line = re.search(rf"{re.escape(os.path.basename(tmp_path))}:(\d+)", raw_err)
            if not m_line:
                m_line = re.search(r":(\d+)\b", raw_err)
            if m_line:
                try:
                    rel_line = max(1, int(m_line.group(1)))
                except ValueError:
                    rel_line = 1
            err_lines = [ln.strip() for ln in raw_err.splitlines() if ln.strip()]
            cleaned_lines = [ln for ln in err_lines if tmp_path not in ln][:3]
            msg = " | ".join(cleaned_lines) if cleaned_lines else "JavaScript sintaksis xatosi"
            return msg, rel_line
    except Exception:
        return None, 1
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
    return None, 1


def _check_js_snippet_syntax(js_code: str, is_module: bool = False) -> Optional[str]:
    """Node.js mavjud bo'lsa, JS kodi sintaksisini tezkor tekshiradi."""
    msg, _ = _check_js_snippet_syntax_with_line(js_code, is_module=is_module)
    return msg


def validate_html_onclick_and_js(files_map: Dict[str, str]) -> Dict[str, Any]:
    """
    3-BOSQICH Auto-Check:
    1) HTML fayllaridagi inline `onclick="..."` (va boshqa `on*=` hodisa) funksiyalari
       `<script>` bloklari yoki `.js/.ts/.jsx/.tsx` fayllari ichida e'lon qilinganini tekshiradi.
    2) Inline `<script>` bloklari va `.js/.mjs/.cjs` fayllarining JS sintaksisini tekshiradi.
    """
    missing_handlers: List[Dict[str, Any]] = []
    js_syntax_errors: List[Dict[str, Any]] = []

    inline_scripts: List[Tuple[str, str]] = []
    called_handlers: List[Tuple[str, str, int]] = []  # (fname, func_name, line)

    for fname, content in sorted(files_map.items()):
        if not isinstance(content, str) or not content.strip():
            continue
        low = fname.lower()
        if low.endswith((".html", ".htm")):
            cleaned_html = _strip_html_comments(content)
            for sm in _INLINE_SCRIPT_BLOCK_RE.finditer(cleaned_html):
                attrs = (sm.group(1) or "").lower()
                if re.search(r"""\bsrc\s*=""", attrs):
                    continue
                type_m = re.search(r"""\btype\s*=\s*["']([^"']+)["']""", attrs)
                if type_m:
                    stype = type_m.group(1).strip().lower()
                    if stype not in ("text/javascript", "application/javascript", "module", ""):
                        continue
                    is_mod = stype == "module"
                else:
                    is_mod = False
                body = sm.group(2) or ""
                if body.strip():
                    inline_scripts.append((fname, body))
                    body_offset = sm.start(2)
                    script_start_line = cleaned_html[:body_offset].count("\n") + 1
                    syn_err, rel_line = _check_js_snippet_syntax_with_line(body, is_module=is_mod)
                    if syn_err:
                        actual_line = max(1, script_start_line + rel_line - 1)
                        js_syntax_errors.append({
                            "file": fname,
                            "line": actual_line,
                            "message": f"{fname}:{actual_line} ichidagi <script> JS sintaksis xatosi: {syn_err}",
                        })

            # Inline event handlerlardagi funksiya chaqiruvlarini yig'amiz
            html_without_scripts = _INLINE_SCRIPT_BLOCK_RE.sub(
                lambda m: "\n" * m.group(0).count("\n"),
                cleaned_html,
            )
            for em in _HTML_INLINE_EVENT_RE.finditer(html_without_scripts):
                ev_line = html_without_scripts[:em.start()].count("\n") + 1
                expr = em.group(1) if em.group(1) is not None else (em.group(2) or "")
                expr_clean = _strip_js_comments(expr)
                # String literallar ichidagi matnni e'tiborsiz qoldiramiz
                expr_no_strings = re.sub(r"""(["'`])(?:\\.|(?!\1).)*\1""", " ", expr_clean)
                for fn_m in re.finditer(r"""(?<![.\w$])([A-Za-z_$][A-Za-z0-9_$]*)\s*\(""", expr_no_strings):
                    fn_name = fn_m.group(1)
                    if fn_name.lower() in _INLINE_JS_BUILTINS:
                        continue
                    called_handlers.append((fname, fn_name, ev_line))
        elif low.endswith((".js", ".mjs", ".cjs")) and not low.endswith((".test.js", ".spec.js")):
            syn_err, rel_line = _check_js_snippet_syntax_with_line(content, is_module=low.endswith(".mjs"))
            if syn_err:
                js_syntax_errors.append({
                    "file": fname,
                    "line": rel_line,
                    "message": f"{fname}:{rel_line} JS sintaksis xatosi: {syn_err}",
                })

    script_exts = (".js", ".mjs", ".cjs", ".ts", ".tsx", ".jsx")
    test_suffixes = tuple(f".test{ext}" for ext in script_exts) + tuple(f".spec{ext}" for ext in script_exts)
    all_js_sources: List[str] = [_strip_js_comments(body) for _, body in inline_scripts]
    for fname, content in files_map.items():
        if not isinstance(content, str) or not content.strip():
            continue
        low = fname.lower()
        if low.endswith(script_exts) and not low.endswith(test_suffixes):
            all_js_sources.append(_strip_js_comments(content))

    combined_js = "\n".join(all_js_sources)
    declared_funcs: set = set()
    for pat in (
        r"""\b(?:async\s+)?function\s*\*?\s*([A-Za-z_$][A-Za-z0-9_$]*)\s*\(""",
        r"""\b(?:const|let|var)\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*=\s*(?:async\s+)?(?:function\b|\([^)]*\)\s*=>|[A-Za-z_$][A-Za-z0-9_$]*\s*=>)""",
        r"""\b(?:window|globalThis|self)\.([A-Za-z_$][A-Za-z0-9_$]*)\s*=""",
        r"""(?:^|[;\n])\s*([A-Za-z_$][A-Za-z0-9_$]*)\s*=\s*(?:async\s+)?(?:function\b|\([^)]*\)\s*=>)""",
    ):
        declared_funcs.update(re.findall(pat, combined_js))

    seen_missing = set()
    for html_file, fn_name, ev_line in called_handlers:
        if fn_name not in declared_funcs and (html_file, fn_name) not in seen_missing:
            seen_missing.add((html_file, fn_name))
            missing_handlers.append({
                "file": html_file,
                "function": fn_name,
                "line": ev_line,
                "message": (
                    f"{html_file}:{ev_line} da chaqirilgan `{fn_name}()` funksiyasi <script> yoki JS fayllar ichida "
                    "e'lon qilinmagan (ReferenceError xavfi)."
                ),
            })

    return {
        "ok": len(missing_handlers) == 0 and len(js_syntax_errors) == 0,
        "missing_handlers": missing_handlers,
        "js_syntax_errors": js_syntax_errors,
        "declared_functions": sorted(declared_funcs),
    }


_HTML_LOCAL_REF_RE = re.compile(
    r"""<(script|link|img|source)\b[^>]*?\b(src|href)\s*=\s*(?:"([^"]+)"|'([^']+)')""",
    re.IGNORECASE,
)


def validate_html_local_assets(files_map: Dict[str, str]) -> List[Dict[str, Any]]:
    """
    HTML fayllaridagi lokal `src` / `href` havolalari (script, link, img, source)
    loyiha fayllari (`files_map`) ichida haqiqatan mavjudligini tekshiradi.
    Tashqi URL (`http://`, `https://`, `//`, `data:`, `blob:`, `#`, `mailto:`) larni o'tkazib yuboradi.
    """
    diagnostics: List[Dict[str, Any]] = []
    if not files_map:
        return diagnostics

    existing_norm = {
        (normalize_project_filename(k) or k.strip().lstrip("./").lstrip("/")).lower()
        for k in files_map.keys()
    }
    seen_missing: set = set()

    for fname, content in sorted(files_map.items()):
        if not isinstance(content, str) or not content.strip():
            continue
        if not fname.lower().endswith((".html", ".htm")):
            continue
        base_dir = os.path.dirname(fname.replace("\\", "/"))
        cleaned_html = _strip_html_comments(content)
        for m in _HTML_LOCAL_REF_RE.finditer(cleaned_html):
            tag_name = (m.group(1) or "").lower()
            attr_name = (m.group(2) or "").lower()
            raw_ref = (m.group(3) if m.group(3) is not None else (m.group(4) or "")).strip()
            if not raw_ref:
                continue
            low_ref = raw_ref.lower()
            if low_ref.startswith((
                "http://", "https://", "//", "data:", "blob:", "mailto:", "tel:", "javascript:", "#",
            )):
                continue
            if "${" in raw_ref or "{{" in raw_ref:
                continue
            # Query va hash qismini olib tashlaymiz
            ref_path = raw_ref.split("?", 1)[0].split("#", 1)[0].strip()
            if not ref_path:
                continue
            # Faqat haqiqiy lokal faylga o'xshash (kengaytmali) havolalarni tekshiramiz
            if "." not in os.path.basename(ref_path):
                continue
            # Favicon bo'lmasa ko'p web-ilovalarda ixtiyoriy bo'ladi — uni yolg'on xato qilmaymiz
            if tag_name == "link" and os.path.basename(ref_path).lower() in ("favicon.ico", "favicon.png", "favicon.svg"):
                continue

            if ref_path.startswith("/"):
                candidate = ref_path.lstrip("/")
            elif base_dir:
                candidate = os.path.normpath(os.path.join(base_dir, ref_path)).replace("\\", "/")
            else:
                candidate = ref_path
            while candidate.startswith("./"):
                candidate = candidate[2:]
            candidate_norm = (normalize_project_filename(candidate) or candidate).lower()

            if candidate_norm not in existing_norm:
                line_num = cleaned_html[: m.start()].count("\n") + 1
                key = (fname, candidate_norm)
                if key not in seen_missing:
                    seen_missing.add(key)
                    diagnostics.append({
                        "file": fname,
                        "line": line_num,
                        "column": 1,
                        "severity": "error",
                        "source": "ASSET",
                        "message": f"{fname} ichida ko'rsatilgan lokal `{attr_name}=\"{raw_ref}\"` fayli loyihada topilmadi.",
                    })
    return diagnostics


def validate_python_files_py_compile(files_map: Dict[str, str]) -> List[Dict[str, Any]]:
    """Loyihadagi barcha `.py` fayllarini `py_compile` orqali sintaksisga tekshiradi."""
    diagnostics: List[Dict[str, Any]] = []
    if not files_map:
        return diagnostics

    for fname, content in sorted(files_map.items()):
        if not isinstance(content, str) or not content.strip():
            continue
        if not fname.lower().endswith(".py"):
            continue
        tmp_path = None
        cfile_path = None
        try:
            with tempfile.NamedTemporaryFile("w", suffix=".py", encoding="utf-8", delete=False) as tmp:
                tmp.write(content)
                tmp_path = tmp.name
            cfile_path = tmp_path + "c"
            py_compile.compile(tmp_path, cfile=cfile_path, dfile=fname, doraise=True)
        except py_compile.PyCompileError as exc:
            line_no = 1
            err_msg = str(exc.msg or exc)
            if isinstance(exc.exc_value, SyntaxError):
                line_no = int(exc.exc_value.lineno or 1)
                err_msg = f"SyntaxError: {exc.exc_value.msg}"
            diagnostics.append({
                "file": fname,
                "line": line_no,
                "column": 1,
                "severity": "error",
                "source": "PY_COMPILE",
                "message": f"{fname}:{line_no} Python sintaksis xatosi — {err_msg}",
            })
        except Exception:
            pass
        finally:
            for p in (tmp_path, cfile_path):
                if p and os.path.exists(p):
                    try:
                        os.unlink(p)
                    except OSError:
                        pass
    return diagnostics


_ESM_RELATIVE_IMPORT_RE = re.compile(
    r"""^\s*import\s+(?:(type)\s+)?(?:(\*\s+as\s+[A-Za-z_$][\w$]*)|([A-Za-z_$][\w$]*)(?:\s*,\s*\{([^}]*)\})?|\{([^}]*)\})?\s*(?:from\s+)?["'](\.\.?/[^"']+)["']""",
    re.MULTILINE,
)
_CJS_RELATIVE_REQUIRE_RE = re.compile(
    r"""\brequire\(\s*["'](\.\.?/[^"']+)["']\s*\)""",
)


def _resolve_relative_module_path(
    importer_path: str,
    rel_spec: str,
    existing_norm_map: Dict[str, str],
) -> Optional[str]:
    spec_clean = (rel_spec or "").split("?", 1)[0].split("#", 1)[0].strip()
    if not spec_clean:
        return None
    base_dir = os.path.dirname(importer_path.replace("\\", "/"))
    joined = os.path.normpath(os.path.join(base_dir, spec_clean)).replace("\\", "/")
    while joined.startswith("./"):
        joined = joined[2:]
    joined_low = joined.lower()
    if joined_low in existing_norm_map:
        return existing_norm_map[joined_low]
    exts = (".js", ".mjs", ".cjs", ".ts", ".tsx", ".jsx", ".json")
    for ext in exts:
        cand = (joined + ext).lower()
        if cand in existing_norm_map:
            return existing_norm_map[cand]
    for ext in (".js", ".mjs", ".ts", ".tsx", ".jsx"):
        cand = (joined + "/index" + ext).lower()
        if cand in existing_norm_map:
            return existing_norm_map[cand]
    return None


def _extract_exported_symbols(module_body: str) -> Tuple[set[str], bool]:
    """
    Modul eksport qilgan barcha nomlarni (`export function/const/class/type/{...}/default`)
    va wildcard (`export * from ...`) mavjudligini qaytaradi.
    """
    cleaned = _strip_js_comments(module_body or "")
    exports: set[str] = set()
    has_wildcard = bool(re.search(r"^\s*export\s+\*\s+from\s+", cleaned, re.MULTILINE))
    if re.search(r"\bexport\s+default\b", cleaned):
        exports.add("default")
    for pat in (
        r"\bexport\s+(?:async\s+)?function\s*\*?\s*([A-Za-z_$][\w$]*)",
        r"\bexport\s+(?:const|let|var|class|interface|type|enum)\s+([A-Za-z_$][\w$]*)",
    ):
        exports.update(re.findall(pat, cleaned))
    for blk in re.findall(r"\bexport\s*\{([^}]*)\}", cleaned):
        for part in blk.split(","):
            item = part.strip()
            if not item:
                continue
            if re.search(r"\s+as\s+", item):
                alias = re.split(r"\s+as\s+", item, maxsplit=1)[1].strip()
                if alias:
                    exports.add(alias)
            else:
                exports.add(item)
    return exports, has_wildcard


def validate_esm_import_export_contracts(files_map: Dict[str, str]) -> List[Dict[str, Any]]:
    """
    Cross-file ESM/Require shartnoma tekshiruvi:
    - Nisbiy (`./`, `../`) import ko'rsatgan fayl loyihada mavjudligini tekshiradi.
    - `import { a, b } from './mod'` dagi nomlar maqsad modulda haqiqatan `export` qilinganini tekshiradi.
    """
    diagnostics: List[Dict[str, Any]] = []
    if not files_map:
        return diagnostics

    existing_norm_map: Dict[str, str] = {}
    for k, v in files_map.items():
        if not isinstance(v, str):
            continue
        norm_k = normalize_project_filename(k) or k.strip().lstrip("./").lstrip("/")
        existing_norm_map[norm_k.lower()] = k

    script_exts = (".js", ".mjs", ".cjs", ".ts", ".tsx", ".jsx")
    test_suffixes = tuple(f".test{ext}" for ext in script_exts) + tuple(f".spec{ext}" for ext in script_exts)
    seen_diags: set = set()

    for fname, content in sorted(files_map.items()):
        if not isinstance(content, str) or not content.strip():
            continue
        low = fname.lower()
        if not low.endswith(script_exts) or low.endswith(test_suffixes):
            continue
        cleaned = _strip_js_comments(content)

        for m in _ESM_RELATIVE_IMPORT_RE.finditer(cleaned):
            is_type_only = bool(m.group(1))
            named_block = m.group(4) or m.group(5) or ""
            rel_spec = (m.group(6) or "").strip()
            if not rel_spec:
                continue
            line_num = cleaned[: m.start()].count("\n") + 1
            target_key = _resolve_relative_module_path(fname, rel_spec, existing_norm_map)
            if not target_key:
                key = (fname, "missing_mod", rel_spec)
                if key not in seen_diags:
                    seen_diags.add(key)
                    diagnostics.append({
                        "file": fname,
                        "line": line_num,
                        "column": 1,
                        "severity": "error",
                        "source": "IMPORT",
                        "message": f"{fname}:{line_num} — '{rel_spec}' nisbiy moduli loyihada topilmadi.",
                    })
                continue

            if target_key.lower().endswith((".css", ".scss", ".json", ".svg")) or is_type_only:
                continue
            if named_block.strip():
                target_body = files_map.get(target_key) or ""
                if "export" in target_body:
                    target_exports, has_wildcard = _extract_exported_symbols(target_body)
                    if not has_wildcard and target_exports:
                        for raw_sym in named_block.split(","):
                            tok = raw_sym.strip()
                            if not tok:
                                continue
                            tok = re.sub(r"^type\s+", "", tok).strip()
                            imported_name = re.split(r"\s+as\s+", tok, maxsplit=1)[0].strip()
                            if imported_name and imported_name not in target_exports:
                                key = (fname, "missing_sym", target_key, imported_name)
                                if key not in seen_diags:
                                    seen_diags.add(key)
                                    diagnostics.append({
                                        "file": fname,
                                        "line": line_num,
                                        "column": 1,
                                        "severity": "error",
                                        "source": "IMPORT",
                                        "message": f"{fname}:{line_num} — '{target_key}' modulidan import qilingan `{imported_name}` eksport qilinmagan.",
                                    })

        for m_req in _CJS_RELATIVE_REQUIRE_RE.finditer(cleaned):
            rel_spec = (m_req.group(1) or "").strip()
            if not rel_spec:
                continue
            line_num = cleaned[: m_req.start()].count("\n") + 1
            if not _resolve_relative_module_path(fname, rel_spec, existing_norm_map):
                key = (fname, "missing_mod", rel_spec)
                if key not in seen_diags:
                    seen_diags.add(key)
                    diagnostics.append({
                        "file": fname,
                        "line": line_num,
                        "column": 1,
                        "severity": "error",
                        "source": "IMPORT",
                        "message": f"{fname}:{line_num} — require('{rel_spec}') fayli loyihada topilmadi.",
                    })

    return diagnostics


def validate_ts_jsx_syntax_in_workspace(files_map: Dict[str, str]) -> List[Dict[str, Any]]:
    """Loyihadagi `.ts`, `.tsx`, `.jsx` fayllarini transpile/sintaksis tekshiruvidan o'tkazadi."""
    diagnostics: List[Dict[str, Any]] = []
    if not files_map:
        return diagnostics
    try:
        from code_verifier import _transpile_typescript
    except Exception:
        return diagnostics

    for fname, content in sorted(files_map.items()):
        if not isinstance(content, str) or not content.strip():
            continue
        low = fname.lower()
        if not low.endswith((".ts", ".tsx", ".jsx")) or low.endswith((".test.ts", ".test.tsx", ".spec.ts", ".spec.tsx")):
            continue
        loader = "tsx" if low.endswith(".tsx") else ("jsx" if low.endswith(".jsx") else "ts")
        ok_ts, _, err_ts, line_ts, _ = _transpile_typescript(content, timeout_sec=1.5, loader=loader)
        if not ok_ts:
            diagnostics.append({
                "file": fname,
                "line": int(line_ts or 1),
                "column": 1,
                "severity": "error",
                "source": "TS",
                "message": f"{fname}:{int(line_ts or 1)} TypeScript/JSX sintaksis xatosi — {err_ts}",
            })
    return diagnostics


def validate_css_syntax_in_workspace(files_map: Dict[str, str]) -> List[Dict[str, Any]]:
    """CSS/SCSS fayllarida yopilmagan izoh (`/*`) va muvozanatsiz `{`/`}` qavslarni aniqlaydi."""
    diagnostics: List[Dict[str, Any]] = []
    for fname, content in sorted(files_map.items()):
        if not isinstance(content, str) or not content.strip():
            continue
        if not fname.lower().endswith((".css", ".scss")):
            continue
        no_strings = re.sub(r"""(["'])(?:\\.|(?!\1).)*\1""", " ", content)
        no_comments = re.sub(r"/\*[\s\S]*?\*/", "", no_strings)
        if "/*" in no_comments:
            ln = no_comments[: no_comments.find("/*")].count("\n") + 1
            diagnostics.append({
                "file": fname,
                "line": ln,
                "column": 1,
                "severity": "error",
                "source": "CSS",
                "message": f"{fname}:{ln} — yopilmagan CSS izoh (`/* ... */`).",
            })
            continue
        depth = 0
        err_line: Optional[int] = None
        for idx, ch in enumerate(no_comments):
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth < 0:
                    err_line = no_comments[:idx].count("\n") + 1
                    break
        if err_line is not None or depth != 0:
            ln = err_line or max(1, len(content.splitlines()))
            diagnostics.append({
                "file": fname,
                "line": ln,
                "column": 1,
                "severity": "error",
                "source": "CSS",
                "message": f"{fname}:{ln} — CSS qavslari (`{{` / `}}`) muvozanatsiz.",
            })
    return diagnostics


def validate_workspace_auto_check(files_map: Dict[str, str]) -> Dict[str, Any]:
    """
    3-BOSQICH & P0 Yagona Avto-Tekshiruv:
    1) `validate_html_onclick_and_js` (inline hodisalar + `node --check` JS sintaksisi)
    2) `.ts`/`.tsx`/`.jsx` TypeScript/JSX sintaksis tekshiruvi
    3) `.css`/`.scss` qavs va izoh tekshiruvi
    4) Python fayllari uchun `py_compile`
    5) HTML ichidagi lokal `src`/`href` fayllar mavjudligi
    6) Cross-file ESM `import`/`export` va `require` shartnoma tekshiruvi
    7) HTML <-> JS DOM ID sinxronizatsiyasi
    """
    diagnostics: List[Dict[str, Any]] = []

    onclick_res = validate_html_onclick_and_js(files_map)
    for mh in onclick_res.get("missing_handlers") or []:
        diagnostics.append({
            "file": mh.get("file", "index.html"),
            "line": int(mh.get("line") or 1),
            "column": 1,
            "severity": "error",
            "source": "ONCLICK",
            "message": mh.get("message", "Inline onclick funksiyasi topilmadi."),
        })
    for se in onclick_res.get("js_syntax_errors") or []:
        diagnostics.append({
            "file": se.get("file", "app.js"),
            "line": int(se.get("line") or 1),
            "column": 1,
            "severity": "error",
            "source": "JS",
            "message": se.get("message", "JavaScript sintaksis xatosi."),
        })

    diagnostics.extend(validate_ts_jsx_syntax_in_workspace(files_map))
    diagnostics.extend(validate_css_syntax_in_workspace(files_map))
    diagnostics.extend(validate_python_files_py_compile(files_map))
    diagnostics.extend(validate_html_local_assets(files_map))
    diagnostics.extend(validate_esm_import_export_contracts(files_map))

    dom_res = validate_html_js_dom_sync(files_map)
    if not dom_res.get("ok") and dom_res.get("missing_ids"):
        for mid in dom_res["missing_ids"][:6]:
            diagnostics.append({
                "file": "index.html",
                "line": 1,
                "column": 1,
                "severity": "error",
                "source": "DOM",
                "message": f"JS da chaqirilgan '#{mid}' ID HTML fayllarida topilmadi.",
            })

    has_blocking_prior_err = any(
        d.get("severity") == "error"
        and d.get("source") in ("ONCLICK", "JS", "TS", "JSX", "Struktura", "IMPORT", "ASSET", "Python")
        for d in diagnostics
    )
    if not has_blocking_prior_err and (files_map.get("index.html") or "").strip():
        try:
            from code_verifier import verify_web_project_dom_runtime
            dom_rt = verify_web_project_dom_runtime(files_map)
            for derr in dom_rt.get("errors") or []:
                diagnostics.append({
                    "file": str(derr.get("file") or "app.js"),
                    "line": int(derr.get("line") or 1),
                    "column": 1,
                    "severity": "error",
                    "source": "DOM Runtime",
                    "message": str(derr.get("message") or "Brauzer DOM runtime xatosi"),
                })
        except Exception:
            pass

    errors = [d for d in diagnostics if d.get("severity") == "error"]
    return {
        "ok": len(errors) == 0,
        "diagnostics": diagnostics,
        "errors": errors,
    }


def extract_relevant_file_lines(
    content: str,
    search_text: str = "",
    *,
    radius: int = 4,
    max_lines: int = 24,
) -> str:
    """
    `patch` mos kelmaganda faylning eng yaqin qatorlarini (qator raqami bilan) qaytaradi,
    toki model taxmin qilmasdan darhol aniq `search`/`replace` yubora olsin.
    """
    lines = (content or "").splitlines()
    if not lines:
        return "(bo'sh fayl)"

    search_lines = [ln.strip() for ln in (search_text or "").splitlines() if ln.strip()]
    anchor_tokens: List[str] = []
    for sl in search_lines[:3]:
        for tok in re.findall(r"[A-Za-z0-9_#.\-]{3,}", sl.lower()):
            if tok not in anchor_tokens:
                anchor_tokens.append(tok)
            if len(anchor_tokens) >= 6:
                break

    best_indices: List[int] = []
    if anchor_tokens:
        scored: List[Tuple[int, int]] = []
        for idx, ln in enumerate(lines):
            low_ln = ln.lower()
            score = sum(1 for tok in anchor_tokens if tok in low_ln)
            if score > 0:
                scored.append((score, idx))
        scored.sort(key=lambda item: (-item[0], item[1]))
        if scored:
            center = scored[0][1]
            start_i = max(0, center - radius)
            end_i = min(len(lines), center + radius + max(4, len(search_lines)))
            best_indices = list(range(start_i, min(end_i, start_i + max_lines)))

    if not best_indices:
        best_indices = list(range(0, min(len(lines), max_lines)))

    return "\n".join(f"  {i + 1}: {lines[i][:140]}" for i in best_indices)


def _apply_replace_with_indent(
    orig_lines: List[str],
    start_idx: int,
    span_len: int,
    replace_chunk: str,
    preserve_trailing_nl: bool,
) -> str:
    leading_ws = ""
    if 0 <= start_idx < len(orig_lines):
        first_orig = orig_lines[start_idx]
        ws_m = re.match(r"^(\s*)", first_orig)
        rep_lines_raw = replace_chunk.splitlines()
        if ws_m and rep_lines_raw and not rep_lines_raw[0].startswith((" ", "\t")):
            leading_ws = ws_m.group(1)
    rep_lines = replace_chunk.splitlines()
    if leading_ws:
        rep_lines = [(leading_ws + rl if rl.strip() else rl) for rl in rep_lines]
    updated_lines = orig_lines[:start_idx] + rep_lines + orig_lines[start_idx + span_len :]
    out = "\n".join(updated_lines)
    if preserve_trailing_nl and not out.endswith("\n"):
        out += "\n"
    return out


def _find_fuzzy_anchored_block(
    orig_lines: List[str],
    search_chunk: str,
) -> Optional[Tuple[int, int]]:
    """
    4B model `SEARCH` blokida bo'sh qator, chekinish (indentation) yoki 1-2 belgidan sal adashganda
    anchor va normalized block similarity (`difflib.SequenceMatcher >= 0.84`) orqali xavfsiz mos joyni topadi.
    Noaniq/dublikat moslikda None qaytaradi.
    """
    raw_search_lines = search_chunk.splitlines()
    norm_search_lines = [re.sub(r"\s+", " ", ln.strip()) for ln in raw_search_lines if ln.strip()]
    if len(norm_search_lines) < 2 or len(search_chunk.strip()) < 18:
        return None
    if len(orig_lines) > 2500:
        return None

    search_norm_str = "\n".join(norm_search_lines)
    first_anchor = norm_search_lines[0]
    last_anchor = norm_search_lines[-1]
    n_raw = len(raw_search_lines)
    min_win = max(1, min(len(norm_search_lines), n_raw - 2))
    max_win = min(len(orig_lines), n_raw + 2)

    norm_orig = [re.sub(r"\s+", " ", ln.strip()) for ln in orig_lines]
    candidates: List[Tuple[float, int, int]] = []

    for i in range(len(orig_lines)):
        if not norm_orig[i]:
            continue
        head_sim = difflib.SequenceMatcher(None, norm_orig[i], first_anchor).ratio()
        if head_sim < 0.65 and first_anchor[:12] not in norm_orig[i]:
            continue
        for win in range(min_win, max_win + 1):
            end_i = i + win
            if end_i > len(orig_lines):
                break
            cand_nonempty = [norm_orig[k] for k in range(i, end_i) if norm_orig[k]]
            if not cand_nonempty:
                continue
            tail_sim = difflib.SequenceMatcher(None, cand_nonempty[-1], last_anchor).ratio()
            cand_str = "\n".join(cand_nonempty)
            blk_sim = difflib.SequenceMatcher(None, cand_str, search_norm_str).ratio()
            # Bo'shliq/izoh biroz siljiganda bosh va oxirgi qator mosligiga kichik qo'shimcha ball
            score = blk_sim * 0.85 + ((head_sim + tail_sim) * 0.5) * 0.15
            if blk_sim >= 0.82 and score >= 0.84:
                candidates.append((score, i, win))

    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0], reverse=True)
    best_score, best_i, best_win = candidates[0]

    # Bir-birini kesmaydigan ikkinchi eng yaxshi kandidat bilan aniqlik farqini tekshirish
    for alt_score, alt_i, alt_win in candidates[1:]:
        overlaps = not (alt_i + alt_win <= best_i or alt_i >= best_i + best_win)
        if overlaps:
            continue
        gap = best_score - alt_score
        if gap < 0.04 or (best_score < 0.94 and gap < 0.06):
            return None
        break
    return best_i, best_win


def apply_line_range_edit(
    original: str,
    start_line: int,
    end_line: int,
    replacement: str,
) -> Tuple[str, bool, str]:
    """
    1-indeksli qator oralig'i (`start_line..end_line`, inclusive) bo'yicha deterministik tahrir.
    """
    if original is None:
        return "", False, "Fayl mavjud emas."
    norm_orig = original.replace("\r\n", "\n").replace("\r", "\n")
    orig_lines = norm_orig.splitlines()
    total = len(orig_lines)
    if total == 0:
        out = (replacement or "").replace("\r\n", "\n")
        return out, True, "OK"
    s = int(start_line)
    e = int(end_line)
    if s < 1 or e < s or s > total:
        return original, False, f"Noto'g'ri qator oralig'i: {s}-{e} (jami {total} qator)."
    e_clamped = min(total, e)
    rep_lines = (replacement or "").replace("\r\n", "\n").replace("\r", "\n").splitlines()
    updated = orig_lines[: s - 1] + rep_lines + orig_lines[e_clamped:]
    out = "\n".join(updated)
    if norm_orig.endswith("\n") and out and not out.endswith("\n"):
        out += "\n"
    return out, True, "OK"


def apply_search_replace_patches(
    original: str,
    patch_text: str,
    error_out: Optional[Dict[str, str]] = None,
) -> Tuple[str, bool, int]:
    """
    <<<<<<< SEARCH
    ...
    =======
    ...
    >>>>>>> REPLACE
    formatidagi patch bloklarini mavjud kodga xavfsiz va atomik qo'llaydi:
    1) Aniq matn mosligi (exact — faqat yagona moslik bo'lsa)
    2) Bo'shliq/indentation e'tiborsiz qatorma-qator moslik (faqat yagona moslik bo'lsa)
    3) Tolerant Anchor + Fuzzy blok mosligi (difflib >= 0.84, noaniq bo'lsa rad etadi)
    Bir nechta joyga mos keladigan (ambiguous/duplicate) yoki topilmagan patchda fayl o'zgarishsiz qoladi.
    """
    if not original or not patch_text:
        if error_out is not None:
            error_out["reason"] = "invalid_patch"
            error_out["message"] = "Asl fayl yoki patch matni bo'sh."
        return original, False, 0

    normalized_orig = original.replace("\r\n", "\n").replace("\r", "\n")
    normalized_patch = patch_text.replace("\r\n", "\n").replace("\r", "\n")

    block_re = re.compile(
        r"<{5,9}\s*SEARCH\s*\n([\s\S]*?)\n={5,9}\s*\n([\s\S]*?)\n>{5,9}\s*REPLACE",
        re.MULTILINE,
    )
    matches = list(block_re.finditer(normalized_patch))
    if not matches:
        if error_out is not None:
            error_out["reason"] = "invalid_patch"
            error_out["message"] = "Yaroqli SEARCH/REPLACE bloki topilmadi."
        return original, False, 0

    current = normalized_orig
    applied_count = 0
    preserve_nl = normalized_orig.endswith("\n")

    for m in matches:
        search_chunk = m.group(1)
        replace_chunk = m.group(2)

        if not search_chunk or not search_chunk.strip():
            if error_out is not None:
                error_out["reason"] = "invalid_patch"
                error_out["message"] = "SEARCH bloki bo'sh bo'lishi mumkin emas."
            return original, False, 0

        # 1-daraja: Aniq substring mosligi (dublikat/ambiguous bo'lsa darhol rad etiladi)
        exact_count = current.count(search_chunk)
        if exact_count > 1:
            if error_out is not None:
                error_out["reason"] = "ambiguous_search"
                error_out["message"] = (
                    f"SEARCH bloki faylda {exact_count} marta takrorlangan (noaniq). "
                    "Atrofdagi noyob qatorlarni ham qo'shib aniqroq yozing."
                )
            return original, False, 0
        if exact_count == 1:
            current = current.replace(search_chunk, replace_chunk, 1)
            applied_count += 1
            continue

        # 2-daraja: Bo'sh joy (indentation / trailing spaces) farq qilganda qatorma-qator moslashtirish
        orig_lines = current.splitlines()
        search_lines = [ln.strip() for ln in search_chunk.splitlines()]
        matched_tier2 = False
        if search_lines and any(search_lines):
            n = len(search_lines)
            tier2_hits = [
                i
                for i in range(0, len(orig_lines) - n + 1)
                if [orig_lines[i + k].strip() for k in range(n)] == search_lines
            ]
            if len(tier2_hits) > 1:
                if error_out is not None:
                    error_out["reason"] = "ambiguous_search"
                    error_out["message"] = (
                        f"SEARCH bloki faylda {len(tier2_hits)} ta o'xshash joyda topildi (noaniq). "
                        "Atrofdagi noyob qatorlarni ham qo'shing."
                    )
                return original, False, 0
            if len(tier2_hits) == 1:
                current = _apply_replace_with_indent(orig_lines, tier2_hits[0], n, replace_chunk, preserve_nl)
                applied_count += 1
                matched_tier2 = True
        if matched_tier2:
            continue

        # 3-daraja: Tolerant Anchor + Fuzzy blok moslashtirish (noaniq/dublikat bo'lsa None qaytaradi)
        fuzzy_hit = _find_fuzzy_anchored_block(orig_lines, search_chunk)
        if fuzzy_hit is not None:
            f_start, f_win = fuzzy_hit
            current = _apply_replace_with_indent(orig_lines, f_start, f_win, replace_chunk, preserve_nl)
            applied_count += 1
            continue

        # Atomik kafolat: birorta patch bloki mos kelmasa yoki noaniq bo'lsa fayl o'zgarishsiz qoladi
        if error_out is not None and "reason" not in error_out:
            error_out["reason"] = "search_mismatch"
            error_out["message"] = "SEARCH bloki fayl tarkibiga aniq mos kelmadi."
        return original, False, 0

    if applied_count == 0:
        if error_out is not None and "reason" not in error_out:
            error_out["reason"] = "search_mismatch"
            error_out["message"] = "SEARCH bloki fayl tarkibiga mos kelmadi."
        return original, False, 0
    return current, True, applied_count


_HTML_CLASS_ATTR_RE = re.compile(r"""\bclass\s*=\s*(?:"([^"]*)"|'([^']*)')""", re.IGNORECASE)
_HTML_LINK_SCRIPT_REF_RE = re.compile(
    r"""<(script|link)\b([^>]*?)\b(src|href)\s*=\s*(?:"([^"]+)"|'([^']+)')([^>]*)>""",
    re.IGNORECASE,
)


def _extract_html_linked_assets_and_classes(files_map: Dict[str, str]) -> Dict[str, Any]:
    """
    HTML fayllaridagi lokal `<script src="...">`, `<link href="...">` havolalari
    hamda `class="..."` nomlarini ajratadi va hali yaratilmagan bog'langan fayllarni aniqlaydi.
    """
    existing_norm = {
        (normalize_project_filename(k) or k.strip().lstrip("./").lstrip("/")).lower()
        for k, v in files_map.items()
        if isinstance(v, str) and v.strip()
    }
    linked_files: List[str] = []
    linked_js: List[str] = []
    linked_css: List[str] = []
    missing_linked: List[str] = []
    html_classes: List[str] = []

    for fname, content in sorted(files_map.items()):
        if not isinstance(content, str) or not content.strip():
            continue
        if not fname.lower().endswith((".html", ".htm")):
            continue
        base_dir = os.path.dirname(fname.replace("\\", "/"))
        cleaned_html = _strip_html_comments(content)

        for m in _HTML_LINK_SCRIPT_REF_RE.finditer(cleaned_html):
            tag_name = (m.group(1) or "").lower()
            attr_name = (m.group(3) or "").lower()
            raw_ref = (m.group(4) if m.group(4) is not None else (m.group(5) or "")).strip()
            attrs_all = f"{m.group(2) or ''} {m.group(6) or ''}".lower()
            if not raw_ref:
                continue
            low_ref = raw_ref.lower()
            if low_ref.startswith((
                "http://", "https://", "//", "data:", "blob:", "mailto:", "tel:", "javascript:", "#",
            )) or "${" in raw_ref or "{{" in raw_ref:
                continue
            ref_path = raw_ref.split("?", 1)[0].split("#", 1)[0].strip()
            if not ref_path or "." not in os.path.basename(ref_path):
                continue

            if tag_name == "script" and attr_name == "src":
                is_js_ref = True
                is_css_ref = False
            elif tag_name == "link" and attr_name == "href":
                is_stylesheet = bool(re.search(r"""\brel\s*=\s*["'][^"']*stylesheet[^"']*["']""", attrs_all))
                if not is_stylesheet and not ref_path.lower().endswith((".css", ".scss")):
                    continue
                is_js_ref = False
                is_css_ref = True
            else:
                continue

            if ref_path.startswith("/"):
                candidate = ref_path.lstrip("/")
            elif base_dir:
                candidate = os.path.normpath(os.path.join(base_dir, ref_path)).replace("\\", "/")
            else:
                candidate = ref_path
            while candidate.startswith("./"):
                candidate = candidate[2:]
            norm_cand = normalize_project_filename(candidate) or candidate

            if norm_cand not in linked_files:
                linked_files.append(norm_cand)
            if is_js_ref and norm_cand not in linked_js:
                linked_js.append(norm_cand)
            if is_css_ref and norm_cand not in linked_css:
                linked_css.append(norm_cand)
            if norm_cand.lower() not in existing_norm and norm_cand not in missing_linked:
                missing_linked.append(norm_cand)

        for cm in _HTML_CLASS_ATTR_RE.finditer(cleaned_html):
            cls_raw = cm.group(1) if cm.group(1) is not None else (cm.group(2) or "")
            for tok in cls_raw.split():
                tok_c = tok.strip()
                if re.match(r"^[a-zA-Z][a-zA-Z0-9_-]{1,36}$", tok_c) and tok_c not in html_classes:
                    html_classes.append(tok_c)

    return {
        "linked_files": linked_files,
        "linked_js": linked_js,
        "linked_css": linked_css,
        "missing_linked": missing_linked,
        "html_classes": html_classes,
    }


def extract_symbol_line_spans(fname: str, body: str, max_items: int = 18) -> List[str]:
    """
    Fayldagi funksiya, klass, eksport, HTML ID va CSS selektorlarni aniq qator
    raqamlari (`L12-45: function renderBoard`) bilan ajratadi (Symbol-First indekslash).
    """
    low = (fname or "").lower()
    lines = (body or "").splitlines()
    total_lines = len(lines)
    if total_lines == 0:
        return []
    entries: List[str] = []

    def _add(item: str) -> None:
        cleaned = item.strip()
        if cleaned and cleaned not in entries and len(entries) < max_items:
            entries.append(cleaned)

    def _find_js_block_end(start_idx: int) -> int:
        depth = 0
        opened = False
        limit_i = min(total_lines, start_idx + 180)
        for j in range(start_idx, limit_i):
            ln_raw = lines[j]
            # Oddiy qavslar balansi (katta fayllarda tezkor taxminiy diapazon)
            for ch in ln_raw:
                if ch == "{":
                    depth += 1
                    opened = True
                elif ch == "}":
                    depth -= 1
                    if opened and depth <= 0:
                        return j + 1
        return min(total_lines, start_idx + 1)

    if low.endswith((".js", ".ts", ".jsx", ".tsx", ".mjs", ".cjs")):
        pats = (
            re.compile(r"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?function\s+([a-zA-Z0-9_$]+)\s*\("),
            re.compile(r"^\s*(?:export\s+)?(?:const|let|var)\s+([a-zA-Z0-9_$]+)(?:\s*:\s*[^=;\n]+)?\s*=\s*(?:async\s*)?(?:\([^)]*\)|[a-zA-Z0-9_$]+)(?:\s*:\s*[^=;\n]+)?\s*=>"),
            re.compile(r"^\s*(?:export\s+)?(?:default\s+)?class\s+([a-zA-Z0-9_$]+)\b"),
            re.compile(r"^\s*(?:export\s+)?(?:interface|type)\s+([a-zA-Z0-9_$]+)\b"),
        )
        for idx, ln in enumerate(lines):
            for pat in pats:
                m = pat.match(ln)
                if m:
                    sym = m.group(1)
                    s_ln = idx + 1
                    e_ln = _find_js_block_end(idx) if "{" in ln or (idx + 1 < total_lines and "{" in lines[idx + 1]) else s_ln
                    span = f"L{s_ln}-{e_ln}" if e_ln > s_ln else f"L{s_ln}"
                    _add(f"{span}:{sym}")
                    break
    elif low.endswith(".py"):
        py_pat = re.compile(r"^(\s*)(?:async\s+def|def|class)\s+([a-zA-Z0-9_]+)\b")
        for idx, ln in enumerate(lines):
            m = py_pat.match(ln)
            if m:
                base_indent = len(m.group(1))
                s_ln = idx + 1
                e_ln = s_ln
                for j in range(idx + 1, min(total_lines, idx + 180)):
                    nxt = lines[j]
                    if nxt.strip() and not nxt.lstrip().startswith("#") and (len(nxt) - len(nxt.lstrip(" "))) <= base_indent:
                        break
                    if nxt.strip():
                        e_ln = j + 1
                span = f"L{s_ln}-{e_ln}" if e_ln > s_ln else f"L{s_ln}"
                _add(f"{span}:{m.group(2)}")
    elif low.endswith((".html", ".htm")):
        id_pat = re.compile(r'\bid\s*=\s*["\']([a-zA-Z0-9_-]{2,32})["\']')
        for idx, ln in enumerate(lines):
            for m in id_pat.finditer(ln):
                _add(f"L{idx + 1}:#{m.group(1)}")
    elif low.endswith((".css", ".scss")):
        sel_pat = re.compile(r"^\s*(:root|[.#@][a-zA-Z][a-zA-Z0-9_-]{1,36})\s*[,{:]")
        for idx, ln in enumerate(lines):
            m = sel_pat.match(ln)
            if m:
                _add(f"L{idx + 1}:{m.group(1)}")
    return entries


def _extract_file_outline_markers(fname: str, body: str, max_items: int = 8) -> List[str]:
    """Fayl turi bo'yicha asosiy teg, selektor, funksiya yoki sarlavhalarni ixcham ajratadi."""
    low = (fname or "").lower()
    markers: List[str] = []

    def _add(item: str) -> None:
        cleaned = item.strip()
        if cleaned and cleaned not in markers and len(markers) < max_items:
            markers.append(cleaned)

    if low.endswith((".html", ".htm")):
        for tag in re.findall(r"<(header|nav|main|section|article|aside|footer|form|canvas|table|dialog)\b", body, re.IGNORECASE):
            _add(f"<{tag.lower()}>")
        for hid in re.findall(r'\bid\s*=\s*["\']([a-zA-Z0-9_-]{2,32})["\']', body):
            _add(f"#{hid}")
        html_links = _extract_html_linked_assets_and_classes({fname: body})
        for lpath in html_links["linked_files"]:
            _add(lpath)
    elif low.endswith((".css", ".scss")):
        for kf in re.findall(r"@keyframes\s+([a-zA-Z0-9_-]{2,32})", body):
            _add(f"@keyframes {kf}")
        for sel in re.findall(r"(?:^|\n)\s*(:root|[.#][a-zA-Z][a-zA-Z0-9_-]{1,28})\s*[,{:]", body):
            _add(sel)
    elif low.endswith((".js", ".ts", ".jsx", ".tsx", ".mjs", ".cjs")):
        for span_sym in extract_symbol_line_spans(fname, body, max_items=max_items):
            _add(span_sym)
    elif low.endswith(".py"):
        for span_sym in extract_symbol_line_spans(fname, body, max_items=max_items):
            _add(span_sym)
    elif low.endswith(".sql"):
        for tbl in re.findall(r"CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?([a-zA-Z0-9_\"`]+)", body, re.IGNORECASE):
            _add(f"TABLE {tbl}")
    elif low.endswith(".md"):
        for heading in re.findall(r"^\s*#{1,3}\s+(.{2,48})$", body, re.MULTILINE):
            _add(heading)
    elif low.endswith(".json"):
        for key in re.findall(r'^\s*"([a-zA-Z0-9_-]{2,32})"\s*:', body, re.MULTILINE):
            _add(key)

    return markers


def format_symbol_first_preview(
    fname: str,
    lang: str,
    raw_body: str,
    limit: int,
    query_low: str = "",
    focus_lines: Optional[List[int]] = None,
) -> str:
    """
    Katta fayllarni (`len > limit`) ko'r-ko'rona boshidan kesish o'rniga:
    1) Simvollar va qator diapazonlari xaritasini (`L12-45:fn`) chiqaradi
    2) Bosh qatorlarni raqam bilan ko'rsatadi
    3) Xato qatorlari (`focus_lines`) yoki so'rov kalit so'zlariga mos bo'limni aniq qator raqami bilan ko'rsatadi.
    """
    body_clean = (raw_body or "").strip()
    if len(body_clean) <= limit:
        return f"{fname}:\n```{lang}:{fname}\n{body_clean}\n```"

    lines = body_clean.splitlines()
    total_ln = len(lines)
    sym_spans = extract_symbol_line_spans(fname, body_clean, max_items=14)
    sym_header = f"[Simvollar xaritasi: {', '.join(sym_spans)}]\n" if sym_spans else ""

    head_budget = max(400, int(limit * 0.45))
    mid_budget = max(400, int(limit * 0.40))

    head_lines_out: List[str] = []
    used_h = 0
    head_end_idx = 0
    for idx, ln in enumerate(lines):
        row = f"{idx + 1}: {ln}"
        if used_h + len(row) + 1 > head_budget and head_lines_out:
            break
        head_lines_out.append(row)
        used_h += len(row) + 1
        head_end_idx = idx + 1

    # So'rovga mos o'rta/oxirgi bo'lakni topish (kod identifikatorlarini ustuvorlash)
    raw_q_tokens = [
        t for t in re.findall(r"[a-z0-9_#.\-]{3,}", (query_low or "").lower())
        if t not in {
            "fayl", "faylni", "faylda", "kod", "kodni", "kodda", "qator", "qatorni",
            "tuzat", "tuzatib", "ozgartir", "o'zgartir", "qosh", "qo'sh", "uchun",
            "bilan", "qanday", "iltimos", "menga", "mening", "loyiha", "loyihada",
            "funksiya", "funksiyani", "funksiyasi", "tekshir", "tekshirib", "bering",
        }
    ]
    q_tokens = sorted(
        dict.fromkeys(raw_q_tokens),
        key=lambda tok: (0 if any(c in tok for c in ("_", "#", ".")) else 1, -len(tok)),
    )[:18]

    mid_lines_out: List[str] = []
    valid_focus = sorted({
        int(ln) for ln in (focus_lines or [])
        if isinstance(ln, (int, float)) and head_end_idx < int(ln) <= total_ln
    })
    if head_end_idx < total_ln:
        if valid_focus:
            used_f = 0
            seen_mid_idx: set[int] = set()
            for fln in valid_focus[:3]:
                w_s = max(head_end_idx, fln - 6)
                w_e = min(total_ln, fln + 5)
                for idx in range(w_s, w_e):
                    if idx in seen_mid_idx:
                        continue
                    row = f"{idx + 1}: {lines[idx]}"
                    if used_f + len(row) + 1 > mid_budget and mid_lines_out:
                        break
                    seen_mid_idx.add(idx)
                    mid_lines_out.append(row)
                    used_f += len(row) + 1
        else:
            target_center: Optional[int] = None
            if q_tokens:
                best_sc = 0
                for idx in range(head_end_idx, total_ln):
                    ln_l = lines[idx].lower()
                    sc = sum(1 for tok in q_tokens if tok in ln_l)
                    if sc > best_sc:
                        best_sc = sc
                        target_center = idx
            if target_center is not None:
                m_start = max(head_end_idx, target_center - 8)
                used_m = 0
                for idx in range(m_start, total_ln):
                    row = f"{idx + 1}: {lines[idx]}"
                    if used_m + len(row) + 1 > mid_budget and mid_lines_out:
                        break
                    mid_lines_out.append(row)
                    used_m += len(row) + 1
            else:
                # So'rov aniq nishon bermasa, fayl oxirgi qatorlarini ko'rsatamiz
                tail_collected: List[str] = []
                used_t = 0
                for idx in range(total_ln - 1, head_end_idx - 1, -1):
                    row = f"{idx + 1}: {lines[idx]}"
                    if used_t + len(row) + 1 > mid_budget and tail_collected:
                        break
                    tail_collected.append(row)
                    used_t += len(row) + 1
                mid_lines_out = list(reversed(tail_collected))

    pieces = ["\n".join(head_lines_out)]
    if mid_lines_out:
        first_mid_ln = int(mid_lines_out[0].split(":", 1)[0])
        if first_mid_ln > head_end_idx + 1:
            pieces.append(
                f"... ({head_end_idx + 1}–{first_mid_ln - 1} qatorlar o'tkazib yuborildi; "
                "yuqoridagi [Simvollar xaritasi] va qator raqamlaridan foydalanib SEARCH/REPLACE qo'llang) ..."
            )
        pieces.append("\n".join(mid_lines_out))

    return (
        f"{fname} (qisqartirilgan — jami {total_ln} qator, Symbol-First kesim):\n"
        + sym_header
        + f"```{lang}:{fname}\n"
        + "\n".join(pieces)
        + "\n```"
    )


def build_project_file_tree_summary(
    files: Dict[str, str],
    active_file: Optional[str] = None,
) -> str:
    """
    Loyihadagi barcha fayllar ro'yxati, qatorlar soni va asosiy teg/funksiya sarlavhalarini
    ixcham daraxt ko'rinishida qaytaradi (model ko'p faylli loyihada fayllarni aralashtirmasligi uchun).
    """
    non_empty = [
        (fn, body)
        for fn, body in sorted(files.items())
        if isinstance(body, str) and body.strip()
    ]
    if not non_empty:
        return ""

    tree_lines = ["[LOYIHA FAYL DARAXTI]"]
    for fn, body in non_empty[:24]:
        line_count = len(body.splitlines())
        flags: List[str] = []
        if active_file and fn == active_file:
            flags.append("faol")
        if line_count >= 80:
            flags.append("80+ qator: SEARCH/REPLACE yoki replace_lines")
        flag_str = f" [{', '.join(flags)}]" if flags else ""
        markers = _extract_file_outline_markers(fn, body, max_items=7)
        marker_str = f" — {', '.join(markers)}" if markers else ""
        tree_lines.append(f"- {fn} ({line_count} qator){flag_str}{marker_str}")
    return "\n".join(tree_lines)


def build_project_dependency_graph(files_map: Dict[str, str]) -> Dict[str, Any]:
    """
    Loyihadagi barcha fayllar orasidagi bog'liqlik grafigini tuzadi:
    - HTML `<script src="...">` va `<link href="...">`
    - JS/TS/JSX/TSX nisbiy `import ... from './...'` va `require('./...')`
    - Python lokal `import mod` / `from mod import ...`
    Qaytaradi:
      `imports`: {file -> [target_files]}
      `imported_by`: {file -> [importer_files]}
      `edges_summary`: ["index.html -> app.js, style.css", "app.js -> utils.js"]
    """
    imports_map: Dict[str, List[str]] = {}
    imported_by_map: Dict[str, List[str]] = {}
    if not files_map:
        return {"imports": imports_map, "imported_by": imported_by_map, "edges_summary": []}

    existing_norm_map: Dict[str, str] = {}
    for k, v in sorted(files_map.items()):
        if not isinstance(v, str) or not v.strip():
            continue
        norm_k = normalize_project_filename(k) or k.strip().lstrip("./").lstrip("/")
        existing_norm_map[norm_k.lower()] = k
        imports_map[k] = []
        imported_by_map[k] = []

    def _add_edge(src: str, dst: str) -> None:
        if not src or not dst or src == dst:
            return
        if dst not in imports_map.setdefault(src, []):
            imports_map[src].append(dst)
        if src not in imported_by_map.setdefault(dst, []):
            imported_by_map[dst].append(src)

    script_exts = (".js", ".mjs", ".cjs", ".ts", ".tsx", ".jsx")
    for fname, body in sorted(files_map.items()):
        if not isinstance(body, str) or not body.strip():
            continue
        low = fname.lower()
        if low.endswith((".html", ".htm")):
            html_links = _extract_html_linked_assets_and_classes({fname: body})
            for lfile in html_links.get("linked_files") or []:
                target = existing_norm_map.get(lfile.lower())
                if target:
                    _add_edge(fname, target)
        elif low.endswith(script_exts):
            cleaned = _strip_js_comments(body)
            for m in _ESM_RELATIVE_IMPORT_RE.finditer(cleaned):
                rel_spec = (m.group(6) or "").strip()
                target = _resolve_relative_module_path(fname, rel_spec, existing_norm_map)
                if target:
                    _add_edge(fname, target)
            for m_req in _CJS_RELATIVE_REQUIRE_RE.finditer(cleaned):
                rel_spec = (m_req.group(1) or "").strip()
                target = _resolve_relative_module_path(fname, rel_spec, existing_norm_map)
                if target:
                    _add_edge(fname, target)
        elif low.endswith(".py"):
            for m_py in re.finditer(r"^\s*(?:from\s+\.?([a-zA-Z0-9_]+)\s+import|import\s+([a-zA-Z0-9_]+))", body, re.MULTILINE):
                mod_name = (m_py.group(1) or m_py.group(2) or "").strip()
                if not mod_name:
                    continue
                cand_py = f"{mod_name}.py".lower()
                if cand_py in existing_norm_map:
                    _add_edge(fname, existing_norm_map[cand_py])

    edges_summary: List[str] = []
    for src, targets in sorted(imports_map.items()):
        if targets:
            edges_summary.append(f"{src} -> {', '.join(targets[:5])}")

    return {
        "imports": imports_map,
        "imported_by": imported_by_map,
        "edges_summary": edges_summary[:10],
    }


def _classify_workspace_focus(query_low: str) -> str:
    """
    So'rov mazmunidan qaysi fayllarga e'tibor berishni aniqlaydi:
    'css' | 'js' | 'html' | 'full'
    """
    css_kw = (
        "rang", "dizayn", "stil", "css", "style.css", "shrift", "font", "padding", "margin",
        "border", "animatsiya", "hover", "tema", "theme", "dark", "light", "layout",
        "flex", "grid", "chiroyli", "bezak", "soya", "shadow", "kenglik", "balandlik",
    )
    js_kw = (
        "hisob", "funksiya", "mantiq", "app.js", "js", "javascript", "xato", "xatolik",
        "ishlamayapti", "click", "bosilganda", "hodisa", "event", "localstorage", "fetch",
        "api", "saqlash", "filtr", "qidiruv", "saralash", "timer", "taymer", "runtime",
        "console", "tekshir", "tuzat",
    )
    html_kw = ("html", "index.html", "tugma qo'sh", "bo'lim qo'sh", "forma", "jadval", "element qo'sh")

    has_css = any(k in query_low for k in css_kw)
    has_js = any(k in query_low for k in js_kw)
    has_html = any(k in query_low for k in html_kw)

    if has_css and not has_js and not has_html:
        return "css"
    if has_js and not has_css and not has_html:
        return "js"
    if has_html and not has_js and not has_css:
        return "html"
    return "full"


def build_selective_workspace_context(
    proj: Optional[Dict[str, Any]],
    query_low: str,
    live_files: Optional[Dict[str, str]] = None,
    active_file: Optional[str] = None,
    *,
    read_only: bool = False,
    error_hints: Optional[List[Tuple[str, int, str]]] = None,
) -> str:
    """
    Joriy Web-loyiha fayllarini selektiv tarzda modelga uzatadi:
    - Avval barcha fayllar, qatorlar soni va asosiy teg/funksiyalar bilan ixcham Fayl daraxtini beradi.
    - To'liq fayl matnini esa birinchi navbatda faol ochiq yoki so'rovda ko'rsatilgan/tahrirlanayotgan
      fayllar hamda ularning bevosita `import`/`export` qo'shnilari uchun beradi.
    - 80+ qatorli mavjud fayllar uchun SEARCH/REPLACE patch ko'rsatmasini aniq beradi.
    """
    if not proj and not live_files:
        return ""

    proj_title = (proj.get("title") if proj else None) or "Web Loyiha"
    desc_raw = ((proj.get("description") if proj else "") or "").strip()
    plan_raw = ((proj.get("plan_markdown") if proj else "") or "").strip()

    files = dict((proj.get("files") if proj else None) or {})
    if live_files:
        for k, v in live_files.items():
            if isinstance(v, str) and v.strip():
                files[k] = v

    html_raw = (files.get("index.html") or "").strip()
    css_raw = (files.get("style.css") or "").strip()
    js_raw = (files.get("app.js") or "").strip()

    extra_non_empty = [
        (extra_name, extra_content)
        for extra_name, extra_content in sorted(files.items())
        if extra_name not in ("index.html", "style.css", "app.js")
        and isinstance(extra_content, str)
        and extra_content.strip()
    ]

    is_boilerplate_or_empty = (
        not extra_non_empty
        and (
            (not html_raw and not css_raw and not js_raw)
            or '<main id="app"></main>' in html_raw
            or "Loyiha karkasi tayyor" in html_raw
            or "interaktiv mantiqiy qismi" in js_raw
        )
    )

    sections = [f"\n\n[JORIY OCHIQ LOYIHA: «{proj_title}»]"]
    if desc_raw:
        sections.append(f"Loyiha maqsadi va tavsifi: {desc_raw}")
    if plan_raw:
        sections.append(f"Loyiha qarorlari va rejasi:\n{plan_raw[:650]}")

    if is_boilerplate_or_empty:
        if read_only:
            sections.append(
                "Loyiha hozircha bo'sh. Foydalanuvchining oxirgi savoliga to'g'ridan-to'g'ri maslahat yoki tushuntirish bilan javob ber (<file> yozma)."
            )
        else:
            sections.append(
                "Loyiha hozircha bo'sh. So'ralgan kodni to'g'ridan-to'g'ri "
                "`<file path=\"index.html\">...to'liq kod...</file>` ichida yoz."
            )
        return "\n".join(sections)

    non_empty_files: Dict[str, str] = {
        fn: body.strip()
        for fn, body in sorted(files.items())
        if isinstance(body, str) and body.strip()
    }

    # 1. Ixcham Fayl daraxti (barcha fayllar ro'yxati, qatorlar soni va asosiy teg/funksiya sarlavhalari)
    file_tree_block = build_project_file_tree_summary(non_empty_files, active_file=active_file)
    if file_tree_block:
        sections.append(file_tree_block)

    dom_sync = validate_html_js_dom_sync(files)
    html_meta = _extract_html_linked_assets_and_classes(non_empty_files)
    dep_graph = build_project_dependency_graph(non_empty_files)

    # Ko'p tilli (JS/TS/Python) aniq simvollar xaritasi (function, typed/untyped arrow const, class, def)
    all_symbols: List[str] = []
    for fn, body in sorted(non_empty_files.items()):
        low_fn = fn.lower()
        if low_fn.endswith((".js", ".ts", ".jsx", ".tsx", ".mjs", ".cjs")):
            for pat in (
                r"\b(?:export\s+)?(?:default\s+)?(?:async\s+)?function\s+([a-zA-Z0-9_$]+)\s*\(",
                r"\b(?:export\s+)?(?:const|let|var)\s+([a-zA-Z0-9_$]+)(?:\s*:\s*[^=;\n]+)?\s*=\s*(?:async\s*)?(?:\([^)]*\)|[a-zA-Z0-9_$]+)(?:\s*:\s*[^=;\n]+)?\s*=>",
                r"\b(?:export\s+)?(?:default\s+)?class\s+([a-zA-Z0-9_$]+)\b",
            ):
                for m in re.findall(pat, body):
                    sym = f"{fn}:{m}" if fn != "app.js" else m
                    if sym not in all_symbols:
                        all_symbols.append(sym)
        elif low_fn.endswith(".py"):
            for pat in (
                r"^\s*(?:async\s+)?def\s+([a-zA-Z0-9_]+)\s*\(",
                r"^\s*class\s+([a-zA-Z0-9_]+)\b",
            ):
                for m in re.findall(pat, body, re.MULTILINE):
                    sym = f"{fn}:{m}"
                    if sym not in all_symbols:
                        all_symbols.append(sym)

    all_css_raw = "\n".join(
        content
        for fn, content in sorted(non_empty_files.items())
        if fn.lower().endswith((".css", ".scss"))
    )
    css_classes = list(dict.fromkeys(re.findall(r"(?:^|[\s,{])\.([a-zA-Z][a-zA-Z0-9_-]{1,28})(?=[\s,{:.])", all_css_raw)))
    extra_html_classes = [c for c in html_meta["html_classes"] if c not in css_classes]
    file_inventory = [
        f"{fn} ({len(content.splitlines())} qator)"
        for fn, content in sorted(non_empty_files.items())
    ]
    contract_parts = [f"Fayllar: {', '.join(file_inventory)}"]
    if html_meta["linked_files"]:
        contract_parts.append("HTML havolalar: " + ", ".join(html_meta["linked_files"][:8]))
    if dep_graph["edges_summary"]:
        contract_parts.append("Bog'liqliklar: " + "; ".join(dep_graph["edges_summary"][:6]))
    if dom_sync["html_ids"]:
        contract_parts.append("HTML ID'lar: " + ", ".join(f"#{i}" for i in dom_sync["html_ids"][:24]))
    if css_classes:
        contract_parts.append("CSS klasslar: " + ", ".join(f".{c}" for c in css_classes[:16]))
    if extra_html_classes:
        contract_parts.append("HTML klasslar: " + ", ".join(f".{c}" for c in extra_html_classes[:16]))
    if all_symbols:
        contract_parts.append("Simvollar: " + ", ".join(all_symbols[:24]))
    sections.append("[Arxitektura xaritasi: " + " | ".join(contract_parts) + "]")

    if html_meta["missing_linked"]:
        sections.append(
            "[Diqqat — index.html havola qilgan, lekin hali yaratilmagan fayllar: "
            + ", ".join(html_meta["missing_linked"][:6])
            + " — yangi JS/CSS fayl qo'shganda AYNAN shu nom(lar)dan foydalan!]"
        )

    if dom_sync["missing_ids"]:
        sections.append(
            "[Diqqat — HTML da topilmagan JS ID'lar: " + ", ".join(f"#{m}" for m in dom_sync["missing_ids"][:6]) + "]"
        )

    error_lines_by_file: Dict[str, List[int]] = {}
    for e_fn, e_ln, _e_msg in (error_hints or []):
        if isinstance(e_fn, str) and e_fn in non_empty_files:
            error_lines_by_file.setdefault(e_fn, []).append(int(e_ln or 1))

    def _preview_slice(fname: str, lang: str, raw_body: str, limit: int) -> str:
        return format_symbol_first_preview(
            fname,
            lang,
            raw_body,
            limit,
            query_low=query_low,
            focus_lines=error_lines_by_file.get(fname),
        )

    ext_lang_map = {
        ".json": "json",
        ".py": "python",
        ".ts": "typescript",
        ".tsx": "tsx",
        ".jsx": "jsx",
        ".js": "javascript",
        ".mjs": "javascript",
        ".cjs": "javascript",
        ".css": "css",
        ".scss": "scss",
        ".html": "html",
        ".htm": "html",
        ".sql": "sql",
        ".yaml": "yaml",
        ".yml": "yaml",
        ".toml": "toml",
        ".csv": "csv",
        ".xml": "xml",
        ".svg": "svg",
        ".md": "markdown",
        ".txt": "text",
        ".sh": "bash",
        ".graphql": "graphql",
    }

    def _lang_for(fname: str) -> str:
        low_f = fname.lower()
        dot_i = low_f.rfind(".")
        return ext_lang_map.get(low_f[dot_i:] if dot_i != -1 else "", "text")

    # 2. Selektiv to'liq fayl tanlovi:
    #    - Barcha fayllar yuqoridagi Fayl daraxtida ko'rsatilgan;
    #    - To'liq matn faqat faol ochiq yoki so'rovda ko'rsatilgan/tahrirlanayotgan fayllarga
    #      va ularning bevosita bog'langan qo'shni modullariga beriladi.
    q_low_clean = (query_low or "").lower()
    mentioned_files = [
        fn for fn in non_empty_files
        if fn.lower() in q_low_clean or (fn.rsplit("/", 1)[-1].lower() in q_low_clean)
    ]
    focus = _classify_workspace_focus(q_low_clean)
    total_chars = sum(len(v) for v in non_empty_files.values())
    is_multi_file = len(non_empty_files) >= 3
    is_single_html_project = bool(html_raw and not css_raw and not js_raw and not extra_non_empty)

    selected_full_files: List[str] = []

    def _select(fn: Optional[str]) -> None:
        if fn and fn in non_empty_files and fn not in selected_full_files:
            selected_full_files.append(fn)

    for e_fn in error_lines_by_file:
        _select(e_fn)
    if active_file and active_file in non_empty_files:
        _select(active_file)
    for mfn in mentioned_files:
        _select(mfn)

    # Tanlangan fayllarning bevosita import/imported_by qo'shnilarini qo'shamiz (cross-file o'zgarishlar buzilmasligi uchun)
    seed_targets = list(selected_full_files)
    for sfn in seed_targets:
        for imp_target in (dep_graph["imports"].get(sfn) or [])[:2]:
            if len(selected_full_files) < 5:
                _select(imp_target)
        for imp_caller in (dep_graph["imported_by"].get(sfn) or [])[:2]:
            if len(selected_full_files) < 5:
                _select(imp_caller)

    if is_multi_file and (mentioned_files or focus in ("css", "js", "html") or total_chars > 4200):
        if focus == "css":
            _select("style.css")
            for lcss in html_meta["linked_css"]:
                _select(lcss)
            if not any(fn.lower().endswith((".css", ".scss")) for fn in selected_full_files):
                for fn in non_empty_files:
                    if fn.lower().endswith((".css", ".scss")):
                        _select(fn)
                        break
        elif focus == "js":
            _select("app.js")
            for ljs in html_meta["linked_js"]:
                _select(ljs)
            if not any(fn.lower().endswith((".js", ".mjs", ".cjs", ".ts", ".tsx", ".jsx")) for fn in selected_full_files):
                for fn in non_empty_files:
                    if fn.lower().endswith((".js", ".mjs", ".cjs", ".ts", ".tsx", ".jsx")):
                        _select(fn)
                        break
            for sfn in list(selected_full_files):
                for imp_target in (dep_graph["imports"].get(sfn) or [])[:2]:
                    if len(selected_full_files) < 5:
                        _select(imp_target)
        elif focus == "html":
            _select("index.html")
        elif not selected_full_files:
            # Faol fayl yoki aniq tilga olingan fayl bo'lmasa asosiy kirish va bog'langan fayllarni olamiz
            for core_fn in ("index.html", "style.css", "app.js", *html_meta["linked_files"]):
                _select(core_fn)
        # Agar faol fayl aniq ko'rsatilgan bo'lsa ham, JS/CSS tahririda HTML ID mosligi yuqorida berilgan,
        # lekin barcha boshqa fayllar daraxtda qoladi (kontekst toza va adashishsiz).
        if not mentioned_files and focus == "full":
            for core_fn in ("index.html", "style.css", "app.js", *html_meta["linked_files"]):
                if len(selected_full_files) < 4:
                    _select(core_fn)
    else:
        for core_fn in ("index.html", "style.css", "app.js", *html_meta["linked_files"]):
            _select(core_fn)
        for extra_name, _ in extra_non_empty[:4]:
            _select(extra_name)

    has_large_target_file = False
    for fn in selected_full_files[:5]:
        body_str = non_empty_files[fn]
        if len(body_str.splitlines()) >= 80:
            has_large_target_file = True
        if fn == "index.html":
            limit = 6500 if (is_single_html_project or active_file == fn) else 4800
        elif fn == "style.css":
            limit = 3800 if active_file == fn else 2600
        elif fn == "app.js":
            limit = 4800 if active_file == fn else 3400
        else:
            limit = 3800 if active_file == fn else 2000
        sections.append(_preview_slice(fn, _lang_for(fn), body_str, limit))

    omitted_files = [fn for fn in non_empty_files if fn not in selected_full_files[:5]]
    if omitted_files:
        sections.append(
            f"[Eslatma: Boshqa fayllar ({', '.join(omitted_files[:8])}) yuqoridagi Fayl daraxtida ko'rsatilgan — ularni zarur bo'lmasa qayta yozma va aralashtirma.]"
        )

    consistency_rule = (
        " Ko'p faylli qoida: yangi JS/CSS fayl qo'shganda albatta `index.html` dagi aniq fayl nomiga "
        "(`<script src=\"...\">` / `<link href=\"...\">`) mos nom bilan yarat (yoki `index.html` ni ham birga yangila); "
        "JS yozishdan oldin `index.html` dagi haqiqiy `id` va `class` nomlarini tekshir va faqat mavjud `id`/`class` lardan foydalan."
    )

    if read_only:
        sections.append(
            "Ko'rsatma (Faqat o'qish): Yuqoridagi loyiha fayllari faqat kontekst sifatida berilgan. "
            "Fayllarni o'zgartirma, <file> teglari yozma va foydalanuvchining oxirgi savoliga to'g'ridan-to'g'ri maslahat yoki tushuntirish bilan javob ber."
        )
    elif has_large_target_file:
        sections.append(
            "Ko'rsatma: 80+ qatorli mavjud faylni tahrirlashda FAQAT o'zgaradigan qismni "
            "`<file path=\"...\">` ichida aniq `<<<<<<< SEARCH\\n...eski kod...\\n=======\\n...yangi kod...\\n>>>>>>> REPLACE` "
            "bloki bilan yoz — butun katta faylni SEARCH/REPLACE siz qayta yozish bloklanadi "
            "(faqat foydalanuvchi butun faylni boshidan qayta yozishni so'ragandagina `<file path=\"...\" mode=\"overwrite\">...</file>` ishlat). "
            "Yangi yoki kichik (<80 qator) fayllarni to'liq `<file path=\"...\">...to'liq kod...</file>` ichida ber."
            + consistency_rule
        )
    else:
        sections.append(
            "Ko'rsatma: Yangilangan to'liq faylni darhol `<file path=\"index.html\">...to'liq kod...</file>` ichida yoz. "
            "Bitta HTML fayl yetarli bo'lsa bitta `index.html` yoz; alohida fayllar kerak bo'lsa har birini alohida `<file path=\"...\">...</file>` ichida ber."
            + consistency_rule
        )
    return "\n".join(sections)


def merge_project_decision_memory(existing_plan: str, user_query: str) -> Optional[str]:
    """
    Foydalanuvchi loyiha bo'yicha muhim dizayn yoki funksional qaror aytsa,
    loyiha qarorlari xotirasida qisqa izoh sifatida saqlaydi.
    """
    q = (user_query or "").strip()
    if not q or len(q) < 12:
        return None
    q_low = q.lower()
    decision_signals = (
        "ishlat", "bo'lsin", "bolsin", "saqlansin", "dark", "yorug'", "tema",
        "localstorage", "valyuta", "so'm", "dollar", "mobil", "responsiv", "tilida",
        "qo'sh", "qosh", "o'zgartir", "rang",
    )
    if not any(sig in q_low for sig in decision_signals):
        return None

    first_line = re.sub(r"\s+", " ", q).strip()[:140]
    base = (existing_plan or "").strip()
    if first_line.lower() in base.lower():
        return None

    bullet = f"- {first_line}"
    if not base:
        return f"**Loyiha talablari:**\n{bullet}"

    lines = [ln for ln in base.splitlines() if ln.strip()]
    # Oxirgi 6 ta talabni saqlab qolish (shishib ketmasligi uchun)
    if len(lines) >= 8:
        lines = lines[:2] + lines[-5:]
    lines.append(bullet)
    return "\n".join(lines)[:700]
