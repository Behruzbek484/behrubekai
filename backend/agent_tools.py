"""
Sandboxed ReAct Agent uchun real ish muhiti vositalari (Agent Tools):
- list_files: loyiha fayllari ro'yxati va tarkib imzosi
- read_file: istalgan faylni qator raqamlari bilan to'liq/diapazonli o'qish
- write_or_patch_file: no-op rad etish, aniq SEARCH/REPLACE tekshiruvi va noto'g'ri til/fayl himoyasi
- delete_file: ortiqcha faylni sandbox ichida o'chirish
- run_terminal: sandbox ichida check / node / python / ls / deps ishga tushirish
- finish_task: vazifani yakunlab foydalanuvchiga hisobot berish
"""

from __future__ import annotations

import json
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

from sandbox import WorkspaceSandbox, normalize_sandbox_relpath
from workspace_context import (
    apply_line_range_edit,
    apply_search_replace_patches,
    is_large_existing_file,
    strip_outer_markdown_fences,
)


def _split_sql_statements(sql_text: str) -> List[str]:
    """SQL matnini satr literallari ('...', "...") va izohlar (--, /* */) ichidagi ';' ni buzmasdan bayonotlarga ajratadi."""
    stmts: List[str] = []
    buf: List[str] = []
    i = 0
    n = len(sql_text)
    in_single = False
    in_double = False
    in_line_comment = False
    in_block_comment = False
    while i < n:
        ch = sql_text[i]
        nxt = sql_text[i + 1] if i + 1 < n else ""
        if in_line_comment:
            buf.append(ch)
            if ch == "\n":
                in_line_comment = False
            i += 1
            continue
        if in_block_comment:
            buf.append(ch)
            if ch == "*" and nxt == "/":
                buf.append(nxt)
                in_block_comment = False
                i += 2
                continue
            i += 1
            continue
        if in_single:
            buf.append(ch)
            if ch == "'" and nxt == "'":
                buf.append(nxt)
                i += 2
                continue
            if ch == "'":
                in_single = False
            i += 1
            continue
        if in_double:
            buf.append(ch)
            if ch == '"' and nxt == '"':
                buf.append(nxt)
                i += 2
                continue
            if ch == '"':
                in_double = False
            i += 1
            continue
        if ch == "-" and nxt == "-":
            buf.append(ch)
            buf.append(nxt)
            in_line_comment = True
            i += 2
            continue
        if ch == "/" and nxt == "*":
            buf.append(ch)
            buf.append(nxt)
            in_block_comment = True
            i += 2
            continue
        if ch == "'":
            in_single = True
            buf.append(ch)
            i += 1
            continue
        if ch == '"':
            in_double = True
            buf.append(ch)
            i += 1
            continue
        if ch == ";":
            stmt = "".join(buf).strip()
            if stmt:
                stmts.append(stmt)
            buf = []
            i += 1
            continue
        buf.append(ch)
        i += 1
    tail = "".join(buf).strip()
    if tail:
        stmts.append(tail)
    return stmts


def _detect_content_language_mismatch(path: str, content: str) -> Optional[str]:
    """
    Bir faylga boshqa til/fayl kodi adashib tushib qolishini aniqlaydi.
    Masalan: app.js ichiga <!DOCTYPE html> yoki sof CSS yozilishi,
    yoki style.css ichiga HTML hujjat / JavaScript funksiyalari yozilishi.
    """
    low = path.lower()
    stripped = (content or "").strip()
    if not stripped or len(stripped) < 20:
        return None

    has_full_html_doc = bool(re.search(r"<!DOCTYPE\s+html|<html\b|<head\b|<body\b", stripped, re.IGNORECASE))
    js_signals = len(re.findall(
        r"\b(?:function\s+\w+|const\s+\w+\s*=|let\s+\w+\s*=|var\s+\w+\s*=|document\.|window\.|addEventListener|=>|console\.log)\b",
        stripped,
    ))
    css_rule_signals = len(re.findall(
        r"(?:^|\n)\s*(?:[.#*:@]?[a-zA-Z0-9_\-\s,>+~:\[\]=]+\s*\{[^}]*:[^{}]+;[^}]*\})",
        stripped,
    ))

    if low.endswith((".js", ".ts", ".mjs", ".cjs")):
        if has_full_html_doc and js_signals == 0:
            return (
                f"XATO: '{path}' JavaScript/TypeScript fayli, lekin ichiga to'liq HTML hujjat yozilmoqda. "
                "HTML kodini 'index.html' ga yozing."
            )
        if css_rule_signals >= 2 and js_signals == 0 and "return " not in stripped and "(" not in stripped[:180]:
            return (
                f"XATO: '{path}' JavaScript fayli, lekin ichiga sof CSS stillari yozilmoqda. "
                "CSS kodini 'style.css' ga yozing."
            )

    if low.endswith(".css"):
        if has_full_html_doc:
            return (
                f"XATO: '{path}' CSS fayli, lekin ichiga HTML hujjat yozilmoqda. "
                "HTML kodini 'index.html' ga yozing."
            )
        if js_signals >= 3 and css_rule_signals == 0:
            return (
                f"XATO: '{path}' CSS fayli, lekin ichiga JavaScript kodi yozilmoqda. "
                "JS kodini 'app.js' ga yozing."
            )

    if low.endswith(".json"):
        try:
            json.loads(stripped)
        except json.JSONDecodeError as exc:
            return f"XATO: '{path}' haqiqiy JSON emas (qator {exc.lineno}: {exc.msg})."

    return None


def _summarize_file_signature(path: str, content: str) -> str:
    """list_files da noto'g'ri faylga tushib qolgan kodni darhol ko'rish uchun qisqa belgi."""
    stripped = (content or "").strip()
    if not stripped:
        return "bo'sh"
    mismatch = _detect_content_language_mismatch(path, stripped)
    if mismatch:
        return f"OGOHLANTIRISH: {mismatch}"
    first_non_empty = next((ln.strip()[:60] for ln in stripped.splitlines() if ln.strip()), "")
    return f"1-qator: {first_non_empty}"


def _find_closest_line_hint(content: str, search_text: str) -> str:
    """Patch topilmaganda modelga qaysi qatorlar yaqin ekanini ko'rsatadi."""
    search_lines = [ln.strip() for ln in (search_text or "").splitlines() if ln.strip()]
    if not search_lines:
        return ""
    anchor = search_lines[0][:40].lower()
    tokens = [t for t in re.findall(r"[a-zA-Z0-9_#.\-]+", anchor) if len(t) >= 3]
    if not tokens:
        return ""
    orig_lines = content.splitlines()
    hits: List[str] = []
    for idx, ln in enumerate(orig_lines, start=1):
        low_ln = ln.lower()
        if any(tok in low_ln for tok in tokens[:3]):
            hits.append(f"  {idx}: {ln[:100]}")
            if len(hits) >= 4:
                break
    if not hits:
        return ""
    return "\nYaqin qatorlar:\n" + "\n".join(hits)


_BROWSER_DOM_SIGNALS = (
    "document.",
    "window.",
    "localStorage",
    "sessionStorage",
    "navigator.",
    "HTMLElement",
    "requestAnimationFrame",
    "addEventListener",
    "getElementById",
    "querySelector",
    "fetch(",
    "alert(",
    "prompt(",
    "confirm(",
    "location.",
    "history.",
    "XMLHttpRequest",
    "WebSocket",
    "Audio(",
    "Image(",
    "canvas",
)


def _verify_js_or_ts_before_write(path: str, content: str) -> Optional[Dict[str, Any]]:
    """
    JS/TS fayl yozilishidan oldin xavfli shablonlar (cheksiz sikl, document.write, eval,
    <10ms setInterval), V8 sintaksisi va sof JS uchun qisqa vaqt chegarali (1.5s)
    runtime ijro tekshiruvini o'tkazadi.
    Xato/xavf topilsa rad etish obyektini qaytaradi, aks holda None (yoki non-blocking warning list).
    """
    low = path.lower()
    if not low.endswith((".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs")):
        return None
    stripped = (content or "").strip()
    if not stripped:
        return None

    from code_verifier import (
        _check_js_syntax_with_location,
        _transpile_typescript,
        inspect_js_code_patterns,
        trace_nodejs_code,
    )

    # 1. Xavfli / Preview-ni qotiruvchi shablonlarni darhol to'sish
    guard = inspect_js_code_patterns(stripped)
    if not guard["ok"]:
        first_h = guard["hazards"][0]
        all_msgs = "; ".join(f"qator {h['line']}: {h['message']}" for h in guard["hazards"][:3])
        return {
            "blocking": True,
            "rejected_reason": "unsafe_js_pattern",
            "error": (
                f"XAVFLI JS SHABLON RAD ETILDI ('{path}', qator {first_h['line']}): {all_msgs}. "
                "Preview oynasini qotirmaydigan xavfsiz kod yozib qayta urining."
            ),
            "hazards": guard["hazards"],
        }

    # 2. V8 / esbuild sintaksis tekshiruvi (.ts, .tsx, .jsx uchun esbuild)
    if low.endswith((".ts", ".tsx", ".jsx")):
        es_loader = "tsx" if low.endswith(".tsx") else ("jsx" if low.endswith(".jsx") else "ts")
        ok_ts, _, err_ts, line_ts, _ = _transpile_typescript(stripped, timeout_sec=1.5, loader=es_loader)
        if not ok_ts:
            loc = f" (qator {line_ts})" if line_ts else ""
            lbl = "JSX" if low.endswith(".jsx") else "TypeScript"
            return {
                "blocking": True,
                "rejected_reason": "ts_syntax_error",
                "error": f"{lbl} sintaksis xatosi ('{path}'{loc}): {err_ts}. Xatoni tuzatib qayta yozing.",
            }
        return {"blocking": False, "warnings": guard["warnings"]}

    ok_js, err_js, line_js = _check_js_syntax_with_location(stripped, timeout_sec=1.2)
    if not ok_js:
        loc = f" (qator {line_js})" if line_js else ""
        return {
            "blocking": True,
            "rejected_reason": "js_syntax_error",
            "error": f"JavaScript sintaksis xatosi ('{path}'{loc}): {err_js}. Xatoni tuzatib qayta yozing.",
        }

    # 3. Sof JS (brauzer DOM va tashqi/nisbiy modullar talab qilmaydigan) uchun qisqa vaqtli (1.5s) V8 runtime tekshiruvi.
    # Nisbiy modulli importlar (`./`, `../`) izolyatsiyalangan /tmp da emas, `run_terminal` sandboxda bajariladi.
    code_stripped_comments = re.sub(
        r'("(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|`(?:\\.|[^`\\])*`|/\*[\s\S]*?\*/|//[^\n]*)',
        " ",
        stripped,
    )
    uses_browser_dom = any(sig in code_stripped_comments for sig in _BROWSER_DOM_SIGNALS)
    has_non_builtin_import = bool(
        re.search(r"""(?:require\s*\(\s*|import\s+(?:[^;\n]*?\sfrom\s+)?)\s*["'](?!node:)([^"']+)["']""", stripped)
    )
    if not uses_browser_dom and not has_non_builtin_import:
        trace = trace_nodejs_code(stripped, timeout_sec=1.5)
        if trace:
            if not trace.get("ok"):
                err_txt = str(trace.get("error") or "JS Runtime/Timeout xatosi")
                return {
                    "blocking": True,
                    "rejected_reason": "js_runtime_timeout",
                    "error": (
                        f"JS RUNTIME / TIMEOUT HIMOYASI ('{path}'): {err_txt}. "
                        "Kod vaqt chegarasidan oshdi yoki xato berdi — uni tuzatib qayta yozing."
                    ),
                }
            if trace.get("runtime_error"):
                r_err = str(trace["runtime_error"])
                return {
                    "blocking": True,
                    "rejected_reason": "js_runtime_error",
                    "error": (
                        f"JS RUNTIME XATOSI ('{path}'): {r_err}. "
                        "Xatoni tuzatib qayta yozing."
                    ),
                }

    return {"blocking": False, "warnings": guard["warnings"]}


def _verify_other_formats_before_write(path: str, content: str) -> Optional[Dict[str, Any]]:
    """Python (`ast.parse`), JSON, XML, CSS, HTML (inline script va teglar) hamda SQL fayllarini yozishdan oldin sintaksisga tekshiradi."""
    low = (path or "").lower()
    stripped = (content or "").strip()
    if not stripped:
        return None
    if low.endswith(".py"):
        import ast as _ast
        try:
            _ast.parse(stripped)
        except SyntaxError as exc:
            loc = f" (qator {exc.lineno})" if exc.lineno else ""
            return {
                "blocking": True,
                "rejected_reason": "py_syntax_error",
                "error": f"Python sintaksis xatosi ('{path}'{loc}): {exc.msg}. Xatoni tuzatib qayta yozing.",
            }
    elif low.endswith(".json"):
        try:
            json.loads(stripped)
        except json.JSONDecodeError as exc:
            return {
                "blocking": True,
                "rejected_reason": "json_syntax_error",
                "error": f"JSON sintaksis xatosi ('{path}', qator {exc.lineno}): {exc.msg}. Xatoni tuzatib qayta yozing.",
            }
    elif low.endswith(".xml"):
        import xml.etree.ElementTree as _ET
        try:
            _ET.fromstring(stripped)
        except _ET.ParseError as exc:
            return {
                "blocking": True,
                "rejected_reason": "xml_syntax_error",
                "error": f"XML sintaksis xatosi ('{path}'): {exc}. Xatoni tuzatib qayta yozing.",
            }
    elif low.endswith(".css"):
        # Izohlar va qo'shtirnoq ichidagi matnlarni qator raqamini buzmasdan tozalab, { va } balansini tekshiramiz
        cleaned_css = re.sub(
            r'/\*[\s\S]*?\*/|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'',
            lambda m: "\n" * m.group(0).count("\n"),
            stripped,
        )
        depth = 0
        first_open_line = 1
        for ln_idx, ln_txt in enumerate(cleaned_css.splitlines(), 1):
            for ch in ln_txt:
                if ch == "{":
                    if depth == 0:
                        first_open_line = ln_idx
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth < 0:
                        return {
                            "blocking": True,
                            "rejected_reason": "css_syntax_error",
                            "error": f"CSS sintaksis xatosi ('{path}', qator {ln_idx}): ortiqcha yopiluvchi '}}' qavs. Xatoni tuzatib qayta yozing.",
                        }
        if depth > 0:
            return {
                "blocking": True,
                "rejected_reason": "css_syntax_error",
                "error": f"CSS sintaksis xatosi ('{path}', qator {first_open_line}): '{depth}' ta ochilgan '{{' qavs yopilmagan. Xatoni tuzatib qayta yozing.",
            }
    elif low.endswith((".html", ".htm")):
        open_scripts = len(re.findall(r"<script\b[^>]*>", stripped, re.IGNORECASE))
        close_scripts = len(re.findall(r"</script\s*>", stripped, re.IGNORECASE))
        if open_scripts != close_scripts:
            return {
                "blocking": True,
                "rejected_reason": "html_unclosed_script",
                "error": f"HTML sintaksis xatosi ('{path}'): <script> ({open_scripts} ta) va </script> ({close_scripts} ta) teglari soni mos emas.",
            }
        open_styles = len(re.findall(r"<style\b[^>]*>", stripped, re.IGNORECASE))
        close_styles = len(re.findall(r"</style\s*>", stripped, re.IGNORECASE))
        if open_styles != close_styles:
            return {
                "blocking": True,
                "rejected_reason": "html_unclosed_style",
                "error": f"HTML sintaksis xatosi ('{path}'): <style> ({open_styles} ta) va </style> ({close_styles} ta) teglari soni mos emas.",
            }
        # HTML ichidagi inline <script>...</script> bloklarini yozish vaqtidanoq V8 sintaksisiga tekshiramiz
        from code_verifier import _check_js_syntax_with_location
        for m_sc in re.finditer(r"(<script\b([^>]*)>)([\s\S]*?)</script\s*>", stripped, re.IGNORECASE):
            attrs_sc = (m_sc.group(2) or "").lower()
            js_body = (m_sc.group(3) or "").strip()
            if not js_body or re.search(r"\bsrc\s*=", attrs_sc):
                continue
            if any(t in attrs_sc for t in ("application/ld+json", "application/json", "importmap", "text/template", "text/babel")):
                continue
            ok_inl, err_inl, line_inl = _check_js_syntax_with_location(js_body, timeout_sec=1.0)
            if not ok_inl:
                base_line = stripped[: m_sc.end(1)].count("\n") + 1
                html_line = base_line + max(0, (line_inl or 1) - 1)
                return {
                    "blocking": True,
                    "rejected_reason": "html_inline_js_syntax_error",
                    "error": f"HTML ichidagi inline <script> JavaScript sintaksis xatosi ('{path}', qator {html_line}): {err_inl}. Xatoni tuzatib qayta yozing.",
                }
    elif low.endswith(".sql"):
        import sqlite3 as _sqlite3
        import time as _time
        conn = _sqlite3.connect(":memory:")
        try:
            _sql_deadline = _time.perf_counter() + 0.5

            def _sql_authorizer(action_code, arg1, arg2, db_name, trigger_name):
                if action_code in (
                    _sqlite3.SQLITE_ATTACH,
                    _sqlite3.SQLITE_DETACH,
                    _sqlite3.SQLITE_PRAGMA,
                ):
                    return _sqlite3.SQLITE_DENY
                return _sqlite3.SQLITE_OK

            def _sql_progress():
                return 1 if _time.perf_counter() > _sql_deadline else 0

            conn.set_authorizer(_sql_authorizer)
            conn.set_progress_handler(_sql_progress, 1000)
            for st in _split_sql_statements(stripped):
                # Faqat izohdan iborat bo'lakni o'tkazib yuboramiz
                st_no_comments = re.sub(r"/\*[\s\S]*?\*/|--[^\n]*", "", st).strip()
                if not st_no_comments:
                    continue
                if re.match(r"^(?:ATTACH|DETACH|PRAGMA)\b", st_no_comments, re.IGNORECASE):
                    return {
                        "blocking": True,
                        "rejected_reason": "sql_disallowed_statement",
                        "error": f"SQL xavfsizlik cheklovi ('{path}'): ATTACH/DETACH/PRAGMA buyruqlari sandbox ichida ruxsat etilmaydi.",
                    }
                try:
                    conn.execute(f"EXPLAIN {st}")
                except _sqlite3.DatabaseError as db_exc:
                    msg_op = str(db_exc)
                    low_op = msg_op.lower()
                    if "not authorized" in low_op:
                        return {
                            "blocking": True,
                            "rejected_reason": "sql_disallowed_statement",
                            "error": f"SQL xavfsizlik cheklovi ('{path}'): {msg_op}.",
                        }
                    if "syntax error" in low_op or "incomplete input" in low_op:
                        return {
                            "blocking": True,
                            "rejected_reason": "sql_syntax_error",
                            "error": f"SQL sintaksis xatosi ('{path}'): {msg_op}. Xatoni tuzatib qayta yozing.",
                        }
                except _sqlite3.Error:
                    pass
        finally:
            conn.close()
    return None


class AgentToolset:
    """
    ReAct Agent chaqiradigan barcha sandbox vositalarining bajaruvchisi.
    """

    def __init__(
        self,
        sandbox: WorkspaceSandbox,
        on_files_changed: Optional[Callable[[Dict[str, str], str], None]] = None,
        on_before_first_mutation: Optional[Callable[[Dict[str, str]], Optional[Dict[str, Any]]]] = None,
        rollback_snapshot_fn: Optional[Callable[[Optional[int]], Optional[Dict[str, Any]]]] = None,
        search_memory_fn: Optional[Callable[[str, int], Dict[str, Any]]] = None,
        ephemeral_search_fn: Optional[Callable[[str, int], Dict[str, Any]]] = None,
        preview_errors: Optional[List[str]] = None,
        allow_file_mutations: bool = True,
        allow_large_overwrite: bool = False,
    ):
        self.sandbox = sandbox
        self.on_files_changed = on_files_changed
        self.on_before_first_mutation = on_before_first_mutation
        self.rollback_snapshot_fn = rollback_snapshot_fn
        self.search_memory_fn = search_memory_fn
        self.ephemeral_search_fn = ephemeral_search_fn
        self.preview_errors: List[str] = [str(e).strip() for e in (preview_errors or []) if str(e).strip()][:15]
        self.allow_file_mutations = allow_file_mutations
        self.allow_large_overwrite: bool = bool(allow_large_overwrite)
        self.files_mutated: bool = False
        self.mutated_paths: List[str] = []
        self.last_diagnostics: List[Dict[str, Any]] = []
        self.pre_edit_snapshot_created: bool = False
        self.last_snapshot_info: Optional[Dict[str, Any]] = None

    def _ensure_pre_edit_snapshot(self) -> Optional[Dict[str, Any]]:
        """
        Agent fayllarga birinchi marta o'zgartirish kiritishidan oldin
        avtomatik ravishda SQLite'da yengil himoya nuqtasi (snapshot) saqlaydi.
        """
        if self.pre_edit_snapshot_created or not self.on_before_first_mutation:
            return self.last_snapshot_info
        if not self.sandbox.files:
            return None
        self.pre_edit_snapshot_created = True
        try:
            snap_info = self.on_before_first_mutation(dict(self.sandbox.files))
            self.last_snapshot_info = snap_info
            return snap_info
        except Exception:
            return None

    def execute(self, tool_name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        name = (tool_name or "").strip().lower()
        args = arguments if isinstance(arguments, dict) else {}

        if name == "list_files":
            return self.list_files()
        if name in ("inspect_environment", "env_info", "get_environment"):
            return self.inspect_environment()
        if name in ("read_preview_errors", "get_preview_errors", "preview_console"):
            return self.read_preview_errors()
        if name in ("run_ephemeral_code", "eval_code", "run_code", "run_scratchpad"):
            return self.run_ephemeral_code(
                language=str(args.get("language") or args.get("lang") or "python"),
                code=str(args.get("code") or args.get("content") or ""),
            )
        if name in ("web_search_ephemeral", "ephemeral_search", "search_web"):
            q = str(args.get("query") or args.get("q") or "").strip()
            raw_lim = args.get("limit", 3)
            lim = int(raw_lim) if isinstance(raw_lim, int) or (isinstance(raw_lim, str) and raw_lim.isdigit()) else 3
            return self.web_search_ephemeral(query=q, limit=lim)
        if name in ("search_in_files", "grep", "search_files", "find_in_files"):
            return self.search_in_files(
                query=str(args.get("query") or args.get("pattern") or args.get("q") or ""),
                path_prefix=args.get("path_prefix") or args.get("path"),
                case_sensitive=bool(args.get("case_sensitive", False)),
                max_results=int(args.get("max_results", 25)) if str(args.get("max_results", 25)).isdigit() else 25,
            )
        if name in ("get_file_outline", "file_outline", "list_symbols", "outline"):
            return self.get_file_outline(path=str(args.get("path") or args.get("file") or ""))
        if name == "read_file":
            return self.read_file(
                path=str(args.get("path") or args.get("file") or ""),
                start_line=args.get("start_line"),
                end_line=args.get("end_line"),
            )
        if name in ("multi_edit", "multi_patch"):
            if not self.allow_file_mutations:
                return {"ok": False, "error": "Joriy rejim faqat o'qish/tahlil uchun — loyiha fayllarini o'zgartirish bloklangan."}
            return self.multi_edit(
                path=str(args.get("path") or args.get("file") or ""),
                edits=args.get("edits") if isinstance(args.get("edits"), list) else [],
            )
        if name in ("rename_file", "move_file"):
            if not self.allow_file_mutations:
                return {"ok": False, "error": "Joriy rejim faqat o'qish/tahlil uchun — fayl ko'chirish bloklangan."}
            return self.rename_file(
                old_path=str(args.get("old_path") or args.get("from") or args.get("source") or ""),
                new_path=str(args.get("new_path") or args.get("to") or args.get("dest") or ""),
            )
        if name in ("replace_lines", "edit_lines", "patch_lines"):
            if not self.allow_file_mutations:
                return {"ok": False, "error": "Joriy rejim faqat o'qish/tahlil uchun — loyiha fayllarini o'zgartirish bloklangan."}
            return self.replace_lines(
                path=str(args.get("path") or args.get("file") or ""),
                start_line=args.get("start_line"),
                end_line=args.get("end_line"),
                content=args.get("content") if args.get("content") is not None else args.get("replace"),
            )
        if name in ("write_or_patch_file", "write_file", "edit_file", "patch_file"):
            if not self.allow_file_mutations:
                return {"ok": False, "error": "Joriy rejim faqat o'qish/tahlil uchun — loyiha fayllarini o'zgartirish bloklangan."}
            mode = str(args.get("mode") or ("patch" if name in ("edit_file", "patch_file") or args.get("search") else "write")).lower()
            return self.write_or_patch_file(
                path=str(args.get("path") or args.get("file") or ""),
                mode=mode,
                content=args.get("content"),
                search=args.get("search"),
                replace=args.get("replace"),
            )
        if name == "delete_file":
            if not self.allow_file_mutations:
                return {"ok": False, "error": "Joriy rejim faqat o'qish/tahlil uchun — fayl o'chirish bloklangan."}
            return self.delete_file(path=str(args.get("path") or args.get("file") or ""))
        if name in ("run_terminal", "run_check", "terminal"):
            cmd = str(args.get("command") or args.get("cmd") or ("check" if name == "run_check" else ""))
            return self.run_terminal(command=cmd)
        if name in ("search_chat_history", "search_memory"):
            q = str(args.get("query") or args.get("q") or "").strip()
            raw_lim = args.get("limit", 5)
            lim = int(raw_lim) if isinstance(raw_lim, int) or (isinstance(raw_lim, str) and raw_lim.isdigit()) else 5
            return self.search_chat_history(query=q, limit=lim)
        if name in ("rollback_snapshot", "restore_snapshot", "rollback"):
            if not self.allow_file_mutations:
                return {"ok": False, "error": "Joriy rejimda snapshot qaytarish o'chirilgan."}
            raw_sid = args.get("snapshot_id")
            snap_id = int(raw_sid) if isinstance(raw_sid, int) or (isinstance(raw_sid, str) and raw_sid.isdigit()) else None
            return self.rollback_snapshot(snapshot_id=snap_id)
        if name == "finish_task":
            summary = str(args.get("summary") or args.get("message") or "").strip()
            return {"ok": True, "finished": True, "summary": summary, "output": summary or "Vazifa yakunlandi."}

        return {
            "ok": False,
            "error": (
                f"Noma'lum vosita: '{tool_name}'. Mavjud vositalar: "
                "list_files, inspect_environment, read_preview_errors, search_in_files, get_file_outline, "
                "read_file, write_or_patch_file, multi_edit, rename_file, delete_file, run_terminal, "
                "run_ephemeral_code, web_search_ephemeral, search_chat_history, rollback_snapshot, finish_task."
            ),
        }

    def list_files(self) -> Dict[str, Any]:
        if not self.sandbox.files:
            return {"ok": True, "files": [], "output": "Loyiha hozircha bo'sh (fayllar yo'q)."}
        entries = []
        grouped: Dict[str, List[str]] = {}
        for fn in sorted(self.sandbox.files.keys()):
            body = self.sandbox.files[fn]
            line_count = len(body.splitlines()) if body else 0
            byte_size = len(body.encode("utf-8"))
            sig = _summarize_file_signature(fn, body)
            entries.append({"path": fn, "lines": line_count, "bytes": byte_size, "note": sig})
            folder_key = fn.rsplit("/", 1)[0] + "/" if "/" in fn else "[ildiz]"
            grouped.setdefault(folder_key, []).append(f"  - {fn} ({line_count} qator, {byte_size} bayt) | {sig}")

        lines: List[str] = []
        if "[ildiz]" in grouped:
            lines.append("[ildiz]")
            lines.extend(grouped["[ildiz]"])
        for fk in sorted(k for k in grouped.keys() if k != "[ildiz]"):
            lines.append(f"[{fk}]")
            lines.extend(grouped[fk])
        return {"ok": True, "files": entries, "output": "\n".join(lines)}

    def search_in_files(
        self,
        query: str,
        path_prefix: Optional[str] = None,
        case_sensitive: bool = False,
        max_results: int = 25,
    ) -> Dict[str, Any]:
        """Loyiha fayllari ichidan matn yoki regex bo'yicha aniq qator raqami bilan tezkor qidiruv (grep)."""
        q_raw = (query or "").strip()
        if not q_raw:
            return {"ok": False, "error": "Qidiruv so'rovi (`query`) bo'sh bo'lishi mumkin emas."}
        if not self.sandbox.files:
            return {"ok": True, "matches": [], "output": "Loyihada hali fayllar mavjud emas."}

        flags = 0 if case_sensitive else re.IGNORECASE
        try:
            rx = re.compile(q_raw, flags)
        except re.error:
            rx = re.compile(re.escape(q_raw), flags)

        prefix_clean = (path_prefix or "").strip().lstrip("./")
        limit = max(1, min(int(max_results or 25), 50))
        matches: List[Dict[str, Any]] = []
        lines_out: List[str] = []

        for fn in sorted(self.sandbox.files.keys()):
            if prefix_clean and not fn.startswith(prefix_clean):
                continue
            body = self.sandbox.files.get(fn) or ""
            file_lines = body.splitlines()
            for idx, ln in enumerate(file_lines, start=1):
                if rx.search(ln):
                    matches.append({"file": fn, "line": idx, "text": ln.strip()[:140]})
                    lines_out.append(f"- {fn}:{idx}: {ln.strip()[:140]}")
                    if len(matches) >= limit:
                        break
            if len(matches) >= limit:
                break

        if not matches:
            return {
                "ok": True,
                "matches": [],
                "output": f"Loyiha fayllarida '{q_raw}' bo'yicha hech qanday moslik topilmadi.",
            }
        header = f"'{q_raw}' bo'yicha {len(matches)} ta aniq qator topildi:"
        return {
            "ok": True,
            "matches": matches,
            "output": header + "\n" + "\n".join(lines_out),
        }

    def get_file_outline(self, path: str) -> Dict[str, Any]:
        """Faylning barcha funksiyalar, klasslar, eksportlar, HTML ID va CSS selektorlari xaritasini qator raqami bilan beradi."""
        norm, body, err = self.sandbox.read_file(path)
        if err or body is None or not norm:
            return {"ok": False, "error": err or f"Fayl topilmadi: {path}"}

        lines = body.splitlines()
        low = norm.lower()
        symbols: List[Dict[str, Any]] = []

        if low.endswith((".js", ".ts", ".jsx", ".tsx", ".mjs", ".cjs")):
            patterns = [
                ("function", re.compile(r"^\s*(?:export\s+(?:default\s+)?)?(?:async\s+)?function\s+([a-zA-Z0-9_$]+)\s*\(")),
                ("const_fn", re.compile(r"^\s*(?:export\s+)?(?:const|let|var)\s+([a-zA-Z0-9_$]+)\s*=\s*(?:async\s*)?(?:\([^)]*\)|[a-zA-Z0-9_$]+)\s*=>")),
                ("class", re.compile(r"^\s*(?:export\s+(?:default\s+)?)?class\s+([a-zA-Z0-9_$]+)\b")),
                ("type", re.compile(r"^\s*(?:export\s+)?(?:interface|type)\s+([a-zA-Z0-9_$]+)\b")),
            ]
            for i, ln in enumerate(lines, start=1):
                for kind, pat in patterns:
                    m = pat.search(ln)
                    if m:
                        symbols.append({"kind": kind, "name": m.group(1), "line": i})
                        break
        elif low.endswith(".py"):
            pat_py = re.compile(r"^(\s*)(async\s+def|def|class)\s+([a-zA-Z0-9_]+)\b")
            for i, ln in enumerate(lines, start=1):
                m = pat_py.match(ln)
                if m:
                    indent_prefix = "  " if len(m.group(1)) >= 2 else ""
                    symbols.append({"kind": m.group(2), "name": f"{indent_prefix}{m.group(3)}", "line": i})
        elif low.endswith((".html", ".htm")):
            pat_id = re.compile(r"""<([a-zA-Z0-9]+)[^>]*\bid\s*=\s*["']([^"']+)["']""", re.IGNORECASE)
            for i, ln in enumerate(lines, start=1):
                for m in pat_id.finditer(ln):
                    symbols.append({"kind": f"<{m.group(1).lower()}>", "name": f"#{m.group(2)}", "line": i})
        elif low.endswith(".css"):
            pat_css = re.compile(r"^\s*([.#a-zA-Z:@][^{}]{1,60})\s*\{")
            for i, ln in enumerate(lines, start=1):
                m = pat_css.match(ln)
                if m:
                    symbols.append({"kind": "selector", "name": m.group(1).strip(), "line": i})
        elif low.endswith(".json"):
            try:
                parsed = json.loads(body)
                if isinstance(parsed, dict):
                    for k in list(parsed.keys())[:40]:
                        symbols.append({"kind": "key", "name": str(k), "line": 1})
            except Exception:
                pass

        if not symbols:
            return {
                "ok": True,
                "path": norm,
                "symbols": [],
                "output": f"[{norm}] ({len(lines)} qator): alohida simvol/funksiya topilmadi — `read_file` dan foydalaning.",
            }
        out_lines = [f"[{norm} | jami {len(lines)} qator | {len(symbols)} ta simvol]:"]
        for sym in symbols[:60]:
            out_lines.append(f"- qator {sym['line']}: [{sym['kind']}] {sym['name']}")
        return {
            "ok": True,
            "path": norm,
            "symbols": symbols[:60],
            "output": "\n".join(out_lines),
        }

    def read_file(
        self,
        path: str,
        start_line: Optional[int] = None,
        end_line: Optional[int] = None,
    ) -> Dict[str, Any]:
        norm, body, err = self.sandbox.read_file(path)
        if err or body is None or not norm:
            return {"ok": False, "error": err or f"Fayl topilmadi: {path}"}

        all_lines = body.splitlines()
        total = len(all_lines)
        if total == 0:
            return {"ok": True, "path": norm, "total_lines": 0, "output": f"[{norm}] (bo'sh fayl)"}

        s_ln = max(1, int(start_line)) if isinstance(start_line, int) or (isinstance(start_line, str) and start_line.isdigit()) else 1
        e_ln = min(total, int(end_line)) if isinstance(end_line, int) or (isinstance(end_line, str) and end_line.isdigit()) else min(total, s_ln + 249)
        if e_ln < s_ln:
            e_ln = min(total, s_ln + 99)

        numbered = [f"{i}: {all_lines[i - 1]}" for i in range(s_ln, e_ln + 1)]
        header = f"[{norm} | qatorlar {s_ln}-{e_ln} / jami {total}]"
        if e_ln < total:
            header += f" (davomini o'qish uchun start_line={e_ln + 1})"
        return {
            "ok": True,
            "path": norm,
            "total_lines": total,
            "start_line": s_ln,
            "end_line": e_ln,
            "output": header + "\n" + "\n".join(numbered),
        }

    def write_or_patch_file(
        self,
        path: str,
        mode: str = "write",
        content: Optional[str] = None,
        search: Optional[str] = None,
        replace: Optional[str] = None,
        allow_overwrite: bool = False,
        _internal_patched: bool = False,
    ) -> Dict[str, Any]:
        if not self.allow_file_mutations:
            return {
                "ok": False,
                "rejected_reason": "read_only_mode",
                "error": "Joriy rejim faqat o'qish (read-only): fayl yozish yoki tahrirlash o'chirilgan.",
            }
        norm = normalize_sandbox_relpath(path)
        if not norm:
            return {
                "ok": False,
                "rejected_reason": "invalid_path",
                "error": f"Sandbox himoyasi: '{path}' ruxsat etilgan loyiha fayli emas.",
            }

        existing = self.sandbox.files.get(norm)
        if existing is None:
            norm_low = norm.lower()
            for k_ex, v_ex in self.sandbox.files.items():
                if k_ex.lower() == norm_low:
                    existing = v_ex
                    break

        if mode == "append":
            if content is None or not str(content).strip():
                return {
                    "ok": False,
                    "rejected_reason": "missing_content",
                    "error": "append rejimi uchun bo'sh bo'lmagan 'content' matni majburiy.",
                }
            chunk_text = str(content)
            if existing is not None and existing:
                sep = "" if existing.endswith("\n") or chunk_text.startswith("\n") else "\n"
                new_content = existing + sep + chunk_text
            else:
                new_content = chunk_text
        elif mode == "patch" or (search is not None and content is None):
            if existing is None:
                return {
                    "ok": False,
                    "rejected_reason": "file_not_found",
                    "error": f"Patch uchun '{norm}' mavjud emas. Avval list_files/read_file qiling yoki mode='write' bilan yarating.",
                }
            if search is None and content and "<<<<<<< SEARCH" in str(content) and ">>>>>>> REPLACE" in str(content):
                patch_err: Dict[str, str] = {}
                patched_text, ok_patch, applied_n = apply_search_replace_patches(existing, str(content), error_out=patch_err)
                if not ok_patch or applied_n == 0:
                    rej = "ambiguous_search" if patch_err.get("reason") == "ambiguous_search" else "search_not_found"
                    msg = patch_err.get("message") or f"Patch bloki '{norm}' faylida mos kelmadi. Avval read_file('{norm}') bilan aniq qatorlarni o'qing."
                    return {
                        "ok": False,
                        "rejected_reason": rej,
                        "error": msg,
                    }
                if patched_text == existing:
                    return {
                        "ok": False,
                        "rejected_reason": "no_op",
                        "error": f"Patch rad etildi (no-op): '{norm}' tarkibi o'zgarmadi.",
                    }
                new_content = patched_text
            else:
                s_str = str(search or "")
                r_str = str(replace if replace is not None else "")
                if not s_str.strip():
                    return {
                        "ok": False,
                        "rejected_reason": "empty_search",
                        "error": "Patch rad etildi: 'search' bo'sh bo'lishi mumkin emas.",
                    }
                if s_str == r_str:
                    return {
                        "ok": False,
                        "rejected_reason": "no_op",
                        "error": f"Patch rad etildi (no-op): '{norm}' da search va replace matnlari bir xil — hech narsa o'zgarmaydi.",
                    }

                patch_block = f"<<<<<<< SEARCH\n{s_str}\n=======\n{r_str}\n>>>>>>> REPLACE"
                patch_err = {}
                patched_text, ok_patch, applied_n = apply_search_replace_patches(existing, patch_block, error_out=patch_err)
                if not ok_patch or applied_n == 0:
                    if patch_err.get("reason") == "ambiguous_search":
                        return {
                            "ok": False,
                            "rejected_reason": "ambiguous_search",
                            "error": patch_err.get("message") or f"Patch rad etildi: '{norm}' da SEARCH bir nechta joyda topildi.",
                        }
                    hint = _find_closest_line_hint(existing, s_str)
                    return {
                        "ok": False,
                        "rejected_reason": "search_not_found",
                        "error": (
                            f"Patch rad etildi: '{norm}' ichida ko'rsatilgan 'search' bo'lagi topilmadi. "
                            f"Avval read_file('{norm}') bilan aniq qatorlarni ko'ring.{hint}"
                        ),
                    }
                if patched_text == existing:
                    return {
                        "ok": False,
                        "rejected_reason": "no_op",
                        "error": f"Patch rad etildi (no-op): '{norm}' tarkibi o'zgarmadi.",
                    }
                new_content = patched_text
        else:
            if content is None or not str(content).strip():
                return {
                    "ok": False,
                    "rejected_reason": "missing_content",
                    "error": (
                        f"write rejimi uchun bo'sh bo'lmagan 'content' matni majburiy. "
                        f"JSON ichida kod yubormasdan, to'g'ridan-to'g'ri <file path=\"{norm}\">...to'liq kod...</file> blokida yozing."
                    ),
                }
            new_content = strip_outer_markdown_fences(str(content))
            if not new_content.strip():
                new_content = str(content)
            # Agar model content ichiga SEARCH/REPLACE patch bloki bergan bo'lsa, aqlli qo'llaymiz
            applied_autodetect_patch = False
            if (
                not getattr(self, "_suppress_patch_autodetect", False)
                and not _internal_patched
                and existing is not None
                and "<<<<<<< SEARCH" in new_content
                and ">>>>>>> REPLACE" in new_content
            ):
                patch_err = {}
                patched_text, ok_patch, applied_n = apply_search_replace_patches(existing, new_content, error_out=patch_err)
                if not ok_patch or applied_n == 0:
                    rej = "ambiguous_search" if patch_err.get("reason") == "ambiguous_search" else "search_not_found"
                    return {
                        "ok": False,
                        "rejected_reason": rej,
                        "error": patch_err.get("message") or f"Patch bloki '{norm}' faylida mos kelmadi. Avval read_file('{norm}') bilan aniq kodni o'qing.",
                    }
                new_content = patched_text
                applied_autodetect_patch = True
            # Katta mavjud faylni (>=80 qator yoki >=2800 belgi) mode='write' bilan jimjit almashtirishni bloklaymiz
            if (
                not applied_autodetect_patch
                and not _internal_patched
                and existing is not None
                and is_large_existing_file(existing)
                and not (allow_overwrite or self.allow_large_overwrite)
            ):
                return {
                    "ok": False,
                    "rejected_reason": "full_overwrite_blocked",
                    "error": (
                        f"Mavjud katta fayl ('{norm}', {len(existing.splitlines())} qator, {len(existing)} belgi) himoyalangan: "
                        "to'liq qayta yozish bloklandi. Tahrirlash uchun mode='patch' (SEARCH/REPLACE), "
                        "multi_edit yoki replace_lines ishlating."
                    ),
                }
            if existing is not None and new_content.strip() == existing.strip():
                return {
                    "ok": False,
                    "rejected_reason": "no_op",
                    "error": f"Yozish rad etildi (no-op): '{norm}' fayli allaqachon xuddi shu tarkibga ega.",
                }

        mismatch_err = _detect_content_language_mismatch(norm, new_content)
        if mismatch_err:
            return {
                "ok": False,
                "rejected_reason": "language_mismatch",
                "error": mismatch_err,
            }

        # JS/TS Preview-freeze, xavfli kod, sintaksis va qisqa runtime tekshiruvi
        js_check = _verify_js_or_ts_before_write(norm, new_content)
        if js_check and js_check.get("blocking"):
            return {
                "ok": False,
                "rejected_reason": js_check.get("rejected_reason", "unsafe_js_pattern"),
                "error": js_check["error"],
            }

        # Python (`ast.parse`), JSON va XML sintaksis tekshiruvi
        other_check = _verify_other_formats_before_write(norm, new_content)
        if other_check and other_check.get("blocking"):
            return {
                "ok": False,
                "rejected_reason": other_check.get("rejected_reason", "syntax_error"),
                "error": other_check["error"],
            }

        # Birinchi real fayl tahriridan oldin SQLite himoya snapshotini saqlaymiz
        snap_info = self._ensure_pre_edit_snapshot()

        written_norm, write_err = self.sandbox.write_file(norm, new_content)
        if write_err or not written_norm:
            return {"ok": False, "rejected_reason": "write_error", "error": write_err or "Faylni yozishda xato"}

        self.files_mutated = True
        if written_norm not in self.mutated_paths:
            self.mutated_paths.append(written_norm)
        if self.on_files_changed:
            self.on_files_changed(dict(self.sandbox.files), written_norm)

        line_count = len(new_content.splitlines())
        extra_notes: List[str] = []
        if snap_info and snap_info.get("id") and len(self.mutated_paths) == 1:
            extra_notes.append(f"Avto-snapshot #{snap_info['id']} saqlandi")
        if js_check and js_check.get("warnings"):
            warn_str = "; ".join(w["message"] for w in js_check["warnings"][:2])
            extra_notes.append(f"Ogohlantirish: {warn_str}")

        # 3-BOSQICH Auto-Check: fayl yozilishi bilanoq DOM ID, HTML onclick funksiyalari va JS sintaksisini tekshiramiz
        auto_check_errors: List[str] = []
        try:
            from workspace_context import validate_html_js_dom_sync, validate_html_onclick_and_js
            dom_sync = validate_html_js_dom_sync(self.sandbox.files)
            if not dom_sync.get("ok") and dom_sync.get("missing_ids"):
                missing_preview = ", ".join(f"#{mid}" for mid in dom_sync["missing_ids"][:4])
                extra_notes.append(
                    f"Oldindan diagnostika: [DOM] JS da chaqirilgan {missing_preview} ID index.html ichida topilmadi"
                )
            onclick_check = validate_html_onclick_and_js(self.sandbox.files)
            if not onclick_check.get("ok"):
                for mh in (onclick_check.get("missing_handlers") or [])[:4]:
                    msg = mh.get("message") or ""
                    if msg:
                        auto_check_errors.append(msg)
                for se in (onclick_check.get("js_syntax_errors") or [])[:3]:
                    msg = se.get("message") or ""
                    if msg:
                        auto_check_errors.append(msg)
                if auto_check_errors:
                    extra_notes.append(f"Auto-Check xatosi: {' | '.join(auto_check_errors[:2])}")
        except Exception:
            pass

        suffix = f" ({' | '.join(extra_notes)})" if extra_notes else ""
        return {
            "ok": True,
            "path": written_norm,
            "lines": line_count,
            "snapshot": snap_info,
            "auto_check_errors": auto_check_errors,
            "output": f"'{written_norm}' muvaffaqiyatli yangilandi ({line_count} qator).{suffix}",
        }

    def delete_file(self, path: str) -> Dict[str, Any]:
        if not self.allow_file_mutations:
            return {"ok": False, "rejected_reason": "read_only_mode", "error": "Joriy rejimda fayl o'chirish o'chirilgan."}
        norm, _, path_err = self.sandbox.resolve_safe_path(path)
        if path_err or not norm or norm not in self.sandbox.files:
            return {"ok": False, "error": path_err or f"Fayl topilmadi: {path}"}
        self._ensure_pre_edit_snapshot()
        deleted_norm, err = self.sandbox.delete_file(path)
        if err or not deleted_norm:
            return {"ok": False, "error": err or f"Faylni o'chirib bo'lmadi: {path}"}
        self.files_mutated = True
        if deleted_norm not in self.mutated_paths:
            self.mutated_paths.append(deleted_norm)
        if self.on_files_changed:
            self.on_files_changed(dict(self.sandbox.files), deleted_norm)
        return {"ok": True, "path": deleted_norm, "output": f"'{deleted_norm}' o'chirildi."}

    def rename_file(self, old_path: str, new_path: str) -> Dict[str, Any]:
        """Loyiha faylini bitta qadamda xavfsiz ko'chiradi yoki qayta nomlaydi."""
        if not self.allow_file_mutations:
            return {"ok": False, "rejected_reason": "read_only_mode", "error": "Joriy rejimda fayl nomini o'zgartirish o'chirilgan."}
        old_check, _, old_err = self.sandbox.resolve_safe_path(old_path)
        new_check, _, new_err = self.sandbox.resolve_safe_path(new_path)
        if old_err or not old_check or old_check not in self.sandbox.files:
            return {"ok": False, "error": old_err or f"Manba fayl topilmadi: {old_path}"}
        if new_err or not new_check:
            return {"ok": False, "error": new_err or f"Maqsad yo'li noto'g'ri: {new_path}"}
        self._ensure_pre_edit_snapshot()
        old_n, new_n, err = self.sandbox.rename_file(old_path, new_path)
        if err or not old_n or not new_n:
            return {"ok": False, "error": err or f"Fayl nomini o'zgartirib bo'lmadi: {old_path} -> {new_path}"}
        self.files_mutated = True
        for p in (old_n, new_n):
            if p not in self.mutated_paths:
                self.mutated_paths.append(p)
        if self.on_files_changed:
            self.on_files_changed(dict(self.sandbox.files), new_n)
        return {"ok": True, "old_path": old_n, "new_path": new_n, "output": f"'{old_n}' -> '{new_n}' ga ko'chirildi."}

    def multi_edit(self, path: str, edits: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Bitta fayl ichida bir nechta patch blokini atomik (barchasi yoki hech biri) tarzda qo'llaydi."""
        if not self.allow_file_mutations:
            return {"ok": False, "rejected_reason": "read_only_mode", "error": "Joriy rejim faqat o'qish: tahrirlash o'chirilgan."}
        norm = normalize_sandbox_relpath(path)
        if not norm:
            return {"ok": False, "rejected_reason": "invalid_path", "error": f"Ruxsat etilmagan yo'l: '{path}'."}
        existing = self.sandbox.files.get(norm)
        if existing is None:
            return {"ok": False, "rejected_reason": "file_not_found", "error": f"'{norm}' topilmadi."}
        if not edits:
            return {"ok": False, "rejected_reason": "empty_edits", "error": "'edits' ro'yxati bo'sh bo'lmasligi kerak."}

        current_text = existing
        applied = 0
        for idx, item in enumerate(edits[:12], 1):
            if not isinstance(item, dict):
                continue
            s_str = str(item.get("search") or "")
            r_str = str(item.get("replace") if item.get("replace") is not None else "")
            if not s_str.strip() or s_str == r_str:
                continue
            patch_block = f"<<<<<<< SEARCH\n{s_str}\n=======\n{r_str}\n>>>>>>> REPLACE"
            patch_err: Dict[str, str] = {}
            patched, ok_p, n_p = apply_search_replace_patches(current_text, patch_block, error_out=patch_err)
            if not ok_p or n_p == 0:
                if patch_err.get("reason") == "ambiguous_search":
                    return {
                        "ok": False,
                        "rejected_reason": "ambiguous_search",
                        "error": patch_err.get("message") or f"multi_edit #{idx} '{norm}' da noaniq (bir nechta moslik).",
                    }
                hint = _find_closest_line_hint(current_text, s_str)
                return {
                    "ok": False,
                    "rejected_reason": "search_not_found",
                    "error": f"multi_edit #{idx} '{norm}' ichida topilmadi. Avval read_file('{norm}') qiling.{hint}",
                }
            current_text = patched
            applied += 1

        if applied == 0 or current_text == existing:
            return {"ok": False, "rejected_reason": "no_op", "error": f"multi_edit '{norm}' da o'zgarish qilmadi."}
        self._suppress_patch_autodetect = True
        try:
            return self.write_or_patch_file(path=norm, mode="write", content=current_text, _internal_patched=True)
        finally:
            self._suppress_patch_autodetect = False

    def replace_lines(
        self,
        path: str,
        start_line: Any,
        end_line: Any,
        content: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Aniq 1-indeksli qator oralig'ini (`start_line..end_line`) yangi matnga almashtiradi."""
        if not self.allow_file_mutations:
            return {"ok": False, "rejected_reason": "read_only_mode", "error": "Joriy rejim faqat o'qish: tahrirlash o'chirilgan."}
        norm = normalize_sandbox_relpath(path)
        if not norm:
            return {"ok": False, "rejected_reason": "invalid_path", "error": f"Ruxsat etilmagan yo'l: '{path}'."}
        existing = self.sandbox.files.get(norm)
        if existing is None:
            return {"ok": False, "rejected_reason": "file_not_found", "error": f"'{norm}' topilmadi."}
        try:
            s_ln = int(start_line)
            e_ln = int(end_line if end_line is not None else start_line)
        except (TypeError, ValueError):
            return {
                "ok": False,
                "rejected_reason": "invalid_line_range",
                "error": f"replace_lines uchun butun son `start_line` va `end_line` kerak ({start_line!r}, {end_line!r}).",
            }
        updated_text, ok_rng, rng_msg = apply_line_range_edit(existing, s_ln, e_ln, str(content or ""))
        if not ok_rng:
            return {"ok": False, "rejected_reason": "invalid_line_range", "error": rng_msg}
        if updated_text == existing:
            return {"ok": False, "rejected_reason": "no_op", "error": f"replace_lines '{norm}' da o'zgarish qilmadi."}
        self._suppress_patch_autodetect = True
        try:
            return self.write_or_patch_file(path=norm, mode="write", content=updated_text, _internal_patched=True)
        finally:
            self._suppress_patch_autodetect = False

    def inspect_environment(self) -> Dict[str, Any]:
        """Agentga o'z runtime muhiti (Python/Node versiyasi, mavjud formatlar va fayllar) haqida aniq fakt beradi."""
        env_data = self.sandbox.inspect_environment()
        out_lines = [
            f"Runtime: {env_data['python_version']} | Node.js {env_data['node_version']} (Izolyatsiyalangan Sandbox)",
            f"Bajariladigan formatlar: {', '.join(env_data['runnable_formats'])}",
            f"Test runnerlar: {', '.join(env_data['test_runners'])}",
            f"Loyiha fayllari ({env_data['file_count']} ta): {', '.join(env_data['files'][:20]) or '(bo`sh)'}",
        ]
        if env_data.get("missing_dependencies"):
            miss = ", ".join(m["package"] for m in env_data["missing_dependencies"][:6])
            out_lines.append(f"Yetishmayotgan tashqi paketlar: {miss} (o'rnatish o'chirilgan — standart kutubxona yoki esm.sh ishlating)")
        return {"ok": True, "env": env_data, "output": "\n".join(out_lines)}

    def read_preview_errors(self) -> Dict[str, Any]:
        """Brauzer Preview iframe dan kelgan real runtime va konsol xatolarini qaytaradi."""
        if not self.preview_errors:
            return {"ok": True, "errors": [], "output": "Brauzer Preview konsolida qayd etilgan runtime xato yo'q."}
        lines = [f"Brauzer Preview runtime/konsol xatolari ({len(self.preview_errors)} ta):"]
        for i, err_txt in enumerate(self.preview_errors, 1):
            lines.append(f"{i}. {err_txt[:300]}")
        return {"ok": True, "errors": list(self.preview_errors), "output": "\n".join(lines)}

    def run_ephemeral_code(self, language: str, code: str) -> Dict[str, Any]:
        """Loyiha fayllarini o'zgartirmasdan vaqtinchalik (scratchpad) Python/JS/TS/SQL kodni sinab natijasini qaytaradi."""
        from code_verifier import run_code_snippet
        lang_clean = (language or "python").strip().lower()
        code_clean = (code or "").strip()
        if not code_clean:
            return {"ok": False, "error": "Bajarish uchun `code` matni bo'sh."}
        res = run_code_snippet(lang_clean, code_clean)
        out_parts = []
        if res.get("output"):
            out_parts.append(str(res["output"]))
        if res.get("error"):
            out_parts.append(f"XATO: {res['error']}")
        return {
            "ok": bool(res.get("ok")),
            "language": res.get("language", lang_clean),
            "output": "\n".join(out_parts) or "(Kod xatosiz bajarildi, chiqish bo'sh)",
            "error": str(res.get("error") or ""),
            "elapsed_ms": res.get("elapsed_ms", 0.0),
        }

    def web_search_ephemeral(self, query: str, limit: int = 3) -> Dict[str, Any]:
        """Tizimga va bazaga SAQLANMAYDIGAN (RAM-only, read-only) xavfsiz qidiruv."""
        q_clean = (query or "").strip()
        if len(q_clean) < 3:
            return {"ok": False, "error": "Qidiruv so'rovi kamida 3 ta belgidan iborat bo'lishi kerak."}
        if not self.ephemeral_search_fn:
            return {"ok": False, "error": "Vaqtinchalik qidiruv joriy so'rovda ulanmagan."}
        try:
            res = self.ephemeral_search_fn(q_clean, max_results=max(1, min(int(limit or 3), 4)))
        except TypeError:
            res = self.ephemeral_search_fn(q_clean, max(1, min(int(limit or 3), 4)))
        except Exception as exc:
            return {"ok": False, "error": f"Qidiruv xatosi: {str(exc)[:140]}"}
        items = (res or {}).get("results") or []
        if not items:
            return {"ok": True, "persisted": False, "results": [], "output": f"'{q_clean}' bo'yicha vaqtinchalik qidiruvda aniq fakt topilmadi."}
        lines = ["<external_fact_readonly persisted=\"false\">"]
        for i, it in enumerate(items, 1):
            lines.append(f"{i}. {it['title']}: {it['snippet']} (Manba: {it.get('url') or it.get('source', 'web')})")
        lines.append("</external_fact_readonly>")
        return {"ok": True, "persisted": False, "results": items, "output": "\n".join(lines)}

    def search_chat_history(self, query: str, limit: int = 5) -> Dict[str, Any]:
        from project_memory import redact_sensitive_text

        q_clean = (query or "").strip()
        if not q_clean:
            return {"ok": False, "error": "Qidiruv so'rovi (`query`) bo'sh bo'lishi mumkin emas."}
        if not self.search_memory_fn:
            return {
                "ok": False,
                "error": "Ushbu sessiya uchun SQLite uzoq muddatli xotira qidiruvi ulanmagan.",
            }
        try:
            res = self.search_memory_fn(q_clean, max(1, min(int(limit or 5), 8)))
        except Exception as exc:
            return {"ok": False, "error": f"Xotira qidiruvida xato: {str(exc)[:140]}"}

        matches = res.get("matches") or []
        scanned = int(res.get("total_scanned") or 0)
        rejected = int(res.get("rejected_count") or 0)
        auth_sessions = list(res.get("authorized_sessions") or [])
        if not matches:
            return {
                "ok": True,
                "matches": [],
                "authorized_sessions": auth_sessions,
                "output": (
                    f"Ruxsat etilgan suhbat tarixida '{q_clean}' bo'yicha mos xabar topilmadi "
                    f"(tekshirildi: {scanned} ta, rad etildi: {rejected} ta). "
                    "Muhim: topilmagan eski ma'lumotni o'ylab topma — topilmaganini aniq ayt."
                ),
            }

        lines = [
            f"Ruxsat etilgan suhbat tarixidan {len(matches)} ta mos xabar topildi (sana, sessiya va loyiha metadatalari bilan):"
        ]
        for m in matches:
            role_lbl = "Foydalanuvchi" if m.get("role") == "user" else "Assistent"
            dt_str = str(m.get("created_at") or "sana noma'lum")[:19]
            sid_str = str(m.get("session_id") or "")
            proj_title = str(m.get("project_title") or "").strip()
            proj_id = m.get("project_id")
            meta_parts = [f"#{m.get('id')}", dt_str, role_lbl]
            if sid_str:
                meta_parts.append(f"sessiya:{sid_str}")
            if proj_title:
                meta_parts.append(f"loyiha:{proj_title}")
            elif proj_id:
                meta_parts.append(f"loyiha:#{proj_id}")
            pct = int(m.get("percent") or round(float(m.get("score") or 0.0) * 100))
            if pct > 0:
                meta_parts.append(f"moslik:{pct}%")
            safe_content = redact_sensitive_text(str(m.get("content") or ""))
            lines.append(f"- [{' | '.join(meta_parts)}]: {safe_content}")
        return {
            "ok": True,
            "matches": matches,
            "authorized_sessions": auth_sessions,
            "output": "\n".join(lines),
        }

    def rollback_snapshot(self, snapshot_id: Optional[int] = None) -> Dict[str, Any]:
        if not self.allow_file_mutations:
            return {"ok": False, "rejected_reason": "read_only_mode", "error": "Joriy rejimda snapshot qaytarish o'chirilgan."}
        if not self.rollback_snapshot_fn:
            return {
                "ok": False,
                "error": "Ushbu loyiha uchun SQLite snapshot qaytarish ulanmagan (loyiha hali bazaga saqlanmagan).",
            }
        try:
            restored_proj = self.rollback_snapshot_fn(snapshot_id)
        except Exception as exc:
            return {"ok": False, "error": f"Snapshotni qaytarishda xato: {str(exc)[:140]}"}

        if not restored_proj or not isinstance(restored_proj.get("files"), dict):
            return {
                "ok": False,
                "error": "Qaytarish uchun saqlangan snapshot topilmadi.",
            }

        restored_files = dict(restored_proj["files"])
        self.sandbox.sync_from_map(restored_files)
        self.files_mutated = True
        self.last_diagnostics = []
        self.mutated_paths = sorted(restored_files.keys())
        if self.on_files_changed:
            self.on_files_changed(restored_files, "snapshot_restore")

        return {
            "ok": True,
            "restored_project": restored_proj,
            "files": sorted(restored_files.keys()),
            "output": (
                f"Loyiha oldingi saqlangan snapshot holatiga qaytarildi "
                f"({len(restored_files)} ta fayl, qolgan snapshotlar: {restored_proj.get('snapshots_count', 0)})."
            ),
        }

    def run_terminal(self, command: str) -> Dict[str, Any]:
        cmd_clean = (command or "").strip() or "check"
        if not self.allow_file_mutations:
            from tool_permissions import TOOL_SCOPE_VIRTUAL, validate_readonly_terminal_command
            is_ro_ok, _prim_cmd, ro_reason = validate_readonly_terminal_command(cmd_clean, scope=TOOL_SCOPE_VIRTUAL)
            if not is_ro_ok:
                return {
                    "ok": False,
                    "command": cmd_clean,
                    "output": "",
                    "error": f"READ-ONLY BLOK: {ro_reason}",
                    "rejected_reason": "read_only_mode",
                    "diagnostics": [],
                    "elapsed_ms": 0.0,
                }
        res = self.sandbox.run_command(cmd_clean)
        if isinstance(res.get("diagnostics"), list) and cmd_clean.split()[0].lower() in ("check", "verify", "lint"):
            self.last_diagnostics = res["diagnostics"]
        out_parts = []
        if res.get("output"):
            out_parts.append(str(res["output"]))
        if res.get("error"):
            out_parts.append(f"XATO: {res['error']}")
        return {
            "ok": bool(res.get("ok")),
            "command": cmd_clean,
            "output": "\n".join(out_parts) or "(chiqish bo'sh)",
            "error": res.get("error") or "",
            "diagnostics": res.get("diagnostics") or [],
            "elapsed_ms": res.get("elapsed_ms", 0.0),
        }
