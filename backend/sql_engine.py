"""
Lokal Studio Ma'lumotlar Ombori (`data.db`): Suhbatlar Xotirasi, Loyihalar, Sozlamalar va O'qitish Namunalari.
(Oflayn RAG bilimlar bazasi alohida `offline_rag.db` da yuritiladi.)
"""

import copy
import io
import json
import os
import re
import sqlite3
import threading
import zipfile
from datetime import datetime
from typing import Dict, List, Any, Optional, Sequence
from uzbek_nlp import (
    normalize_uzbek_text,
    UZBEK_STOPWORDS,
)

DB_PATH = os.path.join(os.path.dirname(__file__), "data.db")
_db_ready_mtime: Optional[float] = None
_PROFILE_CACHE_LOCK = threading.Lock()
_PROFILE_CACHE: Dict[tuple[str, str], Dict[str, Any]] = {}
_CHAT_DB_LOCK = threading.RLock()


def _strip_think_for_fts(text: str) -> str:
    raw = str(text or "")
    if not raw:
        return ""
    cleaned = re.sub(r"<think>[\s\S]*?(?:</think>|$)", " ", raw, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", cleaned).strip()


def _build_chat_fts_stemmed(text: str) -> str:
    clean = _strip_think_for_fts(text)
    if not clean:
        return ""
    try:
        from offline_rag_db import build_stemmed_text
        return build_stemmed_text(clean)
    except Exception:
        from uzbek_nlp import stem_uzbek_word
        words = re.findall(r"[a-zA-Z0-9_#.\-']{2,}", normalize_uzbek_text(clean).lower())
        stems: List[str] = []
        for w in words:
            st_info = stem_uzbek_word(w.strip("'.-_"))
            st = st_info.get("stem", "") if isinstance(st_info, dict) else str(st_info or "")
            if st and len(st) >= 2:
                stems.append(st)
        return " ".join(stems)


def get_connection(skip_auto_init: bool = False) -> sqlite3.Connection:
    global _db_ready_mtime
    need_init = not os.path.exists(DB_PATH) or os.path.getsize(DB_PATH) < 4096
    if need_init and not skip_auto_init:
        try:
            init_db()
        except Exception:
            pass
    conn = sqlite3.connect(DB_PATH, timeout=20.0)
    conn.row_factory = sqlite3.Row
    # busy_timeout HAR DOIM birinchi bo'lishi shart (database is locked xatosini oldini olish)
    conn.execute("PRAGMA busy_timeout=15000;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute("PRAGMA temp_store=FILE;")
    conn.execute("PRAGMA mmap_size=0;")
    conn.execute("PRAGMA cache_size=-4000;")
    return conn


# Suhbat tarixida qidiruvda ortiqcha umumiy suhbat fe'llarini filtrlash uchun
CONVERSATIONAL_NOISE_WORDS = {
    "olasanmi", "olasizmi", "bilasanmi", "bilasizmi", "bera", "berasanmi",
    "tekshirib", "tekshirish", "yordam", "masala", "masalalarimni", "masalalarni",
    "savol", "savolim", "javob", "tahlil", "qila", "qilasanmi", "demadim",
    "dedim", "so'ramadim", "soramadim", "nega", "nimaga", "qanday", "salom",
    "qalaysan", "qalaysiz", "rahmat", "tashakkur", "mohiyat", "asosiy",
}


def auto_close_html_tags(html_fragment: str) -> tuple[str, List[str]]:
    """
    Ochiq qolgan HTML teglarini avtomatik yopadi va avtomatlashtirilgan teglar ro'yxatini qaytaradi.
    """
    void_tags = {
        "area", "base", "br", "col", "embed", "hr", "img", "input",
        "link", "meta", "param", "source", "track", "wbr",
    }
    tracked_tags = {
        "div", "section", "main", "header", "footer", "nav", "ul", "ol", "li",
        "button", "form", "label", "select", "option", "textarea", "span", "p",
        "h1", "h2", "h3", "h4", "a", "strong", "em", "article", "aside",
        "table", "thead", "tbody", "tr", "th", "td",
    }
    stack: List[str] = []
    auto_closed: List[str] = []

    out_parts: List[str] = []
    last_idx = 0
    tag_pattern = re.compile(r"</?([a-zA-Z0-9]+)(?:\s[^>]*)?>")
    for match in tag_pattern.finditer(html_fragment):
        full_tag = match.group(0)
        tag_name = match.group(1).lower()
        if tag_name in void_tags or full_tag.endswith("/>"):
            continue
        if full_tag.startswith("</"):
            if tag_name in stack:
                out_parts.append(html_fragment[last_idx:match.start()])
                while stack:
                    popped = stack.pop()
                    if popped == tag_name:
                        break
                    closing_inner = f"</{popped}>"
                    out_parts.append(closing_inner)
                    auto_closed.append(closing_inner)
                out_parts.append(full_tag)
                last_idx = match.end()
        else:
            if tag_name in tracked_tags:
                stack.append(tag_name)

    out_parts.append(html_fragment[last_idx:])
    repaired = "".join(out_parts)
    while stack:
        unclosed = stack.pop()
        repaired += f"\n</{unclosed}>"
        auto_closed.append(f"</{unclosed}>")

    return repaired, auto_closed


def verify_and_repair_project_files(
    files_map: Dict[str, str],
    project_title: str = "Web Loyiha",
) -> tuple[Dict[str, str], Dict[str, Any]]:
    """
    Loyiha fayllarini (index.html, style.css, app.js) avtomatik tekshiradi,
    ochiq qolgan teglar va qavslarni to'g'rilaydi hamda DOM ID mosligini tahlil qiladi.
    """
    repaired = dict(files_map)
    checks: List[str] = []
    auto_fixes: List[str] = []

    html = (repaired.get("index.html") or "").strip()
    css = (repaired.get("style.css") or "").strip()
    js = (repaired.get("app.js") or "").strip()
    safe_title = (project_title or "Web Loyiha").strip() or "Web Loyiha"

    # 1. HTML teglarini avtomatik yopish va HTML5 qobig'ini ta'minlash
    if html:
        fixed_html, closed_tags = auto_close_html_tags(html)
        if closed_tags:
            auto_fixes.append(f"HTML teglar avtomatik yopildi: {', '.join(closed_tags[:4])}")
        if "<html" in fixed_html.lower():
            has_inline_style = "<style" in fixed_html.lower()
            has_inline_script = bool(re.search(r"<script(?![^>]*\bsrc\s*=)[^>]*>", fixed_html, flags=re.IGNORECASE))
            if css and not has_inline_style and "style.css" not in fixed_html and "</head>" in fixed_html.lower():
                fixed_html = re.sub(
                    r"</head>",
                    '  <link rel="stylesheet" href="style.css" />\n</head>',
                    fixed_html,
                    count=1,
                    flags=re.IGNORECASE,
                )
                auto_fixes.append("<link href=\"style.css\"> ulandi")
            if js and not has_inline_script and "app.js" not in fixed_html and "</body>" in fixed_html.lower():
                fixed_html = re.sub(
                    r"</body>",
                    '  <script src="app.js"></script>\n</body>',
                    fixed_html,
                    count=1,
                    flags=re.IGNORECASE,
                )
                auto_fixes.append("<script src=\"app.js\"> ulandi")
        repaired["index.html"] = fixed_html
        checks.append("index.html saqlandi")

    # 2. CSS tekshiruvi (foydalanuvchi/model stillariga jimgina Dark Mode qo'shilmaydi)
    if css:
        open_braces = css.count("{")
        close_braces = css.count("}")
        if open_braces == close_braces:
            checks.append("style.css qavslar balansi to'g'ri")
        else:
            auto_fixes.append(f"style.css qavslar nomuvofiqligi aniqlandi ('{{'={open_braces}, '}}'={close_braces})")
        repaired["style.css"] = css

    # 3. JavaScript V8 sintaksisi va DOM ID bog'lanishi tekshiruvi (kodsiz buzmasdan diagnostika)
    if js:
        try:
            from code_verifier import check_and_repair_js_syntax
            js_syntax_res = check_and_repair_js_syntax(js)
            js = js_syntax_res.get("code", js)
            if js_syntax_res.get("repaired"):
                auto_fixes.append("app.js sintaksis/qavs balansi avtomatik tiklandi")
            if js_syntax_res.get("ok"):
                checks.append("app.js V8 (Node.js) sintaksis tekshiruvidan muvaffaqiyatli o'tdi")
            elif js_syntax_res.get("error"):
                auto_fixes.append(f"app.js sintaksis xatoligi: {js_syntax_res['error']}")
        except Exception:
            pass

        repaired["app.js"] = js

    # Qo'shimcha JS, Python va JSON fayllarni tekshirish (app.js bo'lmasa ham ishlaydi)
    for extra_fname, extra_val in list(repaired.items()):
        if extra_fname in ("index.html", "style.css", "app.js") or not isinstance(extra_val, str) or not extra_val.strip():
            continue
        if extra_fname.endswith((".js", ".mjs", ".cjs")):
            try:
                from code_verifier import check_and_repair_js_syntax
                ex_res = check_and_repair_js_syntax(extra_val)
                repaired[extra_fname] = ex_res.get("code", extra_val)
                if ex_res.get("repaired"):
                    auto_fixes.append(f"{extra_fname}: sintaksis/qavs balansi avtomatik tiklandi")
                if ex_res.get("ok"):
                    checks.append(f"{extra_fname}: V8 sintaksis to'g'ri")
                elif ex_res.get("error"):
                    auto_fixes.append(f"{extra_fname} sintaksis ogohlantirishi: {ex_res['error']}")
            except Exception:
                pass
        elif extra_fname.endswith(".py"):
            try:
                import ast as _py_ast
                cleaned_py = re.sub(r"^```(?:python|py)?\s*\n|\n```\s*$", "", extra_val.strip(), flags=re.IGNORECASE)
                if cleaned_py != extra_val.strip():
                    repaired[extra_fname] = cleaned_py + "\n"
                    auto_fixes.append(f"{extra_fname}: ortiqcha markdown chegaralari tozalandi")
                _py_ast.parse(repaired[extra_fname], filename=extra_fname)
                checks.append(f"{extra_fname}: Python AST sintaksis to'g'ri")
            except SyntaxError as py_err:
                auto_fixes.append(f"{extra_fname} Python sintaksis xatoligi (qator {py_err.lineno}): {py_err.msg}")
            except Exception:
                pass
        elif extra_fname.endswith(".json"):
            try:
                json.loads(extra_val)
                checks.append(f"{extra_fname}: JSON formati to'g'ri")
            except Exception as j_exc:
                auto_fixes.append(f"{extra_fname} JSON xatoligi: {str(j_exc)[:100]}")

    has_any_js = any(
        fn.lower().endswith((".js", ".mjs", ".cjs"))
        and not fn.lower().endswith((".test.js", ".spec.js"))
        and isinstance(val, str)
        and val.strip()
        for fn, val in repaired.items()
    )
    dom_missing_list = []
    if (repaired.get("index.html") or "").strip() and has_any_js:
        from workspace_context import validate_html_js_dom_sync
        dom_sync = validate_html_js_dom_sync(repaired)
        missing_ids = dom_sync["missing_ids"]
        js_ids = dom_sync["js_ids"]
        dom_missing_list = list(missing_ids)
        if missing_ids:
            auto_fixes.append(
                f"HTML <-> JS DOM nomuvofiqligi: {', '.join('#' + m for m in missing_ids[:4])} index.html da topilmadi"
            )
        elif js_ids:
            checks.append(f"JS va index.html DOM ID bog'lanishlari mos ({len(js_ids)} ta ID)")

    try:
        from code_verifier import diagnose_project_files
        diagnostics_list = diagnose_project_files(repaired)
    except Exception:
        diagnostics_list = []

    has_error_diag = any(d.get("severity") == "error" for d in diagnostics_list)
    report = {
        "ok": len(dom_missing_list) == 0 and not has_error_diag,
        "checks": checks,
        "auto_fixes": auto_fixes,
        "missing_dom_ids": dom_missing_list,
        "files_verified": list(repaired.keys()),
        "diagnostics": diagnostics_list,
    }
    return repaired, report


def split_combined_html_to_files(code_content: str) -> Dict[str, str]:
    """
    Yagona HTML kodini yoki qisqa HTML bo'lagini haqiqiy papka fayllariga (index.html, style.css, app.js) ajratadi
    va barcha standart teglarni avtomatlashtiradi.
    """
    raw = (code_content or "").strip()
    if not raw:
        return {
            "index.html": (
                "<!DOCTYPE html>\n"
                "<html lang=\"uz\">\n"
                "<head>\n"
                "  <meta charset=\"UTF-8\" />\n"
                "  <meta name=\"viewport\" content=\"width=device-width, initial-scale=1.0\" />\n"
                "  <title>Yangi Loyiha</title>\n"
                "  <link rel=\"stylesheet\" href=\"style.css\" />\n"
                "</head>\n"
                "<body>\n"
                "  <main id=\"app\"></main>\n"
                "  <script src=\"app.js\"></script>\n"
                "</body>\n"
                "</html>"
            ),
            "style.css": (
                "* { box-sizing: border-box; margin: 0; padding: 0; font-family: system-ui, sans-serif; }\n"
                "body { background-color: #0f172a; color: #f8fafc; min-height: 100vh; padding: 24px; }\n"
            ),
            "app.js": "// Loyiha asosiy JavaScript moduli\n",
        }

    styles: List[str] = []
    scripts: List[str] = []

    def _extract_style(m: re.Match) -> str:
        styles.append(m.group(1).strip())
        return ""

    def _extract_script(m: re.Match) -> str:
        scripts.append(m.group(1).strip())
        return ""

    html_body = re.sub(r"<style[^>]*>([\s\S]*?)</style>", _extract_style, raw, flags=re.IGNORECASE)
    html_body = re.sub(r"<script(?![^>]*\bsrc\s*=)[^>]*>([\s\S]*?)</script>", _extract_script, html_body, flags=re.IGNORECASE).strip()

    css_text = "\n\n".join(s for s in styles if s) or (
        "* { box-sizing: border-box; margin: 0; padding: 0; font-family: system-ui, sans-serif; }\n"
        "body { background-color: #0f172a; color: #f8fafc; min-height: 100vh; padding: 24px; }"
    )
    js_text = "\n\n".join(s for s in scripts if s) or "// Asosiy interaktiv mantiq\n"

    initial_map = {
        "index.html": html_body,
        "style.css": css_text,
        "app.js": js_text,
    }
    repaired_map, _ = verify_and_repair_project_files(initial_map)
    return repaired_map


def combine_files_for_preview(files_dict: Dict[str, str]) -> str:
    """
    Loyiha papkasidagi index.html, style.css va app.js fayllarini Live Preview iframe uchun yagona HTML oqimiga birlashtiradi.
    """
    html = files_dict.get("index.html", "")
    css = files_dict.get("style.css", "")
    js = files_dict.get("app.js", "")

    # Qo'shimcha .css va .js fayllarni ham qo'shish (test fayllarini bundan mustasno)
    extra_css = "\n".join(
        content for name, content in files_dict.items()
        if name.endswith(".css") and name != "style.css"
    )
    extra_js = "\n".join(
        content for name, content in files_dict.items()
        if name.endswith(".js")
        and name != "app.js"
        and not name.lower().endswith((".test.js", ".spec.js"))
    )
    full_css = "\n".join(x for x in [css, extra_css] if x.strip())
    full_js = "\n".join(x for x in [js, extra_js] if x.strip())

    # Tashqi link va script teglarini inline ko'rinishga almashtirish (qo'shimcha fayllar uchun ham)
    combined = html
    for fname in files_dict.keys():
        escaped = re.escape(fname)
        if fname.endswith(".css"):
            combined = re.sub(rf'<link[^>]*href=["\'](?:\./)?{escaped}["\'][^>]*>', "", combined, flags=re.IGNORECASE)
        elif fname.endswith(".js"):
            combined = re.sub(rf'<script[^>]*src=["\'](?:\./)?{escaped}["\'][^>]*>\s*</script>', "", combined, flags=re.IGNORECASE)

    if full_css.strip():
        if re.search(r"</head>", combined, flags=re.IGNORECASE):
            combined = re.sub(
                r"</head>",
                lambda _m: f"<style>\n{full_css}\n</style>\n</head>",
                combined,
                count=1,
                flags=re.IGNORECASE,
            )
        else:
            combined = f"<style>\n{full_css}\n</style>\n" + combined

    if full_js.strip():
        if re.search(r"</body>", combined, flags=re.IGNORECASE):
            combined = re.sub(
                r"</body>",
                lambda _m: f"<script>\n{full_js}\n</script>\n</body>",
                combined,
                count=1,
                flags=re.IGNORECASE,
            )
        else:
            combined = combined + f"\n<script>\n{full_js}\n</script>"

    return combined


# O'zbek dasturchi & kod arxitektori modelini QLoRA / Unsloth bilan o'qitish uchun tayanch "Oltin Dataset"
INITIAL_TRAINING_SAMPLES = [
    {
        "category": "coding",
        "instruction": "O'zbek so'mida valyuta konvertori web ilovasi yarat. Dollar, Yevro va Rublni so'mga aylantirsin.",
        "input_context": "",
        "output_response": (
            "Valyuta konvertori uchun to'liq va ishlaydigan kodni quyidagi fayllar bo'yicha tayyorladim:\n\n"
            "```html\n"
            "<!DOCTYPE html>\n"
            "<html lang=\"uz\">\n"
            "<head>\n"
            "  <meta charset=\"UTF-8\" />\n"
            "  <meta name=\"viewport\" content=\"width=device-width, initial-scale=1.0\" />\n"
            "  <title>Valyuta Konvertori</title>\n"
            "  <link rel=\"stylesheet\" href=\"style.css\" />\n"
            "</head>\n"
            "<body>\n"
            "  <div class=\"card\">\n"
            "    <h2>Valyuta Konvertori</h2>\n"
            "    <div class=\"form-group\">\n"
            "      <label for=\"amount\">Summa:</label>\n"
            "      <input type=\"number\" id=\"amount\" placeholder=\"Masalan: 100\" value=\"100\" />\n"
            "    </div>\n"
            "    <div class=\"form-group\">\n"
            "      <label for=\"currency\">Valyutani tanlang:</label>\n"
            "      <select id=\"currency\">\n"
            "        <option value=\"USD\">AQSH Dollari (USD)</option>\n"
            "        <option value=\"EUR\">Yevro (EUR)</option>\n"
            "        <option value=\"RUB\">Rossiya Rubli (RUB)</option>\n"
            "      </select>\n"
            "    </div>\n"
            "    <button id=\"convert-btn\" type=\"button\">Hisoblash</button>\n"
            "    <div id=\"result\" class=\"result-box\"></div>\n"
            "  </div>\n"
            "  <script src=\"app.js\"></script>\n"
            "</body>\n"
            "</html>\n"
            "```\n\n"
            "```css\n"
            "* { box-sizing: border-box; margin: 0; padding: 0; font-family: system-ui, sans-serif; }\n"
            "body { background: #0b0f19; color: #f1f5f9; min-height: 100vh; display: flex; align-items: center; justify-content: center; padding: 20px; }\n"
            ".card { background: #131b2e; border: 1px solid rgba(255,255,255,0.1); border-radius: 16px; padding: 28px; width: 100%; max-width: 420px; box-shadow: 0 10px 25px rgba(0,0,0,0.5); }\n"
            "h2 { font-size: 20px; margin-bottom: 20px; text-align: center; color: #ffffff; }\n"
            ".form-group { margin-bottom: 16px; }\n"
            "label { display: block; font-size: 13px; margin-bottom: 6px; color: #94a3b8; }\n"
            "input, select { width: 100%; padding: 10px 14px; border-radius: 10px; background: #070a12; border: 1px solid rgba(255,255,255,0.15); color: #fff; font-size: 14px; outline: none; }\n"
            "button { width: 100%; padding: 12px; border-radius: 10px; background: #4f46e5; color: #fff; font-weight: 600; font-size: 14px; border: none; cursor: pointer; transition: background 0.2s; }\n"
            "button:hover { background: #4338ca; }\n"
            ".result-box { margin-top: 18px; padding: 14px; border-radius: 10px; background: rgba(79, 70, 229, 0.15); border: 1px solid rgba(79, 70, 229, 0.3); font-size: 15px; font-weight: 600; text-align: center; color: #a5b4fc; display: none; }\n"
            "```\n\n"
            "```javascript\n"
            "const RATES = { USD: 12850, EUR: 13900, RUB: 135 };\n\n"
            "document.addEventListener('DOMContentLoaded', () => {\n"
            "  const amountInput = document.getElementById('amount');\n"
            "  const currencySelect = document.getElementById('currency');\n"
            "  const convertBtn = document.getElementById('convert-btn');\n"
            "  const resultBox = document.getElementById('result');\n\n"
            "  function calculate() {\n"
            "    const val = parseFloat(amountInput.value) || 0;\n"
            "    const curr = currencySelect.value;\n"
            "    const rate = RATES[curr] || 1;\n"
            "    const total = val * rate;\n"
            "    resultBox.style.display = 'block';\n"
            "    resultBox.textContent = `${val.toLocaleString()} ${curr} = ${total.toLocaleString()} so'm`;\n"
            "  }\n\n"
            "  convertBtn.addEventListener('click', calculate);\n"
            "  amountInput.addEventListener('keyup', (e) => { if (e.key === 'Enter') calculate(); });\n"
            "  calculate();\n"
            "});\n"
            "```\n\n"
            "Ushbu kod valyutani real vaqtda so'mga aylantirib beradi va har qanday brauzerda to'liq mustaqil ishlaydi."
        )
    },
    {
        "category": "continuation",
        "instruction": "Sening avvalgi javobing aynan mana bu yerda to'xtab qolgan edi:\n«...function handleSearch(query) {\n  const sanitized = query.trim().toLowerCase();\n  if (!sanit»\nQAT'IY TALAB: Hech qanday salomlashish, kirish so'zlari yoki yuqoridagi kodni qaytadan boshidan yozma! Aynan to'xtagan nuqtadan boshlab keyingi so'z va kod satrlari bilan davom ettir va to'liq yakunla.",
        "input_context": "",
        "output_response": (
            "ized) return [];\n\n"
            "  return items.filter(item => {\n"
            "    const titleMatch = item.title.toLowerCase().includes(sanitized);\n"
            "    const tagMatch = (item.tags || []).some(t => t.toLowerCase().includes(sanitized));\n"
            "    return titleMatch || tagMatch;\n"
            "  });\n"
            "}\n"
            "```\n\n"
            "Bu funksiya bo'sh satr kiritilganda bo'sh massiv qaytaradi, qolgan holatlarda esa sarlavha va teglar bo'yicha aniq filtrlab beradi."
        )
    },
    {
        "category": "explanation",
        "instruction": "JavaScript'da Closure (yopiq muhit) nima va u amalda nima uchun kerak? Oddiy va hayotiy misol bilan tushuntir.",
        "input_context": "",
        "output_response": (
            "Closure (yopiq muhit) — bu ichki funksiyaning o'zi yaratilgan tashqi funksiya o'zgaruvchilarini, hatto tashqi funksiya o'z ishini tugatib bo'lgandan keyin ham eslab qolish va ulardan foydalana olish qobiliyatidir.\n\n"
            "**Oddiy hayotiy misol:**\n"
            "Tasavvur qil, har bir kassirning o'z seyfi bor. Seyf ichidagi pulga faqat o'sha kassirning o'zi qo'l tekkiza oladi, tashqaridagi odamlar esa uni to'g'ridan-to'g'ri o'g'irlay olmaydi:\n\n"
            "```javascript\n"
            "function yaratKassa() {\n"
            "  let balans = 0; // Tashqaridan yashirin xususiy o'zgaruvchi\n\n"
            "  return {\n"
            "    pulQo'shish: function(miqdor) {\n"
            "      balans += miqdor;\n"
            "      return `Yangi balans: ${balans} so'm`;\n"
            "    },\n"
            "    balansniKo'rish: function() {\n"
            "      return balans;\n"
            "    }\n"
            "  };\n"
            "}\n\n"
            "const kassa1 = yaratKassa();\n"
            "console.log(kassa1.pulQo'shish(50000)); // Yangi balans: 50000 so'm\n"
            "console.log(kassa1.balansniKo'rish()); // 50000\n"
            "// kassa1.balans = 0; deb tashqaridan o'zgartirib bo'lmaydi!\n"
            "```\n\n"
            "**Amalda nima uchun kerak?**\n"
            "1. **Ma'lumotlarni inkapsulyatsiya qilish**: O'zgaruvchilarni global ifloslanishdan va tasodifiy o'zgartirishlardan himoyalaydi.\n"
            "2. **Fabrika funksiyalari va holat saqlash**: React hooklari (`useState`) va debounce/throttle kabi optimallashtirish vositalari 100% closure ustiga qurilgan."
        )
    },
    {
        "category": "debugging",
        "instruction": "React'da 'Cannot update a component while rendering a different component' xatosi nima sababdan chiqadi va uni qanday to'g'irlayman?",
        "input_context": "",
        "output_response": (
            "Bu xato bitta komponent o'zining JSX qismini chizayotgan (render qilayotgan) paytda boshqa bir komponentning yoki ota-komponentning `setState` funksiyasini to'g'ridan-to'g'ri chaqirib yuborganida yuz beradi.\n\n"
            "React bir vaqtning o'zida ikkita har xil render jarayonini aralashtirib yuborolmaydi.\n\n"
            "**Xato yozilgan kod:**\n"
            "```jsx\n"
            "function UserProfile({ onUserLoaded, user }) {\n"
            "  // XATO: JSX chizilayotgan vaqtda to'g'ridan-to'g'ri setState chaqirilmoqda\n"
            "  if (user) {\n"
            "    onUserLoaded(user.name);\n"
            "  }\n"
            "  return <div>{user?.name}</div>;\n"
            "}\n"
            "```\n\n"
            "**To'g'ri yechim — `useEffect` yoki hodisaga (event handler) ko'chirish:**\n"
            "```jsx\n"
            "import { useEffect } from 'react';\n\n"
            "function UserProfile({ onUserLoaded, user }) {\n"
            "  useEffect(() => {\n"
            "    if (user) {\n"
            "      onUserLoaded(user.name);\n"
            "    }\n"
            "  }, [user, onUserLoaded]); // Faqat user o'zgarganda va render tugagach ishlaydi\n\n"
            "  return <div>{user?.name}</div>;\n"
            "}\n"
            "```\n\n"
            "Bunday holatlarda holat o'zgarishini doimo hodisaga (masalan, `onClick`) yoki `useEffect` ichiga o'tkazish kerak."
        )
    }
]


def init_db() -> None:
    with _PROFILE_CACHE_LOCK:
        _PROFILE_CACHE.clear()
    conn = get_connection(skip_auto_init=True)
    try:
        cur_mode = str(conn.execute("PRAGMA journal_mode;").fetchone()[0]).lower()
        if cur_mode != "wal":
            conn.execute("PRAGMA journal_mode=WAL;")
    except sqlite3.OperationalError:
        pass
    cur = conn.cursor()

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS training_samples (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            category TEXT NOT NULL,
            instruction TEXT NOT NULL,
            input_context TEXT DEFAULT '',
            output_response TEXT NOT NULL,
            source TEXT DEFAULT 'curated',
            quality_score REAL DEFAULT 1.0,
            created_at TEXT NOT NULL
        );
        """
    )
    cur.execute("CREATE INDEX IF NOT EXISTS idx_training_category ON training_samples(category);")

    # Oflayn RAG endi alohida `offline_rag.db` faylida saqlanadi; eski dublikat jadvallarni tozalaymiz
    cur.execute("DROP TABLE IF EXISTS knowledge_fts;")
    cur.execute("DROP TABLE IF EXISTS knowledge_items;")

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS interaction_memory (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_query TEXT NOT NULL,
            detected_intent TEXT NOT NULL,
            stemmed_roots TEXT NOT NULL,
            sql_matches_count INTEGER NOT NULL,
            rag_matches_count INTEGER NOT NULL,
            model_used TEXT NOT NULL,
            latency_ms INTEGER NOT NULL,
            created_at TEXT NOT NULL
        );
        """
    )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS chat_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        """
    )
    cur.execute("CREATE INDEX IF NOT EXISTS idx_chat_history_session ON chat_history(session_id, id);")

    # 5-BOSQICH: Har bir chat_id (session_id) bo'yicha diskdagi SQLite FTS5 xotira indeksi
    cur.execute(
        """
        CREATE VIRTUAL TABLE IF NOT EXISTS chat_history_fts USING fts5(
            session_id UNINDEXED,
            role UNINDEXED,
            content,
            stemmed_text,
            tokenize='unicode61 remove_diacritics 2'
        );
        """
    )

    # Uzoq suhbatlar uchun avto-xulosalash va faktlar xotirasi jadvali
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS session_memories (
            session_id TEXT PRIMARY KEY,
            summary TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        """
    )

    # Loyiha versiyalari tarixi (Undo / Restore Snapshot) jadvali
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS project_snapshots (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            project_id INTEGER NOT NULL,
            label TEXT NOT NULL,
            files_json TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        """
    )
    cur.execute("CREATE INDEX IF NOT EXISTS idx_project_snapshots_proj ON project_snapshots(project_id, id);")

    # Phase 3.1: Har bir loyiha uchun alohida, ixcham va doimiy Project Memory jadvali
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS project_memories (
            project_id INTEGER PRIMARY KEY,
            memory_json TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        """
    )

    # Doimiy tizim sozlamalari (masalan: Custom System Prompt server qayta ishga tushganda ham saqlanib qoladi)
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS app_settings (
            setting_key TEXT PRIMARY KEY,
            setting_value TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        """
    )

    # Barcha suhbat va loyihalar bo'ylab amal qiluvchi Yaxlit Foydalanuvchi Profili jadvali
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS user_profiles (
            profile_key TEXT PRIMARY KEY,
            profile_json TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        """
    )

    # Faqat ichki avtomatik test sessiyalarini tozalash (foydalanuvchi yozishmalari hech qachon o'chirilmaydi)
    cur.execute("DROP TABLE IF EXISTS session_wiki_cache;")
    cur.execute(
        """
        DELETE FROM chat_history
        WHERE session_id LIKE 'probe_%'
           OR session_id LIKE 'speed_test_%'
           OR session_id = 'direct_test';
        """
    )
    cur.execute(
        """
        DELETE FROM chat_history_fts
        WHERE session_id LIKE 'probe_%'
           OR session_id LIKE 'speed_test_%'
           OR session_id = 'direct_test';
        """
    )

    # chat_history va chat_history_fts o'rtasidagi 100% sinxronlikni tekshirish
    try:
        hist_cnt = int(cur.execute("SELECT COUNT(*) FROM chat_history").fetchone()[0])
        fts_cnt = int(cur.execute("SELECT COUNT(*) FROM chat_history_fts").fetchone()[0])
        if hist_cnt != fts_cnt:
            cur.execute("DELETE FROM chat_history_fts")
            all_hist_rows = cur.execute(
                "SELECT id, session_id, role, content FROM chat_history ORDER BY id ASC"
            ).fetchall()
            for hr in all_hist_rows:
                c_clean = _strip_think_for_fts(hr["content"])
                c_stem = _build_chat_fts_stemmed(c_clean)
                cur.execute(
                    "INSERT INTO chat_history_fts(rowid, session_id, role, content, stemmed_text) VALUES (?, ?, ?, ?, ?)",
                    (int(hr["id"]), str(hr["session_id"]), str(hr["role"]), c_clean, c_stem),
                )
            cur.execute("INSERT INTO chat_history_fts(chat_history_fts) VALUES('optimize')")
    except Exception:
        pass

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS saved_projects (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            category TEXT DEFAULT 'html_app',
            code_content TEXT NOT NULL,
            files_json TEXT DEFAULT '{}',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        """
    )

    # saved_projects jadvali ustunlarini tekshirish va migratsiya qilish
    try:
        cur.execute("PRAGMA table_info(saved_projects);")
        proj_cols = [col[1] for col in cur.fetchall()]
        if "created_at" not in proj_cols:
            cur.execute("ALTER TABLE saved_projects ADD COLUMN created_at TEXT DEFAULT '';")
        if "updated_at" not in proj_cols:
            cur.execute("ALTER TABLE saved_projects ADD COLUMN updated_at TEXT DEFAULT '';")
        if "files_json" not in proj_cols:
            cur.execute("ALTER TABLE saved_projects ADD COLUMN files_json TEXT DEFAULT '{}';")
        if "plan_markdown" not in proj_cols:
            cur.execute("ALTER TABLE saved_projects ADD COLUMN plan_markdown TEXT DEFAULT '';")
        if "description" not in proj_cols:
            cur.execute("ALTER TABLE saved_projects ADD COLUMN description TEXT DEFAULT '';")
        if "chat_id" not in proj_cols:
            cur.execute("ALTER TABLE saved_projects ADD COLUMN chat_id TEXT DEFAULT '';")
    except Exception:
        pass

    # Mavjud loyihalarda files_json bo'sh bo'lsa, ularni strukturali fayllarga (index.html, style.css, app.js) ajratish
    existing_projs = cur.execute("SELECT id, title, code_content, files_json FROM saved_projects").fetchall()
    for p in existing_projs:
        f_json = p["files_json"] or "{}"
        try:
            parsed_files = json.loads(f_json)
        except Exception:
            parsed_files = {}
        if not parsed_files and (p["code_content"] or "").strip():
            generated_files = split_combined_html_to_files(p["code_content"])
            cur.execute(
                "UPDATE saved_projects SET files_json = ? WHERE id = ?",
                (json.dumps(generated_files, ensure_ascii=False), p["id"]),
            )

    # Alohida diskdagi oflayn RAG bazasini (offline_rag.db) ishga tushiramiz —
    # chat/loyiha ma'lumotlari (data.db) dan to'liq ajratilgan holda saqlanadi.
    try:
        from offline_rag_db import init_offline_rag_db
        init_offline_rag_db()
    except Exception:
        pass

    existing_training_cnt = cur.execute("SELECT COUNT(*) as cnt FROM training_samples").fetchone()["cnt"]
    if existing_training_cnt == 0:
        now = datetime.utcnow().strftime("%Y-%m-%d %H:%M")
        for s in INITIAL_TRAINING_SAMPLES:
            cur.execute(
                """
                INSERT INTO training_samples (category, instruction, input_context, output_response, source, quality_score, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (s["category"], s["instruction"], s["input_context"], s["output_response"], "curated", 1.0, now),
            )

    # Mavjud suhbat tarixidan Yaxlit Profilni bir martalik avto-shakllantirish (agar hali yaratilmagan bo'lsa)
    existing_profile_row = cur.execute(
        "SELECT profile_key FROM user_profiles WHERE profile_key = ?",
        ("default",),
    ).fetchone()
    if existing_profile_row is None:
        try:
            from user_profile import build_profile_from_history, is_profile_populated

            hist_rows = [
                dict(r)
                for r in cur.execute(
                    """
                    SELECT role, content
                    FROM chat_history
                    WHERE role = 'user'
                      AND session_id NOT LIKE 'probe_%'
                      AND session_id NOT LIKE 'speed_test_%'
                      AND session_id != 'direct_test'
                    ORDER BY id ASC
                    """
                ).fetchall()
            ]
            if hist_rows:
                bootstrapped = build_profile_from_history(hist_rows)
                if is_profile_populated(bootstrapped):
                    boot_ts = bootstrapped.get("updated_at") or datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")
                    bootstrapped["updated_at"] = boot_ts
                    cur.execute(
                        """
                        INSERT INTO user_profiles (profile_key, profile_json, updated_at)
                        VALUES (?, ?, ?)
                        """,
                        ("default", json.dumps(bootstrapped, ensure_ascii=False), boot_ts),
                    )
        except Exception:
            pass

    conn.commit()
    conn.close()


def ingest_large_document(
    title: str,
    category: str,
    full_text: str,
    chunk_size: int = 800,
    overlap: int = 100,
    domain: str = "custom_user",
    source: str = "Foydalanuvchi Hujjati",
    section: str = "",
) -> int:
    from offline_rag_db import ingest_offline_document
    return ingest_offline_document(
        title=title,
        category=category,
        full_text=full_text,
        domain=domain,
        source=source,
        section=section,
        chunk_size=chunk_size,
        overlap=overlap,
    )


def search_fts5_knowledge(
    query: str,
    top_k: int = 2,
    domains: Optional[List[str]] = None,
    mode: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Alohida `offline_rag.db` SQLite FTS5 bazasidan qidiruv:
    Stage-1 SKIP qoidasi (workspace/simple_chat, <4 belgi, davomiy buyruqlar) va
    Query Normalizer + BM25 sifat chegarasi (ko'pi bilan 2 ta maqola) orqali ishlaydi.
    """
    from offline_rag_db import search_offline_rag
    from pipeline_router import MAX_RAG_DOCS, should_skip_rag

    skip_now, _ = should_skip_rag(query, mode=mode)
    if skip_now:
        return []
    safe_top_k = max(1, min(int(top_k or MAX_RAG_DOCS), MAX_RAG_DOCS))
    return search_offline_rag(query, top_k=safe_top_k, domains=domains)


def get_all_knowledge_items(limit: int = 200, domain: Optional[str] = None) -> List[Dict[str, Any]]:
    from offline_rag_db import get_all_offline_documents
    return get_all_offline_documents(limit=limit, domain=domain)


def add_knowledge_item(
    title: str,
    category: str,
    keywords: str,
    content: str,
    domain: str = "custom_user",
    source: str = "Foydalanuvchi Hujjati",
) -> int:
    from offline_rag_db import add_offline_document
    return add_offline_document(
        title=title,
        category=category,
        keywords=keywords,
        content=content,
        domain=domain,
        source=source,
    )


def delete_knowledge_item(item_id: int) -> Optional[Dict[str, str]]:
    from offline_rag_db import delete_offline_document
    return delete_offline_document(item_id)


def search_tech_rag(
    query: str,
    categories: Optional[Sequence[str]] = None,
    top_k: int = 2,
    max_chars: int = 1400,
    candidate_limit: Optional[int] = None,
    allow_category_fallback: bool = True,
    db_path_override: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """`offline_rag.db` ichidagi alohida `tech_docs_fts` (Texnik RAG) dan tezkor (<5ms) qidiruv."""
    from offline_rag_db import search_tech_docs_fts
    return search_tech_docs_fts(
        query,
        categories=categories,
        top_k=top_k,
        max_chars=max_chars,
        candidate_limit=candidate_limit,
        allow_category_fallback=allow_category_fallback,
        db_path_override=db_path_override,
    )


def import_tech_rag_document(
    *,
    title: str,
    category: str,
    content: str,
    tags: str = "",
    source: str = "Custom Tech Import",
    chunk_size: int = 700,
    replace_existing: bool = True,
    db_path_override: Optional[str] = None,
) -> Dict[str, Any]:
    """Yangi texnik hujjatni (`.md`/`.txt`) `tech_docs` + `tech_docs_fts` ga import/upsert qiladi."""
    from offline_rag_db import import_tech_document
    return import_tech_document(
        title=title,
        category=category,
        content=content,
        tags=tags,
        source=source,
        chunk_size=chunk_size,
        replace_existing=replace_existing,
        db_path_override=db_path_override,
    )


def update_tech_rag_document(
    item_id: int,
    *,
    title: Optional[str] = None,
    category: Optional[str] = None,
    content: Optional[str] = None,
    tags: Optional[str] = None,
    source: Optional[str] = None,
    db_path_override: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Mavjud `tech_docs` yozuvini ID bo'yicha yangilaydi va FTS5 indeksini sinxronlaydi."""
    from offline_rag_db import update_tech_document
    return update_tech_document(
        item_id,
        title=title,
        category=category,
        content=content,
        tags=tags,
        source=source,
        db_path_override=db_path_override,
    )


def delete_tech_rag_document(
    item_id: Optional[int] = None,
    *,
    doc_key: Optional[str] = None,
    title: Optional[str] = None,
    category: Optional[str] = None,
    delete_all_chunks: bool = True,
    db_path_override: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """`tech_docs` va `tech_docs_fts` dan texnik hujjat (va barcha sibling chunklari)ni o'chiradi."""
    from offline_rag_db import delete_tech_document
    return delete_tech_document(
        item_id=item_id,
        doc_key=doc_key,
        title=title,
        category=category,
        delete_all_chunks=delete_all_chunks,
        db_path_override=db_path_override,
    )


def get_tech_rag_stats(db_path_override: Optional[str] = None) -> Dict[str, Any]:
    """`offline_rag.db` dagi `tech_docs` statistikasini qaytaradi."""
    from offline_rag_db import get_tech_rag_stats as _get_tech_stats
    return _get_tech_stats(db_path_override=db_path_override)


def log_interaction(
    user_query: str,
    detected_intent: str,
    stemmed_roots: List[str],
    sql_matches_count: int,
    rag_matches_count: int,
    model_used: str,
    latency_ms: int,
) -> None:
    now = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO interaction_memory
        (user_query, detected_intent, stemmed_roots, sql_matches_count, rag_matches_count, model_used, latency_ms, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            user_query[:300],
            detected_intent,
            " ".join(stemmed_roots),
            sql_matches_count,
            rag_matches_count,
            model_used,
            latency_ms,
            now,
        ),
    )
    conn.commit()
    conn.close()


def get_app_setting(setting_key: str, default: Optional[str] = None) -> Optional[str]:
    """SQLite `app_settings` jadvalidan doimiy sozlamani parametrli so'rov bilan o'qiydi."""
    key_clean = (setting_key or "").strip()
    if not key_clean:
        return default
    conn = get_connection()
    try:
        cur = conn.cursor()
        row = cur.execute(
            "SELECT setting_value FROM app_settings WHERE setting_key = ?",
            (key_clean,),
        ).fetchone()
        return str(row["setting_value"]) if row else default
    except Exception:
        return default
    finally:
        conn.close()


def set_app_setting(setting_key: str, setting_value: str) -> None:
    """SQLite `app_settings` jadvaliga doimiy sozlamani parametrli UPSERT bilan saqlaydi."""
    key_clean = (setting_key or "").strip()
    if not key_clean:
        return
    now = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")
    conn = get_connection()
    try:
        cur = conn.cursor()
        cur.execute(
            """
            INSERT INTO app_settings (setting_key, setting_value, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(setting_key) DO UPDATE SET
                setting_value = excluded.setting_value,
                updated_at = excluded.updated_at
            """,
            (key_clean, str(setting_value), now),
        )
        conn.commit()
    finally:
        conn.close()


def create_chat_message_returning_id(session_id: str, role: str, content: str) -> int:
    """
    Suhbat xabarini bazaga yozadi va yaratilgan `chat_history.id` ni qaytaradi
    (oqim davomida draft javobni dublikatsiz in-place yangilash uchun).
    """
    now = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")
    sid = (session_id or "").strip() or "default_session"
    r_clean = (role or "assistant").strip()
    c_raw = str(content or "")
    c_fts = _strip_think_for_fts(c_raw)
    c_stem = _build_chat_fts_stemmed(c_fts)
    with _CHAT_DB_LOCK:
        conn = get_connection()
        try:
            cur = conn.cursor()
            cur.execute(
                """
                INSERT INTO chat_history (session_id, role, content, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (sid, r_clean, c_raw, now),
            )
            msg_id = int(cur.lastrowid or 0)
            if msg_id > 0:
                cur.execute(
                    """
                    INSERT INTO chat_history_fts (rowid, session_id, role, content, stemmed_text)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (msg_id, sid, r_clean, c_fts, c_stem),
                )
            conn.commit()
            return msg_id
        finally:
            conn.close()


def update_chat_message_by_id(msg_id: int, session_id: str, content: str) -> bool:
    """Mavjud chat xabari va uning FTS5 indeksini ID bo'yicha atomar yangilaydi."""
    if not msg_id or int(msg_id) <= 0:
        return False
    sid = (session_id or "").strip() or "default_session"
    c_raw = str(content or "")
    c_fts = _strip_think_for_fts(c_raw)
    c_stem = _build_chat_fts_stemmed(c_fts)
    with _CHAT_DB_LOCK:
        conn = get_connection()
        try:
            cur = conn.cursor()
            row = cur.execute(
                "SELECT id, role FROM chat_history WHERE id = ? AND session_id = ?",
                (int(msg_id), sid),
            ).fetchone()
            if not row:
                return False
            role_val = str(row["role"] or "assistant")
            cur.execute(
                "UPDATE chat_history SET content = ? WHERE id = ?",
                (c_raw, int(msg_id)),
            )
            cur.execute("DELETE FROM chat_history_fts WHERE rowid = ?", (int(msg_id),))
            cur.execute(
                """
                INSERT INTO chat_history_fts (rowid, session_id, role, content, stemmed_text)
                VALUES (?, ?, ?, ?, ?)
                """,
                (int(msg_id), sid, role_val, c_fts, c_stem),
            )
            conn.commit()
            return True
        finally:
            conn.close()


def delete_chat_message_by_id(msg_id: int, session_id: str) -> bool:
    """Bo'sh qolgan vaqtinchalik draft xabarni o'chiradi."""
    if not msg_id or int(msg_id) <= 0:
        return False
    sid = (session_id or "").strip() or "default_session"
    with _CHAT_DB_LOCK:
        conn = get_connection()
        try:
            cur = conn.cursor()
            cur.execute(
                "DELETE FROM chat_history WHERE id = ? AND session_id = ?",
                (int(msg_id), sid),
            )
            deleted = int(cur.rowcount or 0) > 0
            if deleted:
                cur.execute("DELETE FROM chat_history_fts WHERE rowid = ?", (int(msg_id),))
            conn.commit()
            return deleted
        finally:
            conn.close()


def delete_chat_message_and_sync_memory(
    session_id: str,
    message_id: Optional[int] = None,
    *,
    role: Optional[str] = None,
    content_match: Optional[str] = None,
    truncate_after: bool = False,
) -> Dict[str, Any]:
    """
    8-BOSQICH CHAT TARIXI GIGIYENASI:
    Yomon / noto'liq yoki gallyutsinatsiyali xabarni `chat_history` va `chat_history_fts` dan
    atomar tranzaksiyada o'chiradi (`optimize` bilan), so'ng qolgan xabarlar asosida
    `session_memories` ni qayta quradi.
    - `truncate_after=True`: tanlangan xabar va undan keyingi barcha xabarlarni o'chiradi
      ("Qayta urinish" / Regenerate uchun zaharlangan kontekst qoldirmaslik).
    - `truncate_after=False`: faqat tanlangan bitta xabarni o'chiradi.
    """
    from chat_memory import extract_structured_session_memory

    sid = (session_id or "").strip() or "default_session"
    clean_role = (role or "").strip().lower()
    if clean_role not in ("user", "assistant"):
        clean_role = ""
    clean_match = (content_match or "").strip()
    target_id: Optional[int] = None

    with _CHAT_DB_LOCK:
        conn = get_connection()
        try:
            cur = conn.cursor()
            cur.execute("BEGIN IMMEDIATE")

            if message_id is not None and int(message_id) > 0:
                row = cur.execute(
                    "SELECT id FROM chat_history WHERE id = ? AND session_id = ?",
                    (int(message_id), sid),
                ).fetchone()
                if row:
                    target_id = int(row["id"])

            if target_id is None:
                if clean_role:
                    cand_rows = cur.execute(
                        """
                        SELECT id, content FROM chat_history
                        WHERE session_id = ? AND role = ?
                        ORDER BY id DESC LIMIT 40
                        """,
                        (sid, clean_role),
                    ).fetchall()
                else:
                    cand_rows = cur.execute(
                        """
                        SELECT id, content FROM chat_history
                        WHERE session_id = ?
                        ORDER BY id DESC LIMIT 40
                        """,
                        (sid,),
                    ).fetchall()

                if clean_match:
                    def _norm_msg_for_match(txt: str) -> str:
                        cleaned_txt = _strip_think_for_fts(txt)
                        cleaned_txt = re.sub(r"\s*\*\((?:Javob\s+)?[Tt]o['’`]?xtatildi\)\*\s*$", "", cleaned_txt).strip()
                        return re.sub(r"\s+", " ", cleaned_txt).strip()

                    norm_match = _norm_msg_for_match(clean_match)
                    match_prefix = norm_match[:120]
                    for r in cand_rows:
                        rc_raw = (r["content"] or "").strip()
                        rc_clean = _norm_msg_for_match(rc_raw)
                        if (
                            rc_raw == clean_match
                            or (norm_match and rc_clean == norm_match)
                            or (len(match_prefix) >= 12 and rc_clean.startswith(match_prefix))
                            or (len(rc_clean) >= 12 and norm_match.startswith(rc_clean))
                        ):
                            target_id = int(r["id"])
                            break
                if target_id is None and cand_rows and not clean_match:
                    target_id = int(cand_rows[0]["id"])

            if target_id is None:
                conn.rollback()
                return {
                    "ok": True,
                    "session_id": sid,
                    "deleted_count": 0,
                    "deleted_ids": [],
                    "remaining_count": 0,
                }

            if truncate_after:
                del_rows = cur.execute(
                    "SELECT id FROM chat_history WHERE session_id = ? AND id >= ? ORDER BY id ASC",
                    (sid, target_id),
                ).fetchall()
                del_ids = [int(r["id"]) for r in del_rows]
            else:
                del_ids = [target_id]

            for did in del_ids:
                cur.execute("DELETE FROM chat_history WHERE id = ? AND session_id = ?", (did, sid))
                cur.execute("DELETE FROM chat_history_fts WHERE rowid = ?", (did,))

            try:
                cur.execute("INSERT INTO chat_history_fts(chat_history_fts) VALUES('optimize')")
            except Exception:
                pass

            rem_rows = cur.execute(
                """
                SELECT role, content FROM chat_history
                WHERE session_id = ?
                ORDER BY id ASC
                """,
                (sid,),
            ).fetchall()
            rem_turns = [{"role": str(r["role"]), "content": str(r["content"] or "")} for r in rem_rows]

            if rem_turns:
                structured = extract_structured_session_memory(rem_turns, active_window_count=min(4, len(rem_turns)))
                summary_text = (structured.get("summary_text") or "").strip()
                if summary_text:
                    now = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")
                    cur.execute(
                        """
                        INSERT INTO session_memories (session_id, summary, updated_at)
                        VALUES (?, ?, ?)
                        ON CONFLICT(session_id) DO UPDATE SET summary = excluded.summary, updated_at = excluded.updated_at
                        """,
                        (sid, summary_text, now),
                    )
                else:
                    cur.execute("DELETE FROM session_memories WHERE session_id = ?", (sid,))
            else:
                cur.execute("DELETE FROM session_memories WHERE session_id = ?", (sid,))

            conn.commit()
            return {
                "ok": True,
                "session_id": sid,
                "deleted_count": len(del_ids),
                "deleted_ids": del_ids,
                "remaining_count": len(rem_turns),
            }
        except Exception:
            try:
                conn.rollback()
            except Exception:
                pass
            raise
        finally:
            conn.close()


def pop_last_assistant_message(
    session_id: str,
    *,
    expected_content: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Sessiyaning eng oxirgi xabari `assistant` bo'lsa (yoki `expected_content` mos kelsa)
    o'sha assistant javobini bazadan, FTS5 dan va `session_memories` dan tozalaydi.
    Agar frontend allaqachon `DELETE /api/chat/message` orqali o'chirib, oxirgi xabar `user`
    bo'lib qolgan bo'lsa, oldingi juftlikka aslo tegmaydi.
    """
    sid = (session_id or "").strip() or "default_session"
    if (expected_content or "").strip():
        return delete_chat_message_and_sync_memory(
            sid,
            role="assistant",
            content_match=expected_content,
            truncate_after=True,
        )

    with _CHAT_DB_LOCK:
        conn = get_connection()
        try:
            latest = conn.execute(
                "SELECT id, role FROM chat_history WHERE session_id = ? ORDER BY id DESC LIMIT 1",
                (sid,),
            ).fetchone()
        finally:
            conn.close()

    if not latest or str(latest["role"] or "").lower() != "assistant":
        return {
            "ok": True,
            "session_id": sid,
            "deleted_count": 0,
            "deleted_ids": [],
            "remaining_count": 0,
        }

    return delete_chat_message_and_sync_memory(
        sid,
        message_id=int(latest["id"]),
        truncate_after=True,
    )


def get_last_assistant_message_record(session_id: str) -> Optional[tuple[int, str]]:
    """Sessiyadagi oxirgi assistant xabari `(id, content)` juftligini qaytaradi."""
    sid = (session_id or "").strip() or "default_session"
    with _CHAT_DB_LOCK:
        conn = get_connection()
        try:
            row = conn.execute(
                """
                SELECT id, content FROM chat_history
                WHERE session_id = ? AND role = 'assistant'
                ORDER BY id DESC LIMIT 1
                """,
                (sid,),
            ).fetchone()
            if not row:
                return None
            return int(row["id"]), str(row["content"] or "")
        finally:
            conn.close()


def get_latest_message_ids(session_id: str) -> Dict[str, Optional[int]]:
    """Sessiyadagi eng oxirgi `user` va `assistant` xabarlarining SQLite ID larini qaytaradi."""
    sid = (session_id or "").strip() or "default_session"
    with _CHAT_DB_LOCK:
        conn = get_connection()
        try:
            u_row = conn.execute(
                """
                SELECT id FROM chat_history
                WHERE session_id = ? AND role = 'user'
                ORDER BY id DESC LIMIT 1
                """,
                (sid,),
            ).fetchone()
            a_row = conn.execute(
                """
                SELECT id FROM chat_history
                WHERE session_id = ? AND role = 'assistant'
                ORDER BY id DESC LIMIT 1
                """,
                (sid,),
            ).fetchone()
            return {
                "user_db_id": int(u_row["id"]) if u_row else None,
                "assistant_db_id": int(a_row["id"]) if a_row else None,
            }
        finally:
            conn.close()


def merge_continuation_text(prev: str, appended_content: str) -> str:
    """Oldingi kesilgan javob bilan davom etgan matnni choksiz birlashtiradi."""
    base_prev = str(prev or "")
    app = str(appended_content or "")
    # Oldingi to'xtatilgan xabar oxiridagi *(To'xtatildi)* va yetim ``` belgisini tozalash
    base_prev = re.sub(r"\s*\*\((?:Javob\s+)?[Tt]o['’`]?xtatildi\)\*\s*$", "", base_prev)
    if base_prev.count("```") % 2 == 1 and re.search(r"```[a-zA-Z0-9_+-]*\s*$", base_prev):
        base_prev = re.sub(r"\n?```[a-zA-Z0-9_+-]*\s*$", "", base_prev)
    elif base_prev.rstrip().endswith("```") and not app.lstrip().startswith("```"):
        trimmed_prev = base_prev.rstrip()
        if trimmed_prev.endswith("\n```"):
            base_prev = trimmed_prev[:-4]
        elif trimmed_prev.endswith("```"):
            base_prev = trimmed_prev[:-3]
    sep = ""
    if base_prev and not base_prev.endswith(("\n", " ", "\t")) and app and not app.startswith(("\n", " ", "\t")):
        if base_prev[-1] in (".", "!", "?", ":"):
            sep = " "
    return base_prev + sep + app


def save_chat_message(session_id: str, role: str, content: str) -> None:
    create_chat_message_returning_id(session_id, role, content)


def update_last_assistant_message(session_id: str, appended_content: str) -> bool:
    sid = (session_id or "").strip() or "default_session"
    with _CHAT_DB_LOCK:
        conn = get_connection()
        try:
            cur = conn.cursor()
            cur.execute(
                """
                SELECT id, content FROM chat_history
                WHERE session_id = ? AND role = 'assistant'
                ORDER BY id DESC LIMIT 1
                """,
                (sid,),
            )
            row = cur.fetchone()
            if row:
                prev = row["content"] or ""
                merged = merge_continuation_text(prev, appended_content)
                row_id = int(row["id"])
                cur.execute(
                    "UPDATE chat_history SET content = ? WHERE id = ?",
                    (merged, row_id),
                )
                c_fts = _strip_think_for_fts(merged)
                c_stem = _build_chat_fts_stemmed(c_fts)
                cur.execute("DELETE FROM chat_history_fts WHERE rowid = ?", (row_id,))
                cur.execute(
                    """
                    INSERT INTO chat_history_fts (rowid, session_id, role, content, stemmed_text)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (row_id, sid, "assistant", c_fts, c_stem),
                )
                conn.commit()
                return True
            return False
        finally:
            conn.close()


def get_chat_history(session_id: str, limit: int = 50) -> List[Dict[str, Any]]:
    conn = get_connection()
    try:
        cur = conn.cursor()
        cur.execute(
            """
            SELECT id, session_id, role, content, created_at
            FROM (
                SELECT id, session_id, role, content, created_at
                FROM chat_history
                WHERE session_id = ?
                ORDER BY id DESC
                LIMIT ?
            )
            ORDER BY id ASC
            """,
            (session_id, limit),
        )
        return [dict(r) for r in cur.fetchall()]
    finally:
        conn.close()


def clear_chat_history(session_id: str) -> Dict[str, Any]:
    """
    5-BOSQICH (0 Qoldiq Kafolati):
    Chat o'chirilganda bitta atomar tranzaksiyada (BEGIN IMMEDIATE ... COMMIT):
    (a) chat_id (session_id) ga tegishli barcha xabarlarni chat_history jadvalidan o'chiradi;
    (b) chat_id ga tegishli barcha yozuvlarni chat_history_fts FTS5 indeksidan o'chiradi
        hamda FTS5 b-tree segmentlarida qoldiq token qolmasligi uchun 'optimize' bajaradi;
    (c) session_memories jadvalidan ushbu chat_id xotirasini o'chiradi.
    """
    sid = (session_id or "").strip()
    if not sid:
        return {"deleted_messages": 0, "deleted_fts": 0, "deleted_memories": 0}
    with _CHAT_DB_LOCK:
        conn = get_connection()
        try:
            cur = conn.cursor()
            cur.execute("BEGIN IMMEDIATE")
            row_ids = [
                int(r[0])
                for r in cur.execute("SELECT id FROM chat_history WHERE session_id = ?", (sid,)).fetchall()
            ]
            cur.execute("DELETE FROM chat_history WHERE session_id = ?", (sid,))
            deleted_msgs = int(cur.rowcount or 0)

            cur.execute("DELETE FROM chat_history_fts WHERE session_id = ?", (sid,))
            deleted_fts = max(0, int(cur.rowcount or 0))
            if row_ids:
                placeholders = ",".join("?" for _ in row_ids)
                cur.execute(f"DELETE FROM chat_history_fts WHERE rowid IN ({placeholders})", tuple(row_ids))
                deleted_fts += max(0, int(cur.rowcount or 0))

            # FTS5 indeksida o'chirilgan chatdan birorta ham qoldiq token/segment qolmasligi uchun:
            cur.execute("INSERT INTO chat_history_fts(chat_history_fts) VALUES('optimize')")

            cur.execute("DELETE FROM session_memories WHERE session_id = ?", (sid,))
            deleted_mems = max(0, int(cur.rowcount or 0))
            conn.commit()
            try:
                conn.execute("PRAGMA wal_checkpoint(PASSIVE);")
            except Exception:
                pass
            return {
                "deleted_messages": deleted_msgs,
                "deleted_fts": deleted_fts,
                "deleted_memories": deleted_mems,
            }
        except Exception:
            try:
                conn.rollback()
            except Exception:
                pass
            raise
        finally:
            conn.close()


def evaluate_relevance_gate(score: float, threshold: float = 0.28) -> Dict[str, Any]:
    """
    Relevance Gate (pipelineHelpers.ts mantiqining Python talqini):
    SQLite tarixidan topilgan eski xabarlar faqat haqiqatan savolga aloqador bo'lsagina
    (score >= threshold) kontekstga kiritilishiga ruxsat beradi.
    """
    safe_score = max(0.0, min(1.0, float(score or 0.0)))
    safe_threshold = max(0.05, min(0.95, float(threshold or 0.28)))
    passed = safe_score >= safe_threshold
    percent = int(round(safe_score * 100))
    return {
        "passed": passed,
        "score": round(safe_score, 4),
        "threshold": round(safe_threshold, 4),
        "percent": percent,
        "status_label": (
            f"O'tdi ({percent}% >= {int(round(safe_threshold * 100))}%)"
            if passed
            else f"Rad etildi ({percent}% < {int(round(safe_threshold * 100))}%)"
        ),
    }


def verify_chat_fts5_unindexed_schema() -> bool:
    """
    5.1-PATCH: `chat_history_fts` virtual jadvalida `session_id` (`chat_id`) ustuni
    `UNINDEXED` sifatida yaratilganini tasdiqlaydi.
    """
    conn = get_connection()
    try:
        row = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name='chat_history_fts'"
        ).fetchone()
        if not row or not row["sql"]:
            return False
        ddl = str(row["sql"]).upper()
        return "SESSION_ID UNINDEXED" in ddl
    finally:
        conn.close()


_MEMORY_RECALL_FILLER_WORDS = {
    "esingdami", "eslaysanmi", "eslab", "avval", "avvalgi", "oldingi", "oldin",
    "boyagi", "boya", "boshida", "yuqorida", "yuqoridagi", "nima", "degandim",
    "degan", "aytgan", "aytgandim", "yozgandim", "yozgan", "haqida", "qanday",
    "qaysi", "suhbat", "suhbatda", "xabar", "tarix", "eslat", "eslatib", "topib",
    "qidir", "qidirib", "ber", "edi", "edik", "edim", "ekan", "uchun", "bilan",
    "mana", "o'sha", "osha", "remember", "earlier", "before", "previous", "said",
    "about", "what", "did", "nechchi", "necha", "qancha", "qayerda", "kim",
}

_EXPLICIT_CHAT_RECALL_PHRASES = (
    "avval degan edim",
    "avval degandim",
    "avval aytgandim",
    "avval yozgandim",
    "oldingi kod",
    "boyagi kod",
    "avvalgi kod",
    "yuqoridagi kod",
    "yozgan kod",
    "yozilgan kod",
    "oldingi funksiya",
    "boyagi funksiya",
    "avvalgi",
    "avval",
    "oldingi",
    "oldin",
    "boyagi",
    "boya",
    "yuqorida",
    "yuqoridagi",
    "esingdami",
    "eslaysanmi",
    "eslat",
    "eslatib",
    "boshida",
    "birinchi xabar",
    "degan edim",
    "degandim",
    "aytgandim",
    "aytgan edim",
    "yozgandim",
    "yozgan edim",
)


def _extract_memory_search_tokens(text: str) -> tuple[set[str], set[str]]:
    """
    Matndan mazmunli so'zlar va ularning o'zbekcha o'zaklarini ajratadi.
    Kod identifikatorlari (app.js, myFunc, #btn, calculateTax) ham saqlanib qoladi.
    """
    from uzbek_nlp import stem_uzbek_word

    norm = normalize_uzbek_text(text or "").lower()
    raw_tokens = re.findall(r"[a-z0-9_#.\-']{2,}", norm)
    exact_terms: set[str] = set()
    stem_terms: set[str] = set()
    for tok in raw_tokens:
        cleaned = tok.strip("'.-_")
        if len(cleaned) < 2:
            continue
        if cleaned in UZBEK_STOPWORDS or cleaned in CONVERSATIONAL_NOISE_WORDS or cleaned in _MEMORY_RECALL_FILLER_WORDS:
            continue
        exact_terms.add(cleaned)
        stemmed_info = stem_uzbek_word(cleaned)
        stemmed = stemmed_info.get("stem", "") if isinstance(stemmed_info, dict) else str(stemmed_info or "")
        if stemmed and len(stemmed) >= 2:
            stem_terms.add(stemmed)
        try:
            from offline_rag_db import uzbek_stem_token
            rag_st = uzbek_stem_token(cleaned)
            if rag_st and len(rag_st) >= 2:
                stem_terms.add(rag_st)
        except Exception:
            pass
        # camelCase / snake_case / fayl.kengaytma qismlarini ham ajratish
        if "." in cleaned or "_" in cleaned or "-" in cleaned:
            for part in re.split(r"[._\-]+", cleaned):
                if len(part) >= 2 and part not in UZBEK_STOPWORDS:
                    exact_terms.add(part)
                    st_info = stem_uzbek_word(part)
                    st_p = st_info.get("stem", "") if isinstance(st_info, dict) else str(st_info or "")
                    if st_p and len(st_p) >= 2:
                        stem_terms.add(st_p)
    return exact_terms, stem_terms


def _extract_code_aware_memory_snippet(
    raw_text: str,
    snippet_cap: int,
    search_terms: Sequence[str] = (),
) -> str:
    """
    5.1-PATCH: Diskdagi `chat_history_fts` dan tortib olingan xabar ichida kod bloki (```)
    bo'lsa, kod blokini buzmasdan (ochuvchi va yopuvchi ``` teglari bilan) `snippet_cap`
    (<= 900 belgi) ichida saqlab qoladi.
    """
    txt = (raw_text or "").strip()
    if len(txt) <= snippet_cap:
        return txt

    # Xabar ichida ```...``` kod bloklari bormi?
    code_blocks = list(re.finditer(r"```[a-zA-Z0-9_+-]*(?::[^\n`]+)?\n[\s\S]*?```", txt))
    if code_blocks:
        low_terms = [t.lower() for t in search_terms if len(t) >= 2]
        best_match = code_blocks[0]
        best_score = -1
        for cb in code_blocks:
            cb_low = cb.group(0).lower()
            sc = sum(1 for t in low_terms if t in cb_low)
            if sc > best_score:
                best_score = sc
                best_match = cb

        cb_str = best_match.group(0).strip()
        pre_text = txt[: best_match.start()].strip()
        first_intro_line = pre_text.splitlines()[0].strip() if pre_text else ""
        if len(first_intro_line) > 110:
            first_intro_line = first_intro_line[:107].rstrip() + "..."

        combined = f"{first_intro_line}\n{cb_str}".strip() if first_intro_line else cb_str
        if len(combined) <= snippet_cap:
            return combined

        if len(cb_str) <= snippet_cap:
            return cb_str

        # Kod blokining o'zi snippet_cap dan katta bo'lsa, ``` sarlavhasini va yopuvchi ``` ni saqlab qisqartiramiz
        cb_lines = cb_str.splitlines()
        fence_open = cb_lines[0] if cb_lines and cb_lines[0].startswith("```") else "```"
        fence_close = "\n...\n```"
        body_str = "\n".join(cb_lines[1:-1] if (len(cb_lines) >= 2 and cb_lines[-1].strip() == "```") else cb_lines[1:])
        allowed_body = max(24, snippet_cap - len(fence_open) - len(fence_close) - 1)
        return f"{fence_open}\n{body_str[:allowed_body].rstrip()}{fence_close}"

    cut = txt[: max(20, snippet_cap - 3)].rstrip() + "..."
    if cut.count("```") % 2 == 1:
        cut += "\n```"
    return cut


def lookup_ordinal_chat_turns(
    session_id: str,
    ordinal_req: Dict[str, Any],
    *,
    allowed_session_ids: Optional[Sequence[str]] = None,
    exclude_current_query: str = "",
    max_chars: int = 1400,
    fallback_rows: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Suhbat tarixidan aniq raqamlangan N-chi savol/javobni (masalan: "3-savolimda nima
    so'ragan edim?", "oxirgi savolim", "barcha savollarim") SQLite `chat_history` dan
    xronologik tartibda (`ORDER BY id ASC`) topadi va aniq `<chat_memory>` blokini tuzadi.
    """
    from chat_memory import select_ordinal_turns_from_rows
    from project_memory import redact_sensitive_text

    sid = (session_id or "").strip()
    scope_sids: List[str] = []
    for raw_s in (allowed_session_ids if allowed_session_ids is not None else ([sid] if sid else [])):
        s_clean = str(raw_s or "").strip()
        if s_clean and s_clean not in scope_sids:
            scope_sids.append(s_clean)
    if sid and sid not in scope_sids:
        scope_sids.insert(0, sid)

    rows_for_lookup: List[Dict[str, Any]] = []
    used_scope = sid or (scope_sids[0] if scope_sids else "")

    if sid:
        conn = get_connection()
        try:
            cur = conn.cursor()
            # Avval joriy chat sessiyasidagi barcha xabarlarni xronologik tartibda olamiz
            cur_rows = cur.execute(
                """
                SELECT id, session_id, role, content, created_at
                FROM chat_history
                WHERE session_id = ?
                ORDER BY id ASC
                """,
                (sid,),
            ).fetchall()
            rows_for_lookup = [
                {
                    "id": int(r["id"]),
                    "session_id": str(r["session_id"]),
                    "role": str(r["role"]),
                    "content": str(r["content"] or ""),
                    "created_at": str(r["created_at"] or ""),
                }
                for r in cur_rows
            ]
            # Joriy sessiyada oldingi xabar bo'lmasa va bog'langan loyiha sessiyalari ruxsat etilgan bo'lsa
            test_ord = select_ordinal_turns_from_rows(
                rows_for_lookup,
                ordinal_req,
                exclude_current_query=exclude_current_query,
            )
            if test_ord.get("total_turns", 0) == 0 and len(scope_sids) > 1:
                ph = ",".join("?" for _ in scope_sids)
                all_scope_rows = cur.execute(
                    f"""
                    SELECT id, session_id, role, content, created_at
                    FROM chat_history
                    WHERE session_id IN ({ph})
                    ORDER BY id ASC
                    """,
                    tuple(scope_sids),
                ).fetchall()
                rows_for_lookup = [
                    {
                        "id": int(r["id"]),
                        "session_id": str(r["session_id"]),
                        "role": str(r["role"]),
                        "content": str(r["content"] or ""),
                        "created_at": str(r["created_at"] or ""),
                    }
                    for r in all_scope_rows
                ]
                used_scope = ",".join(scope_sids)
        finally:
            conn.close()

    ord_res = select_ordinal_turns_from_rows(
        rows_for_lookup,
        ordinal_req,
        exclude_current_query=exclude_current_query,
    )
    if ord_res.get("total_turns", 0) == 0 and fallback_rows:
        ord_res = select_ordinal_turns_from_rows(
            list(fallback_rows),
            ordinal_req,
            exclude_current_query=exclude_current_query,
        )

    role_uz_noun = "foydalanuvchi savoli" if ord_res.get("role") == "user" else "assistent javobi"
    role_label = "Foydalanuvchi" if ord_res.get("role") == "user" else "Assistent"
    total_turns = int(ord_res.get("total_turns") or 0)
    kind = str(ord_res.get("kind") or "ordinal")
    safe_max_chars = max(320, min(int(max_chars or 1400), 1800))

    header = (
        "[Suhbat tarixi — SQLite bazadan olingan aniq raqamlangan xabarlar. "
        "Aynan shu ma'lumotga tayanib to'g'ridan-to'g'ri javob ber; "
        "'tarixni eslay olmayman' yoki 'oldingi savollarni ko'ra olmayman' dema.]\n"
    )
    body_lines: List[str] = []
    final_matches: List[Dict[str, Any]] = []

    if total_turns == 0:
        body_lines.append(
            f"Ushbu chatda hozirgacha oldingi {role_uz_noun} saqlanmagan (bu birinchi murojaat)."
        )
    elif kind == "ordinal" and ord_res.get("found") and ord_res.get("target"):
        tgt = ord_res["target"]
        t_num = int(tgt.get("turn_number") or 1)
        dt_short = str(tgt.get("created_at") or "")[:16].strip()
        meta_tag = f"#{t_num} | {dt_short} | {role_label}" if dt_short else f"#{t_num} | {role_label}"
        clean_target = redact_sensitive_text(str(tgt.get("content") or "").strip())
        if len(clean_target) > 540:
            clean_target = clean_target[:537].rstrip() + "..."
        body_lines.append(f"So'ralgan {t_num}-{role_uz_noun} (ushbu chatda jami {total_turns} ta):")
        body_lines.append(f"- [{meta_tag}]: {clean_target}")
        paired_txt = redact_sensitive_text(str(tgt.get("paired_content") or "").strip())
        if paired_txt:
            paired_role = "Assistent javobi" if ord_res.get("role") == "user" else "Foydalanuvchi savoli"
            paired_short = paired_txt if len(paired_txt) <= 180 else (paired_txt[:177].rstrip() + "...")
            body_lines.append(f"  ({paired_role}: {paired_short})")
        final_matches.append({
            "id": int(tgt.get("id") or 0),
            "session_id": str(tgt.get("session_id") or sid),
            "role": str(tgt.get("role") or "user"),
            "turn_number": t_num,
            "total_turns": total_turns,
            "created_at": str(tgt.get("created_at") or ""),
            "content": clean_target,
            "hit_count": 10,
            "has_code": "```" in clean_target,
        })
        # Chatdagi barcha xabarlarning qisqa raqamlangan indeksini ham ko'rsatamiz (noaniqlik qolmasin)
        all_turns = ord_res.get("all_turns") or []
        if len(all_turns) > 1:
            body_lines.append(f"Ushbu chatdagi raqamlangan xabarlar (jami {total_turns} ta):")
            # Agar 12 tadan ko'p bo'lsa, so'ralgan indeks atrofidagi oynani ko'rsatamiz
            if len(all_turns) <= 12:
                index_slice = all_turns
            else:
                start_i = max(0, (t_num - 1) - 5)
                end_i = min(len(all_turns), start_i + 12)
                start_i = max(0, end_i - 12)
                index_slice = all_turns[start_i:end_i]
            for it in index_slice:
                it_num = int(it.get("turn_number") or 0)
                it_txt = re.sub(r"\s+", " ", redact_sensitive_text(str(it.get("content") or ""))).strip()
                it_short = it_txt if len(it_txt) <= 95 else (it_txt[:92].rstrip() + "...")
                marker = " <-- SO'RALGAN" if it_num == t_num else ""
                body_lines.append(f"  {it_num}) {it_short}{marker}")
    elif kind == "ordinal" and ord_res.get("out_of_range"):
        req_idx = ord_res.get("requested_index")
        body_lines.append(
            f"Ushbu chatda jami {total_turns} ta {role_uz_noun} bor; {req_idx}-{role_uz_noun} mavjud emas."
        )
        all_turns = ord_res.get("all_turns") or []
        if all_turns:
            body_lines.append("Mavjud raqamlangan xabarlar:")
            for it in all_turns[:12]:
                it_num = int(it.get("turn_number") or 0)
                it_txt = re.sub(r"\s+", " ", redact_sensitive_text(str(it.get("content") or ""))).strip()
                it_short = it_txt if len(it_txt) <= 95 else (it_txt[:92].rstrip() + "...")
                body_lines.append(f"  {it_num}) {it_short}")
    else:
        # list_all
        all_turns = ord_res.get("all_turns") or []
        body_lines.append(f"Ushbu chatdagi barcha {role_uz_noun} ro'yxati (jami {total_turns} ta):")
        for it in all_turns[:15]:
            it_num = int(it.get("turn_number") or 0)
            dt_short = str(it.get("created_at") or "")[:16].strip()
            it_txt = re.sub(r"\s+", " ", redact_sensitive_text(str(it.get("content") or ""))).strip()
            it_short = it_txt if len(it_txt) <= 110 else (it_txt[:107].rstrip() + "...")
            dt_part = f" [{dt_short}]" if dt_short else ""
            body_lines.append(f"  {it_num}){dt_part} {it_short}")
            final_matches.append({
                "id": int(it.get("id") or 0),
                "session_id": str(it.get("session_id") or sid),
                "role": str(it.get("role") or "user"),
                "turn_number": it_num,
                "total_turns": total_turns,
                "created_at": str(it.get("created_at") or ""),
                "content": it_short,
                "hit_count": 5,
                "has_code": "```" in it_short,
            })

    inner_text = "\n".join(body_lines)
    wrapper_overhead = len("<chat_memory>\n" + header + "\n</chat_memory>")
    if len(inner_text) + wrapper_overhead > safe_max_chars:
        inner_text = inner_text[: max(120, safe_max_chars - wrapper_overhead - 4)].rstrip() + "..."
    chat_memory_block = "<chat_memory>\n" + header + inner_text + "\n</chat_memory>"

    return {
        "triggered": True,
        "reason": "ordinal_lookup",
        "scope": used_scope,
        "ordinal_meta": {
            "kind": kind,
            "role": ord_res.get("role"),
            "requested_index": ord_res.get("requested_index"),
            "resolved_turn_number": ord_res.get("resolved_turn_number"),
            "total_turns": total_turns,
            "found": bool(ord_res.get("found")),
            "out_of_range": bool(ord_res.get("out_of_range")),
        },
        "matches": final_matches,
        "chat_memory_block": chat_memory_block,
    }


def search_chat_fts5_memory(
    session_id: str,
    query: str,
    *,
    active_recent_messages: Optional[List[Dict[str, Any]]] = None,
    top_k: int = 2,
    max_chars: int = 900,
    exclude_technical_for_factual: bool = False,
    allowed_session_ids: Optional[Sequence[str]] = None,
    fallback_rows: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    5.1-PATCH + 8-BOSQICH + Phase 3.1: Diskdagi ruxsat etilgan `session_id` lar bo'yicha SQLite FTS5
    va gibrid xotira qidiruvi (sana, sessiya metadata va maxfiy ma'lumotlarni tozalash bilan).
    Qoidalar:
    1) Tartib raqamli so'rovlarda ("3-savolimda nima degandim?", "oxirgi savolim", "barcha savollarim")
       bevosita SQLite xronologik indeksi orqali aniq N-chi xabar qaytariladi.
    2) Oddiy savollarda (oldingi gapga/kodga ishora bo'lmasa va savol kalit so'zlari aktiv oynada
       mavjud bo'lsa yoki ruxsat etilgan tarixda topilmasa) eski tarix yuklanmaydi (0 ortiqcha token).
    3) Ruxsat etilgan `allowed_session_ids` dan tashqari boshqa `chat_id`/loyihalar HECH QACHON aralashmaydi.
    4) `exclude_technical_for_factual=True` bo'lganda (tarixiy/umumiy faktik savollarda) eski kodli/texnik
       xabarlar `<chat_memory>` ga kiritilmaydi.
    5) Barcha chiqish parchalaridan maxfiy kalitlar/tokenlar/parollar `[REDACTED]` bilan tozalanadi.
    """
    from chat_memory import (
        extract_ordinal_turn_request,
        is_memory_recall_query,
        is_technical_or_coding_query,
        search_history_rows_for_recall,
    )
    from project_memory import redact_sensitive_text

    sid = (session_id or "").strip()
    q_clean = _strip_think_for_fts(query)
    if not sid or not q_clean or len(q_clean) < 2:
        return {
            "triggered": False,
            "reason": "empty",
            "matches": [],
            "chat_memory_block": "",
        }

    scope_sids: List[str] = []
    for raw_s in (allowed_session_ids if allowed_session_ids is not None else [sid]):
        s_clean = str(raw_s or "").strip()
        if s_clean and s_clean not in scope_sids:
            scope_sids.append(s_clean)
    if sid not in scope_sids:
        scope_sids.insert(0, sid)
    scope_set = set(scope_sids)
    sid_placeholders = ",".join("?" for _ in scope_sids)

    # 0) Aniq tartib raqamli eslash ("3-savolimda...", "uchinchi savol", "oxirgi savolim", "barcha savollarim")
    ordinal_req = extract_ordinal_turn_request(q_clean, allow_bare=False)
    if ordinal_req is not None:
        return lookup_ordinal_chat_turns(
            sid,
            ordinal_req,
            allowed_session_ids=scope_sids,
            exclude_current_query=q_clean,
            max_chars=max(int(max_chars or 900), 1400),
            fallback_rows=fallback_rows,
        )

    q_norm_low = normalize_uzbek_text(q_clean).lower()
    is_explicit_ref = is_memory_recall_query(q_clean) or any(
        phrase in q_norm_low for phrase in _EXPLICIT_CHAT_RECALL_PHRASES
    )

    q_exact, q_stems = _extract_memory_search_tokens(q_clean)

    # Aktiv oynadagi oxirgi xabarlar (oxirgi 3 ta xabar) ichidagi so'z va o'zaklarni tekshiramiz
    active_msgs = list(active_recent_messages or [])[-3:]
    active_text_combined = " ".join(_strip_think_for_fts(m.get("content", "")) for m in active_msgs)
    active_exact, active_stems = _extract_memory_search_tokens(active_text_combined)

    missing_exact = {t for t in q_exact if t not in active_exact and t not in active_stems}
    missing_stems = {s for s in q_stems if s not in active_stems and s not in active_exact}

    # Agar foydalanuvchi oldingi gapga/kodga ishora qilmagan bo'lsa va aktiv oxirgi xabarlarda
    # yo'q bo'lgan mazmunli kalit so'zning o'zi bo'lmasa -> 0 ortiqcha token!
    if not is_explicit_ref and not missing_exact and not missing_stems:
        return {
            "triggered": False,
            "reason": "already_in_active_window",
            "matches": [],
            "chat_memory_block": "",
        }

    conn = get_connection()
    try:
        cur = conn.cursor()
        recent_db_rows = cur.execute(
            f"""
            SELECT id, session_id, role, content, created_at
            FROM chat_history
            WHERE session_id IN ({sid_placeholders})
            ORDER BY id DESC
            LIMIT 8
            """,
            tuple(scope_sids),
        ).fetchall()
        if not recent_db_rows:
            return {
                "triggered": False,
                "reason": "no_history_for_chat_id",
                "matches": [],
                "chat_memory_block": "",
            }

        excluded_ids: set[int] = set()
        # Agar eng oxirgi yozuv hozirgina saqlangan joriy user xabari bo'lsa, uni chiqarib tashlaymiz
        newest = recent_db_rows[0]
        remaining_recent = list(recent_db_rows)
        if str(newest["role"]) == "user" and _strip_think_for_fts(newest["content"]) == q_clean:
            excluded_ids.add(int(newest["id"]))
            remaining_recent = remaining_recent[1:]

        # Oxirgi aktiv xabarlar ID lari
        recent_tail_cap = min(3, max(2, len(active_msgs)))
        active_window_db_ids: set[int] = {
            int(r["id"]) for r in remaining_recent[:recent_tail_cap] if str(r["session_id"]) == sid
        }
        if not is_explicit_ref:
            excluded_ids.update(active_window_db_ids)

        search_terms = sorted(
            (q_exact | q_stems) if is_explicit_ref else (missing_exact | missing_stems),
            key=lambda x: (-len(x), x),
        )
        safe_terms = [re.sub(r"[^a-z0-9_']", "", t) for t in search_terms]
        safe_terms = [t for t in safe_terms if len(t) >= 2][:12]

        candidate_rows: List[Dict[str, Any]] = []
        seen_cand_ids: set[int] = set()
        if safe_terms:
            fts_clauses = []
            for term in safe_terms:
                safe_t = term.replace('"', "")
                fts_clauses.append(f'(content : "{safe_t}"* OR stemmed_text : "{safe_t}"*)')
            match_expr = " OR ".join(fts_clauses)
            try:
                fts_rows = cur.execute(
                    f"""
                    SELECT
                        f.rowid AS id,
                        f.session_id AS session_id,
                        f.role AS role,
                        f.content AS content,
                        COALESCE(h.created_at, '') AS created_at,
                        bm25(chat_history_fts, 0.0, 0.0, 1.0, 1.5) AS bm25_raw
                    FROM chat_history_fts f
                    LEFT JOIN chat_history h ON h.id = f.rowid
                    WHERE chat_history_fts MATCH ?
                      AND f.session_id IN ({sid_placeholders})
                    ORDER BY bm25_raw ASC, f.rowid DESC
                    LIMIT 24
                    """,
                    (match_expr, *scope_sids),
                ).fetchall()
            except Exception:
                fts_rows = []

            for fr in fts_rows:
                rid = int(fr["id"])
                row_sid = str(fr["session_id"])
                if rid in excluded_ids or rid in seen_cand_ids:
                    continue
                if row_sid not in scope_set:
                    continue
                row_content = _strip_think_for_fts(fr["content"])
                if not row_content:
                    continue
                row_exact, row_stems = _extract_memory_search_tokens(row_content)
                exact_hits = len((q_exact if is_explicit_ref else missing_exact) & (row_exact | row_stems))
                stem_hits = len((q_stems if is_explicit_ref else missing_stems) & (row_stems | row_exact))
                total_hits = exact_hits + stem_hits
                has_code_fence = "```" in row_content

                # 8-BOSQICH IZOLYATSIYASI: tarixiy/umumiy faktik savollarda eski texnik/kod xabarlari aralashmasin
                if exclude_technical_for_factual and not is_explicit_ref:
                    if has_code_fence or is_technical_or_coding_query(row_content):
                        continue

                # Oddiy (no-explicit) savolda tasodifiy 1 ta umumiy qisqa so'z mosligiga aldanmaslik:
                if not is_explicit_ref:
                    has_strong_token = any(
                        len(tok) >= 4
                        for tok in ((missing_exact | missing_stems) & (row_exact | row_stems))
                    )
                    if total_hits == 0 or not has_strong_token:
                        continue

                seen_cand_ids.add(rid)
                candidate_rows.append(
                    {
                        "id": rid,
                        "session_id": row_sid,
                        "role": str(fr["role"]),
                        "content": row_content,
                        "created_at": str(fr["created_at"] or ""),
                        "bm25": float(fr["bm25_raw"] or 0.0),
                        "hit_count": total_hits,
                        "has_code": has_code_fence,
                        "in_active_window": rid in active_window_db_ids,
                    }
                )

        # Morfologik/parafraza fallback: FTS5 topolmagan hollarda faqat ruxsat etilgan eski qatorlardan
        # o'zak + 3-gram o'xshashlik bilan xavfsiz qidiruv
        if not candidate_rows:
            older_pool_rows = cur.execute(
                f"""
                SELECT id, session_id, role, content, created_at
                FROM chat_history
                WHERE session_id IN ({sid_placeholders})
                ORDER BY id DESC
                LIMIT 60
                """,
                tuple(scope_sids),
            ).fetchall()
            filtered_pool = []
            for orow in reversed(older_pool_rows):
                rid = int(orow["id"])
                if rid in excluded_ids:
                    continue
                c_txt = _strip_think_for_fts(orow["content"])
                if not c_txt:
                    continue
                if exclude_technical_for_factual and not is_explicit_ref:
                    if "```" in c_txt or is_technical_or_coding_query(c_txt):
                        continue
                filtered_pool.append(
                    {
                        "id": rid,
                        "session_id": str(orow["session_id"]),
                        "role": str(orow["role"]),
                        "content": c_txt,
                        "created_at": str(orow["created_at"] or ""),
                    }
                )
            if filtered_pool:
                recalled_fb_res = search_history_rows_for_recall(
                    filtered_pool,
                    q_clean,
                    top_k=max(2, int(top_k or 2)),
                    exclude_recent=0,
                    threshold=0.22 if is_explicit_ref else 0.34,
                )
                recalled_fb = recalled_fb_res.get("matches") or [] if isinstance(recalled_fb_res, dict) else []
                for rb in recalled_fb:
                    rid = int(rb.get("id") or 0)
                    if rid in seen_cand_ids:
                        continue
                    seen_cand_ids.add(rid)
                    c_txt = str(rb.get("content") or "")
                    candidate_rows.append(
                        {
                            "id": rid,
                            "session_id": str(rb.get("session_id") or sid),
                            "role": str(rb.get("role") or "user"),
                            "content": c_txt,
                            "created_at": str(rb.get("created_at") or ""),
                            "bm25": -float(rb.get("score") or 0.0),
                            "hit_count": max(1, int(round(float(rb.get("score") or 0.25) * 4))),
                            "has_code": "```" in c_txt,
                            "in_active_window": rid in active_window_db_ids,
                        }
                    )

        if is_explicit_ref and not candidate_rows:
            older_rows = cur.execute(
                f"""
                SELECT id, session_id, role, content, created_at
                FROM chat_history
                WHERE session_id IN ({sid_placeholders})
                ORDER BY id ASC
                LIMIT 50
                """,
                tuple(scope_sids),
            ).fetchall()
            for orow in older_rows:
                rid = int(orow["id"])
                if rid in excluded_ids:
                    continue
                c_txt = _strip_think_for_fts(orow["content"])
                if not c_txt:
                    continue
                candidate_rows.append(
                    {
                        "id": rid,
                        "session_id": str(orow["session_id"]),
                        "role": str(orow["role"]),
                        "content": c_txt,
                        "created_at": str(orow["created_at"] or ""),
                        "bm25": 0.0,
                        "hit_count": 1,
                        "has_code": "```" in c_txt,
                        "in_active_window": rid in active_window_db_ids,
                    }
                )

        if not candidate_rows:
            return {
                "triggered": False,
                "reason": "no_fts_match_in_chat",
                "matches": [],
                "chat_memory_block": "",
            }

        wants_code_recall = any(
            w in q_norm_low for w in ("kod", "funksiya", "function", "def ", "class ", "fayl", ".js", ".py", ".ts", ".html", ".css", ".sql")
        )
        # Avval active_window dan tashqaridagi eski xabarlarni ustuvor qo'yamiz, keyin hit_count, kod bloki va bm25 bo'yicha
        candidate_rows.sort(
            key=lambda r: (
                0 if not r.get("in_active_window") else 1,
                -int(r.get("hit_count", 0)),
                0 if (wants_code_recall and r.get("has_code")) else 1,
                float(r.get("bm25", 0.0)),
                int(r.get("id", 0)),
            )
        )

        safe_top_k = max(1, min(int(top_k or 2), 3))
        safe_max_chars = max(160, min(int(max_chars or 900), 900))
        selected = candidate_rows[:safe_top_k]

        # Agar 1-chi natija kod bloki bo'lsa va 2-chi natija ancha kuchsiz bo'lsa, kod bloki to'liq sig'ishi uchun 1 tasini olamiz
        if (
            len(selected) > 1
            and selected[0].get("has_code")
            and len(selected[0]["content"]) > (safe_max_chars // 2)
            and int(selected[0].get("hit_count", 0)) > int(selected[1].get("hit_count", 0))
        ):
            selected = [selected[0]]

        mem_header = "[Eslatma: oldingi suhbat eslatmasi; faktik manba emas. Topilmagan ma'lumotni o'ylab topma.]\n"
        wrapper_overhead = len("<chat_memory>\n" + mem_header + "\n</chat_memory>")
        inner_budget = max(80, safe_max_chars - wrapper_overhead)
        per_item_cap = max(80, (inner_budget // len(selected)) - 24)

        lines: List[str] = []
        used_chars = 0
        final_matches: List[Dict[str, Any]] = []
        for item in selected:
            role_label = "Foydalanuvchi" if item["role"] == "user" else "Assistent"
            dt_short = str(item.get("created_at") or "")[:16].strip()
            meta_tag = f"{dt_short} | {role_label}" if dt_short else role_label
            if item["session_id"] != sid:
                meta_tag += f" | {item['session_id']}"
            prefix = f"- [{meta_tag}]: "
            remain = inner_budget - used_chars - len(prefix) - (1 if lines else 0)
            if remain < 30:
                break
            snippet_cap = min(per_item_cap if len(selected) > 1 else remain, remain)
            txt = redact_sensitive_text(
                _extract_code_aware_memory_snippet(item["content"], snippet_cap, safe_terms)
            )
            line = prefix + txt
            lines.append(line)
            used_chars += len(line) + (1 if len(lines) > 1 else 0)
            final_matches.append(
                {
                    "id": item["id"],
                    "session_id": item["session_id"],
                    "role": item["role"],
                    "created_at": str(item.get("created_at") or ""),
                    "content": txt,
                    "hit_count": item["hit_count"],
                    "has_code": bool(item.get("has_code")),
                }
            )

        if not lines:
            return {
                "triggered": False,
                "reason": "budget_too_small",
                "matches": [],
                "chat_memory_block": "",
            }

        chat_memory_block = "<chat_memory>\n" + mem_header + "\n".join(lines) + "\n</chat_memory>"
        if len(chat_memory_block) > safe_max_chars:
            trimmed_inner = "\n".join(lines)[: max(40, safe_max_chars - wrapper_overhead - 7)].rstrip() + "..."
            if trimmed_inner.count("```") % 2 == 1:
                trimmed_inner += "\n```"
            chat_memory_block = "<chat_memory>\n" + mem_header + trimmed_inner + "\n</chat_memory>"

        return {
            "triggered": True,
            "reason": "explicit_reference" if is_explicit_ref else "keyword_recall_from_fts5",
            "matches": final_matches,
            "chat_memory_block": chat_memory_block,
        }
    finally:
        conn.close()


# ==============================================================================
# PHASE 3.1: AUTHORIZED CHAT HISTORY SEARCH & PERSISTENT PROJECT MEMORY
# ==============================================================================

def get_authorized_session_ids(
    session_id: str,
    project_id: Optional[int] = None,
    *,
    include_related_sessions: bool = True,
) -> tuple[List[str], Dict[str, Dict[str, Any]]]:
    """
    Ruxsat etilgan `session_id` lar doirasini QAT'IY aniqlaydi (Zero Cross-Project Leakage).
    - Joriy `session_id` har doim ruxsat etiladi.
    - Agar faol `project_id` berilgan bo'lsa (yoki `session_id == project_<id>` bo'lsa) va
      `include_related_sessions=True` bo'lsa, FAQAT aynan shu loyihaning `project_<id>` hamda
      1:1 bog'langan `saved_projects.chat_id` sessiyasi ruxsat etiladi.
    - Boshqa loyihalar (`project_B`) yoki begona chat sessiyalari HECH QACHON qaytarilmaydi.
    """
    sid = (session_id or "").strip()
    allowed: List[str] = [sid] if sid else []
    meta_by_sid: Dict[str, Dict[str, Any]] = {}

    resolved_pid: Optional[int] = None
    if project_id is not None:
        try:
            pid_int = int(project_id)
            if pid_int > 0:
                resolved_pid = pid_int
        except Exception:
            resolved_pid = None

    if resolved_pid is None and sid.startswith("project_"):
        m_pid = re.match(r"^project_(\d+)$", sid)
        if m_pid:
            resolved_pid = int(m_pid.group(1))

    conn = get_connection()
    try:
        cur = conn.cursor()
        proj_row = None
        if resolved_pid is not None:
            proj_row = cur.execute(
                "SELECT id, title, chat_id FROM saved_projects WHERE id = ?",
                (resolved_pid,),
            ).fetchone()
        elif sid and include_related_sessions:
            # Agar oddiy chat sessiyasi bitta loyihaga 1:1 bog'langan bo'lsa, faqat shu loyihani olamiz
            proj_row = cur.execute(
                "SELECT id, title, chat_id FROM saved_projects WHERE chat_id = ? ORDER BY updated_at DESC LIMIT 1",
                (sid,),
            ).fetchone()

        if proj_row:
            pid_val = int(proj_row["id"])
            ptitle = str(proj_row["title"] or "")
            proj_sid = f"project_{pid_val}"
            linked_cid = str(proj_row["chat_id"] or "").strip()

            if include_related_sessions:
                if proj_sid not in allowed:
                    allowed.append(proj_sid)
                if linked_cid and linked_cid not in allowed:
                    allowed.append(linked_cid)

            for s_item in allowed:
                meta_by_sid[s_item] = {
                    "project_id": pid_val,
                    "project_title": ptitle,
                }
        else:
            for s_item in allowed:
                meta_by_sid[s_item] = {
                    "project_id": resolved_pid,
                    "project_title": "",
                }
    finally:
        conn.close()

    return allowed, meta_by_sid


def search_authorized_chat_history(
    session_id: str,
    query: str,
    *,
    project_id: Optional[int] = None,
    top_k: int = 5,
    include_related_sessions: bool = True,
    exclude_recent: int = 0,
    min_score: float = 0.20,
) -> Dict[str, Any]:
    """
    `search_chat_history` vositasi uchun xavfsiz, ruxsat doirasiga qat'iy bog'langan
    gibrid (SQLite FTS5 + Uzbek stem + 3-gram) suhbat tarixi qidiruvi.
    Har bir natija sana (`created_at`), `session_id`, `project_id`, `project_title`, `role`
    va maxfiy ma'lumotlardan tozalangan (`redact_sensitive_text`) mazmun bilan qaytadi.
    """
    from chat_memory import extract_ordinal_turn_request, search_history_rows_for_recall
    from project_memory import redact_sensitive_text

    sid = (session_id or "").strip()
    q_clean = _strip_think_for_fts(query)
    if not sid or not q_clean:
        return {
            "ok": False,
            "error": "Qidiruv so'rovi yoki session_id bo'sh.",
            "matches": [],
            "authorized_sessions": [],
        }

    allowed_sids, meta_by_sid = get_authorized_session_ids(
        sid,
        project_id=project_id,
        include_related_sessions=include_related_sessions,
    )
    if not allowed_sids:
        return {
            "ok": False,
            "error": "Ruxsat etilgan sessiya topilmadi.",
            "matches": [],
            "authorized_sessions": [],
        }

    safe_top_k = max(1, min(int(top_k or 5), 8))

    # 0) Tartib raqamli so'rovlar ("3-savol", "uchinchi savolim", "oxirgi savol", "barcha savollarim")
    ordinal_req = extract_ordinal_turn_request(q_clean, allow_bare=True)
    if ordinal_req is not None:
        ord_lookup = lookup_ordinal_chat_turns(
            sid,
            ordinal_req,
            allowed_session_ids=allowed_sids,
            exclude_current_query=q_clean,
            max_chars=1600,
        )
        ord_matches: List[Dict[str, Any]] = []
        for m in (ord_lookup.get("matches") or [])[:safe_top_k]:
            row_sid = str(m.get("session_id") or sid)
            s_meta = meta_by_sid.get(row_sid, {})
            ord_matches.append({
                "id": int(m.get("id") or 0),
                "session_id": row_sid,
                "project_id": s_meta.get("project_id"),
                "project_title": s_meta.get("project_title") or "",
                "role": str(m.get("role") or "user"),
                "turn_number": m.get("turn_number"),
                "total_turns": m.get("total_turns"),
                "created_at": str(m.get("created_at") or ""),
                "content": str(m.get("content") or ""),
                "score": 1.0,
                "percent": 100,
            })
        return {
            "ok": True,
            "query": q_clean,
            "matches": ord_matches,
            "total_matches": len(ord_matches),
            "ordinal_meta": ord_lookup.get("ordinal_meta") or {},
            "summary_block": ord_lookup.get("chat_memory_block") or "",
            "authorized_sessions": allowed_sids,
            "mode": "ordinal_lookup",
        }

    sid_placeholders = ",".join("?" for _ in allowed_sids)
    q_exact, q_stems = _extract_memory_search_tokens(q_clean)
    safe_terms = [re.sub(r"[^a-z0-9_']", "", t) for t in sorted(q_exact | q_stems, key=lambda x: (-len(x), x))]
    safe_terms = [t for t in safe_terms if len(t) >= 2][:12]

    conn = get_connection()
    try:
        cur = conn.cursor()
        # Joriy sessiyadagi eng oxirgi N ta xabarni (ixtiyoriy exclude_recent) chiqarib tashlash
        excluded_ids: set[int] = set()
        if exclude_recent > 0:
            rec_rows = cur.execute(
                "SELECT id FROM chat_history WHERE session_id = ? ORDER BY id DESC LIMIT ?",
                (sid, int(exclude_recent)),
            ).fetchall()
            excluded_ids.update(int(r["id"]) for r in rec_rows)

        matches_by_id: Dict[int, Dict[str, Any]] = {}

        # 1) SQLite FTS5 BM25 qidiruvi (faqat allowed_sids ichida!)
        if safe_terms:
            fts_clauses = []
            for term in safe_terms:
                safe_t = term.replace('"', "")
                fts_clauses.append(f'(content : "{safe_t}"* OR stemmed_text : "{safe_t}"*)')
            match_expr = " OR ".join(fts_clauses)
            try:
                fts_rows = cur.execute(
                    f"""
                    SELECT
                        f.rowid AS id,
                        f.session_id AS session_id,
                        f.role AS role,
                        f.content AS content,
                        COALESCE(h.created_at, '') AS created_at,
                        bm25(chat_history_fts, 0.0, 0.0, 1.0, 1.5) AS bm25_raw
                    FROM chat_history_fts f
                    LEFT JOIN chat_history h ON h.id = f.rowid
                    WHERE chat_history_fts MATCH ?
                      AND f.session_id IN ({sid_placeholders})
                    ORDER BY bm25_raw ASC, f.rowid DESC
                    LIMIT 24
                    """,
                    (match_expr, *allowed_sids),
                ).fetchall()
            except Exception:
                fts_rows = []

            for fr in fts_rows:
                rid = int(fr["id"])
                row_sid = str(fr["session_id"])
                if rid in excluded_ids or row_sid not in meta_by_sid:
                    continue
                c_txt = _strip_think_for_fts(fr["content"])
                if not c_txt:
                    continue
                row_exact, row_stems = _extract_memory_search_tokens(c_txt)
                q_all_terms = q_exact | q_stems
                overlap_terms = q_all_terms & (row_exact | row_stems)
                overlap_cnt = len(overlap_terms)
                if overlap_cnt <= 0:
                    continue
                overlap_ratio = overlap_cnt / max(1, len(q_all_terms))
                if len(q_all_terms) >= 3 and overlap_ratio < 0.30:
                    continue
                score = round(min(1.0, 0.35 + overlap_ratio * 0.45 + overlap_cnt * 0.06 + max(0.0, -float(fr["bm25_raw"] or 0.0)) * 0.02), 3)
                s_meta = meta_by_sid.get(row_sid, {})
                matches_by_id[rid] = {
                    "id": rid,
                    "session_id": row_sid,
                    "project_id": s_meta.get("project_id"),
                    "project_title": s_meta.get("project_title") or "",
                    "role": str(fr["role"]),
                    "created_at": str(fr["created_at"] or ""),
                    "content": redact_sensitive_text(_extract_code_aware_memory_snippet(c_txt, 380, safe_terms)),
                    "score": score,
                    "percent": int(round(score * 100)),
                }

        # 2) Morfologik / 3-gram gibrid to'ldirish (faqat allowed_sids ichida!)
        total_scanned = len(matches_by_id)
        rejected_count = 0
        if len(matches_by_id) < safe_top_k:
            pool_rows = cur.execute(
                f"""
                SELECT id, session_id, role, content, created_at
                FROM chat_history
                WHERE session_id IN ({sid_placeholders})
                ORDER BY id DESC
                LIMIT 160
                """,
                tuple(allowed_sids),
            ).fetchall()
            pool_list = []
            for r in reversed(pool_rows):
                rid = int(r["id"])
                if rid in excluded_ids or rid in matches_by_id:
                    continue
                c_txt = _strip_think_for_fts(r["content"])
                if not c_txt:
                    continue
                pool_list.append(
                    {
                        "id": rid,
                        "session_id": str(r["session_id"]),
                        "role": str(r["role"]),
                        "content": c_txt,
                        "created_at": str(r["created_at"] or ""),
                    }
                )
            total_scanned += len(pool_list)
            if pool_list:
                recalled_res = search_history_rows_for_recall(
                    pool_list,
                    q_clean,
                    top_k=safe_top_k,
                    exclude_recent=0,
                    threshold=min_score,
                )
                recalled = recalled_res.get("matches") or [] if isinstance(recalled_res, dict) else []
                rejected_count = int(recalled_res.get("rejected_count") or 0) if isinstance(recalled_res, dict) else 0
                for rb in recalled:
                    rid = int(rb.get("id") or 0)
                    row_sid = str(rb.get("session_id") or sid)
                    if rid in matches_by_id or row_sid not in meta_by_sid:
                        continue
                    s_meta = meta_by_sid.get(row_sid, {})
                    sc = float(rb.get("score") or 0.25)
                    matches_by_id[rid] = {
                        "id": rid,
                        "session_id": row_sid,
                        "project_id": s_meta.get("project_id"),
                        "project_title": s_meta.get("project_title") or "",
                        "role": str(rb.get("role") or "user"),
                        "created_at": str(rb.get("created_at") or ""),
                        "content": redact_sensitive_text(
                            _extract_code_aware_memory_snippet(str(rb.get("content") or ""), 380, safe_terms)
                        ),
                        "score": sc,
                        "percent": int(rb.get("percent") or round(sc * 100)),
                    }

        ranked = sorted(
            matches_by_id.values(),
            key=lambda m: (-float(m.get("score") or 0.0), -int(m.get("id") or 0)),
        )[:safe_top_k]

        return {
            "ok": True,
            "query": q_clean,
            "authorized_sessions": allowed_sids,
            "matches": ranked,
            "total": len(ranked),
            "total_scanned": total_scanned,
            "rejected_count": rejected_count,
        }
    finally:
        conn.close()


def get_project_memory(project_id: int) -> Dict[str, Any]:
    """
    Berilgan `project_id` uchun saqlangan Project Memory ni SQLite dan o'qiydi.
    Studio qayta ishga tushganda ham to'liq tiklanadi va faqat shu loyihaga tegishli bo'ladi.
    """
    from project_memory import empty_project_memory, normalize_project_memory

    try:
        pid = int(project_id)
    except Exception:
        return {"project_id": 0, "memory": empty_project_memory(), "updated_at": ""}
    if pid <= 0:
        return {"project_id": 0, "memory": empty_project_memory(), "updated_at": ""}

    with _CHAT_DB_LOCK:
        conn = get_connection()
        try:
            row = conn.execute(
                "SELECT project_id, memory_json, updated_at FROM project_memories WHERE project_id = ?",
                (pid,),
            ).fetchone()
            if not row:
                return {"project_id": pid, "memory": empty_project_memory(), "updated_at": ""}
            return {
                "project_id": pid,
                "memory": normalize_project_memory(row["memory_json"]),
                "updated_at": str(row["updated_at"] or ""),
            }
        finally:
            conn.close()


def save_project_memory(project_id: int, memory: Dict[str, Any]) -> Dict[str, Any]:
    """Berilgan `project_id` ning strukturalangan Project Memory yozuvini atomar saqlaydi."""
    from project_memory import normalize_project_memory

    pid = int(project_id)
    if pid <= 0:
        raise ValueError("project_id musbat butun son bo'lishi shart.")
    norm = normalize_project_memory(memory)
    now = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")
    payload = json.dumps(norm, ensure_ascii=False)
    with _CHAT_DB_LOCK:
        conn = get_connection()
        try:
            conn.execute(
                """
                INSERT INTO project_memories (project_id, memory_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(project_id) DO UPDATE SET
                    memory_json = excluded.memory_json,
                    updated_at = excluded.updated_at
                """,
                (pid, payload, now),
            )
            conn.commit()
            return {"project_id": pid, "memory": norm, "updated_at": now}
        finally:
            conn.close()


def update_project_memory_from_turn(
    project_id: int,
    user_msg: str,
    assistant_msg: str = "",
    *,
    project_files: Optional[Dict[str, str]] = None,
    mutated_paths: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Har bir loyiha suhbati yakunida Project Memory ni deterministik va maxfiy ma'lumotlarsiz yangilaydi.
    """
    from project_memory import extract_project_memory_updates, is_project_memory_empty

    try:
        pid = int(project_id)
    except Exception:
        return {"project_id": 0, "memory": {}, "updated_at": ""}
    if pid <= 0:
        return {"project_id": 0, "memory": {}, "updated_at": ""}

    current = get_project_memory(pid)
    old_mem = current.get("memory") or {}
    updated_mem = extract_project_memory_updates(
        user_msg=user_msg,
        assistant_msg=assistant_msg,
        project_files=project_files,
        existing_memory=old_mem,
        mutated_paths=mutated_paths,
    )
    if updated_mem == old_mem and (current.get("updated_at") or is_project_memory_empty(updated_mem)):
        return current
    return save_project_memory(pid, updated_mem)


def delete_project_memory(project_id: int) -> None:
    try:
        pid = int(project_id)
    except Exception:
        return
    if pid <= 0:
        return
    with _CHAT_DB_LOCK:
        conn = get_connection()
        try:
            conn.execute("DELETE FROM project_memories WHERE project_id = ?", (pid,))
            conn.commit()
        finally:
            conn.close()



def search_session_chat_history(
    session_id: str,
    query: str,
    *,
    top_k: int = 5,
    exclude_recent: int = 0,
    threshold: float = 0.24,
) -> Dict[str, Any]:
    """
    Uzoq muddatli SQLite suhbat tarixidan (faqat joriy session_id doirasida)
    parametrlangan SQL so'rov + Gibrid Eslash (xronologik + o'zak + harf n-gram + Relevance Gate)
    orqali aloqador eski xabarlarni topadi.
    """
    from chat_memory import search_history_rows_for_recall

    sid = (session_id or "").strip()
    q_clean = (query or "").strip()
    if not sid or not q_clean:
        return {
            "ok": True,
            "query": q_clean,
            "matches": [],
            "total_scanned": 0,
            "passed_count": 0,
            "rejected_count": 0,
            "threshold": threshold,
        }

    conn = get_connection()
    try:
        cur = conn.cursor()
        cur.execute(
            """
            SELECT id, role, content, created_at
            FROM chat_history
            WHERE session_id = ?
            ORDER BY id DESC
            LIMIT 400
            """,
            (sid,),
        )
        rows = [dict(r) for r in cur.fetchall()]
        rows.reverse()
    finally:
        conn.close()

    return search_history_rows_for_recall(
        rows,
        q_clean,
        top_k=top_k,
        exclude_recent=exclude_recent,
        threshold=threshold,
        evaluate_gate_fn=evaluate_relevance_gate,
    )


def update_and_get_session_memory_structured(
    session_id: str,
    history_turns: List[Dict[str, Any]],
    *,
    active_window_count: int = 0,
) -> Dict[str, Any]:
    """
    Suhbat davomidagi tuzilmali xotirani (profil, eslab qolingan faktlar, taqiqlar,
    uslub talablari, kod identifikatorlari va xronologik qisqa yo'nalish) hisoblaydi
    va `session_memories` jadvalini yangilab boradi.
    """
    from chat_memory import extract_structured_session_memory

    structured = extract_structured_session_memory(
        history_turns,
        active_window_count=active_window_count,
    )
    summary_text = structured.get("summary_text", "").strip()
    if not session_id:
        return structured

    conn = get_connection()
    try:
        cur = conn.cursor()
        cur.execute("SELECT summary FROM session_memories WHERE session_id = ?", (session_id,))
        existing_row = cur.fetchone()
        existing_summary = (existing_row["summary"] if existing_row else "") or ""
        if existing_summary == summary_text:
            return structured
        if summary_text:
            now = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")
            cur.execute(
                """
                INSERT INTO session_memories (session_id, summary, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET summary = excluded.summary, updated_at = excluded.updated_at
                """,
                (session_id, summary_text, now),
            )
        elif existing_row is not None:
            cur.execute("DELETE FROM session_memories WHERE session_id = ?", (session_id,))
        conn.commit()
    finally:
        conn.close()
    return structured


def update_and_get_session_memory(session_id: str, history_turns: List[Dict[str, Any]]) -> str:
    structured = update_and_get_session_memory_structured(session_id, history_turns)
    return structured.get("summary_text", "")


def sync_session_chat_and_memory(source_session_id: str, target_session_id: str) -> None:
    """
    Oddiy chat sessiyasi loyiha sessiyasiga (`project_<id>`) aylanganda
    ham suhbat xabarlarini, ham `chat_history_fts` FTS5 indeksini, ham `session_memories` xulosasini to'liq sinxronlaydi.
    """
    src = (source_session_id or "").strip()
    dst = (target_session_id or "").strip()
    if not src or not dst or src == dst:
        return
    with _CHAT_DB_LOCK:
        conn = get_connection()
        try:
            cur = conn.cursor()
            existing_dst = cur.execute(
                "SELECT COUNT(*) as cnt FROM chat_history WHERE session_id = ?",
                (dst,),
            ).fetchone()["cnt"]
            if existing_dst == 0:
                src_rows = cur.execute(
                    "SELECT role, content, created_at FROM chat_history WHERE session_id = ? ORDER BY id ASC",
                    (src,),
                ).fetchall()
                for sr in src_rows:
                    cur.execute(
                        "INSERT INTO chat_history (session_id, role, content, created_at) VALUES (?, ?, ?, ?)",
                        (dst, sr["role"], sr["content"], sr["created_at"]),
                    )
                    new_rowid = int(cur.lastrowid or 0)
                    if new_rowid > 0:
                        c_fts = _strip_think_for_fts(sr["content"])
                        c_stem = _build_chat_fts_stemmed(c_fts)
                        cur.execute(
                            "INSERT INTO chat_history_fts (rowid, session_id, role, content, stemmed_text) VALUES (?, ?, ?, ?, ?)",
                            (new_rowid, dst, sr["role"], c_fts, c_stem),
                        )
            src_mem = cur.execute(
                "SELECT summary, updated_at FROM session_memories WHERE session_id = ?",
                (src,),
            ).fetchone()
            if src_mem and (src_mem["summary"] or "").strip():
                cur.execute(
                    """
                    INSERT INTO session_memories (session_id, summary, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(session_id) DO UPDATE SET summary = excluded.summary, updated_at = excluded.updated_at
                    """,
                    (dst, src_mem["summary"], src_mem["updated_at"]),
                )
            conn.commit()
        finally:
            conn.close()
    try:
        from session_web_cache import migrate_session_web_cache
        migrate_session_web_cache(src, dst)
    except Exception:
        pass


def get_user_profile(profile_key: str = "default") -> Dict[str, Any]:
    """
    Barcha suhbatlar va loyihalar bo'ylab amal qiluvchi Yaxlit Foydalanuvchi Profilini qaytaradi.
    Hot-path da SQLite ochmaslik uchun xavfsiz xotira keshidan foydalanadi.
    """
    from user_profile import create_empty_profile, normalize_profile_payload

    key = (profile_key or "default").strip() or "default"
    cache_key = (os.path.abspath(DB_PATH), key)
    with _PROFILE_CACHE_LOCK:
        cached = _PROFILE_CACHE.get(cache_key)
        if cached is not None:
            return copy.deepcopy(cached)

    conn = get_connection()
    try:
        cur = conn.cursor()
        row = cur.execute(
            "SELECT profile_json, updated_at FROM user_profiles WHERE profile_key = ?",
            (key,),
        ).fetchone()
        if not row:
            empty_p = create_empty_profile()
            with _PROFILE_CACHE_LOCK:
                _PROFILE_CACHE[cache_key] = copy.deepcopy(empty_p)
            return empty_p
        try:
            parsed = json.loads(row["profile_json"] or "{}")
        except Exception:
            parsed = {}
        profile = normalize_profile_payload(parsed)
        if not profile.get("updated_at") and row["updated_at"]:
            profile["updated_at"] = row["updated_at"]
        with _PROFILE_CACHE_LOCK:
            _PROFILE_CACHE[cache_key] = copy.deepcopy(profile)
        return profile
    finally:
        conn.close()


def save_user_profile(profile: Dict[str, Any], profile_key: str = "default") -> Dict[str, Any]:
    """
    Yaxlit foydalanuvchi profilini validatsiya qilib SQLite bazasiga saqlaydi.
    """
    from user_profile import normalize_profile_payload

    key = (profile_key or "default").strip() or "default"
    clean = normalize_profile_payload(profile)
    now = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")
    clean["updated_at"] = now

    conn = get_connection()
    try:
        cur = conn.cursor()
        cur.execute(
            """
            INSERT INTO user_profiles (profile_key, profile_json, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(profile_key) DO UPDATE SET
                profile_json = excluded.profile_json,
                updated_at = excluded.updated_at
            """,
            (key, json.dumps(clean, ensure_ascii=False), now),
        )
        conn.commit()
    finally:
        conn.close()
    cache_key = (os.path.abspath(DB_PATH), key)
    with _PROFILE_CACHE_LOCK:
        _PROFILE_CACHE[cache_key] = copy.deepcopy(clean)
    return clean


def update_user_profile_from_message(
    user_text: str,
    *,
    profile_key: str = "default",
    persist: bool = True,
) -> tuple[Dict[str, Any], bool]:
    """
    Foydalanuvchining yangi xabaridan profil signallarini ajratadi va mavjud yaxlit profilga
    ziddiyatsiz qo'shadi. `persist=False` (Maxfiy rejim) bo'lsa bazaga yozmaydi.
    """
    from user_profile import extract_profile_delta_from_message, merge_profile_delta

    current = get_user_profile(profile_key=profile_key)
    delta = extract_profile_delta_from_message(user_text)
    merged, changed = merge_profile_delta(current, delta)
    if changed and persist:
        merged = save_user_profile(merged, profile_key=profile_key)
    return merged, changed


def rebuild_user_profile_from_all_chats(profile_key: str = "default") -> Dict[str, Any]:
    """
    Barcha haqiqiy suhbat tarixi asosida Yaxlit Foydalanuvchi Profilini xronologik qayta quradi
    (foydalanuvchi qo'lda yozgan `custom_notes` saqlab qolinadi).
    """
    from user_profile import build_profile_from_history

    current = get_user_profile(profile_key=profile_key)
    existing_notes = current.get("custom_notes", "")

    conn = get_connection()
    try:
        cur = conn.cursor()
        rows = [
            dict(r)
            for r in cur.execute(
                """
                SELECT role, content
                FROM chat_history
                WHERE role = 'user'
                  AND session_id NOT LIKE 'probe_%'
                  AND session_id NOT LIKE 'speed_test_%'
                  AND session_id != 'direct_test'
                ORDER BY id ASC
                """
            ).fetchall()
        ]
    finally:
        conn.close()

    rebuilt = build_profile_from_history(rows, existing_custom_notes=existing_notes)
    return save_user_profile(rebuilt, profile_key=profile_key)


def reset_user_profile(profile_key: str = "default") -> Dict[str, Any]:
    """
    Yaxlit profilni to'liq tozalaydi va bo'sh holatini saqlaydi (qayta ishga tushganda avto-tiklanib ketmaydi).
    """
    from user_profile import create_empty_profile

    return save_user_profile(create_empty_profile(), profile_key=profile_key)


def list_chat_sessions(search_query: str = "") -> List[Dict[str, Any]]:
    """
    Erkin muloqot sessiyalari ro'yxatini qaytaradi (qidiruv so'zi berilsa barcha xabarlar ichidan filtrlaydi).
    """
    conn = get_connection()
    try:
        cur = conn.cursor()
        q_clean = (search_query or "").strip()
        if q_clean:
            like_pat = f"%{q_clean}%"
            cur.execute(
                """
                SELECT
                    session_id,
                    COUNT(*) as message_count,
                    MAX(created_at) as updated_at,
                    (
                        SELECT content FROM chat_history c2
                        WHERE c2.session_id = c1.session_id AND c2.role = 'user'
                        ORDER BY c2.id ASC LIMIT 1
                    ) as first_question
                FROM chat_history c1
                WHERE session_id NOT LIKE 'project_%'
                  AND session_id NOT LIKE 'test%'
                  AND session_id NOT LIKE 'probe_%'
                  AND session_id NOT LIKE 'temp-%'
                  AND session_id NOT LIKE 'speed_test_%'
                  AND session_id != 'direct_test'
                  AND NOT EXISTS (
                      SELECT 1 FROM saved_projects sp
                      WHERE sp.chat_id = c1.session_id
                  )
                  AND EXISTS (
                      SELECT 1 FROM chat_history c3
                      WHERE c3.session_id = c1.session_id AND c3.content LIKE ?
                  )
                GROUP BY session_id
                ORDER BY MAX(id) DESC
                LIMIT 30
                """,
                (like_pat,),
            )
        else:
            cur.execute(
                """
                SELECT
                    session_id,
                    COUNT(*) as message_count,
                    MAX(created_at) as updated_at,
                    (
                        SELECT content FROM chat_history c2
                        WHERE c2.session_id = c1.session_id AND c2.role = 'user'
                        ORDER BY c2.id ASC LIMIT 1
                    ) as first_question
                FROM chat_history c1
                WHERE session_id NOT LIKE 'project_%'
                  AND session_id NOT LIKE 'test%'
                  AND session_id NOT LIKE 'probe_%'
                  AND session_id NOT LIKE 'temp-%'
                  AND session_id NOT LIKE 'speed_test_%'
                  AND session_id != 'direct_test'
                  AND NOT EXISTS (
                      SELECT 1 FROM saved_projects sp
                      WHERE sp.chat_id = c1.session_id
                  )
                GROUP BY session_id
                ORDER BY MAX(id) DESC
                LIMIT 30
                """
            )
        rows = []
        for r in cur.fetchall():
            d = dict(r)
            raw_title = (d.get("first_question") or "Yangi suhbat").strip().split("\n")[0]
            if len(raw_title) > 48:
                raw_title = raw_title[:45] + "..."
            rows.append(
                {
                    "session_id": d["session_id"],
                    "title": raw_title,
                    "message_count": d["message_count"],
                    "updated_at": d["updated_at"],
                }
            )
        return rows
    finally:
        conn.close()


def get_all_projects() -> List[Dict[str, Any]]:
    conn = get_connection()
    try:
        cur = conn.cursor()
        cur.execute(
            "SELECT id, title, category, code_content, files_json, plan_markdown, description, chat_id, created_at, updated_at FROM saved_projects ORDER BY id DESC"
        )
        raw_projects = [dict(r) for r in cur.fetchall()]
        rows = []
        for d in raw_projects:
            try:
                files_map = json.loads(d.get("files_json") or "{}")
            except Exception:
                files_map = {}
            if not files_map and (d.get("code_content") or "").strip():
                files_map = split_combined_html_to_files(d.get("code_content", ""))
            snap_count = cur.execute(
                "SELECT COUNT(*) as cnt FROM project_snapshots WHERE project_id = ?",
                (d["id"],),
            ).fetchone()["cnt"]
            d["files"] = files_map
            d["plan_markdown"] = d.get("plan_markdown") or ""
            d["description"] = d.get("description") or ""
            proj_sid = f"project_{d['id']}"
            d["chat_id"] = (d.get("chat_id") or "").strip() or proj_sid
            d["session_id"] = proj_sid
            d["snapshots_count"] = snap_count
            rows.append(d)
        return rows
    finally:
        conn.close()


def get_project_by_id(proj_id: int) -> Optional[Dict[str, Any]]:
    conn = get_connection()
    try:
        cur = conn.cursor()
        cur.execute(
            "SELECT id, title, category, code_content, files_json, plan_markdown, description, chat_id, created_at, updated_at FROM saved_projects WHERE id = ?",
            (proj_id,),
        )
        row = cur.fetchone()
        if not row:
            return None
        d = dict(row)
        snap_count = cur.execute(
            "SELECT COUNT(*) as cnt FROM project_snapshots WHERE project_id = ?",
            (proj_id,),
        ).fetchone()["cnt"]
    finally:
        conn.close()
    try:
        files_map = json.loads(d.get("files_json") or "{}")
    except Exception:
        files_map = {}
    if not files_map and (d.get("code_content") or "").strip():
        files_map = split_combined_html_to_files(d.get("code_content", ""))
    d["files"] = files_map
    d["plan_markdown"] = d.get("plan_markdown") or ""
    d["description"] = d.get("description") or ""
    proj_sid = f"project_{d['id']}"
    d["chat_id"] = (d.get("chat_id") or "").strip() or proj_sid
    d["session_id"] = proj_sid
    d["snapshots_count"] = snap_count
    return d


def get_project_by_chat_id(chat_id: str) -> Optional[Dict[str, Any]]:
    """
    1 Loyiha = 1 Chat bog'lanishi bo'yicha chat_id yoki project_{id} orqali loyihani topadi.
    """
    cid = (chat_id or "").strip()
    if not cid:
        return None
    if cid.startswith("project_") and cid[8:].isdigit():
        return get_project_by_id(int(cid[8:]))
    conn = get_connection()
    try:
        row = conn.execute(
            "SELECT id FROM saved_projects WHERE chat_id = ? ORDER BY id DESC LIMIT 1",
            (cid,),
        ).fetchone()
    finally:
        conn.close()
    if not row:
        return None
    return get_project_by_id(int(row["id"]))


def rename_project(proj_id: int, new_title: str) -> Optional[Dict[str, Any]]:
    clean_title = (new_title or "").strip()
    if not clean_title:
        return get_project_by_id(proj_id)
    now = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")
    conn = get_connection()
    try:
        cur = conn.cursor()
        cur.execute(
            "UPDATE saved_projects SET title = ?, updated_at = ? WHERE id = ?",
            (clean_title, now, int(proj_id)),
        )
        conn.commit()
    finally:
        conn.close()
    return get_project_by_id(proj_id)


def save_project(
    title: str,
    code_content: str = "",
    category: str = "html_app",
    proj_id: Optional[int] = None,
    files: Optional[Dict[str, str]] = None,
    plan_markdown: Optional[str] = None,
    description: Optional[str] = None,
    session_id: Optional[str] = None,
    skip_verify: bool = False,
) -> Dict[str, Any]:
    now = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")
    cleaned_input_files: Optional[Dict[str, str]] = None
    if isinstance(files, dict):
        cleaned_input_files = {}
        for k, v in files.items():
            if not isinstance(k, str) or not isinstance(v, str):
                continue
            safe_k = _sanitize_zip_member_path(k)
            if not safe_k:
                continue
            if v.strip() or safe_k not in ("index.html", "style.css", "app.js"):
                cleaned_input_files[safe_k] = v
    if skip_verify:
        if isinstance(cleaned_input_files, dict):
            files_map = cleaned_input_files
        elif (code_content or "").strip():
            files_map = split_combined_html_to_files(code_content)
        else:
            files_map = {}
        verification_report = None
        combined_code = combine_files_for_preview(files_map) if files_map else ""
    elif cleaned_input_files:
        files_map, verification_report = verify_and_repair_project_files(cleaned_input_files, project_title=title)
        combined_code = combine_files_for_preview(files_map)
    elif isinstance(files, dict) and not (code_content or "").strip():
        # Yangi bo'sh loyiha yaratilganda model hali yozmasidan 0-bayt bo'sh stub fayllar yaratmaymiz
        files_map = {}
        verification_report = {
            "ok": True,
            "checks": [],
            "auto_fixes": [],
            "missing_dom_ids": [],
            "files_verified": [],
            "diagnostics": [],
        }
        combined_code = ""
    else:
        raw_split = split_combined_html_to_files(code_content)
        files_map, verification_report = verify_and_repair_project_files(raw_split, project_title=title)
        combined_code = combine_files_for_preview(files_map)

    files_json_str = json.dumps(files_map, ensure_ascii=False)

    conn = get_connection()
    try:
        cur = conn.cursor()
        prev_row = None
        if proj_id is None and session_id:
            _sid_clean = (session_id or "").strip()
            if _sid_clean.startswith("project_") and _sid_clean[8:].isdigit():
                proj_id = int(_sid_clean[8:])
        if proj_id is not None and int(proj_id) > 0:
            prev_row = cur.execute(
                "SELECT id, title, files_json, plan_markdown, description, chat_id FROM saved_projects WHERE id = ?",
                (int(proj_id),),
            ).fetchone()
        elif session_id and (session_id or "").strip():
            prev_row = cur.execute(
                "SELECT id, title, files_json, plan_markdown, description, chat_id FROM saved_projects WHERE chat_id = ? ORDER BY id DESC LIMIT 1",
                ((session_id or "").strip(),),
            ).fetchone()
            if prev_row is not None:
                proj_id = int(prev_row["id"])
                if (not title or title == "Yangi Loyiha") and prev_row["title"] and prev_row["title"] != "Yangi Loyiha":
                    title = str(prev_row["title"])

        if prev_row is not None and proj_id is not None:
            if prev_row["files_json"] and prev_row["files_json"] != files_json_str:
                cur.execute(
                    """
                    INSERT INTO project_snapshots (project_id, label, files_json, created_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (int(proj_id), f"{prev_row['title']} ({now[11:16]})", prev_row["files_json"], now),
                )
                cur.execute(
                    """
                    DELETE FROM project_snapshots
                    WHERE project_id = ? AND id NOT IN (
                        SELECT id FROM project_snapshots WHERE project_id = ? ORDER BY id DESC LIMIT 15
                    )
                    """,
                    (int(proj_id), int(proj_id)),
                )

            new_plan = plan_markdown if plan_markdown is not None else prev_row["plan_markdown"]
            new_desc = description if description is not None else prev_row["description"]
            existing_chat_id = (prev_row["chat_id"] or "").strip()
            new_chat_id = existing_chat_id or (session_id or "").strip() or f"project_{int(proj_id)}"

            cur.execute(
                """
                UPDATE saved_projects
                SET title = ?, code_content = ?, files_json = ?, category = ?, plan_markdown = ?, description = ?, chat_id = ?, updated_at = ?
                WHERE id = ?
                """,
                (title, combined_code, files_json_str, category, new_plan or "", new_desc or "", new_chat_id, now, int(proj_id)),
            )
            saved_id = int(proj_id)
        else:
            init_plan = plan_markdown or ""
            init_desc = description or ""
            init_chat_id = (session_id or "").strip()
            cur.execute(
                """
                INSERT INTO saved_projects (title, category, code_content, files_json, plan_markdown, description, chat_id, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (title, category, combined_code, files_json_str, init_plan, init_desc, init_chat_id, now, now),
            )
            saved_id = int(cur.lastrowid or 0)
            if not init_chat_id and saved_id > 0:
                cur.execute(
                    "UPDATE saved_projects SET chat_id = ? WHERE id = ?",
                    (f"project_{saved_id}", saved_id),
                )

        target_proj_session = f"project_{saved_id}"
        if session_id and session_id != target_proj_session:
            existing_proj_msgs = cur.execute(
                "SELECT COUNT(*) as cnt FROM chat_history WHERE session_id = ?",
                (target_proj_session,),
            ).fetchone()["cnt"]
            if existing_proj_msgs == 0:
                src_rows = cur.execute(
                    "SELECT role, content, created_at FROM chat_history WHERE session_id = ? ORDER BY id ASC",
                    (session_id,),
                ).fetchall()
                for sr in src_rows:
                    cur.execute(
                        "INSERT INTO chat_history (session_id, role, content, created_at) VALUES (?, ?, ?, ?)",
                        (target_proj_session, sr["role"], sr["content"], sr["created_at"]),
                    )
                    new_rowid = int(cur.lastrowid or 0)
                    if new_rowid > 0:
                        c_fts = _strip_think_for_fts(sr["content"])
                        c_stem = _build_chat_fts_stemmed(c_fts)
                        cur.execute(
                            "INSERT INTO chat_history_fts (rowid, session_id, role, content, stemmed_text) VALUES (?, ?, ?, ?, ?)",
                            (new_rowid, target_proj_session, sr["role"], c_fts, c_stem),
                        )
            src_mem = cur.execute(
                "SELECT summary, updated_at FROM session_memories WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            if src_mem and (src_mem["summary"] or "").strip():
                cur.execute(
                    """
                    INSERT INTO session_memories (session_id, summary, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(session_id) DO UPDATE SET summary = excluded.summary, updated_at = excluded.updated_at
                    """,
                    (target_proj_session, src_mem["summary"], src_mem["updated_at"]),
                )

        conn.commit()
    finally:
        conn.close()
    res = get_project_by_id(saved_id) or {
        "id": saved_id,
        "title": title,
        "category": category,
        "code_content": combined_code,
        "files": files_map,
        "plan_markdown": plan_markdown or "",
        "description": description or "",
        "session_id": f"project_{saved_id}",
        "snapshots_count": 0,
    }
    res["verification"] = verification_report
    return res


def get_project_snapshots(proj_id: int, include_files: bool = False) -> List[Dict[str, Any]]:
    conn = get_connection()
    try:
        cur = conn.cursor()
        cols = "id, project_id, label, files_json, created_at" if include_files else "id, project_id, label, created_at"
        cur.execute(
            f"SELECT {cols} FROM project_snapshots WHERE project_id = ? ORDER BY id DESC LIMIT 15",
            (int(proj_id),),
        )
        rows: List[Dict[str, Any]] = []
        for r in cur.fetchall():
            item = dict(r)
            if include_files:
                raw_json = item.pop("files_json", "{}")
                try:
                    item["files"] = json.loads(raw_json) if raw_json else {}
                except Exception:
                    item["files"] = {}
            rows.append(item)
        return rows
    finally:
        conn.close()


def create_manual_snapshot(proj_id: int, files_map: Dict[str, str], label: Optional[str] = None) -> Dict[str, Any]:
    """
    Foydalanuvchi Diff oynasida o'zgarishlarni qabul qilganda yoki qo'lda nuqta saqlaganda
    SQLite project_snapshots jadvaliga yangi versiya yozadi.
    """
    conn = get_connection()
    try:
        cur = conn.cursor()
        now = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")
        snap_label = (label or f"Tasdiqlangan nuqta ({now[11:16]})").strip()[:80]
        files_json_str = json.dumps(files_map, ensure_ascii=False)
        cur.execute(
            "INSERT INTO project_snapshots (project_id, label, files_json, created_at) VALUES (?, ?, ?, ?)",
            (int(proj_id), snap_label, files_json_str, now),
        )
        snap_id = int(cur.lastrowid or 0)
        cur.execute(
            """
            DELETE FROM project_snapshots
            WHERE project_id = ? AND id NOT IN (
                SELECT id FROM project_snapshots WHERE project_id = ? ORDER BY id DESC LIMIT 15
            )
            """,
            (int(proj_id), int(proj_id)),
        )
        count_row = cur.execute(
            "SELECT COUNT(*) as cnt FROM project_snapshots WHERE project_id = ?",
            (int(proj_id),),
        ).fetchone()
        conn.commit()
        return {
            "id": snap_id,
            "project_id": int(proj_id),
            "label": snap_label,
            "created_at": now,
            "snapshots_count": int(count_row["cnt"]) if count_row else 1,
        }
    finally:
        conn.close()


def restore_project_snapshot(proj_id: int, snapshot_id: Optional[int] = None) -> Optional[Dict[str, Any]]:
    """
    Loyihani oldingi saqlangan versiyasiga (snapshot) qaytaradi va ishlatilgan snapshotni o'chiradi.
    """
    conn = get_connection()
    try:
        cur = conn.cursor()
        if snapshot_id is not None:
            snap = cur.execute(
                "SELECT id, files_json FROM project_snapshots WHERE project_id = ? AND id = ?",
                (int(proj_id), int(snapshot_id)),
            ).fetchone()
        else:
            snap = cur.execute(
                "SELECT id, files_json FROM project_snapshots WHERE project_id = ? ORDER BY id DESC LIMIT 1",
                (int(proj_id),),
            ).fetchone()

        if not snap:
            return None

        try:
            restored_files = json.loads(snap["files_json"])
        except Exception:
            return None

        cur_proj = cur.execute(
            "SELECT files_json FROM saved_projects WHERE id = ?",
            (int(proj_id),),
        ).fetchone()

        combined_code = combine_files_for_preview(restored_files)
        now = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")
        cur.execute(
            "UPDATE saved_projects SET files_json = ?, code_content = ?, updated_at = ? WHERE id = ?",
            (snap["files_json"], combined_code, now, int(proj_id)),
        )
        if snapshot_id is None:
            cur.execute("DELETE FROM project_snapshots WHERE id = ?", (snap["id"],))
        if cur_proj and cur_proj["files_json"] and cur_proj["files_json"] != snap["files_json"]:
            cur.execute(
                "INSERT INTO project_snapshots (project_id, label, files_json, created_at) VALUES (?, ?, ?, ?)",
                (int(proj_id), f"Tiklashdan oldingi holat ({now[11:16]})", cur_proj["files_json"], now),
            )
            cur.execute(
                """
                DELETE FROM project_snapshots
                WHERE project_id = ? AND id NOT IN (
                    SELECT id FROM project_snapshots WHERE project_id = ? ORDER BY id DESC LIMIT 15
                )
                """,
                (int(proj_id), int(proj_id)),
            )
        conn.commit()
    finally:
        conn.close()
    return get_project_by_id(int(proj_id))


def delete_project(proj_id: int) -> List[str]:
    """
    Loyiha o'chirilganda unga bog'langan barcha chatlar (project_{id} va 1:1 chat_id),
    chat_history, chat_history_fts indeksi hamda session_memories 0 qoldiq bilan atomar o'chiriladi.
    Qaytariladigan ro'yxat (truthy) o'chirilgan session_id larni o'z ichiga oladi.
    """
    proj_sid = f"project_{proj_id}"
    with _CHAT_DB_LOCK:
        conn = get_connection()
        try:
            cur = conn.cursor()
            cur.execute("BEGIN IMMEDIATE")
            linked_row = cur.execute(
                "SELECT chat_id FROM saved_projects WHERE id = ?",
                (proj_id,),
            ).fetchone()
            sessions_to_purge: List[str] = [proj_sid]
            if linked_row:
                linked_cid = (linked_row["chat_id"] or "").strip()
                if linked_cid and linked_cid not in sessions_to_purge:
                    sessions_to_purge.append(linked_cid)

            cur.execute("DELETE FROM saved_projects WHERE id = ?", (proj_id,))
            cur.execute("DELETE FROM project_snapshots WHERE project_id = ?", (proj_id,))
            cur.execute("DELETE FROM project_memories WHERE project_id = ?", (proj_id,))
            for sid in sessions_to_purge:
                row_ids = [
                    int(r[0])
                    for r in cur.execute("SELECT id FROM chat_history WHERE session_id = ?", (sid,)).fetchall()
                ]
                cur.execute("DELETE FROM chat_history WHERE session_id = ?", (sid,))
                cur.execute("DELETE FROM chat_history_fts WHERE session_id = ?", (sid,))
                if row_ids:
                    placeholders = ",".join("?" for _ in row_ids)
                    cur.execute(f"DELETE FROM chat_history_fts WHERE rowid IN ({placeholders})", tuple(row_ids))
                cur.execute("DELETE FROM session_memories WHERE session_id = ?", (sid,))
            cur.execute("INSERT INTO chat_history_fts(chat_history_fts) VALUES('optimize')")
            conn.commit()
            try:
                conn.execute("PRAGMA wal_checkpoint(PASSIVE);")
            except Exception:
                pass
            return sessions_to_purge
        except Exception:
            try:
                conn.rollback()
            except Exception:
                pass
            raise
        finally:
            conn.close()


def _sanitize_zip_member_path(filename: str) -> Optional[str]:
    norm = (filename or "").replace("\\", "/").strip()
    if not norm or norm.startswith("/") or re.match(r"^[a-zA-Z]:", norm):
        return None
    raw_parts = [p for p in norm.split("/") if p]
    if any(p == ".." for p in raw_parts):
        return None
    parts = [p for p in raw_parts if p != "."]
    if not parts:
        return None
    safe_parts = [re.sub(r"[\x00-\x1f]", "", p) for p in parts]
    safe_parts = [p for p in safe_parts if p and p not in (".", "..")]
    return "/".join(safe_parts) if safe_parts else None


def build_project_zip_bytes(proj_id: int) -> Optional[tuple[str, bytes]]:
    """
    Loyihani haqiqiy papka tuzilmasi (index.html, style.css, app.js va README.md) bilan .ZIP arxivga aylantiradi.
    """
    proj = get_project_by_id(proj_id)
    if not proj:
        return None

    raw_title = proj.get("title") or f"loyiha_{proj_id}"
    folder_slug = re.sub(r"[^a-zA-Z0-9_\-]+", "_", normalize_uzbek_text(raw_title).lower()).strip("_") or f"loyiha_{proj_id}"
    files_map: Dict[str, str] = proj.get("files") or split_combined_html_to_files(proj.get("code_content", ""))

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for filename, file_content in files_map.items():
            clean_name = _sanitize_zip_member_path(filename)
            if not clean_name:
                continue
            zf.writestr(f"{folder_slug}/{clean_name}", str(file_content).encode("utf-8"))

        readme_content = (
            f"# {raw_title}\n\n"
            "Ushbu loyiha papkasi **Qwen3.5-4B Dasturchi Studiyasi** tomonidan yaratilgan.\n\n"
            "## Ishga tushirish\n"
            "1. Arxivni istalgan papkaga oching (Extract).\n"
            "2. `index.html` faylini brauzerda oching yoki VS Code Live Server orqali ishga tushiring.\n"
        )
        zf.writestr(f"{folder_slug}/README.md", readme_content.encode("utf-8"))

    return f"{folder_slug}.zip", buf.getvalue()


MAX_UPLOAD_FILES = 80
MAX_UPLOAD_TOTAL_BYTES = 4 * 1024 * 1024  # 4 MB uncompressed total


def _join_target_dir(target_dir: str, rel_path: str) -> str:
    clean_dir = (target_dir or "").strip().replace("\\", "/").strip("/")
    clean_rel = (rel_path or "").strip().replace("\\", "/")
    while clean_rel.startswith("./"):
        clean_rel = clean_rel[2:]
    if not clean_dir:
        return clean_rel
    return f"{clean_dir}/{clean_rel}" if clean_rel else clean_dir


def import_workspace_items_to_project(
    items: Sequence[Dict[str, Any]],
    *,
    proj_id: Optional[int] = None,
    title: str = "Yuklangan Loyiha",
    session_id: Optional[str] = None,
    target_dir: str = "",
) -> Dict[str, Any]:
    """
    Bir nechta matn/kod fayllari yoki .zip arxivlarni xavfsiz tekshirib (ZIP-slip, symlink,
    dotfile, path traversal, 256 KB/fayl, 4 MB/jami, 80 fayl cheklovlari) loyiha papkasiga import qiladi.
    """
    import base64
    from sandbox import MAX_FILE_BYTES, normalize_sandbox_relpath

    existing_proj = get_project_by_id(int(proj_id)) if (proj_id is not None and int(proj_id) > 0) else None
    merged_files: Dict[str, str] = dict((existing_proj.get("files") if existing_proj else None) or {})
    imported_files: List[str] = []
    skipped_files: List[Dict[str, str]] = []
    total_bytes = sum(len(str(v or "").encode("utf-8")) for v in merged_files.values())

    def _try_add_file(raw_rel_path: str, raw_bytes_or_text: Any) -> None:
        nonlocal total_bytes
        if len(merged_files) >= MAX_UPLOAD_FILES and raw_rel_path not in merged_files:
            skipped_files.append({"path": raw_rel_path, "reason": f"Fayllar limiti ({MAX_UPLOAD_FILES}) to'ldi"})
            return
        candidate_path = _join_target_dir(target_dir, raw_rel_path)
        norm_path = normalize_sandbox_relpath(candidate_path)
        if not norm_path:
            skipped_files.append({"path": raw_rel_path, "reason": "Xavfsiz bo'lmagan yoki ruxsat etilmagan fayl yo'li/kengaytmasi"})
            return
        if isinstance(raw_bytes_or_text, bytes):
            if b"\x00" in raw_bytes_or_text:
                skipped_files.append({"path": norm_path, "reason": "Ikkilik (binary) fayllar qo'llab-quvvatlanmaydi"})
                return
            try:
                text_val = raw_bytes_or_text.decode("utf-8")
            except UnicodeDecodeError:
                try:
                    text_val = raw_bytes_or_text.decode("utf-8", errors="strict")
                except UnicodeDecodeError:
                    skipped_files.append({"path": norm_path, "reason": "Fayl UTF-8 matn formatida emas"})
                    return
        else:
            text_val = str(raw_bytes_or_text or "")
            if "\x00" in text_val:
                skipped_files.append({"path": norm_path, "reason": "Ikkilik (binary) tarkib rad etildi"})
                return

        byte_len = len(text_val.encode("utf-8"))
        if byte_len > MAX_FILE_BYTES:
            skipped_files.append({"path": norm_path, "reason": f"Fayl hajmi {MAX_FILE_BYTES // 1024} KB dan oshdi"})
            return
        prev_len = len(str(merged_files.get(norm_path) or "").encode("utf-8"))
        if (total_bytes - prev_len + byte_len) > MAX_UPLOAD_TOTAL_BYTES:
            skipped_files.append({"path": norm_path, "reason": "Umumiy loyiha hajmi 4 MB limitidan oshdi"})
            return

        total_bytes = total_bytes - prev_len + byte_len
        merged_files[norm_path] = text_val
        imported_files.append(norm_path)

    for entry in (items or []):
        if not isinstance(entry, dict):
            continue
        raw_name = str(entry.get("path") or entry.get("name") or "").strip()
        is_zip = bool(entry.get("is_zip")) or raw_name.lower().endswith(".zip")
        b64_data = entry.get("content_base64")
        raw_content = entry.get("content")

        if is_zip:
            if not isinstance(b64_data, str) or not b64_data.strip():
                skipped_files.append({"path": raw_name or "archive.zip", "reason": "Bo'sh ZIP arxiv"})
                continue
            try:
                zip_bytes = base64.b64decode(b64_data, validate=True)
            except Exception:
                skipped_files.append({"path": raw_name or "archive.zip", "reason": "ZIP base64 dekodlash xatosi"})
                continue
            if len(zip_bytes) > MAX_UPLOAD_TOTAL_BYTES * 2:
                skipped_files.append({"path": raw_name or "archive.zip", "reason": "ZIP arxiv hajmi juda katta"})
                continue
            try:
                with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
                    info_list = zf.infolist()
                    max_zip_entries = 250
                    max_zip_decompressed_bytes = MAX_UPLOAD_TOTAL_BYTES + 512 * 1024
                    cumulative_zip_bytes = 0
                    if len(info_list) > max_zip_entries:
                        skipped_files.append({
                            "path": raw_name or "archive.zip",
                            "reason": f"ZIP arxivda juda ko'p yozuv bor (faqat birinchi {max_zip_entries} tasi tekshirildi)",
                        })
                    for zi in info_list[:max_zip_entries]:
                        if zi.is_dir():
                            continue
                        if cumulative_zip_bytes >= max_zip_decompressed_bytes or total_bytes >= MAX_UPLOAD_TOTAL_BYTES:
                            if len(skipped_files) < 100:
                                skipped_files.append({
                                    "path": raw_name or "archive.zip",
                                    "reason": "ZIP arxiv umumiy ochilgan hajm limitidan (4 MB) oshdi",
                                })
                            break
                        member_name = zi.filename.replace("\\", "/")
                        if "__MACOSX/" in member_name or member_name.startswith("__MACOSX"):
                            continue
                        # Symlink himoyasi (Unix mode 0120000)
                        unix_mode = (zi.external_attr >> 16) & 0o170000
                        if unix_mode == 0o120000:
                            if len(skipped_files) < 100:
                                skipped_files.append({"path": member_name, "reason": "Symlink yozuvi rad etildi"})
                            continue
                        if zi.file_size > MAX_FILE_BYTES:
                            if len(skipped_files) < 100:
                                skipped_files.append({"path": member_name, "reason": f"Fayl hajmi {MAX_FILE_BYTES // 1024} KB dan oshdi"})
                            continue
                        clean_member = _sanitize_zip_member_path(member_name)
                        if not clean_member:
                            if len(skipped_files) < 100:
                                skipped_files.append({"path": member_name, "reason": "Xavfsiz bo'lmagan ZIP yo'li rad etildi"})
                            continue
                        remaining_zip_budget = max(0, max_zip_decompressed_bytes - cumulative_zip_bytes)
                        read_cap = min(MAX_FILE_BYTES + 1, remaining_zip_budget + 1)
                        with zf.open(zi, "r") as mf:
                            member_bytes = mf.read(read_cap)
                        cumulative_zip_bytes += len(member_bytes)
                        if cumulative_zip_bytes > max_zip_decompressed_bytes:
                            if len(skipped_files) < 100:
                                skipped_files.append({
                                    "path": clean_member,
                                    "reason": "ZIP arxiv umumiy ochilgan hajm limitidan (4 MB) oshdi",
                                })
                            break
                        if len(member_bytes) > MAX_FILE_BYTES:
                            if len(skipped_files) < 100:
                                skipped_files.append({"path": clean_member, "reason": f"Fayl hajmi {MAX_FILE_BYTES // 1024} KB dan oshdi"})
                            continue
                        _try_add_file(clean_member, member_bytes)
            except zipfile.BadZipFile:
                skipped_files.append({"path": raw_name or "archive.zip", "reason": "Yaroqsiz ZIP arxivi"})
            continue

        if isinstance(b64_data, str) and b64_data.strip():
            try:
                decoded_bytes = base64.b64decode(b64_data, validate=True)
                _try_add_file(raw_name, decoded_bytes)
            except Exception:
                skipped_files.append({"path": raw_name, "reason": "Base64 dekodlash xatosi"})
        elif raw_content is not None:
            _try_add_file(raw_name, str(raw_content))
        else:
            skipped_files.append({"path": raw_name, "reason": "Fayl tarkibi topilmadi"})

    if not imported_files:
        return {
            "ok": False,
            "project": existing_proj,
            "imported_files": [],
            "skipped_files": skipped_files,
            "error": skipped_files[0]["reason"] if skipped_files else "Import qilish uchun yaroqli fayl topilmadi.",
        }

    final_title = (
        existing_proj["title"]
        if existing_proj
        else ((title or "").strip()[:60] or "Yuklangan Loyiha")
    )
    final_cat = existing_proj.get("category", "web_app") if existing_proj else (
        "web_app" if "index.html" in merged_files else "workspace_files"
    )
    saved_proj = save_project(
        title=final_title,
        category=final_cat,
        proj_id=(existing_proj["id"] if existing_proj else None),
        files=merged_files,
        session_id=session_id,
        skip_verify=True,
    )
    try:
        from code_verifier import diagnose_project_files
        diag_list = diagnose_project_files(saved_proj.get("files") or merged_files)
    except Exception:
        diag_list = []
    saved_proj["verification"] = {
        "ok": not any(d.get("severity") == "error" for d in diag_list),
        "checks": [f"{len(imported_files)} ta fayl import qilindi"],
        "auto_fixes": [],
        "missing_dom_ids": [],
        "files_verified": list((saved_proj.get("files") or merged_files).keys()),
        "diagnostics": diag_list,
    }
    return {
        "ok": True,
        "project": saved_proj,
        "imported_files": imported_files,
        "skipped_files": skipped_files,
    }


# ==============================================================================
# O'QITISH (FINE-TUNING) VA OLTIN DATASET MENEJERI
# ==============================================================================

def get_training_samples(category: Optional[str] = None) -> List[Dict[str, Any]]:
    """
    O'qitish bazasidagi barcha namunalarni (yoki tanlangan kategoriya bo'yicha) qaytaradi.
    """
    conn = get_connection()
    cur = conn.cursor()
    if category and category.strip():
        cur.execute(
            """
            SELECT id, category, instruction, input_context, output_response, source, quality_score, created_at
            FROM training_samples
            WHERE category = ?
            ORDER BY id DESC
            """,
            (category.strip(),),
        )
    else:
        cur.execute(
            """
            SELECT id, category, instruction, input_context, output_response, source, quality_score, created_at
            FROM training_samples
            ORDER BY id DESC
            """
        )
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()
    return rows


def add_training_sample(
    instruction: str,
    output_response: str,
    category: str = "coding",
    input_context: str = "",
    source: str = "user_saved",
    quality_score: float = 1.0,
) -> Dict[str, Any]:
    """
    Yangi sifatli o'quv namunasini bazaga qo'shadi.
    """
    conn = get_connection()
    cur = conn.cursor()
    now = datetime.utcnow().strftime("%Y-%m-%d %H:%M")
    cur.execute(
        """
        INSERT INTO training_samples (category, instruction, input_context, output_response, source, quality_score, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (category, instruction.strip(), input_context.strip(), output_response.strip(), source, quality_score, now),
    )
    new_id = cur.lastrowid
    conn.commit()
    conn.close()
    return {
        "id": new_id,
        "category": category,
        "instruction": instruction.strip(),
        "input_context": input_context.strip(),
        "output_response": output_response.strip(),
        "source": source,
        "quality_score": quality_score,
        "created_at": now,
    }


def delete_training_sample(sample_id: int) -> bool:
    """
    O'quv namunasini ID bo'yicha o'chiradi.
    """
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("DELETE FROM training_samples WHERE id = ?", (sample_id,))
    deleted = cur.rowcount > 0
    conn.commit()
    conn.close()
    return deleted


def export_dataset_jsonl_bytes() -> bytes:
    """
    Datasetni ChatML (Qwen3.5-4B va Unsloth / HuggingFace mos keluvchi) JSONL fayl baytlariga aylantiradi.
    """
    samples = get_training_samples()
    lines = []
    for s in samples:
        # ChatML formati: system + user + assistant
        item = {
            "messages": [
                {
                    "role": "system",
                    "content": "Sen aqlli shaxsiy AI yordamchi va tajribali o'zbek dasturchi muhandisisan. Har bir savolga chuqur tahlil, tabiiy o'zbek tili, xatosiz to'liq kod va to'xtagan joyidan choksiz davom ettirish bilan javob berasan.",
                },
                {
                    "role": "user",
                    "content": (f"{s['input_context']}\n\n" if s.get("input_context") else "") + s["instruction"],
                },
                {
                    "role": "assistant",
                    "content": s["output_response"],
                },
            ],
            "category": s["category"],
            "source": s.get("source", "curated"),
        }
        lines.append(json.dumps(item, ensure_ascii=False))

    return ("\n".join(lines) + "\n").encode("utf-8")


def get_unsloth_training_script() -> str:
    """
    Google Colab yoki mahalliy GPU da Qwen3.5-2B ni QLoRA bilan o'qituvchi tayyor Python skriptini qaytaradi.
    """
    return '''"""
Qwen3.5-2B Modelini O'zbek Tili, Dasturlash va Choksiz Davom Ettirish Bo'yicha
Unsloth va QLoRA Yordamida Tezkor O'qitish Skripti (Colab T4/A100 yoki Mahalliy GPU).
"""
import torch
from unsloth import FastLanguageModel
from datasets import load_dataset
from trl import SFTTrainer
from transformers import TrainingArguments

# 1. Konfiguratsiya
MAX_SEQ_LENGTH = 2048
MODEL_NAME = "Qwen/Qwen3.5-2B"

print("[1/5] Qwen3.5-2B modeli 4-bit kvantlash bilan yuklanmoqda...")
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=MODEL_NAME,
    max_seq_length=MAX_SEQ_LENGTH,
    dtype=None,
    load_in_4bit=True,
)

# 2. QLoRA Adapterlarini sozlash (Faqat parametrlar 1-2% o'qitiladi, tez va samarali)
print("[2/5] LoRA adapterlari qo'shilmoqda (rank=16, alpha=32)...")
model = FastLanguageModel.get_peft_model(
    model,
    r=16,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    lora_alpha=32,
    lora_dropout=0,
    bias="none",
    use_gradient_checkpointing="unsloth",
    random_state=3407,
)

# 3. ChatML formatidagi Datasetni yuklash
print("[3/5] O'zbekcha 'Oltin Dataset' yuklanmoqda...")
dataset = load_dataset("json", data_files="dataset_uzbek_copilot.jsonl", split="train")

def format_chatml(examples):
    conversations = examples["messages"]
    texts = [tokenizer.apply_chat_template(conv, tokenize=False, add_generation_prompt=False) for conv in conversations]
    return {"text": texts}

dataset = dataset.map(format_chatml, batched=True)

# 4. SFT Trainer bilan o'qitishni boshlash
print("[4/5] O'qitish (Fine-Tuning) boshlanmoqda...")
trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=dataset,
    dataset_text_field="text",
    max_seq_length=MAX_SEQ_LENGTH,
    dataset_num_proc=2,
    packing=False,
    args=TrainingArguments(
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        warmup_steps=5,
        max_steps=120,
        learning_rate=2e-4,
        fp16=not torch.cuda.is_bf16_supported(),
        bf16=torch.cuda.is_bf16_supported(),
        logging_steps=1,
        optim="adamw_8bit",
        weight_decay=0.01,
        lr_scheduler_type="linear",
        seed=3407,
        output_dir="outputs_uzbek_copilot",
    ),
)

trainer.train()

# 5. GGUF formatida eksport qilish (Lokal Studiyamizga yuklash uchun)
print("[5/5] GGUF formatiga eksport qilinmoqda...")
model.save_pretrained_gguf("qwen35_2b_uzbek_copilot", tokenizer, quantization_method="q5_k_m")
print("Tayyor! Model muvaffaqiyatli o'qitildi va GGUF formatida saqlandi.")
'''

