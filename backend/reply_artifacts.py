"""
Model reply artifact parsers (project files, SEARCH/REPLACE patches, staged plans).

Extracted verbatim from backend/app.py (Stage 3b modularization) with zero
FastAPI or global runtime dependencies. All symbols are re-exported from app.py
for backward compatibility.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from react_agent import parse_tool_calls
from workspace_context import (
    SAFE_PROJECT_EXT_PATTERN,
    apply_search_replace_patches,
    extract_filename_from_context,
    is_large_existing_file,
    normalize_project_filename,
    strip_outer_markdown_fences,
)

def _is_staged_sequence_request(q_low: str) -> bool:
    """
    Foydalanuvchi vazifani ataylab ketma-ket bosqichlarga bo'lganini aniqlaydi:
    masalan: "landing page uchun avval javascript kodini yoz keyin html keyin css",
    "bosqichma-bosqich", "birinchi navbatda X, keyin Y".
    """
    if not q_low:
        return False
    if any(m in q_low for m in ("bosqichma-bosqich", "qadamma-qadam", "ketma-ket yoz")):
        return True
    if re.search(
        r"\b(?:avval|oldin|birinchi(?:\s+navbatda)?|dastlab)\b[\s\S]{1,120}\b(?:keyin|so'ng|song|undan\s+keyin)\b",
        q_low,
    ):
        return True
    if re.search(
        r"\b(?:1-bosqich|1\s*[-.)]\s*(?:bosqich|qadam|qism))\b[\s\S]{1,140}\b(?:2-bosqich|keyin|2\s*[-.)])",
        q_low,
    ):
        return True
    if re.search(r"\b(?:first|step\s*1)\b[\s\S]{1,120}\b(?:then|next|step\s*2)\b", q_low):
        return True
    return False


_EXPLICIT_FULL_REWRITE_RE = re.compile(
    r"(?:\b(?:to['’`]?liq\s+(?:qayta\s+yoz|almashtir|yangila|o['’`]?zgartir)"
    r"|butunlay\s+(?:qayta\s+yoz|almashtir|yangila)"
    r"|noldan\s+(?:yoz|yarat|qur|tuz)"
    r"|boshidan\s+(?:qayta\s+)?yoz"
    r"|hammasini\s+(?:qayta\s+yoz|almashtir)"
    r"|full\s+rewrite|rewrite\s+(?:from\s+scratch|entire|completely|the\s+whole)"
    r"|replace\s+(?:entire|whole)\s+file)\b)",
    re.IGNORECASE,
)

_is_large_existing_file = is_large_existing_file


def _user_requested_full_rewrite(user_query: Optional[str]) -> bool:
    q = (user_query or "").strip()
    if not q:
        return False
    return bool(_EXPLICIT_FULL_REWRITE_RE.search(q))


def _extract_project_files_from_reply(
    reply_text: str,
    existing_files: Optional[Dict[str, str]] = None,
    require_html_for_new_project: bool = True,
    allow_general_js_for_active_project: bool = False,
    project_title: str = "Web Loyiha",
    patch_report: Optional[Dict[str, Any]] = None,
    is_incomplete_generation: bool = False,
    allow_large_overwrite: bool = False,
) -> Optional[Dict[str, str]]:
    """
    Model-Driven Workspace File Extractor:
    1. Agar model kod blokida fayl nomini aniq ko'rsatgan bo'lsa (masalan ```javascript:app.js,
       ```html:index.html, ```css:style.css), aynan model belgilagan fayllarni loyihaga saqlaydi.
    2. Agar model oddiy ```html, ```css, ```javascript blok yozgan bo'lsa:
       - Ochiq loyiha mavjud bo'lganda yoki DOM amallari qatnashganda barcha uchala faylni (HTML/CSS/JS)
         choksiz ajratib oladi va sinxronlashtiradi.
       - Oddiy algoritm masalasini loyihadagi app.js ustiga yozib yubormaydi.
    3. `patch_report` uzatilsa, qo'llangan va mos kelmagan/bloklangan tahrirlarni qayd qiladi.
    4. Mavjud fayllarni himoyalaydi:
       - Bir nechta joyga mos keladigan (ambiguous) SEARCH/REPLACE patch rad etiladi;
       - Tugallanmagan/kesilgan (`is_incomplete_generation` yoki yopilmagan teg/fence) generatsiya
         mavjud fayl ustiga to'liq yozib yubormaydi;
       - Katta mavjud fayllar (>=80 qator yoki >=2800 belgi) explicit overwrite ruxsatisiz
         to'liq almashtirilmaydi (SEARCH/REPLACE talab qilinadi).
    """
    if patch_report is not None:
        patch_report.setdefault("applied_patches", [])
        patch_report.setdefault("failed_patches", [])

    def _record_patch_attempt(
        fname: str,
        ok: bool,
        reason: str = "",
        snippet: str = "",
        detail: str = "",
    ) -> None:
        if patch_report is None:
            return
        if ok:
            if fname not in patch_report["applied_patches"]:
                patch_report["applied_patches"].append(fname)
        else:
            snip_short = (snippet or "")[:300]
            entry: Dict[str, Any] = {
                "file": fname,
                "reason": reason or "search_mismatch",
                "snippet": snip_short,
            }
            if detail:
                entry["detail"] = detail[:300]
            if not any(
                existing.get("file") == entry["file"]
                and existing.get("reason") == entry["reason"]
                and existing.get("snippet") == entry["snippet"]
                for existing in patch_report["failed_patches"]
            ):
                patch_report["failed_patches"].append(entry)

    visible_reply = re.sub(r"<think>[\s\S]*?</think>", "", reply_text, flags=re.IGNORECASE)
    # To'xtatilgan javobdan qolgan yetim ``` va *(To'xtatildi)* belgisini tozalaymiz (fence parity buzilmasligi uchun)
    visible_reply = re.sub(
        r"\n?```[a-zA-Z0-9_+-]*\s*\*\((?:Javob\s+)?[Tt]o['’`]?xtatildi\)\*",
        "\n",
        visible_reply,
    )
    visible_reply = re.sub(r"\*\((?:Javob\s+)?[Tt]o['’`]?xtatildi\)\*", "", visible_reply)

    def _detect_incomplete_reply_markers(text: str) -> Tuple[bool, List[str]]:
        """
        Javobda yopilmagan <file>/<tool>/<tool_call>, yopilmagan SEARCH/REPLACE bloki yoki
        yopilmagan Markdown code fence borligini aniqlaydi va ta'sirlangan fayl nomlarini yig'adi.
        """
        affected: List[str] = []
        has_unclosed = False

        def _add_affected(raw_name: str) -> None:
            norm_p = normalize_project_filename((raw_name or "").strip())
            if norm_p and norm_p not in affected:
                affected.append(norm_p)

        for m_ft in re.finditer(r"<(file|tool)\s+([^>]+?)>([\s\S]*?)(</\1>|$)", text, re.IGNORECASE):
            attr_s = m_ft.group(2) or ""
            m_p = re.search(r'(?:path|file|filename)\s*=\s*["\']([^"\']+)["\']', attr_s, re.IGNORECASE)
            if m_p:
                _add_affected(m_p.group(1))
            if not m_ft.group(4):
                has_unclosed = True

        for m_tc in re.finditer(r"<tool_call\b[^>]*>([\s\S]*?)(</tool_call>|$)", text, re.IGNORECASE):
            m_p = re.search(r'"(?:path|file|filename)"\s*:\s*"([^"]+)"', m_tc.group(1) or "")
            if m_p:
                _add_affected(m_p.group(1))
            if not m_tc.group(2):
                has_unclosed = True

        if text.count("<<<<<<< SEARCH") > text.count(">>>>>>> REPLACE"):
            has_unclosed = True

        # Yopilgan <file>/<tool>/<tool_call> teglarini chetga olib, tashqi Markdown fence muvozanatini tekshiramiz
        outside_tags = re.sub(
            r"<(file|tool)\s+[^>]+?>[\s\S]*?</\1>",
            "",
            text,
            flags=re.IGNORECASE,
        )
        outside_tags = re.sub(
            r"<tool_call\b[^>]*>[\s\S]*?</tool_call>",
            "",
            outside_tags,
            flags=re.IGNORECASE,
        )
        for m_f in re.finditer(r"```([^\n`]*)\n([\s\S]*?)(```|$)", outside_tags, re.IGNORECASE):
            hdr = (m_f.group(1) or "").strip()
            m_nm = re.match(
                rf"^(?:[a-zA-Z0-9_+-]+\s*[:\s]\s*)?([a-zA-Z0-9_\-\./]+\.(?:{SAFE_PROJECT_EXT_PATTERN}))$",
                hdr,
                re.IGNORECASE,
            )
            if m_nm:
                _add_affected(m_nm.group(1))
            if not m_f.group(3):
                has_unclosed = True

        stripped_closed_fences = re.sub(r"```[^\n`]*\n[\s\S]*?```", "", outside_tags)
        if re.search(r"(?:^|\n)[ \t]*```[^\n`]*[ \t]*$", stripped_closed_fences):
            has_unclosed = True

        return has_unclosed, affected

    has_unclosed_markers, incomplete_targets = _detect_incomplete_reply_markers(visible_reply)
    if is_incomplete_generation or has_unclosed_markers:
        for target_fn in (incomplete_targets or ["workspace"]):
            _record_patch_attempt(
                target_fn,
                False,
                "incomplete_generation_overwrite_blocked",
                visible_reply[:200],
                detail=(
                    f"Generatsiya to'liq yakunlanmagani (kesilgan yoki yopilmagan teg/fence) sababli "
                    f"'{target_fn}' bo'yicha barcha o'zgarishlar rad etildi."
                ),
            )
        return None

    # 1. SEARCH/REPLACE Patch bloklarini ajratib mavjud fayllarga qo'llash (masalan ```patch:app.js)
    original_existing: Dict[str, str] = dict(existing_files) if existing_files else {}
    base_files: Dict[str, str] = dict(original_existing)
    changed = False

    def _apply_named_patch(target_fname: str, patch_payload: str) -> None:
        nonlocal changed
        if target_fname in base_files:
            patch_err: Dict[str, str] = {}
            patched_code, did_patch, _ = apply_search_replace_patches(
                base_files[target_fname],
                patch_payload,
                error_out=patch_err,
            )
            _record_patch_attempt(
                target_fname,
                did_patch,
                patch_err.get("reason") or "search_mismatch",
                patch_payload,
                detail=patch_err.get("message") or "",
            )
            if did_patch:
                base_files[target_fname] = patched_code
                changed = True
        else:
            _record_patch_attempt(target_fname, False, "file_missing", patch_payload)

    def _can_apply_full_file(
        target_fname: str,
        new_body: str,
        *,
        is_unclosed: bool = False,
        tag_allows_overwrite: bool = False,
    ) -> bool:
        orig_body = original_existing.get(target_fname)
        is_existing_nonempty = bool(isinstance(orig_body, str) and orig_body.strip())
        if not is_existing_nonempty:
            return True
        if is_incomplete_generation or is_unclosed:
            _record_patch_attempt(
                target_fname,
                False,
                "incomplete_generation_overwrite_blocked",
                new_body[:200],
                detail=(
                    f"Tugallanmagan yoki kesilgan javob sababli mavjud '{target_fname}' faylini "
                    "to'liq almashtirish bloklandi."
                ),
            )
            return False
        if _is_large_existing_file(orig_body) and not (allow_large_overwrite or tag_allows_overwrite):
            _record_patch_attempt(
                target_fname,
                False,
                "full_overwrite_blocked",
                new_body[:200],
                detail=(
                    f"Mavjud katta fayl ('{target_fname}', {len(orig_body.splitlines())} qator) himoyalangan: "
                    "to'liq qayta yozish o'rniga SEARCH/REPLACE patch ishlating."
                ),
            )
            return False
        return True

    patch_blocks = re.findall(
        rf"```(?:patch|diff)?\s*:\s*([a-zA-Z0-9_\-\./]+\.(?:{SAFE_PROJECT_EXT_PATTERN}))\s*\n([\s\S]*?)```",
        visible_reply,
        re.IGNORECASE,
    )
    for raw_fname, patch_body in patch_blocks:
        safe_fname = normalize_project_filename(raw_fname)
        if safe_fname and "<<<<<<< SEARCH" in patch_body:
            if ">>>>>>> REPLACE" in patch_body:
                _apply_named_patch(safe_fname, patch_body)
            else:
                _record_patch_attempt(
                    safe_fname,
                    False,
                    "incomplete_patch",
                    patch_body,
                    detail="SEARCH/REPLACE bloki tugallanmagan (>>>>>>> REPLACE topilmadi).",
                )

    # 2. Maxsus nomlangan fayl bloklari (<file path="...">...</file>, <tool name="write_file" path="...">...</tool> hamda ```html:index.html)
    explicit_map: Dict[str, str] = {}
    explicit_unclosed: Dict[str, bool] = {}
    explicit_overwrite_allowed: Dict[str, bool] = {}

    for m_file_tag in re.finditer(
        r"<(file|tool)\s+([^>]+?)>([\s\S]*?)(</\1>|$)",
        visible_reply,
        re.IGNORECASE,
    ):
        tag_kind = (m_file_tag.group(1) or "").lower()
        attr_s = m_file_tag.group(2) or ""
        file_body = (m_file_tag.group(3) or "").strip()
        tag_closed = bool(m_file_tag.group(4))
        if not file_body:
            continue
        if tag_kind == "tool":
            m_name = re.search(r'name\s*=\s*["\']([^"\']+)["\']', attr_s, re.IGNORECASE)
            t_name = (m_name.group(1).strip().lower() if m_name else "")
            if t_name and t_name not in ("write_file", "create_file", "edit_file", "patch_file", "write_or_patch_file"):
                continue
        m_p = re.search(r'(?:path|file|filename)\s*=\s*["\']([^"\']+)["\']', attr_s, re.IGNORECASE)
        if not m_p:
            continue
        safe_fname = normalize_project_filename(m_p.group(1).strip())
        if not safe_fname:
            continue
        tag_allows_overwrite = bool(
            re.search(
                r'(?:mode\s*=\s*["\'](?:overwrite|replace|rewrite)["\']|overwrite\s*=\s*["\']true["\'])',
                attr_s,
                re.IGNORECASE,
            )
        )
        file_body = strip_outer_markdown_fences(file_body, filename=safe_fname, final=True)
        if not file_body:
            continue
        if "<<<<<<< SEARCH" in file_body:
            if ">>>>>>> REPLACE" in file_body:
                _apply_named_patch(safe_fname, file_body)
            else:
                _record_patch_attempt(
                    safe_fname,
                    False,
                    "incomplete_patch",
                    file_body,
                    detail="SEARCH/REPLACE bloki tugallanmagan (>>>>>>> REPLACE topilmadi).",
                )
        else:
            explicit_map[safe_fname] = file_body
            explicit_unclosed[safe_fname] = not tag_closed
            explicit_overwrite_allowed[safe_fname] = tag_allows_overwrite

    # 2b. Zaxira fallback: agar 4B model <tool name="write_file" path="..."> yoki <tool_call> chiqargan bo'lsa ham
    # uni ReAct siklisiz bevosita fayl sifatida qutqarib olamiz
    if "<tool" in visible_reply.lower():
        try:
            for tc in parse_tool_calls(visible_reply):
                t_name = str(tc.get("name") or "").strip().lower()
                t_args = tc.get("arguments") or {}
                if t_name in ("write_or_patch_file", "write_file", "create_file", "patch_file", "edit_file"):
                    raw_p = str(t_args.get("path") or t_args.get("file") or t_args.get("filename") or "").strip()
                    safe_p = normalize_project_filename(raw_p) if raw_p else None
                    if not safe_p:
                        continue
                    s_txt = str(t_args.get("search") or "")
                    r_txt = str(t_args.get("replace") or "")
                    if s_txt:
                        tc_patch = f"<<<<<<< SEARCH\n{s_txt}\n=======\n{r_txt}\n>>>>>>> REPLACE"
                        _apply_named_patch(safe_p, tc_patch)
                    elif isinstance(t_args.get("content"), str) and t_args["content"].strip():
                        clean_tool_content = strip_outer_markdown_fences(t_args["content"], filename=safe_p, final=True)
                        if not clean_tool_content:
                            continue
                        if "<<<<<<< SEARCH" in clean_tool_content:
                            if ">>>>>>> REPLACE" in clean_tool_content:
                                _apply_named_patch(safe_p, clean_tool_content)
                            else:
                                _record_patch_attempt(
                                    safe_p,
                                    False,
                                    "incomplete_patch",
                                    clean_tool_content,
                                    detail="SEARCH/REPLACE bloki tugallanmagan (>>>>>>> REPLACE topilmadi).",
                                )
                        else:
                            t_mode = str(t_args.get("mode") or "").strip().lower()
                            explicit_map[safe_p] = clean_tool_content
                            explicit_unclosed[safe_p] = False
                            explicit_overwrite_allowed[safe_p] = (
                                t_mode in ("overwrite", "replace", "rewrite") or bool(t_args.get("overwrite"))
                            )
        except Exception:
            pass

    # 2c. `<file>` / `<tool>` teglari ichidagi stray ``` (masalan `</html> ``` </file>`) keyingi fence parserda
    # `</file>` ni alohida kod bloki deb ustiga yozib yubormasligi uchun allaqachon o'qilgan teglarni chetga olamiz
    visible_for_fences = re.sub(
        r"<(file|tool)\s+[^>]+?>[\s\S]*?(?:</\1>|$)",
        "",
        visible_reply,
        flags=re.IGNORECASE,
    )

    fence_iter = re.finditer(
        r"```([^\n`]*)\n([\s\S]*?)(```|$)",
        visible_for_fences,
        re.IGNORECASE,
    )
    for m_fence in fence_iter:
        header_raw = (m_fence.group(1) or "").strip()
        block_body = (m_fence.group(2) or "").strip()
        fence_closed = bool(m_fence.group(3))
        if not block_body:
            continue
        m_named = re.match(
            rf"^(?:[a-zA-Z0-9_+-]+\s*[:\s]\s*)?([a-zA-Z0-9_\-\./]+\.(?:{SAFE_PROJECT_EXT_PATTERN}))$",
            header_raw,
            re.IGNORECASE,
        )
        if "<<<<<<< SEARCH" in block_body:
            already_handled_closed_patch = bool(
                re.match(r"^(?:patch|diff)?\s*:", header_raw, re.IGNORECASE)
                and fence_closed
            )
            if not already_handled_closed_patch and m_named:
                safe_fname = normalize_project_filename(m_named.group(1))
                if safe_fname:
                    if ">>>>>>> REPLACE" in block_body:
                        _apply_named_patch(safe_fname, block_body)
                    else:
                        _record_patch_attempt(
                            safe_fname,
                            False,
                            "incomplete_patch",
                            block_body,
                            detail="SEARCH/REPLACE bloki tugallanmagan (>>>>>>> REPLACE topilmadi).",
                        )
            continue
        if m_named:
            safe_fname = normalize_project_filename(m_named.group(1))
            if safe_fname:
                explicit_map[safe_fname] = block_body
                explicit_unclosed[safe_fname] = not fence_closed
                explicit_overwrite_allowed.setdefault(safe_fname, False)
                continue
        # Fayl nomi sarlavhada emas, balki blok ustidagi satrda (`src/utils.js`) yoki 1-qator izohda (// utils.js) bo'lsa
        # Faqat faol loyiha mavjud bo'lganda (require_html_for_new_project=False) taxminiy fayl nomi chiqaramiz;
        # oddiy suhbatdagi ```python ...``` kabi Markdown bloklar hech qachon Ish muhitiga saqlanmaydi.
        if not require_html_for_new_project:
            preceding_slice = visible_for_fences[max(0, m_fence.start() - 180):m_fence.start()]
            inferred = extract_filename_from_context(preceding_slice, block_body)
            if inferred:
                explicit_map[inferred] = block_body
                explicit_unclosed[inferred] = not fence_closed
                explicit_overwrite_allowed.setdefault(inferred, False)

    # Nomsiz bloklardan BIRINCHISINI emas, OXIRGI (yakuniy/tuzatilgan) blokni olamiz
    html_matches = list(re.finditer(r"```(?:html|htm)\s*\n([\s\S]*?)(```|$)", visible_for_fences, re.IGNORECASE))
    css_matches = list(re.finditer(r"```css\s*\n([\s\S]*?)(```|$)", visible_for_fences, re.IGNORECASE))
    js_matches = list(re.finditer(r"```(?:javascript|js)\s*\n([\s\S]*?)(```|$)", visible_for_fences, re.IGNORECASE))

    general_html = html_matches[-1] if html_matches else None
    general_css = css_matches[-1] if css_matches else None
    general_js = js_matches[-1] if js_matches else None

    html_code = ""
    html_unclosed = False
    if explicit_map.get("index.html"):
        html_code = explicit_map["index.html"]
        html_unclosed = explicit_unclosed.get("index.html", False)
    elif general_html and general_html.group(1).strip():
        html_code = general_html.group(1).strip()
        html_unclosed = not bool(general_html.group(2))

    # Agar fence parity buzilgan bo'lsa yoki model xom <!DOCTYPE html>... yozgan bo'lsa ham index.html ni qutqarib olamiz
    if not html_code:
        m_raw_html = re.search(
            r"(<!DOCTYPE\s+html[^>]*>[\s\S]*?(?:</html>|$)|<html\b[^>]*>[\s\S]*?(?:</html>|$))",
            visible_for_fences,
            re.IGNORECASE,
        )
        if m_raw_html:
            cand_html = m_raw_html.group(1).strip()
            cand_html = re.sub(r"\n?```\s*$", "", cand_html).strip()
            if len(cand_html) >= 60 and any(t in cand_html.lower() for t in ("<head", "<body", "<style", "<div", "<main", "<section")):
                html_code = cand_html
                html_unclosed = not cand_html.lower().rstrip().endswith("</html>")

    css_code = ""
    css_unclosed = False
    if explicit_map.get("style.css"):
        css_code = explicit_map["style.css"]
        css_unclosed = explicit_unclosed.get("style.css", False)
    elif general_css and general_css.group(1).strip():
        css_code = general_css.group(1).strip()
        css_unclosed = not bool(general_css.group(2))

    js_code = ""
    js_unclosed = False
    if explicit_map.get("app.js"):
        js_code = explicit_map["app.js"]
        js_unclosed = explicit_unclosed.get("app.js", False)
    elif general_js and general_js.group(1).strip():
        candidate_js = general_js.group(1).strip()
        has_dom_interaction = any(
            dom_tok in candidate_js
            for dom_tok in (
                "document.", "getElementById", "querySelector", "addEventListener",
                "innerHTML", "textContent", "classList", "createElement", "window.",
                "localStorage", "fetch(", "setInterval", "setTimeout", "alert(",
            )
        )
        if (
            html_code
            or css_code
            or has_dom_interaction
            or allow_general_js_for_active_project
            or "app.js" in candidate_js[:120].lower()
        ):
            js_code = candidate_js
            js_unclosed = not bool(general_js.group(2))

    if require_html_for_new_project and not html_code:
        return None

    # QAT'IY QOIDA: Model bitta index.html yozsa (ichida <style>/<script> bilan bo'lsa ham) —
    # uni majburan regex bilan style.css / app.js ga bo'lmasdan o'z holicha to'liq saqlaymiz.
    # Faqat model o'zi alohida style.css / app.js bloklarini yozgan bo'lsagina alohida fayllar saqlanadi.
    if html_code and _can_apply_full_file(
        "index.html",
        html_code,
        is_unclosed=html_unclosed,
        tag_allows_overwrite=explicit_overwrite_allowed.get("index.html", False),
    ):
        base_files["index.html"] = html_code
        changed = True

    if css_code and _can_apply_full_file(
        "style.css",
        css_code,
        is_unclosed=css_unclosed,
        tag_allows_overwrite=explicit_overwrite_allowed.get("style.css", False),
    ):
        base_files["style.css"] = css_code
        changed = True

    if js_code and _can_apply_full_file(
        "app.js",
        js_code,
        is_unclosed=js_unclosed,
        tag_allows_overwrite=explicit_overwrite_allowed.get("app.js", False),
    ):
        base_files["app.js"] = js_code
        changed = True

    for extra_fname, extra_content in explicit_map.items():
        if extra_fname not in ("index.html", "style.css", "app.js"):
            if _can_apply_full_file(
                extra_fname,
                extra_content,
                is_unclosed=explicit_unclosed.get(extra_fname, False),
                tag_allows_overwrite=explicit_overwrite_allowed.get(extra_fname, False),
            ):
                base_files[extra_fname] = extra_content
                changed = True

    if not changed:
        return None

    # Takroriy tekshiruvdan qochish: save_project() fayllarni 1 marta tekshirib saqlaydi
    return base_files


def _extract_plan_from_reply(reply_text: str) -> Optional[str]:
    """
    Agar model javobida loyiha rejasi / arxitektura bosqichlari bo'lsa, uni ajratib oladi.
    """
    plan_patterns = [
        r"(###\s*(?:Loyiha\s*)?(?:Reja|Bosqichlar|Roadmap|Plan)[\s\S]+?)(?=\n###\s*(?:HTML|CSS|JS|Kod|1\.)|\n```|\Z)",
        r"(\*\*(?:Loyiha\s*)?Rejasi[\s\S]+?)(?=\n\*\*|\n```|\Z)",
        r"((?:1[-.]\s*bosqich|Bosqich\s*1)[^\n]+[\s\S]+?)(?=\n```|\Z)",
    ]
    for pat in plan_patterns:
        m = re.search(pat, reply_text, re.IGNORECASE)
        if m:
            candidate = m.group(1).strip()
            if len(candidate) > 30:
                return candidate[:900]
    return None


