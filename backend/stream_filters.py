"""
Streaming tag sanitization and live workspace file-stream tracking.

Extracted verbatim from backend/app.py (Stage 3a modularization) with zero
FastAPI or global runtime dependencies. All public symbols are re-exported
from app.py for backward compatibility.
"""

from __future__ import annotations

import re
import time
from typing import Any, Dict, List, Optional

from react_agent import KNOWN_TOOL_NAMES, strip_tool_call_tags
from workspace_context import normalize_project_filename, strip_outer_markdown_fences

_PROTECTED_SPAN_RE = re.compile(
    r"(<think>[\s\S]*?(?:</think>|$)|```[\s\S]*?(?:```|$))",
    re.IGNORECASE,
)
_CLOSING_INTERNAL_TAG_RE = re.compile(
    r"`?</(?:context|web_context|chat_memory|conversation_memory|session_search_notes|image_text)>`?",
    re.IGNORECASE,
)
_BACKTICKED_INTERNAL_MENTION_RE = re.compile(
    r"`(?P<tag><context>|<web_context>|<chat_memory>|<conversation_memory>|<session_search_notes>|<image_text>|web_context|chat_memory|conversation_memory|session_search_notes|image_text)"
    r"(?:['’`]?(?P<in_suf>dagi|dan|da|ga|ning|ni))?`"
    r"(?:(?:['’`]|\s+)?(?P<out_suf>dagi|dan|da|ga|ning|ni)(?![a-zA-Z0-9_]))?",
    re.IGNORECASE,
)
_PLAIN_INTERNAL_MENTION_RE = re.compile(
    r"(?<![a-zA-Z0-9_`])(?P<tag><context>|<web_context>|<chat_memory>|<conversation_memory>|<session_search_notes>|<image_text>|web_context|chat_memory|conversation_memory|session_search_notes|image_text)"
    r"(?:(?:['’`]|\s+)?(?P<suf>dagi|dan|da|ga|ning|ni))?(?![a-zA-Z0-9_])",
    re.IGNORECASE,
)
_BACKTICKED_UZ_CLEAN_RE = re.compile(
    r"`(?P<stem>bilim bazasi|manbalar)(?:['’`]?(?P<in_suf>dagi|dan|da|ga|ning|ni))?`"
    r"(?:(?:['’`]|\s+)?(?P<out_suf>dagi|dan|da|ga|ning|ni)(?![a-zA-Z0-9_]))?",
    re.IGNORECASE,
)
_DETACHED_UZ_SUFFIX_RE = re.compile(
    r"(?<![a-zA-Z0-9_])(?P<stem>bilim bazasi|manbalar)(?:\s+|['’`])(?P<suf>dagi|dan|da|ga|ning|ni)(?![a-zA-Z0-9_])",
    re.IGNORECASE,
)
_DUP_SAME_MENTION_RE = re.compile(
    r"(?<![a-zA-Z0-9_])(?P<stem>manbalar|bilim bazasi)(?P<first_suf>dagi|dan|da|ga|ning|ni)?"
    r"(?:\s*(?:,|/|va|yoki|hamda)\s*(?P=stem)(?P<tail_suf>dagi|dan|da|ga|ning|ni)?)+(?![a-zA-Z0-9_])",
    re.IGNORECASE,
)
_PAREN_ECHO_MENTION_RE = re.compile(
    r"(?<![a-zA-Z0-9_])(?P<stem>manbalar|bilim bazasi)\s*\(\s*(?P=stem)\s*\)",
    re.IGNORECASE,
)

_INTERNAL_CONTEXT_TAG_MAP: Dict[str, str] = {
    "<context>": "bilim bazasi",
    "</context>": "",
    "<web_context>": "manbalar",
    "</web_context>": "",
    "<chat_memory>": "manbalar",
    "</chat_memory>": "",
    "<conversation_memory>": "manbalar",
    "</conversation_memory>": "",
    "<session_search_notes>": "manbalar",
    "</session_search_notes>": "",
    "<image_text>": "rasmdagi matn",
    "</image_text>": "",
}


def _is_sentence_start_prefix(prefix_text: str) -> bool:
    if not prefix_text:
        return True
    stripped = prefix_text.rstrip(" \t")
    if not stripped:
        return True
    if stripped.endswith(("\n", "\r", ".", "!", "?")):
        return True
    return bool(re.search(r"(?:^|\n)\s*(?:[-*•–—]|\d{1,2}[.)])\s*$", prefix_text))


def _sanitize_internal_prose_segment(segment: str, *, is_doc_start: bool) -> str:
    if not segment:
        return segment
    out = _CLOSING_INTERNAL_TAG_RE.sub("", segment)

    def _map_tag(raw_tag: str, suffix: str, match_start: int, text_now: str) -> str:
        low_t = raw_tag.lower()
        base = "bilim bazasi" if low_t == "<context>" else "manbalar"
        before = text_now[:match_start]
        should_cap = _is_sentence_start_prefix(before) if (match_start > 0 or is_doc_start) else False
        if should_cap:
            base = base[0].upper() + base[1:]
        return f"{base}{suffix.lower()}" if suffix else base

    def _repl_backtick(m: re.Match[str]) -> str:
        suf = m.group("in_suf") or m.group("out_suf") or ""
        return _map_tag(m.group("tag"), suf, m.start(), m.string)

    out = _BACKTICKED_INTERNAL_MENTION_RE.sub(_repl_backtick, out)

    def _repl_plain(m: re.Match[str]) -> str:
        suf = m.group("suf") or ""
        return _map_tag(m.group("tag"), suf, m.start(), m.string)

    out = _PLAIN_INTERNAL_MENTION_RE.sub(_repl_plain, out)
    out = _BACKTICKED_UZ_CLEAN_RE.sub(
        lambda m: f"{m.group('stem')}{(m.group('in_suf') or m.group('out_suf') or '').lower()}",
        out,
    )
    out = _DETACHED_UZ_SUFFIX_RE.sub(
        lambda m: f"{m.group('stem')}{m.group('suf').lower()}",
        out,
    )
    out = _DUP_SAME_MENTION_RE.sub(
        lambda m: f"{m.group('stem')}{(m.group('tail_suf') or m.group('first_suf') or '').lower()}",
        out,
    )
    out = _PAREN_ECHO_MENTION_RE.sub(lambda m: m.group("stem"), out)
    # Ichki "kontekstdagi hujjatlashtirilgan ma'lumotlarda" kabi tizim iboralarini tabiiy tilga o'tkazish
    out = re.sub(
        r"\bkontekstdagi\s+hujjatlashtirilgan\s+ma['ʻ’]?lumotlarda\b",
        "ochiq manbalarda",
        out,
        flags=re.IGNORECASE,
    )
    out = re.sub(
        r"\bhujjatlashtirilgan\s+(?:ma['ʻ’]?lumotlarda|manbalarda)\b",
        "ochiq manbalarda",
        out,
        flags=re.IGNORECASE,
    )
    out = re.sub(
        r"\bkontekstdagi\s+ma['ʻ’]?lumotlar(?:da|ga|dan)?\b",
        "mavjud ma'lumotlarda",
        out,
        flags=re.IGNORECASE,
    )
    out = re.sub(
        r"(?:\*\*)?\s*(?:web|veb)\s+konteksti\s+asosidagi\s+tahlil\s*:?(?:\*\*)?",
        "",
        out,
        flags=re.IGNORECASE,
    )
    out = re.sub(
        r"\b(?:web|veb)\s+kontekst(?:i|ida|idan|ga)?\b",
        "ochiq manbalar",
        out,
        flags=re.IGNORECASE,
    )
    out = re.sub(
        r"\b(?:ushbu|berilgan)\s+kontekst(?:da|dan|ga)?\b",
        "mavjud ma'lumotlarda",
        out,
        flags=re.IGNORECASE,
    )
    out = re.sub(r"([ \t]{2,})", " ", out)
    out = re.sub(r" +([,.;:!?])", r"\1", out)
    return out


def sanitize_internal_system_mentions(text: str) -> str:
    """
    Yakuniy javob matnida (<think> va ```...``` kod bloklaridan tashqarida) tasodifan chiqib qolgan
    ichki teg/tizim nomlarini (<context>, <web_context>, chat_memory, conversation_memory,
    kontekstdagi hujjatlashtirilgan ma'lumotlarda) tabiiy o'zbekcha iboralarga yumshoq almashtiradi.
    """
    if not text:
        return text
    low = text.lower()
    if (
        "context" not in low
        and "kontekst" not in low
        and "hujjatlashtirilgan" not in low
        and "chat_memory" not in low
        and "conversation_memory" not in low
        and "session_search_notes" not in low
        and "bilim bazasi" not in low
        and "manbalar" not in low
    ):
        return text

    parts = _PROTECTED_SPAN_RE.split(text)
    if len(parts) == 1:
        return _sanitize_internal_prose_segment(text, is_doc_start=True)

    rebuilt: List[str] = []
    for idx, part in enumerate(parts):
        if not part:
            continue
        if idx % 2 == 1:
            rebuilt.append(part)
        else:
            prev_text = "".join(rebuilt)
            is_doc_start = (idx == 0) or _is_sentence_start_prefix(prev_text)
            rebuilt.append(_sanitize_internal_prose_segment(part, is_doc_start=is_doc_start))
    return "".join(rebuilt)


class _LiveStreamTagFilter:
    """
    4-BOSQICH (Toza Stream Delivery):
    Real vaqtli SSE token oqimidan xom ichki teglarni (`<think>`, `<tool_call>`, `<tool ...>`,
    `<search>`, `<replace>`, `<finish_task>`, `finish_task{...}`, `<<<<<<< SEARCH ... >>>>>>> REPLACE`,
    hamda kod blokidan tashqarida sizgan `<context>`, `<web_context>`, `<chat_memory>`, `<conversation_memory>`)
    bo'lak chegaralaridan qat'i nazar to'liq filtrlab kesib tashlaydi/tozalaydi.
    """

    def __init__(self, strip_think: bool = True):
        self.strip_think = strip_think
        self._hold: str = ""
        self._block_end: Optional[str] = None
        self._brace_mode: bool = False
        self._brace_depth: int = 0
        self._brace_in_str: bool = False
        self._brace_quote: str = ""
        self._brace_esc: bool = False
        self._brace_has_paren: bool = False
        self._pending_closing_fence: bool = False
        self._skip_closing_fence: bool = False
        self._in_code_fence: bool = False
        self._prev_tail: str = ""

    def feed(self, incoming: str) -> str:
        if not incoming:
            return ""
        combined = self._hold + incoming
        self._hold = ""
        out: List[str] = []
        pos = 0
        n = len(combined)

        def _emit(piece: str) -> None:
            if piece:
                out.append(piece)
                self._prev_tail = (self._prev_tail + piece)[-12:]

        open_blocks: List[tuple[str, str]] = [
            ("<tool_call>", "</tool_call>"),
            ("<search>", "</search>"),
            ("<replace>", "</replace>"),
            ("<finish_task>", "</finish_task>"),
            ("<<<<<<< search", ">>>>>>> replace"),
        ]
        if self.strip_think:
            open_blocks.insert(0, ("<|thought|>", "<|/thought|>"))
            open_blocks.insert(0, ("<thought>", "</thought>"))
            open_blocks.insert(0, ("<think>", "</think>"))

        stray_tags = [
            "</tool_call>", "</search>", "</replace>", "</finish_task>", "</tool>", "</file>",
        ]
        if self.strip_think:
            stray_tags.insert(0, "<|/thought|>")
            stray_tags.insert(0, "</thought>")
            stray_tags.insert(0, "</think>")

        file_wrap_targets = ("<file ", "<file\n", "<tool ", "<tool\n", "<tool_call>")
        prefix_guards = [b[0] for b in open_blocks] + stray_tags + ["<tool ", "<tool\n", "<file ", "<file\n", "finish_task", "```"]

        while pos < n:
            low = combined.lower()
            if self._brace_mode:
                ch = combined[pos]
                if self._brace_in_str:
                    if self._brace_esc:
                        self._brace_esc = False
                    elif ch == "\\":
                        self._brace_esc = True
                    elif ch == self._brace_quote:
                        self._brace_in_str = False
                else:
                    if ch in ('"', "'"):
                        self._brace_in_str = True
                        self._brace_quote = ch
                    elif ch == "{":
                        self._brace_depth += 1
                    elif ch == "}":
                        self._brace_depth -= 1
                        if self._brace_depth == 0:
                            self._brace_mode = False
                            pos += 1
                            if self._brace_has_paren:
                                while pos < n and combined[pos] in " \t\r\n":
                                    pos += 1
                                if pos < n and combined[pos] == ")":
                                    pos += 1
                                self._brace_has_paren = False
                            continue
                pos += 1
                continue

            if self._block_end is not None:
                end_tok = self._block_end
                c_idx = low.find(end_tok, pos)
                if c_idx != -1:
                    self._block_end = None
                    pos = c_idx + len(end_tok)
                    while pos < n and combined[pos] in ("\r", "\n"):
                        pos += 1
                    if self._pending_closing_fence:
                        self._pending_closing_fence = False
                        self._skip_closing_fence = True
                    continue
                # Qisman yopiluvchi teg oxirida bo'lsa, saqlab qolamiz
                keep_from = max(pos, n - len(end_tok) + 1)
                for k in range(keep_from, n):
                    if end_tok.startswith(low[k:]):
                        self._hold = combined[k:]
                        break
                break

            if self._skip_closing_fence:
                j_ws = pos
                while j_ws < n and combined[j_ws] in " \t\r\n":
                    j_ws += 1
                if j_ws == n:
                    self._hold = combined[pos:]
                    break
                rem_after_ws = combined[j_ws:]
                rem_low = rem_after_ws.lower()
                if rem_after_ws.startswith("```"):
                    pos = j_ws + 3
                    while pos < n and combined[pos] in " \t\r\n":
                        pos += 1
                    self._skip_closing_fence = False
                    continue
                if any(rem_low.startswith(t) for t in file_wrap_targets):
                    self._skip_closing_fence = False
                    self._pending_closing_fence = True
                elif "```".startswith(rem_after_ws) or any(t.startswith(rem_low) for t in file_wrap_targets):
                    self._hold = combined[pos:]
                    break
                else:
                    self._skip_closing_fence = False

            # Eng yaqin ichki teg yoki finish_task{ boshlanishini qidiramiz
            earliest = -1
            earliest_kind = ""
            earliest_end = ""
            earliest_len = 0

            for op_tok, cl_tok in open_blocks:
                idx = low.find(op_tok, pos)
                if idx != -1 and (earliest == -1 or idx < earliest):
                    earliest = idx
                    earliest_kind = "block"
                    earliest_end = cl_tok
                    earliest_len = len(op_tok)

            for st_tok in stray_tags:
                idx = low.find(st_tok, pos)
                if idx != -1 and (earliest == -1 or idx < earliest):
                    earliest = idx
                    earliest_kind = "stray"
                    earliest_len = len(st_tok)

            for xml_op in ("<tool ", "<tool\n", "<file ", "<file\n"):
                idx = low.find(xml_op, pos)
                if idx != -1 and (earliest == -1 or idx < earliest):
                    earliest = idx
                    earliest_kind = "xml_tool"
                    earliest_end = "</file>" if xml_op.startswith("<file") else "</tool>"
                    earliest_len = len(xml_op)

            if not self._in_code_fence:
                for ctx_tok, ctx_rep in _INTERNAL_CONTEXT_TAG_MAP.items():
                    idx = low.find(ctx_tok, pos)
                    if idx != -1 and (earliest == -1 or idx < earliest):
                        earliest = idx
                        earliest_kind = "internal_ctx"
                        earliest_end = ctx_rep
                        earliest_len = len(ctx_tok)

            # Model `<file>`/`<tool>` tegini ```html\n<file ...>\n``` ichiga o'rab yuborsa,
            # singan ```html chatga sizib chiqmasligi uchun wrapper fence'ni aniqlab tozalaymiz.
            fence_scan = combined.find("```", pos)
            while fence_scan != -1 and (earliest == -1 or fence_scan < earliest):
                if self._in_code_fence:
                    earliest = fence_scan
                    earliest_kind = "toggle_fence"
                    earliest_len = 3
                    break
                tail_slice = combined[fence_scan:]
                m_fwrap = re.match(r"^```[a-zA-Z0-9_+-]*[ \t]*\r?\n[ \t\r\n]*", tail_slice)
                if m_fwrap:
                    after_f = tail_slice[m_fwrap.end():].lower()
                    if any(after_f.startswith(t) for t in file_wrap_targets):
                        earliest = fence_scan
                        earliest_kind = "drop_wrap_fence"
                        earliest_len = m_fwrap.end()
                        break
                    if after_f == "" or any(t.startswith(after_f) for t in file_wrap_targets):
                        earliest = fence_scan
                        earliest_kind = "hold_ft"
                        earliest_len = 0
                        break
                elif len(tail_slice) <= 24 and re.match(r"^```[a-zA-Z0-9_+-]*[ \t]*\r?$", tail_slice):
                    earliest = fence_scan
                    earliest_kind = "hold_ft"
                    earliest_len = 0
                    break
                earliest = fence_scan
                earliest_kind = "toggle_fence"
                earliest_len = 3
                break

            ft_idx = low.find("finish_task", pos)
            while ft_idx != -1:
                prev_ok = ft_idx == 0 or not (combined[ft_idx - 1].isalnum() or combined[ft_idx - 1] == "_")
                if prev_ok and (earliest == -1 or ft_idx < earliest):
                    j = ft_idx + 11
                    while j < n and combined[j] in " \t\r\n":
                        j += 1
                    has_p = False
                    if j < n and combined[j] == "(":
                        has_p = True
                        j += 1
                        while j < n and combined[j] in " \t\r\n":
                            j += 1
                    if j == n:
                        earliest = ft_idx
                        earliest_kind = "hold_ft"
                        earliest_len = 0
                    elif combined[j] == "{":
                        earliest = ft_idx
                        earliest_kind = "ft_brace"
                        earliest_len = j - ft_idx + 1
                        self._brace_has_paren = has_p
                    break
                ft_idx = low.find("finish_task", ft_idx + 11)

            # Yalang'och JSON tool chaqiruvi: `{"name": "write_file", ...}` (lekin oddiy `{...}` JS/CSS ga tegmaymiz)
            brace_idx = combined.find("{", pos)
            while brace_idx != -1 and (earliest == -1 or brace_idx < earliest):
                probe = combined[brace_idx : min(n, brace_idx + 96)]
                m_bare = re.match(r'^\{\s*"(?:name|tool)"\s*:\s*"([a-zA-Z0-9_-]+)"', probe)
                if m_bare:
                    if m_bare.group(1).strip().lower() in KNOWN_TOOL_NAMES:
                        earliest = brace_idx
                        earliest_kind = "ft_brace"
                        earliest_len = 1
                        self._brace_has_paren = False
                        break
                elif len(probe) < 64 and re.match(
                    r'^\{\s*(?:"(?:n(?:a(?:m(?:e)?)?)?|t(?:o(?:o(?:l)?)?)?)?(?:"\s*(?::\s*(?:"[a-zA-Z0-9_-]*)?)?)?)?$',
                    probe,
                ):
                    earliest = brace_idx
                    earliest_kind = "hold_ft"
                    earliest_len = 0
                    break
                brace_idx = combined.find("{", brace_idx + 1)

            if earliest != -1:
                if earliest > pos:
                    _emit(combined[pos:earliest])
                if earliest_kind == "toggle_fence":
                    _emit("```")
                    self._in_code_fence = not self._in_code_fence
                    pos = earliest + 3
                elif earliest_kind == "internal_ctx":
                    rep_txt = earliest_end
                    if rep_txt and _is_sentence_start_prefix(self._prev_tail):
                        rep_txt = rep_txt[0].upper() + rep_txt[1:]
                    _emit(rep_txt)
                    pos = earliest + earliest_len
                elif earliest_kind == "drop_wrap_fence":
                    self._pending_closing_fence = True
                    pos = earliest + earliest_len
                elif earliest_kind == "block":
                    self._block_end = earliest_end
                    pos = earliest + earliest_len
                elif earliest_kind == "stray":
                    pos = earliest + earliest_len
                elif earliest_kind == "xml_tool":
                    gt = combined.find(">", earliest + earliest_len)
                    if gt == -1:
                        self._hold = combined[earliest:]
                        break
                    if combined[gt - 1] == "/":
                        pos = gt + 1
                        if self._pending_closing_fence:
                            self._pending_closing_fence = False
                            self._skip_closing_fence = True
                    else:
                        self._block_end = earliest_end or "</tool>"
                        pos = gt + 1
                elif earliest_kind == "hold_ft":
                    self._hold = combined[earliest:]
                    break
                elif earliest_kind == "ft_brace":
                    self._brace_mode = True
                    self._brace_depth = 1
                    self._brace_in_str = False
                    self._brace_quote = ""
                    self._brace_esc = False
                    pos = earliest + earliest_len
                continue

            # Oxirgi qismda qisman ochilayotgan teg/finish_task prefiksi bormi?
            held = False
            active_prefix_guards = (
                prefix_guards
                if self._in_code_fence
                else (prefix_guards + list(_INTERNAL_CONTEXT_TAG_MAP.keys()))
            )
            max_guard = max(len(g) for g in active_prefix_guards)
            scan_start = max(pos, n - max_guard + 1)
            for k in range(scan_start, n):
                tail = low[k:]
                if any(g.startswith(tail) for g in active_prefix_guards):
                    if k > pos:
                        _emit(combined[pos:k])
                    self._hold = combined[k:]
                    held = True
                    break
            if not held:
                _emit(combined[pos:])
            break

        return "".join(out)

    def flush(self) -> str:
        self._in_code_fence = False
        if self._block_end is not None or self._brace_mode:
            self._hold = ""
            self._block_end = None
            self._brace_mode = False
            self._pending_closing_fence = False
            self._skip_closing_fence = False
            return ""
        rem = self._hold
        self._hold = ""
        self._pending_closing_fence = False
        if self._skip_closing_fence:
            self._skip_closing_fence = False
            if rem.strip() in ("", "`", "``", "```"):
                return ""
        if not rem:
            return ""
        cleaned = strip_tool_call_tags(rem)
        if self.strip_think:
            cleaned = re.sub(r"</?think>", "", cleaned, flags=re.IGNORECASE)
        return cleaned


_LIVE_FENCE_LANG_TO_DEFAULT_FILE: Dict[str, str] = {
    "html": "index.html",
    "htm": "index.html",
    "css": "style.css",
    "scss": "style.css",
    "js": "app.js",
    "javascript": "app.js",
    "mjs": "app.js",
    "ts": "script.ts",
    "typescript": "script.ts",
    "tsx": "App.tsx",
    "jsx": "App.jsx",
    "py": "main.py",
    "python": "main.py",
    "json": "data.json",
    "svg": "icon.svg",
    "sql": "query.sql",
    "csv": "data.csv",
    "md": "README.md",
    "markdown": "README.md",
}


def _infer_live_fence_filename(header_raw: str) -> Optional[str]:
    """
    Markdown kod bloki sarlavhasidan (masalan ```html, ```html:index.html, ```js:utils.js, ```python:main.py)
    ish muhiti fayl nomini ajratib oladi.
    """
    hdr = (header_raw or "").strip()
    if not hdr:
        return None
    m_named = re.match(
        r"^(?:[a-zA-Z0-9_+-]+\s*[:\s]\s*)?([a-zA-Z0-9_./-]+\.[a-zA-Z0-9]{1,8})$",
        hdr,
    )
    if m_named:
        cand = normalize_project_filename(m_named.group(1))
        if cand:
            return cand
    lang_tok = re.split(r"[\s:]+", hdr, maxsplit=1)[0].lower()
    if lang_tok in ("patch", "diff", "sandbox", "bash", "sh", "text", "txt"):
        return None
    return _LIVE_FENCE_LANG_TO_DEFAULT_FILE.get(lang_tok)


class _LiveWorkspaceStreamTracker:
    """
    Real vaqtli token oqimidan `<file path="...">...</file>`, `<tool ...>...</tool>` va
    ish muhiti rejimida Markdown kod bloklarini (` ```html `, ` ```css `, ` ```js `) ajratib,
    belgilarni model ichida ushlab qolmasdan darhol `live_file_update` SSE hodisalari bilan
    kod muharririga uzatib boradi.
    """

    def __init__(
        self,
        *,
        enabled: bool,
        track_fences: bool = False,
        ui_run_mode: str = "standard",
        min_emit_interval_sec: float = 0.055,
        step_interval_sec: float = 0.4,
    ):
        self.enabled = enabled
        self.track_fences = track_fences
        self.ui_run_mode = ui_run_mode
        self.min_emit_interval_sec = max(0.0, float(min_emit_interval_sec))
        self.step_interval_sec = max(0.05, float(step_interval_sec))

        self.hold: str = ""
        self.mode: Optional[str] = None  # None | "header" | "body" | "fence_header" | "fence_body"
        self.kind: str = "file"
        self.header: str = ""
        self.path: str = ""
        self.lines: int = 1
        self.last_emitted_lines: int = 0
        self.last_step_ts: float = 0.0
        self.last_file_emit_ts: float = 0.0
        self.body_parts: List[str] = []
        self.emitted_any_for_current: bool = False

    def _emit_live_file_event(self, done_flag: bool) -> Optional[Dict[str, Any]]:
        if not self.path or not self.body_parts:
            return None
        if self.kind not in ("file", "tool", "fence"):
            return None
        raw_body = "".join(self.body_parts)
        body_now = (
            raw_body.lstrip("\r\n")
            if self.kind == "fence"
            else strip_outer_markdown_fences(raw_body, filename=self.path, final=done_flag)
        )
        if done_flag:
            body_now = body_now.rstrip()
        if not body_now or "<<<<<<< SEARCH" in body_now:
            return None
        self.emitted_any_for_current = True
        return {
            "type": "live_file_update",
            "path": self.path,
            "content": body_now,
            "done": done_flag,
        }

    def _open_events(self, path_label: str, tool_name: str = "write_or_patch_file") -> List[Dict[str, Any]]:
        return [
            {
                "type": "status_stage",
                "stage": "editing",
                "mode": self.ui_run_mode,
                "detail": path_label or "loyiha fayli",
            },
            {"type": "phase", "phase": "workspace_action"},
            {
                "type": "agent_step",
                "step": 1,
                "tool": tool_name,
                "args_preview": f"{path_label} (yozilmoqda...)" if path_label else "fayl yozilmoqda...",
                "status": "running",
                "ok": True,
                "output": "",
            },
        ]

    def feed(self, incoming_raw: str, *, now_ts: Optional[float] = None) -> List[Dict[str, Any]]:
        if not self.enabled or not incoming_raw:
            return []
        now = time.perf_counter() if now_ts is None else now_ts
        events_out: List[Dict[str, Any]] = []
        buf = self.hold + incoming_raw
        self.hold = ""
        pos = 0
        n_buf = len(buf)

        while pos < n_buf:
            low_b = buf.lower()

            if self.mode == "header":
                gt = buf.find(">", pos)
                if gt == -1:
                    self.header += buf[pos:]
                    break
                self.header += buf[pos:gt]
                pos = gt + 1
                m_p = re.search(r'(?:path|file|filename)\s*=\s*["\']([^"\']+)["\']', self.header, re.IGNORECASE)
                raw_ft_path = m_p.group(1).strip() if m_p else "index.html"
                self.path = normalize_project_filename(raw_ft_path) or "index.html"
                self_close = self.header.rstrip().endswith("/")
                self.header = ""
                self.lines = 1
                self.last_emitted_lines = 1
                self.body_parts = []
                self.emitted_any_for_current = False
                if self_close:
                    self.mode = None
                    continue
                self.mode = "body"
                self.last_step_ts = now
                self.last_file_emit_ts = 0.0
                events_out.extend(self._open_events(self.path, "write_or_patch_file"))
                continue

            if self.mode == "fence_header":
                nl = buf.find("\n", pos)
                if nl == -1:
                    self.header += buf[pos:]
                    if len(self.header) > 96:
                        self.header = ""
                        self.mode = None
                    break
                self.header += buf[pos:nl]
                pos = nl + 1
                inferred = _infer_live_fence_filename(self.header)
                self.header = ""
                if not inferred:
                    self.mode = None
                    continue
                self.kind = "fence"
                self.path = inferred
                self.lines = 1
                self.last_emitted_lines = 1
                self.body_parts = []
                self.emitted_any_for_current = False
                self.mode = "fence_body"
                self.last_step_ts = now
                self.last_file_emit_ts = 0.0
                events_out.extend(self._open_events(self.path, "write_or_patch_file"))
                continue

            if self.mode == "fence_body":
                c_idx = buf.find("```", pos)
                if c_idx != -1:
                    tail_seg = buf[pos:c_idx]
                    if tail_seg:
                        self.lines += tail_seg.count("\n")
                        self.body_parts.append(tail_seg)
                    live_done_ev = self._emit_live_file_event(True)
                    if live_done_ev:
                        events_out.append(live_done_ev)
                    if self.emitted_any_for_current:
                        events_out.append({
                            "type": "agent_step",
                            "step": 1,
                            "tool": "write_or_patch_file",
                            "args_preview": f"{self.path} ({self.lines} qator)",
                            "status": "done",
                            "ok": True,
                            "output": f"{self.path} saqlandi",
                        })
                    events_out.append({
                        "type": "status_stage",
                        "stage": "generating",
                        "mode": self.ui_run_mode,
                        "detail": "Javob yakunlanmoqda...",
                    })
                    self.mode = None
                    self.body_parts = []
                    pos = c_idx + 3
                    continue
                end_seg = n_buf
                if buf.endswith("``"):
                    self.hold = "``"
                    end_seg = n_buf - 2
                elif buf.endswith("`"):
                    self.hold = "`"
                    end_seg = n_buf - 1
                seg = buf[pos:end_seg]
                if seg:
                    # Agar fence ichida `<file ...>` chiqib qolsa, fence o'rniga XML file rejimiga o'tamiz
                    seg_low = seg.lower()
                    if not self.body_parts and ("<file " in seg_low or "<file\n" in seg_low or "<tool " in seg_low):
                        self.mode = None
                        self.body_parts = []
                        continue
                    self.lines += seg.count("\n")
                    self.body_parts.append(seg)
                    if (not self.emitted_any_for_current) or (now - self.last_file_emit_ts) >= self.min_emit_interval_sec:
                        live_ev = self._emit_live_file_event(False)
                        if live_ev:
                            self.last_file_emit_ts = now
                            events_out.append(live_ev)
                    if self.lines != self.last_emitted_lines and (now - self.last_step_ts) >= self.step_interval_sec:
                        self.last_step_ts = now
                        self.last_emitted_lines = self.lines
                        events_out.append({
                            "type": "agent_step",
                            "step": 1,
                            "tool": "write_or_patch_file",
                            "args_preview": f"{self.path} ({self.lines} qator yozilmoqda...)",
                            "status": "running",
                            "ok": True,
                            "output": "",
                        })
                break

            if self.mode == "body":
                close_tok = "</file>" if self.kind == "file" else ("</tool_call>" if self.kind == "tool_call" else "</tool>")
                c_idx = low_b.find(close_tok, pos)
                if c_idx != -1:
                    tail_seg = buf[pos:c_idx]
                    if tail_seg:
                        self.lines += tail_seg.count("\n")
                        self.body_parts.append(tail_seg)
                    if self.kind == "tool_call":
                        tc_body = "".join(self.body_parts)
                        m_tc_name = re.search(r'"name"\s*:\s*"([^"]+)"', tc_body)
                        tc_name = (m_tc_name.group(1).strip().lower() if m_tc_name else "")
                        if tc_name in ("write_file", "write_or_patch_file", "edit_file", "patch_file"):
                            m_tc_path = re.search(r'"(?:path|file|filename)"\s*:\s*"([^"]+)"', tc_body)
                            tc_path = normalize_project_filename(m_tc_path.group(1).strip()) if m_tc_path else "index.html"
                            tc_lines = max(1, tc_body.count("\\n") + tc_body.count("\n") + 1)
                            events_out.append({
                                "type": "agent_step",
                                "step": 1,
                                "tool": tc_name,
                                "args_preview": f"{tc_path} ({tc_lines} qator)",
                                "status": "done",
                                "ok": True,
                                "output": f"{tc_path} saqlandi",
                            })
                            events_out.append({
                                "type": "status_stage",
                                "stage": "generating",
                                "mode": self.ui_run_mode,
                                "detail": "Javob yakunlanmoqda...",
                            })
                    else:
                        live_done_ev = self._emit_live_file_event(True)
                        if live_done_ev:
                            events_out.append(live_done_ev)
                        if self.emitted_any_for_current:
                            events_out.append({
                                "type": "agent_step",
                                "step": 1,
                                "tool": "write_or_patch_file",
                                "args_preview": f"{self.path} ({self.lines} qator)",
                                "status": "done",
                                "ok": True,
                                "output": f"{self.path} saqlandi",
                            })
                        events_out.append({
                            "type": "status_stage",
                            "stage": "generating",
                            "mode": self.ui_run_mode,
                            "detail": "Javob yakunlanmoqda...",
                        })
                    self.mode = None
                    self.body_parts = []
                    pos = c_idx + len(close_tok)
                    continue
                last_lt = buf.rfind("<", pos)
                end_seg = n_buf
                if last_lt != -1 and (n_buf - last_lt) < len(close_tok) and close_tok.startswith(low_b[last_lt:]):
                    self.hold = buf[last_lt:]
                    end_seg = last_lt
                seg = buf[pos:end_seg]
                if seg:
                    self.lines += seg.count("\n")
                    self.body_parts.append(seg)
                    if self.kind in ("file", "tool") and (
                        (not self.emitted_any_for_current)
                        or (now - self.last_file_emit_ts) >= self.min_emit_interval_sec
                    ):
                        live_ev = self._emit_live_file_event(False)
                        if live_ev:
                            self.last_file_emit_ts = now
                            events_out.append(live_ev)
                    if (
                        self.kind in ("file", "tool")
                        and self.lines != self.last_emitted_lines
                        and (now - self.last_step_ts) >= self.step_interval_sec
                    ):
                        self.last_step_ts = now
                        self.last_emitted_lines = self.lines
                        events_out.append({
                            "type": "agent_step",
                            "step": 1,
                            "tool": "write_or_patch_file",
                            "args_preview": f"{self.path} ({self.lines} qator yozilmoqda...)",
                            "status": "running",
                            "ok": True,
                            "output": "",
                        })
                break

            f_idx = low_b.find("<file ", pos)
            fn_idx = low_b.find("<file\n", pos)
            t_idx = low_b.find("<tool ", pos)
            tc_idx = low_b.find("<tool_call>", pos)
            fence_idx = buf.find("```", pos) if self.track_fences else -1
            cands = [i for i in (f_idx, fn_idx, t_idx, tc_idx, fence_idx) if i != -1]
            if cands:
                first_i = min(cands)
                if first_i == fence_idx:
                    self.mode = "fence_header"
                    self.header = ""
                    pos = first_i + 3
                    continue
                if first_i == tc_idx:
                    self.kind = "tool_call"
                    self.mode = "body"
                    self.path = ""
                    self.lines = 1
                    self.last_emitted_lines = 1
                    self.body_parts = []
                    self.emitted_any_for_current = False
                    self.last_step_ts = now
                    pos = first_i + 11
                    continue
                self.kind = "tool" if first_i == t_idx else "file"
                self.mode = "header"
                self.header = ""
                pos = first_i + 5
                continue

            last_lt = buf.rfind("<", pos)
            if last_lt != -1 and (n_buf - last_lt) < 11:
                tail_l = low_b[last_lt:]
                if (
                    "<file ".startswith(tail_l)
                    or "<file\n".startswith(tail_l)
                    or "<tool ".startswith(tail_l)
                    or "<tool_call>".startswith(tail_l)
                ):
                    self.hold = buf[last_lt:]
                    break
            if self.track_fences:
                if buf.endswith("``"):
                    self.hold = "``"
                elif buf.endswith("`"):
                    self.hold = "`"
            break
        return events_out

    def flush(self) -> List[Dict[str, Any]]:
        if not self.enabled:
            return []
        events_out: List[Dict[str, Any]] = []
        if self.mode in ("body", "fence_body") and self.path:
            if self.hold and self.kind in ("file", "tool", "fence"):
                self.body_parts.append(self.hold)
                self.hold = ""
            live_tail_ev = self._emit_live_file_event(True)
            if live_tail_ev:
                events_out.append(live_tail_ev)
            events_out.append({
                "type": "agent_step",
                "step": 1,
                "tool": "write_or_patch_file",
                "args_preview": f"{self.path} ({self.lines} qator)",
                "status": "done",
                "ok": True,
                "output": f"{self.path} saqlandi",
            })
        self.mode = None
        self.hold = ""
        self.body_parts = []
        return events_out

