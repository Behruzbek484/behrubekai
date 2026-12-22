"""
Sandboxed ReAct Agent dvigateli, User Intent Anchor himoyasi va Rate-Limit boshqaruvi.

Asosiy vazifalari:
1. RateLimitGuard — sessiya va global burst himoyasi (429 + Retry-After).
2. parse_tool_calls — Qwen3 native `<tool_call>{...}</tool_call>` (va JSON fallback) tahlilchisi.
3. build_agent_system_prompt — vositalar sxemasi + qat'iy User Intent Anchor (foydalanuvchi
   so'rovidan chetga chiqmaslik chegarasi).
4. run_react_agent_loop — cheklangan qadamli (`max_steps=5`), loop-breaker himoyali,
   real sandbox vositalari bilan ishlaydigan ReAct sikli.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from collections import deque
from typing import Any, Callable, Deque, Dict, Generator, List, Optional, Tuple

from agent_tools import AgentToolset
from workspace_context import (
    extract_filename_from_context,
    extract_relevant_file_lines,
    normalize_project_filename,
    strip_outer_markdown_fences,
    validate_workspace_auto_check,
)

MAX_SELF_HEAL_ATTEMPTS = 2
_MUTATING_TOOL_NAMES = frozenset({
    "write_or_patch_file",
    "write_file",
    "edit_file",
    "patch_file",
    "replace_lines",
    "edit_lines",
    "patch_lines",
    "multi_edit",
    "multi_patch",
    "rename_file",
    "move_file",
    "delete_file",
    "rollback_snapshot",
    "restore_snapshot",
    "rollback",
})


def _detect_seen_files_in_messages(
    base_messages: List[Dict[str, str]],
    sandbox_files: Dict[str, str],
) -> set:
    """Prompt kontekstida to'liq (qisqartirilmagan) ko'rsatilgan mavjud fayllarni aniqlaydi."""
    seen: set = set()
    if not sandbox_files:
        return seen
    combined = "\n".join(str(m.get("content") or "") for m in base_messages)
    for fname, body in sandbox_files.items():
        if not isinstance(body, str) or not body.strip():
            seen.add(fname)
            continue
        if f"{fname} (qisqa ko'rinish" in combined or f"{fname} (qisqartirilgan" in combined:
            continue
        if f":{fname}\n" in combined or f"{fname}:\n```" in combined:
            seen.add(fname)
    return seen


def _run_post_write_auto_check(toolset: AgentToolset) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """
    3-BOSQICH Avto-Tekshiruv:
    1) `validate_workspace_auto_check` (inline onclick + `node --check`, Python `py_compile`,
       HTML lokal `src`/`href`, DOM ID)
    2) JSON sintaksis tekshiruvi (`json.loads`)
    3) `toolset.run_terminal("check")` (sandbox diagnostikalari)
    """
    auto_res = validate_workspace_auto_check(dict(toolset.sandbox.files))
    term_chk = toolset.run_terminal("check")

    extra_json_diags: List[Dict[str, Any]] = []
    for fname, fbody in dict(toolset.sandbox.files).items():
        if str(fname).lower().endswith(".json") and isinstance(fbody, str) and fbody.strip():
            try:
                json.loads(fbody)
            except json.JSONDecodeError as j_exc:
                extra_json_diags.append({
                    "file": fname,
                    "line": int(getattr(j_exc, "lineno", 1) or 1),
                    "column": int(getattr(j_exc, "colno", 1) or 1),
                    "severity": "error",
                    "source": "JSON",
                    "message": f"JSON sintaksis xatosi: {j_exc.msg}",
                })

    merged_diags: List[Dict[str, Any]] = []
    seen_keys: set = set()
    for d in list(auto_res.get("diagnostics") or []) + extra_json_diags + list(term_chk.get("diagnostics") or []):
        if not isinstance(d, dict):
            continue
        key = (
            str(d.get("file") or ""),
            int(d.get("line") or 1),
            str(d.get("source") or ""),
            str(d.get("message") or "")[:90],
        )
        if key in seen_keys:
            continue
        seen_keys.add(key)
        merged_diags.append(d)

    errors = [
        d for d in merged_diags
        if d.get("severity") == "error" or d.get("source") in ("DOM", "ONCLICK", "PY_COMPILE", "ASSET", "JSON")
    ]
    toolset.last_diagnostics = merged_diags
    summary_out = (
        "\n".join(f"[{d.get('source', 'CHECK')}] {d.get('file', '')}:{d.get('line', 1)} — {d.get('message', '')}" for d in errors[:6])
        if errors
        else str(term_chk.get("output") or "Barcha avto-tekshiruvlar (HTML/JS/Python/JSON) muvaffaqiyatli o'tdi.")
    )
    return {"ok": not errors, "output": summary_out, "diagnostics": merged_diags}, errors


def _format_one_line_check_error(errors: List[Dict[str, Any]], fallback: str = "Sintaksis tekshiruvida xatolik aniqlandi.") -> str:
    if not errors:
        return fallback
    d = errors[0]
    src = str(d.get("source") or "CHECK").strip()
    fn = str(d.get("file") or "").strip()
    ln = int(d.get("line") or 1)
    msg = re.sub(r"\s+", " ", str(d.get("message") or "")).strip()
    loc = f"{fn}:{ln} — " if fn else ""
    line = f"[{src}] {loc}{msg}".strip()
    return line[:157] + "..." if len(line) > 160 else (line or fallback)


def _build_post_edit_reread_steps(
    toolset: AgentToolset,
    target_paths: List[str],
    step_idx: int,
) -> List[Dict[str, Any]]:
    """
    Editing bosqichidan darhol keyin yozilgan/tahrirlangan faylni tezkor qayta o'qish
    (Reading -> Editing -> Reading -> Checking zanjiri uchun).
    """
    read_steps: List[Dict[str, Any]] = []
    seen_p: set = set()
    candidates = [p for p in target_paths if p and p in toolset.sandbox.files]
    if not candidates and toolset.mutated_paths:
        candidates = [p for p in toolset.mutated_paths[-3:] if p in toolset.sandbox.files]
    for path in candidates[:3]:
        if path in seen_p:
            continue
        seen_p.add(path)
        res = toolset.read_file(path, start_line=1, end_line=60)
        ok_r = bool(res.get("ok"))
        total_lines = len((toolset.sandbox.files.get(path) or "").splitlines())
        read_steps.append({
            "step": step_idx,
            "tool": "read_file",
            "args_preview": f"{path} (qayta o'qish)",
            "status": "done" if ok_r else "error",
            "ok": ok_r,
            "output": f"{path}: {total_lines} qator qayta o'qildi" if ok_r else str(res.get("error") or "Faylni o'qib bo'lmadi")[:160],
            **({"error_message": str(res.get("error") or "Faylni o'qib bo'lmadi")[:160]} if not ok_r else {}),
        })
    return read_steps


class RateLimitGuard:
    """
    Sessiya va global darajada tez ketma-ket so'rovlar to'fonini cheklovchi
    sliding-window rate limiter. 429 qaytarilganda aniq `retry_after` soniyasini beradi.
    """

    def __init__(
        self,
        *,
        session_window_sec: float = 15.0,
        session_max_requests: int = 8,
        global_window_sec: float = 15.0,
        global_max_requests: int = 24,
        min_gap_sec: float = 0.25,
    ):
        self._lock = threading.Lock()
        self.session_window_sec = session_window_sec
        self.session_max_requests = session_max_requests
        self.global_window_sec = global_window_sec
        self.global_max_requests = global_max_requests
        self.min_gap_sec = min_gap_sec
        self._session_hits: Dict[str, Deque[float]] = {}
        self._global_hits: Deque[float] = deque()

    def check(self, session_id: str, now_ts: Optional[float] = None) -> Tuple[bool, float]:
        """Qaytaradi: (allowed, retry_after_seconds)."""
        now = time.monotonic() if now_ts is None else now_ts
        sid = (session_id or "default").strip() or "default"

        with self._lock:
            # Global oynani tozalash
            while self._global_hits and (now - self._global_hits[0]) >= self.global_window_sec:
                self._global_hits.popleft()
            if len(self._global_hits) >= self.global_max_requests:
                retry_after = max(0.5, self.global_window_sec - (now - self._global_hits[0]))
                return False, round(retry_after, 2)

            hits = self._session_hits.setdefault(sid, deque())
            while hits and (now - hits[0]) >= self.session_window_sec:
                hits.popleft()

            if hits and (now - hits[-1]) < self.min_gap_sec:
                retry_after = max(0.3, self.min_gap_sec - (now - hits[-1]))
                return False, round(retry_after, 2)

            if len(hits) >= self.session_max_requests:
                retry_after = max(0.5, self.session_window_sec - (now - hits[0]))
                return False, round(retry_after, 2)

            hits.append(now)
            self._global_hits.append(now)

            # Xotira shishib ketmasligi uchun eski sessiyalarni tozalash
            if len(self._session_hits) > 256:
                stale = [k for k, q in self._session_hits.items() if not q or (now - q[-1]) > self.session_window_sec * 4]
                for k in stale:
                    self._session_hits.pop(k, None)

            return True, 0.0

    def refund(self, session_id: str) -> None:
        """Bekor qilingan yoki darhol qayta yuborilgan so'rov uchun oxirgi rate-limit yozuvini qaytaradi."""
        sid = (session_id or "default").strip() or "default"
        with self._lock:
            hits = self._session_hits.get(sid)
            if hits:
                hits.pop()
            if self._global_hits:
                self._global_hits.pop()


_TOOL_CALL_TAG_RE = re.compile(r"<tool_call>\s*([\s\S]*?)\s*</tool_call>", re.IGNORECASE)
_UNCLOSED_TOOL_CALL_TAG_RE = re.compile(r"<tool_call>\s*([\s\S]+)$", re.IGNORECASE)
_XML_TOOL_BLOCK_RE = re.compile(r"<tool\s+([^>]+?)(?:/>|>([\s\S]*?)</tool>)", re.IGNORECASE)
_UNCLOSED_XML_TOOL_BLOCK_RE = re.compile(r"<tool\s+([^>]+?)>([\s\S]+)$", re.IGNORECASE)
_FILE_ARTIFACT_BLOCK_RE = re.compile(r"<file\s+([^>]+?)(?:/>|>([\s\S]*?)</file>)", re.IGNORECASE)
_UNCLOSED_FILE_ARTIFACT_BLOCK_RE = re.compile(r"<file\s+([^>]+?)>([\s\S]+)$", re.IGNORECASE)
_XML_ATTR_RE = re.compile(r'([a-zA-Z_][a-zA-Z0-9_-]*)\s*=\s*(?:"([^"]*)"|\'([^\']*)\')')
_JSON_FENCE_OPEN_RE = re.compile(r"```(?:json|tool_call)[ \t]*\r?\n", re.IGNORECASE)

KNOWN_TOOL_NAMES = {
    "list_files",
    "inspect_environment",
    "env_info",
    "get_environment",
    "read_preview_errors",
    "get_preview_errors",
    "preview_console",
    "run_ephemeral_code",
    "eval_code",
    "run_code",
    "run_scratchpad",
    "web_search",
    "web_search_ephemeral",
    "ephemeral_search",
    "search_web",
    "search_in_files",
    "grep",
    "search_files",
    "find_in_files",
    "get_file_outline",
    "file_outline",
    "list_symbols",
    "outline",
    "read_file",
    "multi_edit",
    "multi_patch",
    "rename_file",
    "move_file",
    "write_or_patch_file",
    "write_file",
    "edit_file",
    "patch_file",
    "replace_lines",
    "edit_lines",
    "patch_lines",
    "write_files",
    "append_file",
    "create_file",
    "create_folder",
    "delete_file",
    "delete_folder",
    "run_terminal",
    "run_check",
    "terminal",
    "search_chat_history",
    "search_memory",
    "rollback_snapshot",
    "restore_snapshot",
    "rollback",
    "finish_task",
}

_FLAT_ARG_KEYS = (
    "path", "file", "mode", "content", "search", "replace",
    "command", "cmd", "query", "q", "pattern", "path_prefix",
    "case_sensitive", "max_results", "edits", "old_path", "new_path",
    "from", "source", "to", "dest", "language", "lang", "code",
    "summary", "message", "snapshot_id", "start_line", "end_line", "limit",
)


def _escape_raw_newlines_in_json_strings(raw: str) -> str:
    """JSON satrlari ichidagi ekranlanmagan newline/tab va oxirgi ortiqcha vergullarni tozalaydi."""
    if not raw:
        return ""
    out: List[str] = []
    in_str = False
    esc = False
    for ch in raw:
        if in_str:
            if esc:
                out.append(ch)
                esc = False
            elif ch == "\\":
                out.append(ch)
                esc = True
            elif ch == '"':
                out.append(ch)
                in_str = False
            elif ch == "\n":
                out.append("\\n")
            elif ch == "\r":
                out.append("\\r")
            elif ch == "\t":
                out.append("\\t")
            else:
                out.append(ch)
        else:
            if ch == '"':
                in_str = True
            out.append(ch)
    fixed = "".join(out)
    # Trailing vergullarni olib tashlash: , } yoki , ]
    fixed = re.sub(r",(\s*[}\]])", r"\1", fixed)
    return fixed


def _unescape_extracted_json_str(val: str) -> str:
    """Strukturali tiklangan JSON satr qiymatidan asosiy JSON escape'larni xavfsiz ochadi."""
    if not val or "\\" not in val:
        return val
    out: List[str] = []
    i = 0
    n = len(val)
    while i < n:
        ch = val[i]
        if ch == "\\" and i + 1 < n:
            nxt = val[i + 1]
            if nxt == "n":
                out.append("\n")
                i += 2
                continue
            if nxt == "r":
                out.append("\r")
                i += 2
                continue
            if nxt == "t":
                out.append("\t")
                i += 2
                continue
            if nxt == '"':
                out.append('"')
                i += 2
                continue
            if nxt == "\\":
                out.append("\\")
                i += 2
                continue
            if nxt == "/":
                out.append("/")
                i += 2
                continue
        out.append(ch)
        i += 1
    return "".join(out)


def _extract_tool_fields_structurally(raw: str, *, allow_eof_content: bool = False) -> Optional[Dict[str, Any]]:
    """
    4B model HTML/CSS/JS ichidagi `"` qo'shtirnoqlarini `\"` qilmay yoki yangi qatorlarda
    yuborganda `json.loads` yiqilsa, kalit chegaralari bo'yicha `name`, `path`, `content` ni tiklaydi.
    """
    if not raw:
        return None
    m_name = re.search(r'"(?:name|tool)"\s*:\s*"([a-zA-Z0-9_-]+)"', raw)
    if not m_name:
        return None
    t_name = m_name.group(1).strip()
    if t_name.lower() not in KNOWN_TOOL_NAMES:
        return None

    recovered: Dict[str, Any] = {"name": t_name}
    short_keys = (
        "path", "file", "mode", "old_path", "new_path", "from", "source",
        "to", "dest", "command", "cmd", "query", "q", "language", "lang",
        "summary", "message",
    )
    for sk in short_keys:
        m_sk = re.search(rf'"{sk}"\s*:\s*"([^"\r\n]{{0,600}})"', raw)
        if m_sk:
            recovered[sk] = _unescape_extracted_json_str(m_sk.group(1))

    for lk in ("content", "search", "replace", "code"):
        m_lk = re.search(rf'"{lk}"\s*:\s*"', raw)
        if not m_lk:
            continue
        v_start = m_lk.end()
        tail = raw[v_start:]
        m_next_key = re.search(
            r'"\s*,\s*"(?:path|file|mode|content|search|replace|name|tool|arguments|args|summary|message|command|language)"\s*:',
            tail,
        )
        if m_next_key:
            raw_val = tail[: m_next_key.start()]
            recovered[lk] = _unescape_extracted_json_str(raw_val)
            continue
        m_close_obj = re.search(r'"\s*\}(?:\s*\})?\s*(?:</tool_call>)?\s*$', tail)
        if m_close_obj:
            raw_val = tail[: m_close_obj.start()]
            recovered[lk] = _unescape_extracted_json_str(raw_val)
            continue
        if allow_eof_content:
            # Kesilib qolgan oxirgi JSON satri: faqat yetarlicha kod bo'lsa tiklaymiz
            trimmed_tail = re.sub(r'</tool_call\s*>?\s*$', "", tail, flags=re.IGNORECASE)
            if len(trimmed_tail.strip()) >= 24:
                recovered[lk] = _unescape_extracted_json_str(trimmed_tail)

    return recovered


def _repair_tool_json_object(raw: str, *, allow_eof_content: bool = False) -> Optional[Dict[str, Any]]:
    raw_clean = (raw or "").strip()
    if not raw_clean:
        return None

    candidates = [raw_clean]
    first_brace = raw_clean.find("{")
    last_brace = raw_clean.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        candidates.append(raw_clean[first_brace : last_brace + 1])

    for cand in candidates:
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
        repaired = _escape_raw_newlines_in_json_strings(cand)
        if repaired != cand:
            try:
                obj = json.loads(repaired)
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                pass

    return _extract_tool_fields_structurally(raw_clean, allow_eof_content=allow_eof_content)


def _normalize_parsed_tool_dict(obj: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if not isinstance(obj, dict):
        return None
    name = str(obj.get("name") or obj.get("tool") or "").strip()
    if not name:
        return None
    raw_args = obj.get("arguments")
    if raw_args is None:
        raw_args = obj.get("args")
    if isinstance(raw_args, str):
        parsed_sub = _repair_tool_json_object(raw_args)
        raw_args = parsed_sub if isinstance(parsed_sub, dict) else {}
    args: Dict[str, Any] = dict(raw_args) if isinstance(raw_args, dict) else {}
    for k in _FLAT_ARG_KEYS:
        if k in obj and k not in args and obj[k] is not None:
            args[k] = obj[k]
    return {"name": name, "arguments": args}


def _find_balanced_json_end(text: str, start_brace: int) -> int:
    """`text[start_brace] == '{'` dan boshlab balanslangan `}` indeksidan keyingi pozitsiyani qaytaradi (-1 topilmasa)."""
    n = len(text)
    if start_brace < 0 or start_brace >= n or text[start_brace] != "{":
        return -1
    depth = 0
    in_str = False
    esc = False
    i = start_brace
    while i < n:
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return i + 1
        i += 1
    return -1


def _build_xml_tool_call(raw_name: str, attrs: Dict[str, str], body: str) -> Optional[Dict[str, Any]]:
    low_name = (raw_name or "").strip().lower()
    if not low_name:
        return None
    if low_name in ("write_file", "create_file"):
        return {
            "name": "write_or_patch_file",
            "arguments": {
                "path": attrs.get("path") or attrs.get("file") or "",
                "mode": attrs.get("mode") or "write",
                "content": body,
            },
        }
    if low_name in ("patch_file", "edit_file"):
        args: Dict[str, Any] = {
            "path": attrs.get("path") or attrs.get("file") or "",
            "mode": "patch",
            "content": body,
        }
        if "search" in attrs:
            args["search"] = attrs["search"]
        if "replace" in attrs:
            args["replace"] = attrs["replace"]
        return {"name": "write_or_patch_file", "arguments": args}
    if low_name == "write_or_patch_file":
        args = dict(attrs)
        if body and "content" not in args:
            args["content"] = body
        return {"name": "write_or_patch_file", "arguments": args}
    if low_name == "run_ephemeral_code":
        return {
            "name": "run_ephemeral_code",
            "arguments": {
                "language": attrs.get("language") or attrs.get("lang") or "python",
                "code": body if body.strip() else attrs.get("code", ""),
            },
        }
    if low_name == "run_terminal":
        cmd = attrs.get("command") or attrs.get("cmd") or body.strip()
        return {"name": "run_terminal", "arguments": {"command": cmd}}
    if low_name == "finish_task":
        return {"name": "finish_task", "arguments": {"summary": body.strip() or attrs.get("summary", "")}}
    args = dict(attrs)
    if body.strip():
        if low_name in ("search_in_files", "search_chat_history", "web_search", "search_web", "web_search_ephemeral", "ephemeral_search") and "query" not in args:
            args["query"] = body.strip()
        elif "content" not in args:
            args["content"] = body
    return {"name": raw_name.strip(), "arguments": args}


def _parse_xml_tool_blocks_with_spans(text: str) -> tuple[List[Dict[str, Any]], List[tuple[int, int]]]:
    """
    Katta kodlarda JSON-escape xatosini butunlay yo'q qiluvchi xom artifakt (`<file path="...">...</file>`)
    hamda XML-blok (`<tool name="...">...</tool>`) chaqiruvlarini ajratadi:
      <file path="index.html">...raw code...</file>
      <tool name="write_file" path="main.py">...raw code...</tool>
      <tool name="list_files" />
      <tool name="patch_file" path="app.js"><<<<<<< SEARCH\n...\n=======\n...\n>>>>>>> REPLACE</tool>
    """
    parsed: List[Dict[str, Any]] = []
    consumed_ranges: List[tuple[int, int]] = []
    combined_matches: List[Tuple[int, str, Any]] = []
    for m in _XML_TOOL_BLOCK_RE.finditer(text or ""):
        combined_matches.append((m.start(), "tool", m))
    for m in _FILE_ARTIFACT_BLOCK_RE.finditer(text or ""):
        combined_matches.append((m.start(), "file", m))
    combined_matches.sort(key=lambda item: item[0])

    for _, kind, m in combined_matches:
        consumed_ranges.append((m.start(), m.end()))
        attr_str = m.group(1) or ""
        body = m.group(2) or ""
        if body.startswith("\n"):
            body = body[1:]
        if body.endswith("\n"):
            body = body[:-1]
        attrs: Dict[str, str] = {}
        for am in _XML_ATTR_RE.finditer(attr_str):
            key = am.group(1).strip().lower()
            val = am.group(2) if am.group(2) is not None else (am.group(3) or "")
            attrs[key] = val.strip()
        if kind == "file":
            raw_name = attrs.pop("name", "").strip() or (
                "patch_file" if ("<<<<<<< SEARCH" in body and ">>>>>>> REPLACE" in body) else "write_file"
            )
        else:
            raw_name = attrs.pop("name", "").strip()
        if raw_name.lower() in ("write_file", "create_file", "write_or_patch_file", "patch_file", "edit_file") or kind == "file":
            body = strip_outer_markdown_fences(
                body,
                filename=attrs.get("path") or attrs.get("file") or attrs.get("filename") or "",
                final=True,
            )
        call_obj = _build_xml_tool_call(raw_name, attrs, body)
        if call_obj:
            parsed.append(call_obj)

    # Yopilmagan <file path="..."> yoki <tool name="write_file" path="..."> oxiridagi kodni ham tiklash
    search_from = max((end for _, end in consumed_ranges), default=0)
    m_unclosed_file = _UNCLOSED_FILE_ARTIFACT_BLOCK_RE.search(text or "", search_from)
    m_unclosed_tool = _UNCLOSED_XML_TOOL_BLOCK_RE.search(text or "", search_from)
    m_unclosed = m_unclosed_file or m_unclosed_tool
    is_file_unclosed = bool(m_unclosed_file)
    if m_unclosed:
        consumed_ranges.append((m_unclosed.start(), len(text or "")))
        attr_str = m_unclosed.group(1) or ""
        body = m_unclosed.group(2) or ""
        if body.startswith("\n"):
            body = body[1:]
        attrs = {}
        for am in _XML_ATTR_RE.finditer(attr_str):
            key = am.group(1).strip().lower()
            val = am.group(2) if am.group(2) is not None else (am.group(3) or "")
            attrs[key] = val.strip()
        raw_name = attrs.pop("name", "").strip() or ("write_file" if is_file_unclosed else "")
        if raw_name.lower() in ("write_file", "create_file", "write_or_patch_file", "patch_file") and len(body.strip()) >= 20:
            body = strip_outer_markdown_fences(
                body,
                filename=attrs.get("path") or attrs.get("file") or attrs.get("filename") or "",
                final=True,
            )
            call_obj = _build_xml_tool_call(raw_name, attrs, body)
            if call_obj:
                parsed.append(call_obj)
    return parsed, consumed_ranges


def _parse_xml_tool_blocks(text: str) -> List[Dict[str, Any]]:
    parsed, _ = _parse_xml_tool_blocks_with_spans(text)
    return parsed


def parse_tool_calls(text: str) -> List[Dict[str, Any]]:
    """
    Model chiqishidan `<file path="...">...</file>`, `<tool name="...">...</tool>`,
    Qwen3 `<tool_call>{...}</tool_call>` (hatto yopilmagan/ekranlanmagan JSON),
    fenced ```json/tool_call``` yoki mustaqil JSON tool bloklarini ajratadi.
    """
    if not text:
        return []
    low = text.lower()
    has_xml_tool = bool(re.search(r"<(?:tool|file)\s", low))
    has_json_tool_hint = '"name"' in text or '"tool"' in text
    if "tool_call" not in low and not has_xml_tool and not has_json_tool_hint:
        return []

    parsed: List[Dict[str, Any]] = []
    xml_spans: List[tuple[int, int]] = []
    if has_xml_tool:
        xml_parsed, xml_spans = _parse_xml_tool_blocks_with_spans(text)
        parsed.extend(xml_parsed)

    def _overlaps_xml(start_pos: int, end_pos: int) -> bool:
        return any(not (end_pos <= s or start_pos >= e) for s, e in xml_spans)

    raw_candidates: List[tuple[str, bool]] = []
    last_closed_tc_end = 0
    for m in _TOOL_CALL_TAG_RE.finditer(text):
        raw_candidates.append((m.group(1).strip(), False))
        last_closed_tc_end = m.end()

    # Agar model <tool_call> ni ochib, </tool_call> yopishga token yetmay kesilib qolgan bo'lsa
    if "<tool_call>" in low[last_closed_tc_end:]:
        m_unclosed_tc = _UNCLOSED_TOOL_CALL_TAG_RE.search(text, last_closed_tc_end)
        if m_unclosed_tc:
            raw_candidates.append((m_unclosed_tc.group(1).strip(), True))

    if not raw_candidates:
        # 1) Fenced ```json / ```tool_call bloklari (no-greedy regex o'rniga balanslangan qidiruv!)
        for fm in _JSON_FENCE_OPEN_RE.finditer(text):
            brace_pos = text.find("{", fm.end())
            if brace_pos == -1 or brace_pos - fm.end() > 24:
                continue
            close_fence = text.find("```", brace_pos)
            bal_end = _find_balanced_json_end(text, brace_pos)
            if close_fence != -1:
                body_end = max(bal_end, close_fence) if bal_end != -1 and bal_end <= close_fence else close_fence
                if _overlaps_xml(brace_pos, body_end):
                    continue
                body = text[brace_pos:body_end].strip()
                if '"name"' in body or '"tool"' in body:
                    raw_candidates.append((body, False))
            elif bal_end != -1:
                if _overlaps_xml(brace_pos, bal_end):
                    continue
                body = text[brace_pos:bal_end].strip()
                if '"name"' in body or '"tool"' in body:
                    raw_candidates.append((body, False))

        # 2) Yalang'och/mustaqil JSON tool chaqiruvlari (`{"name": "write_file", ...}`)
        if not raw_candidates:
            for bm in re.finditer(r'\{\s*"(?:name|tool)"\s*:\s*"([a-zA-Z0-9_-]+)"', text):
                if bm.group(1).strip().lower() not in KNOWN_TOOL_NAMES:
                    continue
                bal_end = _find_balanced_json_end(text, bm.start())
                cand_end = bal_end if bal_end != -1 else len(text)
                if _overlaps_xml(bm.start(), cand_end):
                    continue
                if bal_end != -1:
                    raw_candidates.append((text[bm.start() : bal_end], False))
                else:
                    # Ehtimol JSON ichida ekranlanmagan `"` bor — satr oxirigacha yoki oxirigacha olib ko'ramiz
                    raw_candidates.append((text[bm.start() :], True))

    for raw, allow_eof in raw_candidates:
        obj = _repair_tool_json_object(raw, allow_eof_content=allow_eof)
        if not isinstance(obj, dict):
            continue
        norm_call = _normalize_parsed_tool_dict(obj)
        if not norm_call:
            continue
        parsed.append(norm_call)

    return parsed


_MODEL_WEB_SEARCH_TOOL_NAMES = frozenset({
    "web_search",
    "search_web",
    "web_search_ephemeral",
    "ephemeral_search",
})

_MODEL_RAG_SEARCH_TOOL_NAMES = frozenset({
    "rag_search",
    "search_rag",
    "knowledge_search",
    "search_knowledge",
    "kb_search",
})


def extract_model_knowledge_tool_calls(raw_text: str, *, max_calls: int = 2) -> List[Dict[str, str]]:
    """
    Model javobidan (`raw_accumulated_text`) `web_search` va `rag_search` (yoki sinonimlari)
    tool chaqiruvlarini tartib bilan, dublikatlarsiz `[{"tool": ..., "query": ...}]` ko'rinishida ajratadi.
    """
    if not raw_text or max_calls <= 0:
        return []
    low = raw_text.lower()
    if not any(name in low for name in (_MODEL_WEB_SEARCH_TOOL_NAMES | _MODEL_RAG_SEARCH_TOOL_NAMES)):
        return []

    calls = parse_tool_calls(raw_text)
    extracted: List[Dict[str, str]] = []
    seen: set[Tuple[str, str]] = set()
    for call in calls:
        raw_name = str(call.get("name") or "").strip().lower()
        if raw_name in _MODEL_WEB_SEARCH_TOOL_NAMES:
            canon_tool = "web_search"
        elif raw_name in _MODEL_RAG_SEARCH_TOOL_NAMES:
            canon_tool = "rag_search"
        else:
            continue
        args = call.get("arguments")
        if not isinstance(args, dict):
            continue
        raw_q = (
            args.get("query")
            or args.get("q")
            or args.get("search_query")
            or args.get("keyword")
            or args.get("topic")
            or ""
        )
        q_clean = re.sub(r"\s+", " ", str(raw_q)).strip().strip('"\'«»')
        if len(q_clean) < 2:
            continue
        if len(q_clean) > 220:
            q_clean = q_clean[:220].strip()
        dedup_key = (canon_tool, q_clean.lower())
        if dedup_key in seen:
            continue
        seen.add(dedup_key)
        extracted.append({"tool": canon_tool, "query": q_clean})
        if len(extracted) >= max_calls:
            break
    return extracted


def extract_model_web_search_queries(raw_text: str, *, max_queries: int = 2) -> List[str]:
    """
    Model javobidan (`raw_accumulated_text`) faqat `web_search` (yoki uning sinonimlari)
    tool chaqiruvlaridagi qidiruv so'rovlarini tartib bilan, dublikatlarsiz ajratib oladi.
    Oddiy matnda yoki boshqa tool chaqiruvlarida bo'sh ro'yxat qaytaradi.
    """
    calls = extract_model_knowledge_tool_calls(raw_text, max_calls=max(max_queries * 2, 4))
    return [c["query"] for c in calls if c.get("tool") == "web_search"][:max_queries]


_SEARCH_TAG_BLOCK_RE = re.compile(r"<search>[\s\S]*?</search>", re.IGNORECASE)
_REPLACE_TAG_BLOCK_RE = re.compile(r"<replace>[\s\S]*?</replace>", re.IGNORECASE)
_FINISH_TASK_TAG_BLOCK_RE = re.compile(r"<finish_task>[\s\S]*?</finish_task>", re.IGNORECASE)
_DIFF_SEARCH_REPLACE_RE = re.compile(
    r"<{5,9}\s*SEARCH[\s\S]*?(?:>{5,9}\s*REPLACE|$)",
    re.IGNORECASE,
)


def _strip_finish_task_brace_calls(text: str) -> str:
    """`finish_task{...}` va `finish_task({...})` xom chaqiruvlarini ichma-ich qavslar bilan birga kesib tashlaydi."""
    if not text or "finish_task" not in text.lower():
        return text or ""
    out: List[str] = []
    i = 0
    n = len(text)
    low = text.lower()
    while i < n:
        idx = low.find("finish_task", i)
        if idx == -1:
            out.append(text[i:])
            break
        if idx > 0 and (text[idx - 1].isalnum() or text[idx - 1] == "_"):
            out.append(text[i : idx + 11])
            i = idx + 11
            continue
        j = idx + 11
        while j < n and text[j] in " \t\r\n":
            j += 1
        has_paren = False
        if j < n and text[j] == "(":
            has_paren = True
            j += 1
            while j < n and text[j] in " \t\r\n":
                j += 1
        if j < n and text[j] == "{":
            out.append(text[i:idx])
            bal_end = _find_balanced_json_end(text, j)
            k = bal_end if bal_end != -1 else n
            if has_paren and k < n:
                while k < n and text[k] in " \t\r\n":
                    k += 1
                if k < n and text[k] == ")":
                    k += 1
            i = k
        else:
            out.append(text[i : idx + 11])
            i = idx + 11
    return "".join(out)


def _strip_bare_json_tool_calls(text: str) -> str:
    """Matn ichida ochiq qolib ketgan `{"name":"write_file", ...}` kabi xom tool JSON bo'laklarini kesib tashlaydi."""
    if not text or ('"name"' not in text and '"tool"' not in text):
        return text or ""
    # Avval fenced ```json / ```tool_call bloklar ichidagi tool JSONlarni olib tashlaymiz
    out_parts: List[str] = []
    pos = 0
    for fm in _JSON_FENCE_OPEN_RE.finditer(text):
        if fm.start() < pos:
            continue
        brace_pos = text.find("{", fm.end())
        if brace_pos == -1 or brace_pos - fm.end() > 24:
            continue
        m_tool_key = re.match(r'\{\s*"(?:name|tool)"\s*:\s*"([a-zA-Z0-9_-]+)"', text[brace_pos : brace_pos + 160])
        if not m_tool_key or m_tool_key.group(1).strip().lower() not in KNOWN_TOOL_NAMES:
            continue
        out_parts.append(text[pos : fm.start()])
        close_fence = text.find("```", brace_pos)
        pos = (close_fence + 3) if close_fence != -1 else len(text)
    out_parts.append(text[pos:])
    stage1 = "".join(out_parts)

    # So'ngra ochiq matn ichidagi standalone JSON tool obyektlarini kesib tashlaymiz
    out2: List[str] = []
    cur = 0
    for bm in re.finditer(r'\{\s*"(?:name|tool)"\s*:\s*"([a-zA-Z0-9_-]+)"', stage1):
        if bm.start() < cur:
            continue
        if bm.group(1).strip().lower() not in KNOWN_TOOL_NAMES:
            continue
        out2.append(stage1[cur : bm.start()])
        bal_end = _find_balanced_json_end(stage1, bm.start())
        if bal_end != -1:
            cur = bal_end
        else:
            # Yopilmagan yoki noto'g'ri ekranlangan bir qatorli/oxirgi JSON bo'lagi
            nl_or_end = stage1.find("\n\n", bm.start())
            cur = nl_or_end if nl_or_end != -1 else len(stage1)
    out2.append(stage1[cur:])
    return "".join(out2)


def strip_tool_call_tags(text: str) -> str:
    """
    4-BOSQICH: Foydalanuvchiga ko'rsatiladigan matndan barcha xom ichki teglarni
    (`<file ...>`, `<tool_call>`, yopilmagan `<tool_call>...`, `<tool ...>`, `<search>`, `<replace>`,
    `finish_task{...}`, SEARCH/REPLACE diff, hamda xom `{"name":"write_file",...}` JSON)
    butunlay filtrlab kesib tashlaydi.
    """
    cleaned = _TOOL_CALL_TAG_RE.sub("", text or "")
    cleaned = _UNCLOSED_TOOL_CALL_TAG_RE.sub("", cleaned)
    cleaned = _XML_TOOL_BLOCK_RE.sub("", cleaned)
    cleaned = _UNCLOSED_XML_TOOL_BLOCK_RE.sub("", cleaned)
    cleaned = _FILE_ARTIFACT_BLOCK_RE.sub("", cleaned)
    cleaned = _UNCLOSED_FILE_ARTIFACT_BLOCK_RE.sub("", cleaned)
    cleaned = _SEARCH_TAG_BLOCK_RE.sub("", cleaned)
    cleaned = _REPLACE_TAG_BLOCK_RE.sub("", cleaned)
    cleaned = _FINISH_TASK_TAG_BLOCK_RE.sub("", cleaned)
    cleaned = _DIFF_SEARCH_REPLACE_RE.sub("", cleaned)
    cleaned = _strip_finish_task_brace_calls(cleaned)
    cleaned = _strip_bare_json_tool_calls(cleaned)
    cleaned = re.sub(r"</?(?:tool_call|search|replace|finish_task|file)>", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"</?(?:tool|file)(?:\s+[^>]*)?>", "", cleaned, flags=re.IGNORECASE)
    # Tool call yoki <file> bloki ```...``` ichidan olib tashlanganda qolgan bo'sh yoki oxirida osilib qolgan ``` ni tozalash
    cleaned = re.sub(r"```[a-zA-Z0-9_+-]*\s*```", "", cleaned)
    if cleaned.count("```") % 2 == 1:
        cleaned = re.sub(r"\n?```[a-zA-Z0-9_+-]*\s*$", "", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


_FILE_EDIT_INTENT_RE = re.compile(
    r"(?:\b(?:yarat|yoz|qo['’`]?sh|o['’`]?zgartir|tuzat|to['’`]?g['’`]?rila|yangila|almashtir|"
    r"o['’`]?chir|olib\s+tashla|tahrirla|yasa|qilib\s+ber|qo['’`]?yib\s+ber|ishlamayapti|"
    r"patch|edit|update|fix|add|create|build|make|change|remove|delete|implement|refactor|rewrite)\w*|"
    r"\b(?:tugma|rang|dizayn|tema|animatsiya|forma|modal|jadval|sahifa|kalkulyator|o['’`]?yin|sayt|ilova)\b)",
    re.IGNORECASE,
)
_PURE_EXPLAIN_ONLY_RE = re.compile(
    r"\b(?:tushuntir|nima\s+qiladi|qanday\s+ishlaydi|nimaga\s+kerak|qaysi\s+fayllar|izohla|sharhla|explain|what\s+does)\b",
    re.IGNORECASE,
)
_EXPLICIT_MUTATION_VERB_RE = re.compile(
    r"\b(?:yarat|yoz|qo['’`]?sh|o['’`]?zgartir|tuzat|to['’`]?g['’`]?rila|yangila|almashtir|"
    r"o['’`]?chir|tahrirla|yasa|patch|edit|update|fix|add|create|change|remove|delete|implement|refactor)\w*",
    re.IGNORECASE,
)
_UNAPPLIED_CLAIM_RE = re.compile(
    r"(?:to['’`]?g['’`]?riladim|tuzatdim|o['’`]?zgartirdim|yangiladim|qo['’`]?shdim|yaratdim|"
    r"yozdim|o['’`]?chirdim|saqladim|kiritdim|almashtirdim|tahrirladim|tayyorladim|"
    r"(?:\b(?:index\.html|style\.css|app\.js|main\.py|fayl\w*|kod\w*|[a-zA-Z0-9_-]+\.(?:html|css|js|ts|py|sql|json|md))\b"
    r"[^\n.!?]{0,40}\b(?:yaratildi|yozildi|saqlandi|yangilandi|tuzatildi|to['’`]?g['’`]?rilandi|tahrirlandi|tayyorlandi)\b)|"
    r"(?:\b(?:yaratildi|yozildi|saqlandi|yangilandi|tuzatildi|to['’`]?g['’`]?rilandi|tahrirlandi)\b"
    r"[^\n.!?]{0,30}\b(?:index\.html|style\.css|app\.js|main\.py|fayl\w*|kod\w*)\b)|"
    r"\bi(?:'ve| have)?\s+(?:fixed|updated|edited|modified|created|added|patched|changed|removed)\s+"
    r"(?:the\s+)?(?:code|file|files|html|css|js|javascript|bug|error|button|style))",
    re.IGNORECASE,
)

_READ_ONLY_TOOLS_SET = {
    "list_files",
    "read_file",
    "search_in_files",
    "get_file_outline",
    "read_preview_errors",
    "inspect_environment",
    "search_chat_history",
    "web_search_ephemeral",
    "analyze",
}

_FUTURE_PLAN_VERB_RE = re.compile(
    r"(?:\b(?:yozaman|yarataman|tayyorlayman|qo['’`]?shaman|o['’`]?zgartiraman|"
    r"tuzataman|yangilayman|bajaraman|boshlayman|yozib\s+chiqaman|yozib\s+chiqamiz|"
    r"yaratamiz|qilamiz|tayyorlaymiz|boshlaymiz)\b|"
    r"\b(?:i\s+will|i['’]?ll|let['’]?s)\s+(?:write|create|build|implement|add|update)\b|"
    r"\bquyidagi\s+fayllar(?:ni)?\b)",
    re.IGNORECASE,
)
_FUTURE_PLAN_OBJ_RE = re.compile(
    r"(?:```|\b(?:fayl\w*|kod\w*|index\.html|style\.css|app\.js|main\.py|bosqich|qadam)\b|"
    r"\.(?:html|css|js|jsx|ts|tsx|py|sql|json|md)\b|^\s*\d+[.)]\s+)",
    re.IGNORECASE | re.MULTILINE,
)


def _is_file_edit_intent(user_intent: str) -> bool:
    """Foydalanuvchi so'rovi loyiha fayllarini o'zgartirish/yaratish/tuzatishni talab qiladimi?"""
    q = (user_intent or "").strip()
    if not q:
        return False
    if _EXPLICIT_MUTATION_VERB_RE.search(q):
        return True
    if _PURE_EXPLAIN_ONLY_RE.search(q):
        return False
    return bool(_FILE_EDIT_INTENT_RE.search(q))


def _claims_unapplied_code_fix(text: str) -> bool:
    """Model faylga tegmasdan turib 'kodni to'g'riladim / o'zgartirdim' deb da'vo qilayotganini aniqlaydi."""
    return bool(_UNAPPLIED_CLAIM_RE.search(text or ""))


def _is_future_plan_without_action(text: str) -> bool:
    """
    Model fayl yozish o'rniga '1. index.html ni yozaman, 2. style.css ni yarataman...' deb
    kelajak zamonda reja sanab to'xtab qolganini aniqlaydi.
    """
    cleaned = re.sub(r"<think>[\s\S]*?</think>", "", str(text or ""), flags=re.IGNORECASE).strip()
    if not cleaned:
        return False
    if "<tool_call" in cleaned.lower() or "<tool " in cleaned.lower() or "<file " in cleaned.lower():
        return False
    return bool(_FUTURE_PLAN_VERB_RE.search(cleaned) and _FUTURE_PLAN_OBJ_RE.search(cleaned))


def _extract_requested_filenames(text: str) -> List[str]:
    """Foydalanuvchi so'rovida aniq ko'rsatilgan fayl nomlarini (masalan index.html, style.css, app.js) ajratadi."""
    found: List[str] = []
    seen: set = set()
    for m in re.finditer(
        r"\b([a-zA-Z0-9_\-./]+\.(?:html|htm|css|scss|js|mjs|cjs|jsx|ts|tsx|py|sql|json|md|yaml|yml|svg))\b",
        str(text or ""),
        re.IGNORECASE,
    ):
        norm = normalize_project_filename(m.group(1))
        if norm and norm not in seen:
            seen.add(norm)
            found.append(norm)
    return found


def _call_signature(name: str, arguments: Dict[str, Any]) -> str:
    canonical = json.dumps({"n": name.lower(), "a": arguments}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def _is_clarifying_question_reply(text: str) -> bool:
    """
    Model faylga tegmasdan foydalanuvchidan noaniq so'rovni aniqlashtiruvchi savol
    so'rayotganini aniqlaydi (masalan, javob '?' bilan tugasa yoki qisqa tanlov variantlari bersa).
    Katta kod bloklari chiqarilgan holatlar aniqlashtirish savoli deb hisoblanmaydi.
    """
    cleaned = re.sub(r"<think>[\s\S]*?</think>", "", str(text or ""), flags=re.IGNORECASE).strip()
    if not cleaned or "?" not in cleaned:
        return False
    # Katta tayyor kod bloki berilgan bo'lsa, bu aniqlashtirish savoli emas
    for m in re.finditer(r"```[\s\S]*?(?:```|\Z)", cleaned):
        if len(m.group(0)) >= 120:
            return False
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    if not lines:
        return False
    last_line = lines[-1]
    if last_line.endswith("?") or last_line.endswith('?"') or last_line.endswith("?')"):
        return True
    # Agar savoldan keyin faqat qisqa tanlash variantlari keltirilgan bo'lsa
    q_line_idx = next((i for i, ln in enumerate(lines) if "?" in ln), -1)
    if q_line_idx != -1:
        trailing = lines[q_line_idx + 1 :]
        if 1 <= len(trailing) <= 5 and all(len(t) <= 120 for t in trailing):
            return True
    return False


def _compact_older_read_observations(
    messages: List[Dict[str, str]],
    keep_recent_msgs: int = 4,
) -> List[Dict[str, str]]:
    """
    Ko'p faylli batch-tekshiruvda eski `read_file` kuzatuvlarini ixchamlashtiradi,
    shunda 10+ fayl o'qilganda ham `n_ctx=8192` kontekst oynasi to'lib ketmaydi.
    """
    if len(messages) <= keep_recent_msgs + 2:
        return messages
    cutoff = len(messages) - keep_recent_msgs
    compacted: List[Dict[str, str]] = []
    read_tag_re = re.compile(
        r'(<tool_response\s+name="read_file"[^>]*>)\s*([\s\S]*?)\s*(</tool_response>)',
        re.IGNORECASE,
    )

    def _shrink_read_obs(m: re.Match) -> str:
        open_tag, body, close_tag = m.group(1), m.group(2), m.group(3)
        if len(body) <= 220 or "oldingi o'qilgan fayl ixchamlashtirildi" in body:
            return m.group(0)
        first_line = next((ln.strip() for ln in body.splitlines() if ln.strip()), "[fayl]")
        return f"{open_tag}\n{first_line} | [oldingi o'qilgan fayl ixchamlashtirildi]\n{close_tag}"

    for idx, msg in enumerate(messages):
        if 1 <= idx < cutoff and msg.get("role") == "user" and 'name="read_file"' in str(msg.get("content") or ""):
            new_content = read_tag_re.sub(_shrink_read_obs, str(msg.get("content") or ""))
            compacted.append({**msg, "content": new_content})
        else:
            compacted.append(msg)
    return compacted


def _phase_for_tool_name(tool_name: str) -> str:
    t_low = (tool_name or "").strip().lower()
    if t_low in ("run_terminal", "run_check", "terminal", "verify_project", "check_syntax", "run_ephemeral_code"):
        return "verifying"
    if t_low in ("delete_file", "delete_folder"):
        return "deleting"
    if t_low in (
        "list_files", "read_file", "search_in_files", "get_file_outline",
        "read_preview_errors", "inspect_environment", "search_chat_history", "web_search_ephemeral",
    ):
        return "routing"
    return "workspace_action"


def build_agent_tool_manifest(
    *,
    allow_file_mutations: bool = True,
    ephemeral_search_enabled: bool = True,
    user_intent_anchor: str = "",
    batch_verify_mode: bool = False,
    empty_workspace: bool = False,
    tool_scope: str = "virtual_workspace",
) -> str:
    """
    Ixcham sandboxed agent vositalari manifesti.
    KV-Cache prefiksini (`messages[0]` statik System Prompt) 100% saqlab qolish uchun
    `run_react_agent_loop` ushbu manifestni oxirgi `user` xabariga biriktiradi.
    """
    anchor_clean = re.sub(r"\s+", " ", (user_intent_anchor or "").strip())[:420]
    anchor_rule = (
        f'- [FOYDALANUVCHI MAQSADI — CHETGA CHIQMA]: "{anchor_clean}"\n'
        if anchor_clean
        else "- [FOYDALANUVCHI MAQSADI — CHETGA CHIQMA]: Oxirgi foydalanuvchi xabaridagi aniq so'rov va chegaradan aslo chetga chiqma.\n"
    )
    if not allow_file_mutations:
        if tool_scope == "chat_memory":
            return (
                "[SUHBAT TARIXI QIDIRUV VOSITASI]\n"
                "Sizda joriy suhbat va bog'langan loyiha tarixidan eski xabarlar, qarorlar va muammolarni qidirish uchun real READ-ONLY vosita FAOL:\n"
                "- `search_chat_history`(query, limit?) — ruxsat etilgan suhbat tarixidan (sana, sessiya va loyiha metadatalari bilan) qidirish\n"
                "- `finish_task`(summary) — qidiruv natijasiga asoslangan yakuniy javob\n"
                "Vosita chaqirish formati:\n"
                '<tool_call>{"name": "search_chat_history", "arguments": {"query": "kalit so\'z", "limit": 5}}</tool_call>\n'
                "Qoidalar: oldingi xabar/qarorni aniq eslamasang avval `search_chat_history` chaqir; topilmagan ma'lumotni aslo o'ylab topma, topilmaganini rostgo'y ayt.\n"
                + anchor_rule
            )
        scope_label = (
            "HOST REPO (Murod Studio kod bazasi — FAQAT O'QISH, ruxsat berilgan)"
            if tool_scope == "host_repo"
            else "VIRTUAL WORKSPACE (Loyiha ish muhiti — FAQAT O'QISH)"
        )
        term_cmds = (
            "ls|tree|find|grep|cat|head|tail|wc|pwd|env"
            if tool_scope == "host_repo"
            else "ls|tree|find|grep|cat|head|tail|wc|check|env"
        )
        return (
            "[SANDBOXED AGENT VOSITALARI]\n"
            f"Real READ-ONLY vositalar FAOL — Muhit: {scope_label}.\n"
            "Siz loyiha fayllarini HAQIQATDAN O'QISHINGIZ va QIDIRISHINGIZ MUMKIN. 'Loyihaga kirishim yo'q' demang — avval vosita chaqiring!\n"
            "- Ruxsat etilgan vositalar (FAQAT O'QISH):\n"
            "  1) `list_files` — fayllar va qatorlar ro'yxati\n"
            "  2) `read_file`(path, start_line?, end_line?) — faylni qator raqami bilan o'qish\n"
            "  3) `search_in_files`(query, path_filter?) — barcha fayllardan matn/funksiya qidirish\n"
            "  4) `get_file_outline`(path) — fayldagi klass/funksiya/simvollar xaritasi\n"
            "  5) `inspect_environment` — muhit va struktura xaritasi\n"
            f"  6) `run_terminal`(command: {term_cmds}) — xavfsiz read-only terminal buyruqlari\n"
            "  7) `read_preview_errors` — preview/konsol xatolarini ko'rish\n"
            "  8) `search_chat_history`(query, limit?) — ruxsat etilgan eski suhbatlar, qarorlar va muammolardan qidirish\n"
            "  9) `finish_task`(summary) — tahlil yakunlangach aniq xulosa berish\n"
            "- [READ-ONLY]: Fayl yozish, o'chirish, tahrirlash va o'zboshimcha kod ijrosi BLOKLANGAN.\n"
            "Vosita chaqirish formati (har qadamda aniq JSON yoki XML):\n"
            '<tool_call>{"name": "list_files", "arguments": {}}</tool_call>\n'
            '<tool_call>{"name": "read_file", "arguments": {"path": "backend/app.py", "start_line": 1, "end_line": 120}}</tool_call>\n'
            '<tool_call>{"name": "search_in_files", "arguments": {"query": "chat_stream_completion"}}</tool_call>\n'
            '<tool_call>{"name": "search_chat_history", "arguments": {"query": "avvalgi qaror yoki muammo", "limit": 5}}</tool_call>\n'
            '<tool_call>{"name": "run_terminal", "arguments": {"command": "tree"}}</tool_call>\n'
            "Qoidalar: avval haqiqiy fayl/funksiya nomlarini yoki eski suhbat tarixini vositalar bilan tekshir, taxmin qilma, topilmagan ma'lumotni o'ylab topma, ma'lumot yetarli bo'lgach to'g'ridan-to'g'ri aniq tahlil javobini yoz.\n"
            + anchor_rule
        )
    mutation_spec = (
        "- Tahrir: `<file path=\"...\">...to'liq kod...</file>` (`write_or_patch_file`, `replace_lines`(path,start_line,end_line,content), `multi_edit`, `rename_file`, `delete_file`, `rollback_snapshot`) — yangi fayl uchun to'liq kodni `<file path=\"index.html\">...</file>` ichida yoz; mavjud faylni tahrirlaganda `<file path=\"app.js\"><<<<<<< SEARCH\\n...\\n=======\\n...\\n>>>>>>> REPLACE</file>` yoki qator raqamlari ma'lum bo'lsa `replace_lines` ishlat.\n"
    )
    empty_rule = (
        "- [ISH MUHITI BO'SH (0 ta fayl)]: Loyiha papkasi bo'sh. `list_files` yoki `read_file` ga qadam sarflamay, 1-qadamdayoq darhol `<file path=\"index.html\">...to'liq kod...</file>` (`write_or_patch_file`) bilan fayllarni yoz.\n"
        if (empty_workspace and allow_file_mutations)
        else ""
    )
    batch_rule = (
        "- [KO'P FAYLLI TEKSHIRUV]: Fayllarni `read_file` bilan birma-bir yoki guruhlab o'qib, har bir tekshiruv xulosasini darhol maqsadli hisobot fayliga `write_or_patch_file(mode='write'|'append')` bilan yozib bor.\n"
        if batch_verify_mode
        else ""
    )
    search_spec = " `web_search_ephemeral`(query)," if ephemeral_search_enabled else ""
    return (
        "[SANDBOXED AGENT VOSITALARI]\n"
        "Real sandbox va terminal vositalari FAOL:\n"
        "- O'qish/Tahlil: `list_files`, `read_file`(path,start_line,end_line), `search_in_files`(query), `get_file_outline`(path), `read_preview_errors`, `inspect_environment`, `search_chat_history`(query)."
        + search_spec
        + "\n"
        + mutation_spec
        + "- Ijro/Yakun: `run_terminal`(command: check|run <fayl>|sql <fayl>|test), `run_ephemeral_code`(language,code), `finish_task`(summary).\n"
        + "Fayl yozish asosiy formati (JSON-escape xatosiz xom artifakt):\n"
        + '<file path="index.html">\n<!DOCTYPE html>\n...\n</file>\n'
        + '<file path="app.js">\n<<<<<<< SEARCH\n...\n=======\n...\n>>>>>>> REPLACE\n</file>\n'
        + "Boshqa vositalar: `<tool name=\"read_file\" path=\"index.html\" />` yoki `<tool name=\"run_terminal\" command=\"check\" />`.\n"
        + "Qoidalar: rejani gapirib to'xtab qolmay darhol `<file path=\"...\">` yoz, bo'sh fayl yuborma, shablon maqtovsiz qisqa yakunla.\n"
        + empty_rule
        + batch_rule
        + anchor_rule
    )


def build_agent_system_prompt(
    base_system_prompt: str,
    user_intent_anchor: str = "",
    *,
    allow_file_mutations: bool = True,
    ephemeral_search_enabled: bool = True,
) -> str:
    """
    Asosiy system promptga Sandboxed ReAct vositalari va qat'iy User Intent Anchor qoidasini qo'shadi.
    Backward-compatible yordamchi funksiya; `run_react_agent_loop` KV-Cache prefiksini 100% saqlash
    uchun `messages[0]` ni o'zgartirmasdan `build_agent_tool_manifest` ni oxirgi `user` xabariga qo'shadi.
    """
    tools_spec = "\n\n" + build_agent_tool_manifest(
        allow_file_mutations=allow_file_mutations,
        ephemeral_search_enabled=ephemeral_search_enabled,
        user_intent_anchor=user_intent_anchor,
    )
    return base_system_prompt.rstrip() + tools_spec


def extract_fenced_files_for_toolset(
    reply_text: str,
    existing_files: Dict[str, str],
) -> List[Tuple[str, str, str]]:
    """
    Agar model `<tool_call>` o'rniga oddiy markdown kod bloklari (```js:app.js yoki ```patch:app.js)
    yozgan bo'lsa, ularni yagona `AgentToolset.write_or_patch_file` orqali qo'llash uchun ajratadi.
    Qaytaradi: [(path, mode, body), ...]
    """
    fence_re = re.compile(r"```([a-zA-Z0-9_\-\./: ]*)\n([\s\S]*?)(?:```|\Z)", re.MULTILINE)
    results: List[Tuple[str, str, str]] = []
    seen_order: Dict[str, int] = {}

    for fm in _FILE_ARTIFACT_BLOCK_RE.finditer(reply_text or ""):
        attr_str = fm.group(1) or ""
        body = (fm.group(2) or "").strip()
        if not body:
            continue
        attrs: Dict[str, str] = {}
        for am in _XML_ATTR_RE.finditer(attr_str):
            k = am.group(1).strip().lower()
            v = am.group(2) if am.group(2) is not None else (am.group(3) or "")
            attrs[k] = v.strip()
        f_path = normalize_project_filename(attrs.get("path") or attrs.get("file") or attrs.get("filename") or "")
        if not f_path:
            continue
        mode = "patch" if ("<<<<<<< SEARCH" in body and ">>>>>>> REPLACE" in body) else "write"
        if f_path in seen_order:
            results[seen_order[f_path]] = (f_path, mode, body)
        else:
            seen_order[f_path] = len(results)
            results.append((f_path, mode, body))

    for m in fence_re.finditer(reply_text or ""):
        header = (m.group(1) or "").strip()
        body = (m.group(2) or "").strip()
        if not body:
            continue
        low_header = header.lower()
        # JSON tool_call bloklarini (flat yoki nested) fayl deb olmaslik
        if low_header in ("tool_call", "json"):
            m_tool_hdr = re.search(r'"(?:name|tool)"\s*:\s*"([a-zA-Z0-9_-]+)"', body)
            if ('"arguments"' in body or '"args"' in body) and ('"name"' in body or '"tool"' in body):
                continue
            if m_tool_hdr and m_tool_hdr.group(1).strip().lower() in KNOWN_TOOL_NAMES:
                continue

        explicit_name: Optional[str] = None
        if ":" in header:
            explicit_name = normalize_project_filename(header.split(":", 1)[1].strip())
        elif "." in header:
            tokens = header.split()
            for tok in reversed(tokens):
                cand = normalize_project_filename(tok)
                if cand:
                    explicit_name = cand
                    break

        has_explicit_filename = bool(explicit_name)
        if not explicit_name:
            preceding = reply_text[max(0, m.start() - 220) : m.start()]
            explicit_name = extract_filename_from_context(preceding, body)
            has_explicit_filename = bool(explicit_name)

        if not explicit_name:
            lang_tok = low_header.split(":")[0].split()[0] if low_header else ""
            if lang_tok in ("html", "htm") and ("<" in body and ">" in body):
                explicit_name = "index.html"
            elif lang_tok == "css" and "{" in body and ":" in body:
                explicit_name = "style.css"
            elif lang_tok in ("js", "javascript"):
                explicit_name = "app.js"
            elif lang_tok in ("ts", "typescript"):
                explicit_name = "app.ts"
            elif lang_tok in ("jsx",):
                explicit_name = "App.jsx"
            elif lang_tok in ("tsx",):
                explicit_name = "App.tsx"
            elif lang_tok in ("py", "python"):
                explicit_name = "main.py"
            elif lang_tok in ("sql", "sqlite"):
                explicit_name = "query.sql"
            elif lang_tok in ("json",):
                explicit_name = "data.json"
            elif lang_tok in ("yaml", "yml"):
                explicit_name = "config.yaml"
            elif lang_tok in ("csv",):
                explicit_name = "data.csv"
            elif lang_tok in ("md", "markdown"):
                explicit_name = "README.md"

        if not explicit_name:
            continue

        is_patch = (
            low_header.startswith(("patch", "diff"))
            or ("<<<<<<< SEARCH" in body and ">>>>>>> REPLACE" in body)
        )
        mode = "patch" if (is_patch and explicit_name in existing_files) else "write"

        # Agar fayl nomi aniq ko'rsatilmagan bo'lsa va loyihada bu fayl allaqachon to'liq mavjud bo'lsa,
        # qisqa tushuntirish misoli butun loyiha faylini o'chirib yubormasligi kerak
        if (
            not has_explicit_filename
            and mode == "write"
            and explicit_name in existing_files
            and len((existing_files.get(explicit_name) or "").strip()) > 120
            and len(body.splitlines()) < 8
            and not any(tok in body for tok in ("document.", "window.", "<!DOCTYPE", "<html", "addEventListener"))
        ):
            continue

        if explicit_name in seen_order:
            results[seen_order[explicit_name]] = (explicit_name, mode, body)
        else:
            seen_order[explicit_name] = len(results)
            results.append((explicit_name, mode, body))

    return results


def is_ephemeral_code_execution_request(user_query: str) -> bool:
    """
    Foydalanuvchi kodni real sandbox/terminalda ishga tushirib aniq natija olishni
    (yoki muhitni tekshirishni) o'zbekcha yoki inglizcha so'raganini aniqlaydi.
    """
    q_low = (user_query or "").lower()
    if not q_low.strip():
        return False
    direct_cues = (
        "ishga tushirib natija", "ishlatib natijasini", "ishlatib natija",
        "ishga tushirib ber", "ishlatib ber", "ishlatib ko'r", "ishga tushir",
        "sandboxda ishlat", "sandboxda tekshir", "sandboxda bajar",
        "terminalda ishlat", "terminalda ishga tushir", "terminalda bajar",
        "kod bilan hisobla", "sql ni ishlat", "muhitni tekshir",
        "node versiya", "python versiya",
        "terminal/sandbox", "sandbox tool", "terminal tool",
        "using your terminal", "using terminal", "use terminal", "use the terminal",
        "in the sandbox", "in sandbox", "in terminal",
        "run the code", "run this code", "execute the code", "execute this code",
        "write and execute", "write and run", "must run the code", "must execute",
    )
    if any(k in q_low for k in direct_cues):
        return True
    # Inglizcha "execute a javascript/python/sql solution" kabi iboralar
    if re.search(r"\b(?:execute|run)\b.{0,40}\b(?:javascript|python|node|sql|typescript|script|solution)\b", q_low):
        return True
    return False


REACT_MAX_STEPS_BY_MODE: Dict[str, int] = {
    "fast": 0,
    "standard": 3,
    "think": 4,
}


def resolve_react_max_steps_for_mode(
    chat_run_mode: Optional[str],
    requested_max_steps: Optional[int] = None,
) -> int:
    """
    Phase 3 / 6-BOSQICH: ReAct ko'p qadamli sikl chegarasi (backend majburiy):
    - `fast`: 0 (ReAct ko'p qadamli sikli o'chiq, 0 qo'shimcha qadam)
    - `standard`: maksimal 3 qadam
    - `think`: maksimal 4 qadam
    """
    norm = (chat_run_mode or "").strip().lower()
    if norm in REACT_MAX_STEPS_BY_MODE:
        cap = REACT_MAX_STEPS_BY_MODE[norm]
        if cap <= 0:
            return 0
        if requested_max_steps is not None:
            return max(1, min(int(requested_max_steps), cap))
        return cap
    if requested_max_steps is not None:
        return max(1, min(int(requested_max_steps), 24))
    return 5


def _classify_consecutive_file_op(t_low: str, t_args: Optional[Dict[str, Any]]) -> Optional[Tuple[str, str]]:
    """Faylga o'qish yoki yozish amalini (`('read'|'write', norm_path)`) ko'rinishida aniqlaydi."""
    args = t_args or {}
    if t_low == "read_file":
        raw_p = str(args.get("path") or args.get("file") or args.get("filename") or "").strip()
        norm_p = normalize_project_filename(raw_p) or raw_p.lstrip("./")
        return ("read", norm_p) if norm_p else None
    if t_low in ("write_or_patch_file", "write_file", "edit_file", "patch_file", "replace_lines", "edit_lines", "patch_lines", "multi_edit", "multi_patch"):
        raw_p = str(args.get("path") or args.get("file") or args.get("filename") or "").strip()
        norm_p = normalize_project_filename(raw_p) or raw_p.lstrip("./")
        return ("write", norm_p) if norm_p else None
    return None


def should_use_react_agent(
    *,
    is_project_code_task: bool,
    has_live_workspace: bool,
    has_terminal_context: bool,
    user_query: str,
    is_continue_last: bool,
    has_older_history: bool = False,
    is_standalone_code_problem: bool = False,
    is_staged_sequence_req: bool = False,
    is_question_only: bool = False,
    has_preview_errors: bool = False,
    is_workspace_continue: bool = False,
    has_nonempty_files: bool = False,
    chat_run_mode: Optional[str] = None,
) -> bool:
    """
    Loyiha/fayl tahriri, terminal yoki preview xatosini tuzatish, kodni real ishlatib natija
    chiqarish (Python/JS/TS/SQL), muhitni tekshirish yoki uzoq tarixdan qidirishda Sandboxed ReAct Agent yoqiladi.
    `fast` rejimida ko'p qadamli ReAct sikli to'liq o'chiriladi (0 qo'shimcha qadam).
    Oddiy suhbat, nazariy savol yoki tafsilotsiz umumiy so'rovda tezkor javob / aniqlashtirish beriladi.
    """
    if (chat_run_mode or "").strip().lower() == "fast":
        return False
    if is_continue_last and not is_workspace_continue:
        return False

    q_low = (user_query or "").lower()
    explicit_ephemeral_tool_cue = is_ephemeral_code_execution_request(user_query)

    if is_question_only:
        # Read-only rejimda ham agar ochiq loyiha/xatolar bo'lsa yoki ishga tushirib/tekshirib berish so'ralsa
        # agentni read-only vositalar (`allow_file_mutations=False`) bilan yoqamiz.
        if has_live_workspace or has_preview_errors or has_terminal_context or explicit_ephemeral_tool_cue:
            return True
        return False

    if is_staged_sequence_req and not has_terminal_context:
        return False

    if (
        not is_workspace_continue
        and not has_terminal_context
        and not has_preview_errors
        and not explicit_ephemeral_tool_cue
    ):
        from pipeline_router import is_underspecified_creation_request
        if is_underspecified_creation_request(user_query, has_nonempty_files=has_nonempty_files):
            return False

    explicit_workspace_cue = any(
        k in q_low
        for k in (
            "index.html", "style.css", "app.js", "app.ts", "main.py", "package.json",
            ".sql", ".csv", ".json", ".yaml", ".svg",
            "loyiha", "fayl", "preview", "terminal", "snapshot", "orqaga qaytar",
            "rollback", "ko'chir", "kochir", "papka", "workspace", "test qil", "unit test",
            "portfolio", "vizitka", "menyu", "sahifa", "karta", "galereya", "blog",
            "landing", "sayt", "dizayn", "interfeys",
        )
    ) or bool(re.search(r"\b(?:veb|web|html|css|ui)\b", q_low))

    if is_workspace_continue:
        return True
    if explicit_ephemeral_tool_cue:
        return True
    if has_preview_errors and has_live_workspace:
        return True
    if is_standalone_code_problem and not explicit_workspace_cue and not has_terminal_context:
        return False
    if has_terminal_context and has_live_workspace:
        return True
    if is_project_code_task:
        return True
    if explicit_workspace_cue:
        return True
    if has_live_workspace:
        has_math_word_cue = (
            bool(re.search(r"\d", q_low))
            and any(
                k in q_low
                for k in (
                    "so'm", "som", "tenglama", "hisobla", "yech", "necha", "qancha",
                    "foiz", "%", "marta", "yig'indi", "yigindi", "qoldi", "ehtimol",
                )
            )
            and not any(
                ui in q_low
                for ui in (
                    "rang", "tugma", "forma", "sarlavha", "kart", "menyu", "header",
                    "footer", "css", "html", "js", "kod", "div", "section", "modal",
                    "stil", "fon", "rasm", "jadval", "input", "button",
                )
            )
        )
        if has_math_word_cue:
            return False
        return True
    if has_older_history and any(
        k in q_low
        for k in (
            "esingdami", "eslaysanmi", "avval nima", "avvalgi qaror", "oldingi suhbat",
            "boshida nima", "oldin aytgan", "boyagi", "eslatib",
        )
    ):
        return True
    return False


def _extract_first_runnable_fenced_code(reply_text: str) -> Optional[Tuple[str, str]]:
    """Standalone execution so'rovida model yozgan birinchi bajariladigan kod blokini (lang, code) ajratadi."""
    fence_re = re.compile(r"```([a-zA-Z0-9_\-\./: ]*)\n([\s\S]*?)(?:```|\Z)", re.MULTILINE)
    lang_map = {
        "js": "javascript", "javascript": "javascript", "mjs": "javascript", "cjs": "javascript", "node": "javascript",
        "ts": "typescript", "typescript": "typescript",
        "py": "python", "python": "python",
        "sql": "sql", "sqlite": "sql",
    }
    for m in fence_re.finditer(reply_text or ""):
        header = (m.group(1) or "").strip().lower()
        body = (m.group(2) or "").strip()
        if not body or len(body) < 8:
            continue
        tok = header.split(":")[0].split()[0] if header else ""
        if tok in lang_map:
            return lang_map[tok], body
    for tc in _parse_xml_tool_blocks(reply_text or ""):
        if tc.get("name") == "run_ephemeral_code":
            args = tc.get("arguments") or {}
            t_lang = str(args.get("language") or "javascript").strip().lower()
            t_code = str(args.get("code") or "").strip()
            if t_code:
                return lang_map.get(t_lang, t_lang), t_code
    return None


def run_react_agent_loop(
    *,
    llm_generate_fn: Callable[[List[Dict[str, str]], int, float], Tuple[str, str]],
    base_messages: List[Dict[str, str]],
    toolset: Any,
    user_intent_anchor: str,
    max_steps: int = 5,
    step_max_tokens: int = 1600,
    base_temp: float = 0.32,
    is_cancelled_fn: Optional[Callable[[], bool]] = None,
    on_persist_workspace: Optional[Callable[[Dict[str, str]], Dict[str, Any]]] = None,
    ephemeral_search_enabled: bool = True,
    ephemeral_exec_mode: bool = False,
    batch_verify_mode: bool = False,
    chat_run_mode: Optional[str] = None,
    permission_manager: Optional[Any] = None,
    session_id: str = "",
    tool_scope: str = "virtual_workspace",
) -> Generator[Dict[str, Any], None, Dict[str, Any]]:
    """
    Cheklangan qadamli Sandboxed ReAct sikli (generator).
    Har bir qadamda SSE uchun strukturalangan eventlar yield qiladi:
      - {"type": "agent_step", "step": int, "tool": str, "args": dict, "status": "running"|"done"|"error", "output": str}
      - {"type": "permission_required", "approval": {...}}
      - {"type": "project_updated", "project": ..., "verification": ...}
      - {"type": "token", "text": ...}
    Yakunida {"final_text": str, "finish_reason": str, "steps": list, "mutated": bool, "diagnostics": list} qaytaradi.
    """
    messages: List[Dict[str, str]] = [dict(m) for m in base_messages]
    # 4-Qonun (KV-Cache barqarorligi): `messages[0]` (STATIC_LAYER1_SYSTEM_PROMPT) HECH QACHON
    # o'zgartirilmaydi! Chat <-> Loyiha o'tishlarida LlamaRAMCache 100% prefix-hit saqlab qolishi
    # uchun agent vositalari manifesti va foydalanuvchi maqsadi faqat oxirgi `user` xabariga qo'shiladi.
    if not messages or messages[0].get("role") != "system":
        from pipeline_router import STATIC_LAYER1_SYSTEM_PROMPT
        messages.insert(0, {"role": "system", "content": STATIC_LAYER1_SYSTEM_PROMPT})

    if tool_scope in ("host_repo", "chat_memory"):
        is_empty_workspace = False
    else:
        real_nonempty_files = [
            fn for fn, body in toolset.sandbox.files.items()
            if isinstance(body, str) and body.strip() and "Loyiha karkasi tayyor" not in body
        ]
        is_empty_workspace = len(real_nonempty_files) == 0
    requested_files = _extract_requested_filenames(user_intent_anchor)

    anchor_clean_u = re.sub(r"\s+", " ", (user_intent_anchor or "").strip())[:320]
    tool_manifest_block = build_agent_tool_manifest(
        allow_file_mutations=toolset.allow_file_mutations,
        ephemeral_search_enabled=ephemeral_search_enabled,
        user_intent_anchor=anchor_clean_u,
        batch_verify_mode=batch_verify_mode,
        empty_workspace=is_empty_workspace,
        tool_scope=tool_scope,
    )
    injected_user_turn = False
    for idx_m in range(len(messages) - 1, -1, -1):
        if messages[idx_m].get("role") == "user":
            cur_u = messages[idx_m]["content"].rstrip()
            if "[SANDBOXED AGENT VOSITALARI]" not in cur_u and "[SUHBAT TARIXI QIDIRUV VOSITASI]" not in cur_u:
                cur_u = cur_u + "\n\n" + tool_manifest_block
            if anchor_clean_u and "[FOYDALANUVCHI MAQSADI:" not in cur_u:
                cur_u = cur_u + f'\n[FOYDALANUVCHI MAQSADI: "{anchor_clean_u}"]'
            messages[idx_m]["content"] = cur_u
            injected_user_turn = True
            break
    if not injected_user_turn:
        messages.append({"role": "user", "content": tool_manifest_block})

    seen_call_sigs: Dict[str, int] = {}
    seen_files: set = (
        set()
        if tool_scope in ("host_repo", "chat_memory")
        else _detect_seen_files_in_messages(base_messages, toolset.sandbox.files)
    )
    last_file_op: Optional[Tuple[str, str]] = None
    consecutive_rejections = 0
    executed_steps: List[Dict[str, Any]] = []
    final_text = ""
    first_verified_code_reply = ""
    finish_reason = "stop"
    max_steps_bounded = resolve_react_max_steps_for_mode(chat_run_mode, requested_max_steps=max_steps)
    # 6-BOSQICH: `fast` rejimida ko'p qadamli ReAct sikli o'chiq (0 qo'shimcha qadam) — bitta tezkor javob qaytariladi.
    if max_steps_bounded <= 0:
        if is_cancelled_fn and is_cancelled_fn():
            return {
                "final_text": "",
                "finish_reason": "cancelled",
                "steps": [],
                "mutated": False,
                "diagnostics": [],
            }
        direct_messages: List[Dict[str, str]] = [dict(m) for m in base_messages]
        if not direct_messages or direct_messages[0].get("role") != "system":
            from pipeline_router import STATIC_LAYER1_SYSTEM_PROMPT
            direct_messages.insert(0, {"role": "system", "content": STATIC_LAYER1_SYSTEM_PROMPT})
        step_text, step_reason = llm_generate_fn(direct_messages, step_max_tokens, base_temp)
        direct_clean = strip_tool_call_tags(step_text or "").strip()
        if direct_clean and (step_reason or "stop") != "cancelled":
            yield {"type": "token", "text": direct_clean}
        return {
            "final_text": direct_clean,
            "finish_reason": step_reason or "stop",
            "steps": [],
            "mutated": False,
            "diagnostics": [],
        }
    max_calls_per_step = 6 if batch_verify_mode else 4
    needs_final_check = False
    forced_tool_retries = 0
    self_heal_attempts = 0
    pending_unpersisted_mutation = False

    for step_idx in range(1, max_steps_bounded + 1):
        if is_cancelled_fn and is_cancelled_fn():
            finish_reason = "cancelled"
            break

        if batch_verify_mode and len(messages) > 6:
            messages = _compact_older_read_observations(messages, keep_recent_msgs=4)

        yield {"type": "phase", "phase": "thinking"}
        step_text, step_reason = llm_generate_fn(messages, step_max_tokens, base_temp)
        finish_reason = step_reason or "stop"
        if finish_reason == "cancelled" or (is_cancelled_fn and is_cancelled_fn()):
            finish_reason = "cancelled"
            break

        # Think rejimida model <think>...</think> chiqargan bo'lsa, tool parserga xalaqit bermasligi uchun ajratamiz
        step_text_for_tools = re.sub(r"<think>[\s\S]*?</think>", "", step_text or "", flags=re.IGNORECASE).strip()
        tool_calls = parse_tool_calls(step_text_for_tools)

        # 1-HOLAT: Model native <tool_call> ishlatdi
        if tool_calls:
            yield {"type": "phase", "phase": _phase_for_tool_name(tool_calls[0]["name"])}
            messages.append({"role": "assistant", "content": step_text_for_tools})
            tool_responses: List[str] = []
            task_finished = False
            break_loop = False
            mutated_in_step = False

            for call in tool_calls[:max_calls_per_step]:
                if is_cancelled_fn and is_cancelled_fn():
                    finish_reason = "cancelled"
                    break
                t_name = call["name"]
                t_low = t_name.lower()
                t_args = call["arguments"]

                # PHASE 3: Backend-majburiy schema validatsiyasi va server-enforced permission tekshiruvi
                if permission_manager is not None:
                    perm = permission_manager.evaluate_tool_call(
                        session_id=session_id,
                        scope=tool_scope,
                        tool_name=t_name,
                        arguments=t_args,
                        allow_file_mutations=bool(toolset.allow_file_mutations),
                        allow_code_execution=bool(ephemeral_exec_mode),
                    )
                    if not perm["allowed"]:
                        deny_msg = str(perm.get("reason") or "Ruxsat rad etildi.")
                        step_rec = {
                            "step": step_idx,
                            "tool": perm.get("canonical_name") or t_name,
                            "args_preview": _preview_args(t_args if isinstance(t_args, dict) else {}),
                            "status": "error",
                            "ok": False,
                            "output": deny_msg,
                            "permission_decision": perm.get("decision"),
                        }
                        executed_steps.append(step_rec)
                        yield {"type": "agent_step", **step_rec}
                        if perm.get("decision") == "permission_required" and perm.get("approval"):
                            yield {"type": "permission_required", "approval": perm["approval"]}
                        tool_responses.append(
                            f"<tool_response name=\"{t_name}\" ok=\"false\">\n{deny_msg}\n</tool_response>"
                        )
                        consecutive_rejections += 1
                        continue
                    t_name = str(perm["canonical_name"])
                    t_low = t_name.lower()
                    t_args = dict(perm["arguments"])
                else:
                    # 1-QOIDAGA QAT'IY AMAL: workspace_read rejimida yozish/o'chirish/ko'chirish vositalarini bloklash
                    if not toolset.allow_file_mutations and t_low in _MUTATING_TOOL_NAMES:
                        ro_msg = (
                            "READ-ONLY BLOK: `workspace_read` rejimida faqat o'qish, ro'yxat va tekshirish "
                            "vositalariga ruxsat beriladi; fayl yozish, tahrirlash yoki o'chirish taqiqlangan."
                        )
                        step_rec = {
                            "step": step_idx,
                            "tool": t_name,
                            "args_preview": _preview_args(t_args),
                            "status": "error",
                            "ok": False,
                            "output": ro_msg,
                        }
                        executed_steps.append(step_rec)
                        yield {"type": "agent_step", **step_rec}
                        tool_responses.append(f"<tool_response name=\"{t_name}\" ok=\"false\">\n{ro_msg}\n</tool_response>")
                        consecutive_rejections += 1
                        continue

                sig = _call_signature(t_name, t_args)
                seen_call_sigs[sig] = seen_call_sigs.get(sig, 0) + 1

                # Loop-breaker: aynan bir xil tool chaqiruvini takrorlashdan himoya
                if seen_call_sigs[sig] >= 2 and t_low != "finish_task":
                    dup_msg = (
                        f"LOOP HIMOYASI: `{t_name}` aynan bir xil argumentlar bilan qayta chaqirildi va to'xtatildi. "
                        "Boshqa amal bajaring (masalan `read_file` yoki aniq tuzatish) yoki `finish_task` bilan yakunlang."
                    )
                    step_rec = {
                        "step": step_idx,
                        "tool": t_name,
                        "args_preview": _preview_args(t_args),
                        "status": "error",
                        "ok": False,
                        "output": dup_msg,
                        "internal_loop_guard": True,
                    }
                    executed_steps.append(step_rec)
                    yield {"type": "agent_step", **step_rec}
                    tool_responses.append(f"<tool_response name=\"{t_name}\">\n{dup_msg}\n</tool_response>")
                    consecutive_rejections += 1
                    break_loop = True
                    break

                # 6-BOSQICH: Bir xil faylni ketma-ket qayta o'qish yoki qayta yozishni bloklash
                cur_file_op = _classify_consecutive_file_op(t_low, t_args)
                if cur_file_op is not None and last_file_op == cur_file_op:
                    op_uz = "o'qish" if cur_file_op[0] == "read" else "yozish"
                    consec_msg = (
                        f"KETMA-KET TAKROR BLOKI: '{cur_file_op[1]}' faylini ketma-ket qayta {op_uz} taqiqlangan. "
                        "Boshqa fayl bilan ishlang, tekshiruv bajaring yoki `finish_task` bilan yakunlang."
                    )
                    step_rec = {
                        "step": step_idx,
                        "tool": t_name,
                        "args_preview": _preview_args(t_args),
                        "status": "error",
                        "ok": False,
                        "output": consec_msg,
                        "internal_loop_guard": True,
                    }
                    executed_steps.append(step_rec)
                    yield {"type": "agent_step", **step_rec}
                    tool_responses.append(f"<tool_response name=\"{t_name}\" ok=\"false\">\n{consec_msg}\n</tool_response>")
                    consecutive_rejections += 1
                    if consecutive_rejections >= 2:
                        break_loop = True
                        break
                    continue

                # MAJBURIY ZANJIR (O'QISH -> PATCH): mavjud fayl hali o'qilmagan bo'lsa,
                # to'liq `write` bilan ustidan yozishdan oldin mazmunini o'qib ko'rsatamiz va `patch` talab qilamiz.
                if t_low in ("write_or_patch_file", "write_file", "edit_file", "patch_file", "multi_edit", "multi_patch"):
                    raw_target = str((t_args or {}).get("path") or (t_args or {}).get("file") or "")
                    norm_target = normalize_project_filename(raw_target) or raw_target.strip().lstrip("./")
                    req_mode = str(
                        (t_args or {}).get("mode")
                        or ("patch" if t_low in ("edit_file", "patch_file", "multi_edit", "multi_patch") or (t_args or {}).get("search") else "write")
                    ).lower()
                    existing_target = toolset.sandbox.files.get(norm_target)
                    existing_stripped = (existing_target or "").strip()
                    is_trivial_stub = (
                        len(existing_stripped) < 100
                        or "loyiha karkasi tayyor" in existing_stripped.lower()
                    )
                    if (
                        norm_target
                        and existing_target is not None
                        and not is_trivial_stub
                        and norm_target not in seen_files
                    ):
                        auto_read = toolset.read_file(norm_target)
                        seen_files.add(norm_target)
                        if req_mode == "write":
                            r_out = str(auto_read.get("output") or "")[:1400]
                            guard_msg = (
                                f"AVVAL O'QISH SHART: '{norm_target}' mavjud fayl va uning mazmuni hali o'qilmagan edi. "
                                "Butun faylni `write` qilish o'rniga quyidagi qatorlarni ko'rib, "
                                "`write_or_patch_file(mode='patch')` bilan faqat o'zgargan qismni yangilang:\n"
                                + r_out
                            )
                            step_rec = {
                                "step": step_idx,
                                "tool": t_name,
                                "args_preview": _preview_args(t_args),
                                "status": "error",
                                "ok": False,
                                "output": guard_msg[:500],
                            }
                            executed_steps.append(step_rec)
                            yield {"type": "agent_step", **step_rec}
                            tool_responses.append(f"<tool_response name=\"{t_name}\" ok=\"false\">\n{guard_msg[:1800]}\n</tool_response>")
                            continue

                yield {
                    "type": "agent_step",
                    "step": step_idx,
                    "tool": t_name,
                    "args_preview": _preview_args(t_args),
                    "status": "running",
                    "ok": True,
                    "output": "",
                }

                res = toolset.execute(t_name, t_args)
                ok_flag = bool(res.get("ok"))
                out_text = str(res.get("output") or res.get("error") or "").strip()

                if ok_flag and t_low == "read_file":
                    read_p = str(res.get("path") or (t_args or {}).get("path") or "")
                    if read_p:
                        seen_files.add(read_p)

                # Patch mos kelmasa, xato bilan birga faylning tegishli qatorlarini aniq ko'rsatamiz
                if not ok_flag and res.get("rejected_reason") == "search_not_found":
                    raw_p = str((t_args or {}).get("path") or (t_args or {}).get("file") or "")
                    norm_p = normalize_project_filename(raw_p) or raw_p.strip().lstrip("./")
                    existing_body = toolset.sandbox.files.get(norm_p)
                    if isinstance(existing_body, str) and existing_body.strip():
                        seen_files.add(norm_p)
                        s_hint = str((t_args or {}).get("search") or (t_args or {}).get("content") or "")
                        rel_lines = extract_relevant_file_lines(existing_body, s_hint)
                        if rel_lines and rel_lines not in out_text:
                            out_text = f"{out_text}\n\nTegishli qatorlar ({norm_p}):\n{rel_lines}"

                step_rec = {
                    "step": step_idx,
                    "tool": t_name,
                    "args_preview": _preview_args(t_args),
                    "status": "done" if ok_flag else "error",
                    "ok": ok_flag,
                    "output": out_text[:500],
                }
                executed_steps.append(step_rec)
                yield {"type": "agent_step", **step_rec}

                if t_low in ("run_terminal", "run_check", "terminal"):
                    cmd_low = str((t_args or {}).get("command") or (t_args or {}).get("cmd") or "").strip().lower()
                    if cmd_low in ("", "check", "verify", "lint"):
                        needs_final_check = False

                if ok_flag and t_low in ("rollback_snapshot", "restore_snapshot", "rollback"):
                    consecutive_rejections = 0
                    needs_final_check = False
                    pending_unpersisted_mutation = False
                    restored_proj = res.get("restored_project")
                    if isinstance(restored_proj, dict):
                        yield {
                            "type": "project_updated",
                            "project": restored_proj,
                            "verification": restored_proj.get("verification"),
                        }
                elif ok_flag and t_low in (
                    "write_or_patch_file", "write_file", "edit_file", "patch_file",
                    "replace_lines", "edit_lines", "patch_lines",
                    "multi_edit", "multi_patch", "rename_file", "move_file", "delete_file",
                ):
                    consecutive_rejections = 0
                    needs_final_check = True
                    mutated_in_step = True
                    pending_unpersisted_mutation = True
                    mut_path = str(res.get("path") or res.get("new_path") or "")
                    if mut_path:
                        seen_files.add(mut_path)
                elif not ok_flag:
                    consecutive_rejections += 1
                else:
                    consecutive_rejections = 0

                if ok_flag and cur_file_op is not None:
                    last_file_op = cur_file_op
                elif cur_file_op is None:
                    last_file_op = None

                if res.get("finished"):
                    task_finished = True
                    final_text = strip_tool_call_tags(str(res.get("summary") or "").strip()) or strip_tool_call_tags(step_text)
                    break

                tool_responses.append(
                    f"<tool_response name=\"{t_name}\" ok=\"{str(ok_flag).lower()}\">\n{out_text[:1800]}\n</tool_response>"
                )

                if consecutive_rejections >= 3:
                    tool_responses.append(
                        "<tool_response name=\"system\">\nKetma-ket 3 ta rad etilgan amal aniqlandi. "
                        "Endi takrorlamasdan mavjud holatni foydalanuvchiga aniq tushuntiring.\n</tool_response>"
                    )
                    break_loop = True
                    break

            if finish_reason == "cancelled" or (is_cancelled_fn and is_cancelled_fn()):
                finish_reason = "cancelled"
                break

            if task_finished:
                if pending_unpersisted_mutation and on_persist_workspace:
                    persisted = on_persist_workspace(dict(toolset.sandbox.files))
                    pending_unpersisted_mutation = False
                    if persisted:
                        yield {
                            "type": "project_updated",
                            "project": persisted,
                            "verification": persisted.get("verification"),
                        }
                break

            # 3-BOSQICH (Avto-Tekshiruv va Chegaralangan Self-Heal — max 2 urinish):
            # Har bir yozish/patch amalidan so'ng HTML onclick + node --check + Python py_compile +
            # HTML lokal src/href tekshiruvi ishlaydi. Xato topilsa, foydalanuvchiga singan holatni
            # chiqarmasdan (replace_text="" va project_updated ni kechiktirib) ko'pi bilan 2 marta ichki tuzatiladi.
            has_unread_workspace_files = bool(
                batch_verify_mode
                and any(
                    fn not in seen_files and fn not in toolset.mutated_paths
                    for fn in toolset.sandbox.files
                )
            )
            missing_requested_files = [
                fn for fn in requested_files
                if fn not in toolset.sandbox.files or not str(toolset.sandbox.files.get(fn) or "").strip()
            ]
            only_writes_in_step = (
                not break_loop
                and consecutive_rejections == 0
                and not has_unread_workspace_files
                and not missing_requested_files
                and all(
                    c["name"].lower() in (
                        "write_or_patch_file", "write_file", "edit_file", "patch_file",
                        "replace_lines", "edit_lines", "patch_lines",
                        "multi_edit", "multi_patch",
                    )
                    for c in tool_calls[:max_calls_per_step]
                )
            )
            if mutated_in_step and needs_final_check and not break_loop and not (is_cancelled_fn and is_cancelled_fn()):
                # 3-qadam (Reading): Yozilgan/patch qilingan faylni darhol tezkor qayta o'qish
                step_mutated_targets = [
                    str((c.get("arguments") or {}).get("path") or "").strip()
                    for c in tool_calls[:max_calls_per_step]
                    if c["name"].lower() in (
                        "write_or_patch_file", "write_file", "edit_file", "patch_file",
                        "replace_lines", "edit_lines", "patch_lines",
                    )
                ]
                for rr_step in _build_post_edit_reread_steps(toolset, step_mutated_targets, step_idx):
                    executed_steps.append(rr_step)
                    yield {"type": "agent_step", **rr_step}

                only_report_docs_mutated = bool(
                    batch_verify_mode
                    and step_mutated_targets
                    and all(p.lower().endswith((".md", ".txt")) for p in step_mutated_targets)
                    and all(p.lower().endswith((".md", ".txt")) for p in toolset.mutated_paths)
                )
                if only_report_docs_mutated:
                    needs_final_check = False
                    if pending_unpersisted_mutation and on_persist_workspace:
                        persisted = on_persist_workspace(dict(toolset.sandbox.files))
                        pending_unpersisted_mutation = False
                        if persisted:
                            yield {
                                "type": "project_updated",
                                "project": persisted,
                                "verification": persisted.get("verification"),
                            }
                else:
                    # 4-qadam (Checking): Terminal orqali haqiqiy sintaksis tekshiruvi
                    yield {"type": "phase", "phase": "verifying"}
                    fast_chk, fast_errs = _run_post_write_auto_check(toolset)
                    if missing_requested_files and fast_errs:
                        fast_errs = [
                            d for d in fast_errs
                            if not (
                                d.get("source") == "ASSET"
                                and any(mf in str(d.get("message") or "") for mf in missing_requested_files)
                            )
                        ]
                    fast_chk_step = {
                        "step": step_idx,
                        "tool": "run_terminal",
                        "args_preview": "check",
                        "status": "done" if not fast_errs else "error",
                        "ok": not fast_errs,
                        "output": str(fast_chk.get("output") or "")[:400],
                        **({"error_message": _format_one_line_check_error(fast_errs)} if fast_errs else {}),
                    }
                    executed_steps.append(fast_chk_step)
                    yield {"type": "agent_step", **fast_chk_step}
                    if not fast_errs:
                        needs_final_check = False
                        if pending_unpersisted_mutation and on_persist_workspace:
                            persisted = on_persist_workspace(dict(toolset.sandbox.files))
                            pending_unpersisted_mutation = False
                            if persisted:
                                yield {
                                    "type": "project_updated",
                                    "project": persisted,
                                    "verification": persisted.get("verification"),
                                }
                        if only_writes_in_step:
                            prose_only = strip_tool_call_tags(step_text)
                            file_stats = [
                                f"{p} ({len(str(toolset.sandbox.files.get(p) or '').splitlines())} qator)"
                                for p in toolset.mutated_paths
                            ]
                            final_text = prose_only or (
                                f"Loyiha fayllari ({', '.join(file_stats or toolset.mutated_paths)}) yangilandi va avtomatik tekshiruvdan o'tdi."
                            )
                            break
                    else:
                        # Singan holatni foydalanuvchiga chiqarmaymiz — faqat aniq xato satrini modelga qaytaramiz
                        yield {"type": "replace_text", "text": ""}
                        err_lines_fast = [
                            f"[{d.get('source', 'CHECK')}] {d.get('file', '')}:{d.get('line', 1)} — {d.get('message', '')}"
                            for d in fast_errs[:6]
                        ]
                        if self_heal_attempts < MAX_SELF_HEAL_ATTEMPTS and step_idx < max_steps_bounded:
                            self_heal_attempts += 1
                            needs_final_check = True
                            last_file_op = None
                            tool_responses.append(
                                "<tool_response name=\"run_terminal\" ok=\"false\">\n"
                                + f"Avto-tekshiruv xato aniqladi (ichki self-heal {self_heal_attempts}/{MAX_SELF_HEAL_ATTEMPTS}, foydalanuvchiga chiqarilmadi):\n"
                                + "\n".join(f"- {e}" for e in err_lines_fast)
                                + "\nFaqat yuqoridagi aniq xato satrlarini `<file path=\"...\"><<<<<<< SEARCH...>>>>>>> REPLACE</file>` bilan tuzating."
                                + "\n</tool_response>"
                            )
                        else:
                            needs_final_check = False
                            pending_unpersisted_mutation = False
                            tool_responses.append(
                                "<tool_response name=\"run_terminal\" ok=\"false\">\n"
                                + f"Self-heal limiti ({MAX_SELF_HEAL_ATTEMPTS}/{MAX_SELF_HEAL_ATTEMPTS}) tugadi, quyidagi xatolar qoldi:\n"
                                + "\n".join(f"- {e}" for e in err_lines_fast)
                                + "\n</tool_response>"
                            )
                            final_text = (
                                f"Avto-tekshiruv {MAX_SELF_HEAL_ATTEMPTS} marta tuzatish urinishidan so'ng ham "
                                "quyidagi xatoni aniqladi, shu sabab singan holat saqlanmadi:\n"
                                + "\n".join(f"- {e}" for e in err_lines_fast)
                            )
                            break_loop = True
                            break
            elif pending_unpersisted_mutation and not needs_final_check and on_persist_workspace:
                persisted = on_persist_workspace(dict(toolset.sandbox.files))
                pending_unpersisted_mutation = False
                if persisted:
                    yield {
                        "type": "project_updated",
                        "project": persisted,
                        "verification": persisted.get("verification"),
                    }

            if break_loop and final_text:
                break

            missing_after_step = [
                fn for fn in requested_files
                if fn not in toolset.sandbox.files or not str(toolset.sandbox.files.get(fn) or "").strip()
            ]
            if missing_after_step and toolset.allow_file_mutations:
                extra_step_note = (
                    f"\n\n[QOLGAN FAYLLAR]: Hali quyidagi so'ralgan fayllar yozilmadi: {', '.join(missing_after_step)}. "
                    f"Reja yozib o'tirmasdan darhol `<file path=\"{missing_after_step[0]}\">...to'liq kod...</file>` bilan yoz."
                )
            elif is_empty_workspace and not toolset.files_mutated and toolset.allow_file_mutations:
                first_target = requested_files[0] if requested_files else "index.html"
                extra_step_note = (
                    f"\n\n[MUHIM]: Loyiha bo'sh. Boshqa o'qish amallarini takrorlamay, hoziroq "
                    f"`<file path=\"{first_target}\">...to'liq kod...</file>` bilan yozishni boshla."
                )
            elif not toolset.allow_file_mutations and step_idx == max_steps_bounded - 1:
                extra_step_note = (
                    f"\n\n[OXIRGI QADAM ESLATMASI — Foydalanuvchi maqsadi: \"{user_intent_anchor[:220]}\"]: "
                    "Keyingi qadam oxirgi qadam. Endi qo'shimcha vosita chaqirmasdan, yuqorida o'qilgan haqiqiy fayl "
                    "va funksiya nomlariga asoslanib to'liq va aniq yakuniy javobni yoz."
                )
            else:
                extra_step_note = (
                    f"\n\n[Eslatma — Foydalanuvchi maqsadi: \"{user_intent_anchor[:220]}\". "
                    "Xato qolmagan bo'lsa `finish_task` chaqirib qisqa javob ber.]"
                )
            messages.append({
                "role": "user",
                "content": "\n\n".join(tool_responses) + extra_step_note,
            })
            if break_loop or step_idx == max_steps_bounded:
                if is_cancelled_fn and is_cancelled_fn():
                    finish_reason = "cancelled"
                    break
                if (
                    not toolset.files_mutated
                    and consecutive_rejections > 0
                    and toolset.allow_file_mutations
                    and (_is_file_edit_intent(user_intent_anchor) or bool(requested_files))
                ):
                    yield {"type": "replace_text", "text": ""}
                    err_step = {
                        "step": step_idx,
                        "tool": "write_or_patch_file",
                        "args_preview": "0 bayt yozildi",
                        "status": "error",
                        "ui_status": "Error",
                        "ok": False,
                        "output": "Ish muhitiga hech qanday fayl yozilmadi (0 bayt).",
                        "error_message": "Ish muhitiga hech qanday fayl yozilmadi (0 bayt).",
                    }
                    executed_steps.append(err_step)
                    yield {"type": "agent_step", **err_step}
                    final_text = (
                        "⚠️ Ish muhitiga hech qanday fayl yozilmadi (0 bayt). "
                        "«Davom et» tugmasini bosing yoki so'rovni qayta yuboring."
                    )
                    break
                if step_idx < max_steps_bounded:
                    summary_text, sum_reason = llm_generate_fn(
                        messages + [
                            {
                                "role": "user",
                                "content": (
                                    f"Foydalanuvchi savoli: \"{user_intent_anchor[:220]}\"\n"
                                    "Takroriy vosita chaqiruvi to'xtatildi. "
                                    "Endi HECH QANDAY `<tool_call>` chaqirmasdan, faqat yuqoridagi mavjud "
                                    "natijalar asosida foydalanuvchiga toza, aniq o'zbekcha yakuniy javob yoz."
                                ),
                            }
                        ],
                        min(500, step_max_tokens),
                        0.3,
                    )
                    if sum_reason == "cancelled" or (is_cancelled_fn and is_cancelled_fn()):
                        finish_reason = "cancelled"
                        break
                    final_text = strip_tool_call_tags(summary_text)
                else:
                    final_text = strip_tool_call_tags(step_text)
                break
            continue

        # 2-HOLAT: Model <tool_call> emas, to'g'ridan-to'g'ri markdown kod bloklari yozdi
        if ephemeral_exec_mode:
            runnable = _extract_first_runnable_fenced_code(step_text_for_tools)
            auto_exec_done = sum(1 for st in executed_steps if st.get("tool") == "run_ephemeral_code")
            has_successful_auto_exec = any(
                st.get("tool") == "run_ephemeral_code" and st.get("ok")
                for st in executed_steps
            )
            if runnable and not has_successful_auto_exec and auto_exec_done < 2 and step_idx < max_steps_bounded:
                if is_cancelled_fn and is_cancelled_fn():
                    finish_reason = "cancelled"
                    break
                r_lang, r_code = runnable
                yield {
                    "type": "agent_step",
                    "step": step_idx,
                    "tool": "run_ephemeral_code",
                    "args_preview": f"{r_lang} (auto-exec)",
                    "status": "running",
                    "ok": True,
                    "output": "",
                }
                exec_res = toolset.run_ephemeral_code(r_lang, r_code)
                ok_e = bool(exec_res.get("ok"))
                out_e = str(exec_res.get("output") or exec_res.get("error") or "").strip()
                step_rec = {
                    "step": step_idx,
                    "tool": "run_ephemeral_code",
                    "args_preview": f"{r_lang} (auto-exec)",
                    "status": "done" if ok_e else "error",
                    "ok": ok_e,
                    "output": out_e[:500],
                }
                executed_steps.append(step_rec)
                yield {"type": "agent_step", **step_rec}
                messages.append({"role": "assistant", "content": step_text_for_tools})
                if ok_e:
                    first_verified_code_reply = strip_tool_call_tags(step_text)
                    messages.append({
                        "role": "user",
                        "content": (
                            f"<tool_response name=\"run_ephemeral_code\" ok=\"true\">\n{out_e[:1800]}\n</tool_response>\n\n"
                            "Kodingiz izolyatsiyalangan sandboxda muvaffaqiyatli bajarildi. "
                            "Endi kodni qayta yozmasdan va qo'shimcha vosita chaqirmasdan, aynan shu tasdiqlangan real natijaga tayanib yakuniy qisqa javobni yoz."
                        ),
                    })
                else:
                    messages.append({
                        "role": "user",
                        "content": (
                            f"<tool_response name=\"run_ephemeral_code\" ok=\"false\">\n{out_e[:1800]}\n</tool_response>\n\n"
                            "Sandboxda kod bajarilishida xato chiqdi. Xatoni tuzatib, to'g'rilangan kodni "
                            f'<tool name="run_ephemeral_code" language="{r_lang}">...</tool> orqali qayta ishga tushir.'
                        ),
                    })
                continue
            final_text = strip_tool_call_tags(step_text)
            if first_verified_code_reply and "```" not in final_text:
                final_text = f"{first_verified_code_reply}\n\n{final_text}".strip()
            break

        fenced_ops = (
            extract_fenced_files_for_toolset(step_text_for_tools, toolset.sandbox.files)
            if toolset.allow_file_mutations
            else []
        )
        if fenced_ops:
            apply_errors: List[str] = []
            applied_any = False
            for f_path, f_mode, f_body in fenced_ops:
                if is_cancelled_fn and is_cancelled_fn():
                    finish_reason = "cancelled"
                    break
                res = toolset.write_or_patch_file(
                    path=f_path,
                    mode=f_mode,
                    content=f_body,
                )
                ok_f = bool(res.get("ok"))
                step_rec = {
                    "step": step_idx,
                    "tool": "write_or_patch_file",
                    "args_preview": f"{f_path} ({f_mode})",
                    "status": "done" if ok_f else "error",
                    "ok": ok_f,
                    "output": str(res.get("output") or res.get("error") or "")[:400],
                }
                executed_steps.append(step_rec)
                yield {"type": "agent_step", **step_rec}
                if ok_f:
                    applied_any = True
                    needs_final_check = True
                elif res.get("rejected_reason") != "no_op":
                    apply_errors.append(str(res.get("error") or f"{f_path} yozishda xato"))

            if finish_reason == "cancelled" or (is_cancelled_fn and is_cancelled_fn()):
                finish_reason = "cancelled"
                break

            if applied_any:
                pending_unpersisted_mutation = True

            if is_cancelled_fn and is_cancelled_fn():
                finish_reason = "cancelled"
                break

            # 3-qadam (Reading): Fenced bloklardan yozilgan faylni darhol qayta o'qish
            if applied_any:
                fenced_paths = [fp for fp, _, _ in fenced_ops]
                for rr_step in _build_post_edit_reread_steps(toolset, fenced_paths, step_idx):
                    executed_steps.append(rr_step)
                    yield {"type": "agent_step", **rr_step}

            # 4-qadam (Checking): Terminal sintaksis tekshiruvi + xato topilsa Error (1 qator) -> avto self-heal
            yield {"type": "phase", "phase": "verifying"}
            check_res, err_diags = _run_post_write_auto_check(toolset)
            has_fenced_err = bool(err_diags or apply_errors)
            needs_final_check = bool(err_diags)
            step_chk = {
                "step": step_idx,
                "tool": "run_terminal",
                "args_preview": "check",
                "status": "done" if not has_fenced_err else "error",
                "ok": not has_fenced_err,
                "output": str(check_res.get("output") or "")[:400],
                **(
                    {
                        "error_message": _format_one_line_check_error(
                            err_diags,
                            fallback=(apply_errors[0][:160] if apply_errors else "Sintaksis xatosi aniqlandi."),
                        )
                    }
                    if has_fenced_err
                    else {}
                ),
            }
            executed_steps.append(step_chk)
            yield {"type": "agent_step", **step_chk}

            if (err_diags or apply_errors) and self_heal_attempts < MAX_SELF_HEAL_ATTEMPTS and step_idx < max_steps_bounded:
                self_heal_attempts += 1
                yield {"type": "replace_text", "text": ""}
                messages.append({"role": "assistant", "content": step_text_for_tools})
                err_lines = list(apply_errors) + [
                    f"[{d.get('source', 'CHECK')}] {d.get('file', '')}:{d.get('line', 1)} — {d.get('message', '')}"
                    for d in err_diags[:6]
                ]
                messages.append({
                    "role": "user",
                    "content": (
                        f"Avto-tekshiruv xato aniqladi (ichki self-heal {self_heal_attempts}/{MAX_SELF_HEAL_ATTEMPTS}, foydalanuvchiga chiqarilmadi):\n"
                        + "\n".join(f"- {e}" for e in err_lines)
                        + "\n\nFaqat yuqoridagi aniq xato satrlarini `write_or_patch_file(mode='patch')` bilan tuzat "
                        f"(foydalanuvchi maqsadidan chetga chiqma: \"{user_intent_anchor[:200]}\")."
                    ),
                })
                continue

            if pending_unpersisted_mutation and on_persist_workspace:
                persisted = on_persist_workspace(dict(toolset.sandbox.files))
                pending_unpersisted_mutation = False
                if persisted:
                    yield {
                        "type": "project_updated",
                        "project": persisted,
                        "verification": persisted.get("verification"),
                    }

            final_text = strip_tool_call_tags(step_text)
            break

        # 3-HOLAT: Model vosita chaqirmay turib faqat matnli javob berdi
        # 2-BOSQICH (Brain — Majburiy Tool Calling + "Reja yozib to'xtab qolish" himoyasi):
        plain_reply = strip_tool_call_tags(step_text)
        claims_fake_edit = _claims_unapplied_code_fix(step_text_for_tools)
        has_future_plan = _is_future_plan_without_action(step_text_for_tools)
        missing_now = [
            fn for fn in requested_files
            if fn not in toolset.sandbox.files or not str(toolset.sandbox.files.get(fn) or "").strip()
        ]
        is_clarifying_q = (
            (not claims_fake_edit)
            and (not has_future_plan)
            and (not requested_files)
            and _is_clarifying_question_reply(plain_reply)
        )
        if is_clarifying_q:
            final_text = plain_reply
            break
        only_read_steps_so_far = all(
            str(st.get("tool") or "").lower() in _READ_ONLY_TOOLS_SET
            for st in executed_steps
        )
        needs_forced_tool = (
            toolset.allow_file_mutations
            and not ephemeral_exec_mode
            and (not toolset.files_mutated or bool(missing_now))
            and (only_read_steps_so_far or claims_fake_edit or has_future_plan or bool(missing_now))
            and (_is_file_edit_intent(user_intent_anchor) or claims_fake_edit or has_future_plan or bool(requested_files))
        )
        if needs_forced_tool and forced_tool_retries < 2 and step_idx < max_steps_bounded:
            forced_tool_retries += 1
            yield {"type": "replace_text", "text": ""}
            yield {"type": "phase", "phase": "workspace_action"}
            target_hint = missing_now[0] if missing_now else (requested_files[0] if requested_files else "index.html")
            messages.append({"role": "assistant", "content": step_text_for_tools[:900]})
            if has_future_plan or missing_now:
                nudge_msg = (
                    "REJA YOZISH YETARLI EMAS — AMALGA O'TING: Siz hali faylga real kod yozmadingiz "
                    "(faqat reja matni yozdingiz). Qolgan reja matnini takrorlamasdan HOZIROQ birinchi kerakli "
                    f'faylni `<file path="{target_hint}">...to\'liq kod...</file>` '
                    f'orqali yozing: "{user_intent_anchor[:220]}"'
                )
            else:
                nudge_msg = (
                    "MAJBURIY VOSITA TALABI: Siz hali birorta ham faylni tahrir qilmadingiz "
                    "(`write_or_patch_file` chaqirilmadi). Faylni real o'zgartirmay turib "
                    "'tuzatdim / yaratdim / yangiladim / yaratildi' deb yozish BLOKLANGAN.\n"
                    f'Hozir darhol `<file path="{target_hint}">...to\'liq kod...</file>` '
                    "(yoki mavjud faylda `<<<<<<< SEARCH ... ======= ... >>>>>>> REPLACE`) orqali "
                    f'so\'ralgan o\'zgartirishni bajaring: "{user_intent_anchor[:240]}"'
                )
            messages.append({"role": "user", "content": nudge_msg})
            continue

        if needs_forced_tool and (claims_fake_edit or has_future_plan) and not toolset.files_mutated:
            yield {"type": "replace_text", "text": ""}
            err_step = {
                "step": step_idx,
                "tool": "write_or_patch_file",
                "args_preview": "0 bayt yozildi",
                "status": "error",
                "ui_status": "Error",
                "ok": False,
                "output": "Ish muhitiga hech qanday fayl yozilmadi (0 bayt).",
                "error_message": "Ish muhitiga hech qanday fayl yozilmadi (0 bayt).",
            }
            executed_steps.append(err_step)
            yield {"type": "agent_step", **err_step}
            final_text = (
                "⚠️ Ish muhitiga hech qanday fayl yozilmadi (0 bayt). "
                "«Davom et» tugmasini bosing yoki qaysi fayldan boshlashni yozing, darhol faylga yozaman."
            )
            break

        final_text = plain_reply
        break

    # Agar fayl tahrirlangan bo'lsa-yu, oxirgi tahrirdan keyin check ishlamagan bo'lsa — yakuniy check + chegaralangan self-heal (max 2)
    if needs_final_check and finish_reason != "cancelled" and not (is_cancelled_fn and is_cancelled_fn()):
        yield {"type": "phase", "phase": "verifying"}
        chk_res, chk_errs = _run_post_write_auto_check(toolset)
        chk_step = {
            "step": len(executed_steps) + 1,
            "tool": "run_terminal",
            "args_preview": "check",
            "status": "done" if not chk_errs else "error",
            "ok": not chk_errs,
            "output": str(chk_res.get("output") or "")[:400],
        }
        executed_steps.append(chk_step)
        yield {"type": "agent_step", **chk_step}

        while chk_errs and self_heal_attempts < MAX_SELF_HEAL_ATTEMPTS and not (is_cancelled_fn and is_cancelled_fn()):
            self_heal_attempts += 1
            yield {"type": "replace_text", "text": ""}
            err_lines = [
                f"- [{d.get('source', 'CHECK')}] {d.get('file', '')}:{d.get('line', 1)} — {d.get('message', '')}"
                for d in chk_errs[:6]
            ]
            heal_messages = list(messages) + [
                {
                    "role": "user",
                    "content": (
                        f"Avto-tekshiruv xato aniqladi (self-heal {self_heal_attempts}/{MAX_SELF_HEAL_ATTEMPTS}, foydalanuvchiga chiqarilmadi):\n"
                        + "\n".join(err_lines)
                        + "\n\nFaqat yuqoridagi aniq xato satrlarini `write_or_patch_file(mode='patch')` bilan tuzat. "
                        f'Foydalanuvchi maqsadi: "{user_intent_anchor[:200]}"'
                    ),
                }
            ]
            yield {"type": "phase", "phase": "thinking"}
            heal_text, heal_reason = llm_generate_fn(heal_messages, step_max_tokens, min(0.25, base_temp))
            if heal_reason == "cancelled" or (is_cancelled_fn and is_cancelled_fn()):
                finish_reason = "cancelled"
                break
            heal_clean = re.sub(r"<think>[\s\S]*?</think>", "", heal_text or "", flags=re.IGNORECASE).strip()
            heal_calls = parse_tool_calls(heal_clean)
            healed_any = False
            if heal_calls:
                yield {"type": "phase", "phase": "workspace_action"}
                for hc in heal_calls[:3]:
                    if is_cancelled_fn and is_cancelled_fn():
                        finish_reason = "cancelled"
                        break
                    if hc["name"].lower() in (
                        "write_or_patch_file", "write_file", "edit_file", "patch_file",
                        "replace_lines", "edit_lines", "patch_lines",
                        "multi_edit", "rename_file", "delete_file",
                    ):
                        h_res = toolset.execute(hc["name"], hc["arguments"])
                        ok_h = bool(h_res.get("ok"))
                        h_step = {
                            "step": len(executed_steps) + 1,
                            "tool": hc["name"],
                            "args_preview": _preview_args(hc["arguments"]),
                            "status": "done" if ok_h else "error",
                            "ok": ok_h,
                            "output": str(h_res.get("output") or h_res.get("error") or "")[:400],
                        }
                        executed_steps.append(h_step)
                        yield {"type": "agent_step", **h_step}
                        if ok_h:
                            healed_any = True
                            pending_unpersisted_mutation = True
            else:
                fenced_heal = extract_fenced_files_for_toolset(heal_clean, toolset.sandbox.files)
                if fenced_heal:
                    yield {"type": "phase", "phase": "workspace_action"}
                for f_path, f_mode, f_body in fenced_heal:
                    if is_cancelled_fn and is_cancelled_fn():
                        finish_reason = "cancelled"
                        break
                    h_res = toolset.write_or_patch_file(path=f_path, mode=f_mode, content=f_body)
                    ok_h = bool(h_res.get("ok"))
                    h_step = {
                        "step": len(executed_steps) + 1,
                        "tool": "write_or_patch_file",
                        "args_preview": f"{f_path} ({f_mode})",
                        "status": "done" if ok_h else "error",
                        "ok": ok_h,
                        "output": str(h_res.get("output") or h_res.get("error") or "")[:400],
                    }
                    executed_steps.append(h_step)
                    yield {"type": "agent_step", **h_step}
                    if ok_h:
                        healed_any = True
                        pending_unpersisted_mutation = True

            if not healed_any or finish_reason == "cancelled":
                break
            for rr_step in _build_post_edit_reread_steps(toolset, list(toolset.mutated_paths[-3:]), len(executed_steps) + 1):
                executed_steps.append(rr_step)
                yield {"type": "agent_step", **rr_step}
            yield {"type": "phase", "phase": "verifying"}
            rechk, rechk_errs = _run_post_write_auto_check(toolset)
            rechk_step = {
                "step": len(executed_steps) + 1,
                "tool": "run_terminal",
                "args_preview": f"check (self-heal {self_heal_attempts}/{MAX_SELF_HEAL_ATTEMPTS})",
                "status": "done" if not rechk_errs else "error",
                "ok": not rechk_errs,
                "output": str(rechk.get("output") or "")[:400],
                **({"error_message": _format_one_line_check_error(rechk_errs)} if rechk_errs else {}),
            }
            executed_steps.append(rechk_step)
            yield {"type": "agent_step", **rechk_step}
            chk_errs = rechk_errs

        if pending_unpersisted_mutation and on_persist_workspace and finish_reason != "cancelled":
            persisted = on_persist_workspace(dict(toolset.sandbox.files))
            pending_unpersisted_mutation = False
            if persisted:
                yield {
                    "type": "project_updated",
                    "project": persisted,
                    "verification": persisted.get("verification"),
                }

        if chk_errs:
            err_summary = "\n".join(
                f"- [{d.get('source', 'CHECK')}] {d.get('file', '')}:{d.get('line', 1)} — {d.get('message', '')}"
                for d in chk_errs[:4]
            )
            final_text = (final_text + f"\n\n⚠️ Sandbox yakuniy tekshiruvi xato topdi:\n{err_summary}").strip()
    elif pending_unpersisted_mutation and on_persist_workspace and finish_reason != "cancelled":
        persisted = on_persist_workspace(dict(toolset.sandbox.files))
        pending_unpersisted_mutation = False
        if persisted:
            yield {
                "type": "project_updated",
                "project": persisted,
                "verification": persisted.get("verification"),
            }

    if finish_reason == "cancelled" or (is_cancelled_fn and is_cancelled_fn()):
        finish_reason = "cancelled"
        final_text = ""

    final_text = strip_tool_call_tags(final_text)

    if not final_text and executed_steps and finish_reason != "cancelled":
        if toolset.mutated_paths:
            final_text = f"Loyiha fayllari ({', '.join(toolset.mutated_paths)}) yangilandi va sandboxda tekshirildi."
        else:
            step_summaries = []
            for st in executed_steps[-6:]:
                if st.get("internal_loop_guard"):
                    continue
                st_out = str(st.get("output") or "").strip()
                if not st_out or "LOOP HIMOYASI:" in st_out or "KETMA-KET TAKROR BLOKI:" in st_out:
                    continue
                st_tool = str(st.get("tool") or "tool")
                st_arg = str(st.get("args_preview") or "").strip()
                hdr = f"`{st_tool}({st_arg})`" if st_arg else f"`{st_tool}`"
                step_summaries.append(f"- {hdr}:\n{st_out[:360]}")
            if step_summaries:
                final_text = "Tekshiruv natijalari:\n\n" + "\n\n".join(step_summaries[-4:])
            else:
                final_text = (
                    "Tekshiruv qadam limiti yakunlandi; mavjud natijalar asosida qo'shimcha amal bajarilmadi."
                    if any(st.get("internal_loop_guard") for st in executed_steps)
                    else "Tekshiruv yakunlandi."
                )

    pending_requested = [
        fn for fn in requested_files
        if fn not in toolset.sandbox.files or not str(toolset.sandbox.files.get(fn) or "").strip()
    ]
    if (
        pending_requested
        and toolset.allow_file_mutations
        and finish_reason != "cancelled"
        and "davom et" not in final_text.lower()
    ):
        final_text = (
            final_text.rstrip()
            + f"\n\nQolgan fayllar ({', '.join(pending_requested)}): Davom et desangiz qolganini ham yozaman."
        ).strip()

    if final_text and finish_reason != "cancelled":
        # Silliq oqim (smooth chunked streaming) — butun matnni bir zarbada tashlash o'rniga qulay bo'laklarda uzatish
        if len(final_text) <= 120:
            yield {"type": "token", "text": final_text}
        else:
            pos = 0
            chunk_sz = 96
            while pos < len(final_text):
                if is_cancelled_fn and is_cancelled_fn():
                    finish_reason = "cancelled"
                    break
                end_pos = min(len(final_text), pos + chunk_sz)
                if end_pos < len(final_text):
                    sp = final_text.rfind(" ", pos, end_pos)
                    if sp > pos + 24:
                        end_pos = sp + 1
                yield {"type": "token", "text": final_text[pos:end_pos]}
                pos = end_pos

    return {
        "final_text": final_text,
        "finish_reason": finish_reason,
        "steps": executed_steps,
        "mutated": toolset.files_mutated,
        "mutated_paths": list(toolset.mutated_paths),
        "diagnostics": list(toolset.last_diagnostics),
    }


def _preview_args(args: Dict[str, Any]) -> str:
    if not args:
        return ""
    if "path" in args:
        p = str(args["path"])
        if "start_line" in args or "end_line" in args:
            return f"{p}:{args.get('start_line', 1)}-{args.get('end_line', '')}"
        if "mode" in args:
            return f"{p} ({args['mode']})"
        return p
    if "command" in args:
        return str(args["command"])[:60]
    if "query" in args:
        return str(args["query"])[:60]
    if "snapshot_id" in args:
        return f"snapshot #{args['snapshot_id']}"
    if "summary" in args:
        return str(args["summary"])[:60]
    return json.dumps(args, ensure_ascii=False)[:60]
