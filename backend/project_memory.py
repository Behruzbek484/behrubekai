"""
Murod Studio — Phase 3.1: Project Memory (Loyiha bo'yicha uzoq muddatli ixcham xotira)
va Maxfiy Ma'lumotlarni Tozalash (Secret Redaction).

Asosiy tamoyillar:
1. Project Memory chat tarixini almashtirmaydi — u har bir `project_id` uchun alohida,
   ixcham va strukturalangan uzoq muddatli xotira (`project_memories` jadvalida saqlanadi).
2. Har bir loyiha qat'iy izolyatsiya qilingan (`project_id` bo'yicha): A loyiha qarorlari
   va muammolari hech qachon B loyihaga o'tmaydi.
3. Maxfiy kalitlar, tokenlar, parollar va private key'lar (`redact_sensitive_text`)
   saqlanishidan va model kontekstiga uzatilishidan oldin `[REDACTED]` bilan almashtiriladi.
4. Studio qayta ishga tushganda SQLite `project_memories` dan avtomatik tiklanadi.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence

PROJECT_MEMORY_SECTIONS: tuple[str, ...] = (
    "architecture",
    "completed_steps",
    "decisions",
    "open_issues",
    "next_tasks",
    "user_instructions",
)

SECTION_LIMITS: Dict[str, int] = {
    "architecture": 6,
    "completed_steps": 6,
    "decisions": 8,
    "open_issues": 6,
    "next_tasks": 6,
    "user_instructions": 6,
}

MAX_ITEM_CHARS = 160
DEFAULT_PROJECT_MEMORY_PROMPT_CHARS = 950

# ==============================================================================
# 1. SECRET / SENSITIVE CREDENTIAL REDACTION
# ==============================================================================

_PRIVATE_KEY_BLOCK_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----",
    re.IGNORECASE,
)
_BEARER_TOKEN_RE = re.compile(
    r"\b(Bearer|Basic)\s+[A-Za-z0-9\-._~+/=]{10,}\b",
    re.IGNORECASE,
)
_KNOWN_KEY_PREFIX_RE = re.compile(
    r"\b("
    r"sk-(?:proj-|live-|test-)?[A-Za-z0-9_\-]{16,}|"
    r"AIza[0-9A-Za-z\-_]{20,}|"
    r"gh[pousr]_[A-Za-z0-9]{20,}|"
    r"github_pat_[A-Za-z0-9_]{20,}|"
    r"xox[baprs]-[A-Za-z0-9\-]{16,}|"
    r"AKIA[0-9A-Z]{16}|"
    r"eyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}"
    r")\b"
)
_DB_URI_CRED_RE = re.compile(
    r"\b((?:postgres(?:ql)?|mysql|mongodb(?:\+srv)?|redis|amqp)://[^:\s/@]+:)([^@\s/]+)(@)",
    re.IGNORECASE,
)
_KV_SECRET_RE = re.compile(
    r"(?i)\b("
    r"(?:api|secret|access|refresh|private|auth|client|session|db|database|openai|gemini|anthropic|stripe|jwt|smtp|telegram|bot)[\s_\-]*"
    r"(?:key|token|secret|password|passwd|pwd|credential)s?"
    r"|password|passwd|parol|maxfiy[\s_\-]*kalit"
    r")\s*([:=])\s*(['\"]?)([^\s'\",;}{]{6,})\3"
)


def redact_sensitive_text(text: str) -> str:
    """
    Chat tarixi qidiruvi va Project Memory chiqishlaridan API kalitlari, Bearer/JWT tokenlar,
    parollar, DB credentials va private key bloklarini `[REDACTED]` ga almashtiradi.
    """
    raw = str(text or "")
    if not raw:
        return ""
    cleaned = _PRIVATE_KEY_BLOCK_RE.sub("[REDACTED_PRIVATE_KEY]", raw)
    cleaned = _DB_URI_CRED_RE.sub(r"\1[REDACTED]\3", cleaned)
    cleaned = _BEARER_TOKEN_RE.sub(r"\1 [REDACTED]", cleaned)
    cleaned = _KNOWN_KEY_PREFIX_RE.sub("[REDACTED]", cleaned)
    cleaned = _KV_SECRET_RE.sub(r"\1\2[REDACTED]", cleaned)
    return cleaned


def contains_sensitive_secret(text: str) -> bool:
    raw = str(text or "")
    if not raw:
        return False
    return redact_sensitive_text(raw) != raw


# ==============================================================================
# 2. PROJECT MEMORY DATA MODEL & NORMALIZATION
# ==============================================================================

def empty_project_memory() -> Dict[str, List[str]]:
    return {sec: [] for sec in PROJECT_MEMORY_SECTIONS}


def _clean_item(raw: Any) -> str:
    txt = str(raw or "")
    txt = re.sub(r"<think>[\s\S]*?(?:</think>|$)", " ", txt, flags=re.IGNORECASE)
    txt = re.sub(r"```[\s\S]*?```", " ", txt)
    txt = re.sub(r"<file\b[^>]*>[\s\S]*?</file>", " ", txt, flags=re.IGNORECASE)
    txt = redact_sensitive_text(txt)
    txt = re.sub(r"\s+", " ", txt).strip(" -*•\t\r\n")
    if len(txt) > MAX_ITEM_CHARS:
        txt = txt[: MAX_ITEM_CHARS - 3].rstrip() + "..."
    return txt


def _norm_key(item: str) -> str:
    return re.sub(r"[^a-z0-9а-яё']+", " ", (item or "").lower()).strip()


def _merge_unique_items(existing: Sequence[str], additions: Iterable[str], limit: int) -> List[str]:
    out: List[str] = []
    seen: set[str] = set()
    for val in list(existing) + list(additions):
        c = _clean_item(val)
        if len(c) < 5:
            continue
        k = _norm_key(c)
        if not k or k in seen:
            continue
        # Agar yangi yozuv eski yozuvni to'liq o'z ichiga olsa yoki aksincha — qisqa takrorni o'tkazamiz
        duplicate = False
        for idx, prev in enumerate(out):
            pk = _norm_key(prev)
            if k == pk or (len(k) >= 18 and k in pk):
                duplicate = True
                break
            if len(pk) >= 18 and pk in k:
                out[idx] = c
                seen.add(k)
                duplicate = True
                break
        if duplicate:
            continue
        seen.add(k)
        out.append(c)
    if len(out) > limit:
        out = out[-limit:]
    return out


def normalize_project_memory(raw: Any) -> Dict[str, List[str]]:
    """
    Har qanday kiruvchi dict / JSON string ni xavfsiz, tozalangan va cheklangan
    Project Memory strukturasiga keltiradi.
    """
    data: Dict[str, Any] = {}
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                data = parsed
        except Exception:
            data = {}
    elif isinstance(raw, dict):
        data = raw

    normalized = empty_project_memory()
    for sec in PROJECT_MEMORY_SECTIONS:
        vals = data.get(sec)
        if isinstance(vals, str):
            vals = [ln.strip() for ln in vals.splitlines() if ln.strip()]
        elif not isinstance(vals, list):
            vals = []
        normalized[sec] = _merge_unique_items([], [str(v) for v in vals], SECTION_LIMITS[sec])
    return normalized


def is_project_memory_empty(memory: Optional[Dict[str, Any]]) -> bool:
    if not isinstance(memory, dict):
        return True
    return not any(bool(memory.get(sec)) for sec in PROJECT_MEMORY_SECTIONS)


# ==============================================================================
# 3. DETERMINISTIC EXTRACTOR (ZERO EXTRA LLM LATENCY)
# ==============================================================================

_SPLIT_SENTENCES_RE = re.compile(r"(?:\n+|(?<=[.!?;])\s+)")

_ARCHITECTURE_PATTERNS = re.compile(
    r"\b("
    r"arxitektura|architecture|stack|stek|frontend|backend|fastapi|express|sqlite|fts5|"
    r"postgres|redis|react|typescript|vite|tailwind|canvas|webgl|indexeddb|localstorage|"
    r"microservice|monolit|api\s+endpoint|schema|jadval|database|ma'lumotlar\s+bazasi"
    r")\b",
    re.IGNORECASE,
)

_DECISION_PATTERNS = re.compile(
    r"\b("
    r"qaror|tanladik|tanlaymiz|ishlatamiz|ishlatishga|o'rniga|orniga|saqlaymiz|"
    r"qo'llaymiz|qollaymiz|hal\s+qildik|kelishdik|foydalanamiz|o'tkazamiz|otkazamiz|"
    r"decided|decision|we\s+will\s+use|switched\s+to|instead\s+of|chosen|architecture\s+decision|"
    r"решили|выбрали|будем\s+использовать|вместо"
    r")\b",
    re.IGNORECASE,
)

_COMPLETED_PATTERNS = re.compile(
    r"\b("
    r"yakunlandi|tugallandi|tugadi|tayyor\s+bo'ldi|bajarildi|qo'shildi|qoshildi|"
    r"tuzatildi|hal\s+qilindi|integratsiya\s+qilindi|o'rnatildi|ornatildi|"
    r"completed|finished|implemented|fixed|resolved|done|deployed|"
    r"завершено|исправлено|реализовано|готово"
    r")\b",
    re.IGNORECASE,
)

_OPEN_ISSUE_PATTERNS = re.compile(
    r"\b("
    r"muammo|xato|xatolik|nosozlik|ishlamayapti|ishlamaydi|qolib\s+ket|hal\s+qilinmagan|"
    r"ochiq\s+muammo|bug|issue|error|broken|deadlock|race\s+condition|timeout|crash|"
    r"leak|regression|fail(?:ed|ing)?|blocker|ошибка|проблема|не\s+работает|баг"
    r")\b",
    re.IGNORECASE,
)

_ISSUE_RESOLVED_PATTERNS = re.compile(
    r"\b("
    r"tuzatildi|hal\s+qilindi|yechildi|bartaraf\s+etildi|yopildi|"
    r"fixed|resolved|solved|closed|исправлено|решено"
    r")\b",
    re.IGNORECASE,
)

_NEXT_TASK_PATTERNS = re.compile(
    r"\b("
    r"keyingi\s+(?:vazifa|bosqich|qadam|ish|reja)|keyin\s+(?:qo'shamiz|qilamiz|tuzatamiz|yozamiz)|"
    r"endi\s+(?:qo'shish|qilish|tuzatish|yozish)\s+kerak|rejalashtirilgan|reja:|"
    r"next\s+(?:task|step|phase)|todo|to-do|planned|upcoming|follow-up|"
    r"следующ(?:ая|ий|ие)\s+(?:задач|шаг|этап)|планируется"
    r")\b",
    re.IGNORECASE,
)

_USER_INSTRUCTION_PATTERNS = re.compile(
    r"\b("
    r"eslab\s+qol|har\s+doim|doimo|hech\s+qachon|aslo|buzma|o'zgartirma|ozgartirma|"
    r"faqat\s+.{2,40}\s+ishlat|qoida:|shart:|talab:|"
    r"always|never|must\s+not|do\s+not\s+change|keep\s+.{2,40}\s+intact|strictly|"
    r"всегда|никогда|не\s+меняй|обязательно|помни"
    r")\b",
    re.IGNORECASE,
)

_QUESTION_ONLY_RE = re.compile(r"^\s*(?:nima|qanday|qayerda|qaysi|nega|kim|what|how|where|why|who|что|как|где|почему)\b.*\?\s*$", re.IGNORECASE)
_SPECULATIVE_ASSISTANT_RE = re.compile(
    r"\b(?:ehtimol|balki|mumkin|tavsiya|agar\b|masalan|taxminan|shunchaki|variant\w*|taklif\w*|"
    r"bo'?lishi\s+mumkin|foydalansa\s+bo'?ladi|ishlatsa\s+bo'?ladi|maybe|perhaps|might|could|probably|would|option|suggest)\b",
    re.IGNORECASE,
)
_FILE_OR_CODE_CLAIM_RE = re.compile(
    r"(?:\b[a-z0-9_\-]+\.(?:html|css|js|ts|tsx|jsx|py|sql|json|md)\b|"
    r"\b(?:fayl\w*|kod\w*|funksiya\w*|komponent\w*|endpoint\w*|sahifa\w*)\b)",
    re.IGNORECASE,
)
_DECISION_SUPERSEDE_RE = re.compile(
    r"(?:\b([a-z0-9_.\-]{2,24})\s+(?:o'?rniga|orniga)\s+([a-z0-9_.\-]{2,24})\b"
    r"|\b([a-z0-9_.\-]{2,24})\s+emas[,;\s]+(?:endi\s+)?([a-z0-9_.\-]{2,24})\b"
    r"|\binstead\s+of\s+([a-z0-9_.\-]{2,24})\b"
    r"|\bswitched\s+from\s+([a-z0-9_.\-]{2,24})\s+to\s+([a-z0-9_.\-]{2,24})\b"
    r"|\bвместо\s+([a-z0-9_а-яё.\-]{2,24})\b)",
    re.IGNORECASE,
)


def _strip_code_and_xml(text: str) -> str:
    txt = str(text or "")
    txt = re.sub(r"<think>[\s\S]*?(?:</think>|$)", " ", txt, flags=re.IGNORECASE)
    txt = re.sub(r"<file\b[^>]*>[\s\S]*?</file>", " ", txt, flags=re.IGNORECASE)
    txt = re.sub(r"<tool_call>[\s\S]*?</tool_call>", " ", txt, flags=re.IGNORECASE)
    txt = re.sub(r"<tool_response>[\s\S]*?</tool_response>", " ", txt, flags=re.IGNORECASE)
    txt = re.sub(r"```[\s\S]*?```", " ", txt)
    return txt


def _iter_meaningful_sentences(text: str, max_sentences: int = 12) -> List[str]:
    clean = _strip_code_and_xml(text)
    if not clean.strip():
        return []
    out: List[str] = []
    for raw in _SPLIT_SENTENCES_RE.split(clean):
        s = _clean_item(raw)
        if len(s) < 10:
            continue
        if s.startswith("[") and s.endswith("]"):
            continue
        out.append(s)
        if len(out) >= max_sentences:
            break
    return out


def _extract_architecture_from_files(project_files: Optional[Dict[str, str]]) -> List[str]:
    if not isinstance(project_files, dict) or not project_files:
        return []
    names = sorted(k for k, v in project_files.items() if isinstance(k, str) and isinstance(v, str) and v.strip())
    if not names:
        return []
    shown = ", ".join(names[:8])
    if len(names) > 8:
        shown += f" (+{len(names) - 8})"
    return [f"Loyiha fayllari ({len(names)} ta): {shown}"]


def _prune_resolved_issues(open_issues: List[str], resolution_sentences: List[str]) -> List[str]:
    if not open_issues or not resolution_sentences:
        return open_issues
    res_blob = " ".join(_norm_key(s) for s in resolution_sentences)
    res_tokens = {w for w in res_blob.split() if len(w) >= 4}
    if not res_tokens:
        return open_issues
    kept: List[str] = []
    for issue in open_issues:
        issue_tokens = {w for w in _norm_key(issue).split() if len(w) >= 4}
        overlap = issue_tokens & res_tokens
        if len(overlap) >= 2:
            continue
        kept.append(issue)
    return kept


def _prune_superseded_decisions(existing_decisions: List[str], new_sentences: Sequence[str]) -> List[str]:
    if not existing_decisions or not new_sentences:
        return existing_decisions
    superseded_tokens: set[str] = set()
    stop_words = {"endi", "yangi", "eski", "buni", "shuni", "uni", "faqat", "odatda", "uchun", "bilan", "qildik"}
    for sent in new_sentences:
        for m in _DECISION_SUPERSEDE_RE.finditer(sent or ""):
            cand = next((g for g in (m.group(1), m.group(3), m.group(5), m.group(6), m.group(8)) if g), "")
            tok = cand.strip().lower()
            if len(tok) >= 3 and tok not in stop_words:
                superseded_tokens.add(tok)
    if not superseded_tokens:
        return existing_decisions
    kept: List[str] = []
    for dec in existing_decisions:
        dec_low = _norm_key(dec)
        if any(re.search(rf"(?<![a-z0-9]){re.escape(st)}(?![a-z0-9])", dec_low) for st in superseded_tokens):
            continue
        kept.append(dec)
    return kept


def extract_project_memory_updates(
    user_msg: str,
    assistant_msg: str = "",
    *,
    project_files: Optional[Dict[str, str]] = None,
    existing_memory: Optional[Dict[str, Any]] = None,
    mutated_paths: Optional[Sequence[str]] = None,
) -> Dict[str, List[str]]:
    """
    Loyiha suhbati (user + assistant) va fayllar ro'yxatidan strukturalangan
    Project Memory yangilanishlarini ajratib, mavjud xotira bilan birlashtiradi.
    Phase 3.2: Spekulyativ assistant gaplarini, fayl o'zgarmagan (`mutated_paths=[]`) holatdagi
    yolg'on tugatish da'volarini filtrlaydi va ziddiyatli qarorlarni yangilaydi.
    """
    mem = normalize_project_memory(existing_memory)

    arch_add: List[str] = []
    completed_add: List[str] = []
    decisions_add: List[str] = []
    issues_add: List[str] = []
    next_add: List[str] = []
    instr_add: List[str] = []
    resolution_sents: List[str] = []

    user_sents = _iter_meaningful_sentences(user_msg, max_sentences=12)
    asst_sents = _iter_meaningful_sentences(assistant_msg, max_sentences=10)
    did_mutate_flag = True if mutated_paths is None else len(list(mutated_paths)) > 0

    for s in user_sents:
        is_pure_q = bool(_QUESTION_ONLY_RE.match(s))
        if _USER_INSTRUCTION_PATTERNS.search(s) and not is_pure_q:
            instr_add.append(s)
        if _DECISION_PATTERNS.search(s) and not is_pure_q:
            decisions_add.append(s)
        if _ARCHITECTURE_PATTERNS.search(s) and not is_pure_q:
            arch_add.append(s)
        if _NEXT_TASK_PATTERNS.search(s) and not is_pure_q:
            next_add.append(s)
        if _COMPLETED_PATTERNS.search(s) and not is_pure_q:
            completed_add.append(s)
            if _ISSUE_RESOLVED_PATTERNS.search(s):
                resolution_sents.append(s)
        elif _OPEN_ISSUE_PATTERNS.search(s):
            # Savol ichida ham muammo qayd etilgan bo'lishi mumkin ("SQLite lock muammosi bor, nima qilaylik?")
            if not (s.endswith("?") and len(s.split()) <= 5):
                issues_add.append(s)

    for s in asst_sents:
        is_pure_q = bool(_QUESTION_ONLY_RE.match(s))
        if is_pure_q or _SPECULATIVE_ASSISTANT_RE.search(s):
            continue
        is_code_claim = bool(_FILE_OR_CODE_CLAIM_RE.search(s))
        if _COMPLETED_PATTERNS.search(s):
            if did_mutate_flag or not is_code_claim:
                completed_add.append(s)
                if _ISSUE_RESOLVED_PATTERNS.search(s) and (did_mutate_flag or not is_code_claim):
                    resolution_sents.append(s)
        if _DECISION_PATTERNS.search(s):
            decisions_add.append(s)
        if _NEXT_TASK_PATTERNS.search(s):
            next_add.append(s)

    # Fayllar strukturasini ixcham yangilaymiz (eski "Loyiha fayllari (...)" yozuvini almashtiramiz)
    file_arch = _extract_architecture_from_files(project_files)
    if file_arch:
        mem["architecture"] = [a for a in mem["architecture"] if not a.startswith("Loyiha fayllari (")]
        arch_add = file_arch + arch_add

    if resolution_sents:
        mem["open_issues"] = _prune_resolved_issues(mem["open_issues"], resolution_sents)
    if decisions_add:
        mem["decisions"] = _prune_superseded_decisions(mem["decisions"], decisions_add + user_sents)

    mem["architecture"] = _merge_unique_items(mem["architecture"], arch_add, SECTION_LIMITS["architecture"])
    mem["completed_steps"] = _merge_unique_items(mem["completed_steps"], completed_add, SECTION_LIMITS["completed_steps"])
    mem["decisions"] = _merge_unique_items(mem["decisions"], decisions_add, SECTION_LIMITS["decisions"])
    mem["open_issues"] = _merge_unique_items(mem["open_issues"], issues_add, SECTION_LIMITS["open_issues"])
    mem["next_tasks"] = _merge_unique_items(mem["next_tasks"], next_add, SECTION_LIMITS["next_tasks"])
    mem["user_instructions"] = _merge_unique_items(mem["user_instructions"], instr_add, SECTION_LIMITS["user_instructions"])
    return mem


# ==============================================================================
# 4. COMPACT PROMPT FORMATTER (<project_memory>)
# ==============================================================================

_SECTION_LABELS: Dict[str, str] = {
    "architecture": "Arxitektura",
    "decisions": "Texnik qarorlar",
    "open_issues": "Ochiq muammolar",
    "user_instructions": "Foydalanuvchi ko'rsatmalari",
    "completed_steps": "Yakunlangan bosqichlar",
    "next_tasks": "Keyingi vazifalar",
}

# Kontekst byudjeti tor bo'lganda muhimlik tartibi
_SECTION_PRIORITY_ORDER: tuple[str, ...] = (
    "user_instructions",
    "decisions",
    "open_issues",
    "architecture",
    "next_tasks",
    "completed_steps",
)


def format_project_memory_for_prompt(
    memory: Optional[Dict[str, Any]],
    *,
    project_title: str = "",
    project_id: Optional[int] = None,
    max_chars: int = DEFAULT_PROJECT_MEMORY_PROMPT_CHARS,
) -> str:
    """
    Loyiha xotirasini 8192-token byudjetga mos ixcham `<project_memory>` blokiga aylantiradi.
    Chat tarixidan alohida beriladi va bo'sh bo'lsa bo'sh satr qaytaradi.
    """
    norm = normalize_project_memory(memory)
    if is_project_memory_empty(norm):
        return ""

    safe_title = redact_sensitive_text(re.sub(r'["<>]+', "", str(project_title or "").strip()))[:80]
    attrs = []
    if project_id is not None:
        attrs.append(f'project_id="{int(project_id)}"')
    if safe_title:
        attrs.append(f'title="{safe_title}"')
    open_tag = f"<project_memory {' '.join(attrs)}>" if attrs else "<project_memory>"
    close_tag = "</project_memory>"

    header = "Loyiha bo'yicha saqlangan doimiy xotira (faqat joriy loyiha):"
    lines: List[str] = [open_tag, header]
    budget = max(220, int(max_chars))
    cur_len = len(open_tag) + len(close_tag) + len(header) + 4

    for sec in _SECTION_PRIORITY_ORDER:
        items = norm.get(sec) or []
        if not items:
            continue
        label = _SECTION_LABELS[sec]
        # Har bir bo'limni ixcham 1 qatorga jamlaymiz
        joined = "; ".join(items[-4:])
        line = f"- {label}: {joined}"
        if cur_len + len(line) + 1 > budget:
            rem = budget - cur_len - len(f"- {label}: ") - 4
            if rem >= 28:
                line = f"- {label}: {joined[:rem].rstrip()}..."
                lines.append(line)
                cur_len += len(line) + 1
            continue
        lines.append(line)
        cur_len += len(line) + 1

    if len(lines) <= 2:
        return ""
    lines.append(close_tag)
    return "\n".join(lines)
