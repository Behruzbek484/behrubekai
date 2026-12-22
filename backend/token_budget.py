"""
Adaptive answer/thinking token budget and query brevity/math detection.

Extracted verbatim from backend/app.py (Stage 3b modularization) with zero
FastAPI or global runtime dependencies. All symbols are re-exported from app.py
for backward compatibility.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Optional

from chat_memory import is_memory_recall_query as _is_memory_recall_query
from pipeline_router import is_formal_letter_or_translation_or_coding

MAX_THINK_TOKENS: int = 800
VALID_CHAT_RUN_MODES = ("fast", "standard", "think")
CHAT_RUN_MODE_MAX_TOKENS: Dict[str, int] = {
    "fast": 2048,
    "standard": 4096,
    "think": 8192,
}
CHAT_RUN_MODE_MAX_THINK_TOKENS: Dict[str, int] = {
    "fast": 0,
    "standard": 280,
    "think": 640,
}


def _normalize_chat_run_mode(raw: Optional[str]) -> Optional[str]:
    """UI composer rejimini (`fast` | `standard` | `think`) qat'iy allowlist bo'yicha tekshiradi."""
    val = (raw or "").strip().lower()
    if val in VALID_CHAT_RUN_MODES:
        return val
    return None


def _is_math_or_logic_query(
    query: str,
    nlp: Dict[str, Any],
    *,
    is_impl_task: bool = False,
    has_test_harness: bool = False,
    has_code_trace: bool = False,
) -> bool:
    """
    Matematik, mantiqiy va hisob-kitob masalalarini aniqlaydi (Think tugmasini majburan YOQISH uchun emas,
    balki No-Think rejimida aniq deterministik sampling va tenglama yozib hisoblash tartibini yoqish uchun).
    """
    q_clean = (query or "").strip()
    if len(q_clean) < 8:
        return False
    q_low = q_clean.lower()
    intent = nlp.get("intent", "general_chat")
    if intent == "greeting" and len(q_low.split()) <= 5:
        return False

    # Imkoniyat haqidagi oddiy savollar ("masalalarni yechib bera olasanmi?") matematik masala emas
    if any(p in q_low for p in ("olasanmi", "olasizmi", "bilasanmi", "berasanmi")) and not re.search(r"\d", q_low):
        return False

    if has_code_trace or _is_memory_recall_query(q_clean):
        return False

    nums = re.findall(r"(?<![a-z0-9_])\d+(?:[.,]\d+)?", q_low)
    if (
        len(nums) <= 1
        and re.search(r"\b(?:dollar\w*|yevro\w*|rubl\w*|funt\w*|yuan\w*|tenge\w*|valyuta\w*|kurs\w*)\b", q_low)
        and "%" not in q_low
        and not re.search(r"\b\d+\s*[\+\-\*/\^=]\s*\d+\b", q_low)
        and not any(c in q_low for c in ("tenglama", "isbot", "foiz", "ehtimol", "yig'indi", "yigindi", "ko'paytma", "kopaytma"))
    ):
        return False

    math_logic_cues = (
        "tenglama", "hisobla", "isbotla", "isbot", "ehtimol", "ehtimollik",
        "kombinatorika", "topishmoq", "qancha turadi", "necha so'm", "necha som",
        "nechta qoldi", "qimmat", "arzon", "foiz", "%", "marta katta", "marta kichik",
        "o'rtacha tezlik", "ortacha tezlik", "masofa", "yig'indi", "yigindi",
        "ko'paytma", "kopaytma", "bo'linma", "qoldiq", "tub son", "ekub", "ekuk",
        "how many", "how much", "calculate", "equation", "probability",
        "puzzle", "riddle", "prove",
    )
    has_math_cue = any(cue in q_low for cue in math_logic_cues)
    # Defisli so'zlar va tartib raqamlari ("3-savolimda", "web-sayt", "utf-8") ayirish tenglamasi emas!
    has_equation_expr = bool(
        re.search(r"(?:\b\d+\s*[\+\*/\^=]\s*\d+\b|\b[a-z]\s*[\+\*/\^=]\s*(?:\d+|[a-z]\b)|\b\d+\s*-\s*\d+\b|\b[a-z]\s+-\s+(?:\d+|[a-z]\b)|\b\d+\s*-\s*[a-z]\b)", q_low)
    )

    if has_math_cue and (len(nums) >= 1 or has_equation_expr or len(q_low.split()) >= 7):
        return True
    if re.search(r"(?<![a-z0-9_])\d+\s*ta\b", q_low) and re.search(r"\b(?:nechta|necha|nechchi|qancha|jami|qoldi|bo'?ladi|bor)\b", q_low):
        if not re.search(r"\b(?:202[0-9]|1[0-9]{3}|dollar|yevro|rubl|valyuta|kurs|olimpiada|medal|viloyat|davlat)\b", q_low):
            return True
    if len(nums) >= 2 and ("?" in q_clean or any(w in q_low for w in ("top", "qol", "jami", "necha", "nechta", "qancha", "teng"))):
        return True
    if has_equation_expr and (
        "=" in q_low
        or bool(re.search(r"\b(?:top\w*|yech\w*|hisobla\w*|solve|x|y)\b", q_low))
    ):
        return True
    return False


_EXPLICIT_BREVITY_CONSTRAINT_RE = re.compile(
    r"(?:"
    r"(?<![a-z0-9_])\d+\s*(?:ta\s+)?(?:belgi|harf|so'?z|jumla|qator|satr)\w*(?:\s+(?:maxsimal|maksimal|gacha|ichida|bilan|da))?"
    r"|\b(?:maxsimal|maksimal|eng\s+ko'?pi|ko'?pi\s+bilan)\s+\d+\s*(?:ta\s+)?(?:belgi|harf|so'?z|jumla|qator|satr)\w*"
    r"|\b(?:faqat\s+(?:raqam|son|bitta\s+so'?z|bitta\s+son|javob(?:ni)?)\s*(?:bilan|yoz|ayt|ber)?|one\s+word|number\s+only|max\s+\d+\s*(?:chars?|characters?|words?))\b"
    r")",
    re.IGNORECASE,
)


def _has_explicit_brevity_constraint(query: str) -> bool:
    """Foydalanuvchi aniq qisqa uzunlik chegarasini ('10ta belgi maxsimal', 'faqat raqam') so'raganini aniqlaydi."""
    raw = (query or "").strip()
    if not raw or len(raw) > 260:
        return False
    return bool(_EXPLICIT_BREVITY_CONSTRAINT_RE.search(raw))


def compute_adaptive_token_budget(
    query: str,
    nlp: Dict[str, Any],
    chat_profile: str,
    *,
    available_ctx_tokens: int,
    is_webapp_req: bool = False,
    has_workspace: bool = False,
    is_impl_task: bool = False,
    has_test_harness: bool = False,
    effective_thinking: bool = False,
    is_continue_last: bool = False,
    is_math_logic: bool = False,
    is_staged_req: bool = False,
    is_underspecified_clarify: bool = False,
    governor_max_tokens: Optional[int] = None,
    chat_run_mode: Optional[str] = None,
    knowledge_lane: str = "",
) -> tuple[int, int]:
    """
    Aqlli adaptiv token boshqaruvchisi:
    So'rov tabiatiga, `fast`/`standard`/`think` rejimiga va tizim resurslari (RAM/CPU governor) holatiga qarab
    (answer_budget, think_budget) hisoblaydi.
    """
    q_low = (query or "").lower().strip()
    word_count = len(q_low.split())
    intent = nlp.get("intent", "general_chat")

    deep_request_markers = (
        "batafsil", "to'liq", "toliq", "chuqur", "reja", "ro'yxat", "royxat",
        "bosqichma", "taqqosla", "solishtir", "farqi", "strategiya", "yo'l xaritasi",
        "detailed", "step by step", "roadmap", "architecture", "explain in detail",
    )
    advice_or_explain_markers = (
        "maslahat", "tavsiya", "tushuntir", "izoh", "qanday ishlaydi", "nega", "nimaga", "nima uchun",
        "sabab", "qaysi biri", "yordam ber", "fikring", "nima qilsam", "misol", "variant",
        "prinsip", "farqi", "afzallik", "kamchilik", "1 ta", "2 ta", "3 ta", "4 ta", "5 ta",
    )
    wants_deep = any(m in q_low for m in deep_request_markers) or word_count >= 24
    wants_advice_or_explain = any(m in q_low for m in advice_or_explain_markers) or word_count >= 14
    is_formal_doc_req, formal_doc_reason = is_formal_letter_or_translation_or_coding(query)
    is_formal_letter_budget = bool(is_formal_doc_req and formal_doc_reason == "intent:formal_letter")

    is_explicit_brevity = (
        _has_explicit_brevity_constraint(query)
        and not is_webapp_req
        and not has_workspace
        and not is_impl_task
    )
    if is_underspecified_clarify:
        answer_cap = 420
        think_cap = 160
    elif is_staged_req and not has_workspace:
        answer_cap = 1600
        think_cap = 240
    elif is_webapp_req or has_workspace or is_continue_last:
        answer_cap = 2800
        think_cap = 240
    elif is_impl_task or has_test_harness or chat_profile == "coding_or_project":
        answer_cap = 2400 if wants_deep else 1900
        think_cap = 700
    elif chat_profile == "advisor_arch":
        answer_cap = 2200 if wants_deep else 1600
        think_cap = 800
    elif is_explicit_brevity:
        answer_cap = 128
        think_cap = 0
    elif is_math_logic:
        answer_cap = 1300
        think_cap = 800
    elif intent == "greeting" and word_count <= 4 and not wants_advice_or_explain:
        answer_cap = 96
        think_cap = 0
    elif chat_profile == "casual" and not wants_deep and not wants_advice_or_explain:
        answer_cap = 360
        think_cap = 0
    elif is_formal_letter_budget and not wants_deep:
        answer_cap = 950
        think_cap = 0
    elif wants_deep:
        answer_cap = 2000
        think_cap = 800
    elif wants_advice_or_explain:
        answer_cap = 900
        think_cap = 500
    elif knowledge_lane == "live_news" and not wants_deep:
        # Jonli yangilik/ob-havo/valyuta/kripto: ixcham, lo'nda va tez javob byudjeti
        answer_cap = 460
        think_cap = 0
    elif chat_profile == "factual_or_general":
        # Oddiy faktik/ensiklopedik savollar ("X kim?", "Y nima?"): ixcham 550 token byudjeti
        answer_cap = 550
        think_cap = 0
    else:
        answer_cap = 650
        think_cap = 0

    effective_ctx_limit = available_ctx_tokens
    if governor_max_tokens is not None and governor_max_tokens > 0:
        effective_ctx_limit = min(available_ctx_tokens, max(256, int(governor_max_tokens)))
        # Og'ir yuklama (eco_guard) vaqtida javobni ham, fikrlash byudjetini ham muvozanatlashtiramiz
        if not (is_webapp_req or has_workspace):
            answer_cap = min(answer_cap, max(256, int(governor_max_tokens)))
            think_cap = min(think_cap, max(256, int(governor_max_tokens) // 2))

    norm_run_mode = _normalize_chat_run_mode(chat_run_mode)
    if norm_run_mode == "fast":
        answer_cap = min(answer_cap, CHAT_RUN_MODE_MAX_TOKENS["fast"])
        effective_thinking = False
        think_cap = 0
    elif norm_run_mode == "standard":
        if is_webapp_req or has_workspace or is_continue_last:
            answer_cap = min(max(answer_cap, 3200), CHAT_RUN_MODE_MAX_TOKENS["standard"])
        else:
            answer_cap = min(answer_cap, CHAT_RUN_MODE_MAX_TOKENS["standard"])
        if effective_thinking and not is_explicit_brevity:
            think_cap = min(max(think_cap, 240), CHAT_RUN_MODE_MAX_THINK_TOKENS["standard"])
    elif norm_run_mode == "think":
        is_heavy_think = bool(
            is_webapp_req
            or has_workspace
            or is_impl_task
            or has_test_harness
            or is_math_logic
            or wants_deep
            or chat_profile in ("coding_or_project", "advisor_arch")
        )
        if not is_explicit_brevity and is_heavy_think:
            answer_cap = max(answer_cap, 4096)
        answer_cap = min(answer_cap, CHAT_RUN_MODE_MAX_TOKENS["think"])
        if effective_thinking:
            if is_explicit_brevity:
                think_cap = min(max(think_cap, 240), 320)
            elif is_heavy_think:
                think_cap = max(think_cap, 512)
            else:
                think_cap = min(max(think_cap, 240), 320)

    mode_think_ceiling = (
        CHAT_RUN_MODE_MAX_THINK_TOKENS[norm_run_mode]
        if norm_run_mode is not None
        else MAX_THINK_TOKENS
    )

    if effective_thinking:
        if intent != "greeting" and not is_underspecified_clarify and not is_explicit_brevity and effective_ctx_limit >= 2400:
            answer_cap = max(answer_cap, 1600)
        min_answer_reserve = (
            min(answer_cap, 1600)
            if effective_ctx_limit >= 2400
            else (min(answer_cap, 900) if effective_ctx_limit >= 1200 else 256)
        )
        max_think_room = max(160, effective_ctx_limit - min_answer_reserve)
        final_think = min(think_cap, mode_think_ceiling, max_think_room)
    else:
        final_think = 0
    remaining_for_answer = max(256, effective_ctx_limit - final_think)
    final_answer = min(answer_cap, remaining_for_answer)
    if norm_run_mode is not None:
        final_answer = min(final_answer, CHAT_RUN_MODE_MAX_TOKENS[norm_run_mode])
    return final_answer, final_think


