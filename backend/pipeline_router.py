"""
Qwen3.5-4B 1-Bosqich Konveyeri (Stage-1 Pipeline):
1. Aqlli Python Router (4 qat'iy rejim: simple_chat, knowledge_rag, workspace_read, workspace_edit)
2. RAG Skip Filtri, Query Normalizer va Sifat/Hajm Chegarasi (<= 2 maqola, <= 1800 belgi)
3. Prefix-Keshni (LlamaRAMCache) buzmaydigan 3 Qatlamli Prompt Konstruktori
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple
try:
    from zoneinfo import ZoneInfo
except Exception:  # pragma: no cover
    ZoneInfo = None  # type: ignore

from uzbek_nlp import normalize_uzbek_text, uzbek_stem_token
from router_rules import (
    RouteContext,
    RoutingRule,
    WebGateContext,
    evaluate_route_rules,
    evaluate_web_gate_rules,
    sort_rules,
)

RouteMode = Literal["simple_chat", "knowledge_rag", "workspace_read", "workspace_edit"]
ToolsMode = Literal["none", "read_only", "full"]
RagTarget = Literal["none", "general", "tech"]
TechCategory = Literal["backend", "frontend", "security", "devops"]
KnowledgeLane = Literal["live_news", "tech_rag", "general_rag", "direct_llm"]

MIN_VALID_SYSTEM_PROMPT_LEN = 30
MAX_RAG_DOCS = 3
MAX_RAG_CONTEXT_CHARS = 1800
MAX_FACTUAL_RAG_CHARS = 1200
MAX_TECH_RAG_DOCS = 2
MAX_TECH_RAG_CHARS = 1400
FAST_RAG_MAX_DOCS = 1
FAST_RAG_MAX_CHARS = 600
FAST_WEB_TIMEOUT_SEC = 2.0

_TASHKENT_FIXED_TZ = timezone(timedelta(hours=5))
_UZ_MONTHS = (
    "yanvar", "fevral", "mart", "aprel", "may", "iyun",
    "iyul", "avgust", "sentabr", "oktabr", "noyabr", "dekabr",
)
_UZ_WEEKDAYS = (
    "dushanba", "seshanba", "chorshanba", "payshanba", "juma", "shanba", "yakshanba",
)


def format_tashkent_time_prefix(now_dt: Optional[datetime] = None) -> str:
    """
    KV-Cache prefixini (messages[0] statik System Prompt) buzmasdan, faqat inference
    paytida oxirgi user xabari boshiga qo'shiladigan joriy O'zbekiston vaqti (Asia/Tashkent, UTC+5).
    """
    tz_tashkent = _TASHKENT_FIXED_TZ
    if ZoneInfo is not None:
        try:
            tz_tashkent = ZoneInfo("Asia/Tashkent")
        except Exception:
            tz_tashkent = _TASHKENT_FIXED_TZ
    if now_dt is None:
        dt = datetime.now(tz_tashkent)
    elif now_dt.tzinfo is None:
        dt = now_dt.replace(tzinfo=tz_tashkent)
    else:
        dt = now_dt.astimezone(tz_tashkent)
    month_name = _UZ_MONTHS[dt.month - 1]
    weekday_name = _UZ_WEEKDAYS[dt.weekday()]
    yesterday_dt = dt - timedelta(days=1)
    y_month_name = _UZ_MONTHS[yesterday_dt.month - 1]
    return (
        f"[Tizim vaqti: Bugun {dt.year}-yil {dt.day}-{month_name}, "
        f"{weekday_name}, soat {dt.strftime('%H:%M')} | "
        f"Kecha: {yesterday_dt.year}-yil {yesterday_dt.day}-{y_month_name} (O'zbekiston vaqti)]"
    )


def format_tashkent_year_hint(now_dt: Optional[datetime] = None) -> str:
    """
    KV-Cache static `messages[0]` ni buzmasdan user dinamik kontekstiga joriy yilni
    ixcham ko'rinishda beradi (footer/copyright/sana 2024 ga ketib qolmasligi uchun).
    """
    tz_tashkent = _TASHKENT_FIXED_TZ
    if ZoneInfo is not None:
        try:
            tz_tashkent = ZoneInfo("Asia/Tashkent")
        except Exception:
            tz_tashkent = _TASHKENT_FIXED_TZ
    if now_dt is None:
        dt = datetime.now(tz_tashkent)
    elif now_dt.tzinfo is None:
        dt = now_dt.replace(tzinfo=tz_tashkent)
    else:
        dt = now_dt.astimezone(tz_tashkent)
    return f"[Joriy yil: {dt.year}]"


def format_tashkent_date_label(now_dt: Optional[datetime] = None) -> str:
    """O'zbekcha joriy sanani (`2026-yil 3-dekabr`) qaytaradi."""
    tz_tashkent = _TASHKENT_FIXED_TZ
    if ZoneInfo is not None:
        try:
            tz_tashkent = ZoneInfo("Asia/Tashkent")
        except Exception:
            tz_tashkent = _TASHKENT_FIXED_TZ
    if now_dt is None:
        dt = datetime.now(tz_tashkent)
    elif now_dt.tzinfo is None:
        dt = now_dt.replace(tzinfo=tz_tashkent)
    else:
        dt = now_dt.astimezone(tz_tashkent)
    month_name = _UZ_MONTHS[dt.month - 1]
    return f"{dt.year}-yil {dt.day}-{month_name}"


_LEGACY_STATIC_DATE_ANCHOR_RE = re.compile(
    r"Bugun\s+2026-yil\s+3-dekabr\.",
)


def resolve_system_prompt_placeholders(prompt_text: str, now_dt: Optional[datetime] = None) -> str:
    """
    System prompt yuborilishidan oldin `{current_date}` belgisini hamda eskirgan
    `Bugun 2026-yil 3-dekabr.` qatorini haqiqiy joriy Toshkent sanasiga almashtiradi
    (kun davomida 100% statik qoladi -> KV-cache prefix hit saqlanadi).
    """
    text = str(prompt_text or "")
    has_placeholder = "{current_date}" in text or "{{current_date}}" in text
    has_legacy_date = bool(_LEGACY_STATIC_DATE_ANCHOR_RE.search(text))
    if not has_placeholder and not has_legacy_date:
        return text
    date_label = format_tashkent_date_label(now_dt)
    if has_placeholder:
        text = text.replace("{{current_date}}", date_label).replace("{current_date}", date_label)
    if has_legacy_date:
        text = _LEGACY_STATIC_DATE_ANCHOR_RE.sub(f"Bugun {date_label}.", text)
    return text


_PAST_OR_HISTORICAL_EVENT_RE = re.compile(
    r"\b(?:tug['’`]?il\w*|vafot\w*|o['’`]?l\w*|yashagan\w*|bo['’`]?lib\s+o['’`]?tgan|"
    r"qo['’`]?lga\s+kirit\w*|kirit\w*|kashf\s+et\w*|yarat\w*|quril\w*|tashkil\s+et\w*|"
    r"asos\s+sol\w*|jang\w*|urush\w*|hukmronlik\w*|sulola\w*|g['’`]?olib\s+bo['’`]?l\w*|yutgan\w*)\b",
    re.IGNORECASE,
)

_ON_DEMAND_TIME_CUES_RE = re.compile(
    r"(?:"
    r"\b(?:bugun\w*|hozir\w*|ertaga|joriy\s+(?:yil|sana|vaqt|oy|hafta)|"
    r"soat\s+necha\w*|vaqt\s+qancha\w*|hafta\s+kuni\w*|qaysi\s+sana\b|sana\s+necha\b|"
    r"valyuta\s+kurs\w*|dollar\s+kurs\w*|ob[- ]?havo\w*|"
    r"(?:so['’`]?nggi|oxirgi)\s+yangilik\w*|yangiliklar\w*|"
    r"today|current\s+date|what\s+time|latest\s+news)\b"
    r"|"
    r"\b(?:ariza\w*|shartnoma\w*|murojaatnoma\w*|qaror\w*|bildirishnoma\w*|bayonnoma\w*|"
    r"tilxat\w*|ishonchnoma\w*|buyruq\w*|tushuntirish\s+xati|rasmiy\s+xat|rasmiy\s+hujjat)\b"
    r")",
    re.IGNORECASE,
)


def should_attach_time_prefix(message: str) -> bool:
    """
    ON-DEMAND TIME: Vaqt belgisini FAQAT so'rovda joriy sana/vaqt/yangilik yoki
    rasmiy hujjat (xat, ariza, shartnoma, murojaatnoma, qaror) so'ralgandagina qo'shadi.
    Tarixiy, ilmiy va o'tgan zamonga oid savollarda vaqt prefiksi qo'shilmaydi (modelni joriy yilga bog'lab chalg'itmaydi).
    """
    raw = (message or "").strip()
    if not raw:
        return False
    norm = normalize_uzbek_text(raw).lower()
    if _PAST_OR_HISTORICAL_EVENT_RE.search(norm):
        return False
    return bool(_ON_DEMAND_TIME_CUES_RE.search(norm))


def is_pure_historical_query(message: str) -> bool:
    """
    Tarixiy davr, asr, sulola yoki 1000-1999 yillarga oid sof tarixiy savolni aniqlaydi
    (2020-2039 va joriy yangilik belgilari bo'lmaganda). Bunday savollarda
    `[Joriy yil: 2026]` prefiksini qo'shmaslik modelni 2026 ga tortib ketishini oldini oladi.
    """
    raw = (message or "").strip()
    if not raw:
        return False
    norm = normalize_uzbek_text(raw).lower()
    if re.search(r"\b(?:202[0-9]|203\d)\b", norm):
        return False
    if _ON_DEMAND_TIME_CUES_RE.search(norm):
        return False
    if re.search(r"\b1[0-9]{3}\b", norm):
        return True
    if _PAST_OR_HISTORICAL_EVENT_RE.search(norm) and not any(w in norm for w in ("bugun", "hozir", "bu yil", "joriy")):
        return True
    return bool(
        re.search(
            r"\b(?:asr\w*|davr\w*|sulola\w*|xonli[kg]\w*|amirli[kg]\w*|saltanat\w*|imperiya\w*|"
            r"qadimgi|o'rta\s+asr\w*|temuriylar\w*|somoniylar\w*|shayboniylar\w*|qoraxoniylar\w*|"
            r"sovet\s+davr\w*|jadid\w*)\b",
            norm,
        )
    )


# Studio muhiti va vositalar haqidagi ixcham statik qoida (~140-165 token):
# FAQAT faol loyiha / Ish muhiti / web-ilova sessiyalarida qo'llanadi ("Oddiy suhbat"da yuborilmaydi).
STUDIO_ENV_TOOLS_RULE = (
    "Ish muhiti: Sen Dasturchi Studiyasidasan (Kod, Jonli Preview va Terminal mavjud). "
    "Foydalanuvchi loyiha faylini yaratish yoki o'zgartirishni so'ragandagina <file path=\"index.html\">...</file> tegidan foydalan; "
    "oddiy tushuntirish, misol yoki qisqa kod bo'lagini chatda oddiy Markdown kod blokida yoz. "
    "Mavjud faylda kichik o'zgartirish (1-15 qator) so'ralganda butun faylni boshidan yozma — "
    "<file path=\"...\"> ichida <<<<<<< SEARCH\\n...\\n=======\\n...\\n>>>>>>> REPLACE bloki bilan tahrirla. "
    "Saqlangan fayllar Jonli Preview da ko'rinadi — chatda 'faylni yuklab olib oching' deb yozma."
)

# 1-QATLAM (100% statik — KV-cache prefix hit saqlanadi):
# Oddiy suhbatda `<file>` / `# file path="..."` ko'rsatmasi yo'q — model erkin o'ylab javob beradi.
STATIC_LAYER1_SYSTEM_PROMPT = (
    "Sen aqlli, samimiy va aniq yordamchisan — tabiiy o'zbek tilida (lotin alifbosida, qo'shimchalarni to'g'ri yozib) javob ber.\n"
    "Fikrlashda qoidalarni sanamay, faqat savol mohiyatini qisqa tahlil qil va darhol javobga o't.\n"
    "Imkoniyatlar: rasm OCR tahlili, `web_search`, bilim bazasi, Ish muhiti, Jonli Preview va Terminal.\n"
    "Savolni takrorlamay, shablon kirish ishlatmasdan to'g'ridan-to'g'ri mazmunli javob ber; "
    "joriy voqealarda `<web_context>` ga, oldingi chat uchun `<chat_memory>` (avvalgi savol va xabarlari uchun ishonchli manbadir) ga tayan. "
    "Aniq fakt, sana yoki ism manbada topilmasa nom to'qima — 'Bu bo'yicha aniq ma'lumot topa olmadim' yoki 'Bu shaxs haqida aniq ma'lumotim yo'q' de; "
    "atoqli otni taxminiy yoki buzilgan so'zga tarjima qilma.\n"
    "4. Toza yakuniy javob: kod savollariga Markdown kod blokida yoz; bosqichli so'rovda faqat so'ralgan bosqichni bajar; "
    "ichki tizim atamalari va qoida tekshiruvini tashqariga chiqarma."
)

MODEL_WEB_SEARCH_TOOL_HINT = (
    "[Jonli qidiruv vositasi: Agar manba berilmagan bo'lsa, unda aniq fakt yetishmasa yoki "
    "boshqa mavzu chiqqan bo'lsa, taxmin qilma va uzoq o'ylama — darhol aniq qidiruv so'rovini "
    '(o\'zbekcha/inglizcha/ruscha aniq nom bilan) faqat shu teg bilan yubor: '
    '<tool_call>{"name": "web_search", "arguments": {"query": "aniq qidiruv so\'rovi"}}</tool_call> '
    "va tizimdan jonli natija olgach yakuniy javob yoz. Agar manba yetarli bo'lsa, to'g'ridan-to'g'ri javob ber.]"
)

MODEL_RAG_SEARCH_TOOL_HINT = (
    "[Oflayn bilimlar bazasi: Agar texnik hujjat, tarixiy fakt yoki o'zbek tili qoidasi kerak bo'lsa "
    "va kontekstda yetarli manba bo'lmasa, taxmin qilmay shu teg bilan oflayn bazadan qidir: "
    '<tool_call>{"name": "rag_search", "arguments": {"query": "kalit so\'zlar"}}</tool_call>. '
    "Oddiy suhbatda esa to'g'ridan-to'g'ri javob ber.]"
)

MODEL_HYBRID_SEARCH_TOOL_HINT = (
    "[Qidiruv vositalari: Oflayn texnik/tarixiy baza uchun "
    '<tool_call>{"name": "rag_search", "arguments": {"query": "so\'rov"}}</tool_call>, '
    "yangi/tashqi faktlar uchun "
    '<tool_call>{"name": "web_search", "arguments": {"query": "aniq nom"}}</tool_call> '
    "ishlatishing mumkin; kerak bo'lmasa to'g'ridan-to'g'ri javob ber.]"
)

EMPTY_WEB_RETRY_WITH_TOOL_CONTEXT = (
    "<web_context>\n"
    "[Dastlabki qidiruv natija bermadi: avval "
    '<tool_call>{"name": "web_search", "arguments": {"query": "aniq inglizcha/o\'zbekcha nom"}}</tool_call> '
    'orqali o\'zing aniqroq so\'rov bilan qidir; agar shunda ham topilmasa nom/sana to\'qimasdan '
    '"Bu bo\'yicha ishonchli ma\'lumot topa olmadim" deb javob ber]\n'
    "</web_context>"
)


def should_enable_model_web_search_tool(
    *,
    web_search_enabled: bool,
    chat_run_mode: Optional[str],
    knowledge_lane: str,
    effective_workspace_active: bool,
    is_webapp_req: bool,
    is_project_code_task: bool,
    is_continue_last: bool,
    is_davom_et_msg: bool,
    is_tiny_greeting: bool,
    is_meta_self_q: bool,
    is_direct_conv_q: bool,
    is_pure_coding_puzzle: bool,
    is_memory_recall_query: bool,
    is_followup_search_req: bool,
    has_offline_rag_hits: bool,
    is_creative_or_editing: bool = False,
    is_formal_or_translation: bool = False,
) -> bool:
    """
    Modelning o'zi `<tool_call>{"name": "web_search", ...}</tool_call>` orqali aqlli qidiruv
    so'rovini yuborish huquqini Standard/Think suhbatlarda (hatto backend `if/else` regexlari
    tanimagan faktik/tarixiy/aniqlashtiruvchi savollarda ham) yoqadi.
    Fast rejimi, oddiy salomlashish, meta-savol ('sen kimsan?'), ijodiy matn/tarjima,
    sof kodlash va loyiha ish muhitini buzmaydi.
    """
    if not web_search_enabled:
        return False
    if chat_run_mode == "fast":
        return False
    if (
        is_continue_last
        or is_davom_et_msg
        or is_meta_self_q
        or is_pure_coding_puzzle
        or is_webapp_req
        or is_project_code_task
        or is_memory_recall_query
    ):
        return False
    if effective_workspace_active and not is_followup_search_req:
        return False
    if (
        is_tiny_greeting
        or is_direct_conv_q
        or is_creative_or_editing
        or is_formal_or_translation
    ) and not is_followup_search_req:
        return False
    if knowledge_lane == "tech_rag" and has_offline_rag_hits and not is_followup_search_req:
        return False
    return True


def should_enable_model_rag_search_tool(
    *,
    chat_run_mode: Optional[str],
    is_webapp_req: bool,
    is_project_code_task: bool,
    is_continue_last: bool,
    is_davom_et_msg: bool,
    is_tiny_greeting: bool,
    is_meta_self_q: bool,
    is_direct_conv_q: bool,
    is_memory_recall_query: bool,
    is_followup_search_req: bool,
    is_creative_or_editing: bool = False,
    is_formal_or_translation: bool = False,
) -> bool:
    """
    Modelning o'zi `<tool_call>{"name": "rag_search", ...}</tool_call>` orqali oflayn
    bilimlar bazasiga (hatto web o'chiq bo'lganda yoki dastlabki router RAG ni chetlab
    o'tgan texnik/faktik savollarda ham) murojaat qila olishini boshqaradi.
    """
    if chat_run_mode == "fast":
        return False
    if (
        is_continue_last
        or is_davom_et_msg
        or is_meta_self_q
        or is_webapp_req
        or is_project_code_task
        or is_memory_recall_query
    ):
        return False
    if (
        is_tiny_greeting
        or is_direct_conv_q
        or is_creative_or_editing
        or is_formal_or_translation
    ) and not is_followup_search_req:
        return False
    return True


def build_model_search_tool_hint(
    *,
    allow_web: bool,
    allow_rag: bool,
    preturn_rag_ran: bool,
    has_rag_hits: bool,
    has_strong_verified_web: bool,
    has_strong_rag_hits: bool = False,
) -> str:
    """
    2B model kontekstini ortiqcha cho'zmasdan mos tool hintni tanlaydi:
    - Web ochiq va dastlabki RAG allaqachon 0 natija bergan bo'lsa faqat `web_search` beriladi
      (2B model yangi faktlarda chalg'imasligi uchun).
    - Agar oflayn RAG allaqachon kuchli mos natija qaytargan bo'lsa (`has_strong_rag_hits=True`),
      ortiqcha `<tool_call>` shovqini berilmaydi.
    - Web o'chiq bo'lsa yoki pre-turn RAG chetlab o'tilgan bo'lsa `rag_search` taklif etiladi.
    """
    if allow_web and not has_strong_verified_web and not has_strong_rag_hits:
        if allow_rag and not preturn_rag_ran and not has_rag_hits:
            return MODEL_HYBRID_SEARCH_TOOL_HINT
        return MODEL_WEB_SEARCH_TOOL_HINT
    if allow_rag and not has_rag_hits and not has_strong_verified_web:
        if not preturn_rag_ran or not allow_web:
            return MODEL_RAG_SEARCH_TOOL_HINT
    return ""


CUSTOM_PROMPT_GROUNDING_GUARD = (
    "[Aniqlik: Savolni takrorlamay to'g'ridan-to'g'ri javob ber. Aniq fakt, sana yoki shaxs nomini manbadan aniq ol; "
    "topilmasa taxmin qilma ('Bu bo'yicha aniq ma'lumot topa olmadim' / 'Bu haqda aniq ma'lumotim yo'q').]"
)

# 2-QATLAM (Rejim qoidalari — statik 1-qatlamdan alohida, prefiks-keshni buzmaydi)
LAYER2_KNOWLEDGE_RAG_RULE = (
    "Berilgan manbalardan savolga tegishli aniq faktlarni ol va to'g'ridan-to'g'ri javob yoz; "
    "nom yoki sana topilmasa taxmin qilma ('Bu haqda aniq ma'lumotim yo'q')."
)

LAYER2_WORKSPACE_EDIT_RULE = (
    "Faqat mavjud fayllarga tayanib (fayl daraxti bo'yicha) ishla: yangi fayllar yoki katta qayta yozishda <file path=\"...\">...to'liq kod...</file> "
    "ichida yoz; mavjud faylda kichik o'zgartirish (1-15 qator: yil, matn, rang, bitta funksiya) so'ralganda fayl hajmidan qat'i nazar butun faylni boshidan yozma — "
    "qat'iy ravishda <file path=\"...\"> ichida SEARCH/REPLACE bloki bilan tahrirla (faqat mos kelmasa to'liq fayl yoz). "
    "Mavjud loyihaga yangi JS/CSS fayl qo'shganda albatta index.html dagi aniq fayl nomiga (<script src=\"...\"> / <link href=\"...\">) mos nom bilan yarat (yoki index.html ni ham birga yangila). "
    "JavaScript yozishdan oldin index.html dagi haqiqiy id va class nomlarini tekshir — faqat o'sha mavjud id/class lardan foydalan (o'ylab topilgan id ishlatma). "
    "Brauzerda ishlaydigan web-ilova va previewda alohida backend server so'ralmagan bo'lsa, mavjud bo'lmagan /api/... manzillariga fetch() qilma — barcha holat va ma'lumotlarni localStorage yoki xotirada mustaqil saqla. "
    "Fayllar Ish muhitiga avtomatik saqlanadi va Jonli Preview panelida ishga tushadi — chatda 'faylni saqlang', 'nusxalab oling' yoki 'yuklab olib oching' deb yozma."
)

LAYER2_WORKSPACE_READ_RULE = (
    "Mavjud loyiha fayllarini faqat o'qib tahlil qil va foydalanuvchining oxirgi savoliga to'g'ridan-to'g'ri javob/maslahat ber. "
    "Fayllarni o'zgartirma, eski buyruqlarni takrorlama va <file> yozma."
)

# Oddiy salomlashish / qisqa ijtimoiy iboralar
_SIMPLE_GREETING_EXACT = {
    "salom", "assalomu alaykum", "assalom", "salomlar", "hello", "hi", "hey",
    "privet", "zdravstvuy", "zdravstvuyte", "dobriy den", "dobryy den",
    "dobroye utro", "dobroe utro", "dobriy vecher", "dobryy vecher", "kak dela",
    "spasibo", "poka",
    "xayr", "xayrli kun", "xayrli tong", "xayrli kech", "qalaysan", "qalaysiz",
    "yaxshimisan", "yaxshimisiz", "ishlar qalay", "nima gap", "nima gaplar",
    "nima gaplar ishlar qalay", "nima gap ishlar qalay", "ishlaringiz qalay",
    "ishlaring qalay", "ahvollar qalay", "tinchmi", "tinchmisiz", "salomatmisiz",
    "rahmat", "raxmat", "tashakkur", "katta rahmat", "thanks", "thank you",
    "ok", "okay", "xo'p", "xop", "hop", "yaxshi", "zo'r", "zor", "tushunarli",
    "ha", "yo'q", "yoq", "mayli", "bo'ldi", "boldi", "test", "ping",
}

# RAG qidiruvini to'liq chetlab o'tadigan davomiy / formatlash buyruqlari
_RAG_SKIP_EXACT_COMMANDS = {
    "1", "2", "3", "4", "5", "6", "7", "8", "9", "0",
    "davom et", "davom ettir", "davomini yoz", "davomini ber", "davomi",
    "batafsil", "batafsilroq", "batafsil yoz", "batafsil tushuntir", "batafsilroq yoz",
    "qisqartir", "qisqaroq", "qisqacha", "qisqaroq qil", "qisqa qil",
    "jadval qil", "jadvalga sol", "jadval ko'rinishida", "jadval korinishida",
    "ro'yxat qil", "royxat qil", "xulosa qil", "xulosa ber",
    "yana", "yana yoz", "yana misol", "misol ber", "boshqa misol",
    "continue", "more", "shorter", "summarize", "table", "next",
    "ha", "yo'q", "yoq", "tushunarli", "rahmat", "raxmat", "ok", "xo'p", "xop",
}

_RAG_SKIP_PREFIX_RE = re.compile(
    r"^(?:"
    r"\d+(?:[-.\)]?\s*(?:band|qism|variant|bosqich|punkt)?)?"
    r"|davom\s+(?:et|ettir|ini\b)"
    r"|batafsil(?:roq)?(?:\s+(?:yoz|tushuntir|ayt|ber))?"
    r"|qisqar(?:tir|oq)(?:\s+(?:qil|yoz|ayt|ber))?"
    r"|jadval(?:\s+(?:qil|ga\s+sol|ko'rinishida|korinishida|tuz))?"
    r"|ro'yxat\s+qil"
    r"|royxat\s+qil"
    r"|xulosa\s+(?:qil|ber|yoz)"
    r"|uzilgan\s+oxirgi"
    r"|kelgan\s+joyidan"
    r")[\s.!?]*$",
    re.IGNORECASE,
)

# FTS5 qidiruvidan oldin olib tashlanadigan ko'makchi iboralar (uzunidan qisqasiga)
_RAG_FILLER_PHRASES: Tuple[str, ...] = (
    "tarjimai holini yozma",
    "tarjimai holini yozmang",
    "tarjimai holini yoz",
    "tarjimai holi kerak emas",
    "tarjimai holi",
    "tahlil qilib ber",
    "tahlil qilib bering",
    "tahlil qil",
    "gapirib ber",
    "gapirib bering",
    "aytib ber",
    "aytib bering",
    "yozib ber",
    "yozib bering",
    "tushuntirib ber",
    "tushuntirib bering",
    "izohlab ber",
    "izohlab bering",
    "solishtirib ber",
    "solishtirib bering",
    "ma'lumot ber",
    "ma'lumot bering",
    "malumot ber",
    "malumot bering",
    "misol keltir",
    "misol keltiring",
    "haqida gapir",
    "haqida yoz",
    "haqida ayt",
    "haqida tushuntir",
    "haqida ma'lumot",
    "haqida malumot",
    "to'g'risida",
    "tog'risida",
    "togrisida",
    "nima degani",
    "qanday ishlaydi",
    "nima uchun",
    "menga ayt",
    "assalomu alaykum",
    "ayta olasanmi",
    "ayta olasizmi",
    "aytib bera olasanmi",
    "aytib bera olasizmi",
    "kak rabotayet",
    "kak rabotaet",
    "chto takoye",
    "chto takoe",
    "kto takoy",
    "kak zashititsya",
    "kak zashchititsya",
    "kak izbezhat",
    "kak nastroit",
)

_RAG_FILLER_WORDS = {
    "haqida", "haqda", "tahlil", "qil", "qiling", "qilib", "ber", "bering",
    "yozma", "yozmang", "yoz", "yozing", "ayt", "ayting", "gapir", "gapiring",
    "tushuntir", "tushuntiring", "izohla", "izohlang", "solishtir", "solishtiring",
    "qisqacha", "qisqa", "batafsil", "batafsilroq", "menga", "bizga", "iltimos",
    "nima", "nimani", "kim", "kimlar", "qanday", "qaysi", "qachon", "qayerda",
    "nega", "nimaga", "kerak", "emas", "ekan", "edi", "bor", "yo'q", "yoq",
    "va", "ham", "bilan", "uchun", "bo'yicha", "boyicha", "aniq", "faktlar",
    "fakt", "haqiqiy", "to'liq", "toliq",
    "salom", "assalom", "bilasanmi", "bilasizmi", "olasanmi", "olasizmi",
    "privet", "zdravstvuy", "zdravstvuyte", "kak", "chto", "takoye", "takoe",
    "kto", "takoy", "dlya", "pri", "bez", "ili", "eto", "kogda", "gde", "pochemu",
    "mozhno", "nuzhno", "nastroit", "izbezhat", "zashititsya", "zashchititsya",
    "rabotayet", "rabotaet", "problem", "problemi", "problemy", "rodilsya",
}

# Workspace tahrirlash/yaratish (mutatsiya) fe'llari va belgilari
_WORKSPACE_EDIT_CUES = (
    "yarat", "yasa", "yasab", "qo'sh", "qosh", "tuzat", "to'g'rila", "togrila",
    "to'g'irla", "togirla", "o'zgartir", "ozgartir", "yangila", "o'chir", "ochir",
    "olib tashla", "almashtir", "kirit", "joylashtir", "yaxshila", "chiroyli qil",
    "bezat", "qayta yoz", "refaktor", "refactor", "optimallashtir", "tuzib ber",
    "qilib ber", "yozib ber", "ulab ber", "rangini", "fonini", "dizaynini",
    "tugma", "forma", "modal", "animatsiya", "stil", "karta",
    "create", "add", "fix", "edit", "update", "change", "modify", "remove",
    "delete", "build", "implement", "refactor", "style", "patch", "rewrite",
)

# Workspace faqat o'qish / tushuntirish / diagnostika belgilari
_WORKSPACE_READ_CUES = (
    "nima bor", "nimalar bor", "qanday fayllar", "qaysi fayl", "fayllar ro'yxati",
    "fayllar royxati", "xato qayerda", "xatolik qayerda", "muammo qayerda",
    "nega ishlamayapti", "nimaga ishlamayapti", "sababi nima", "tushuntir",
    "izohla", "ko'rsat", "korsat", "o'qib ber", "oqib ber", "tahlil qil",
    "tekshir", "ko'rib chiq", "korib chiq", "qanday ishlaydi", "tuzilishi qanday",
    "arxitekturasi", "sharhla", "nimani bajaradi", "what is in", "where is the bug",
    "explain", "inspect", "review", "show me", "list files", "read", "diagnose",
)

# Yangi web/UI sahifa yaratish so'rovlari (loyiha ochilmagan bo'lsa ham workspace_edit)
_WEB_UI_BUILD_NOUNS = (
    "index.html", "style.css", "app.js", "html", "css", "web ilova", "veb ilova",
    "web-ilova", "veb-ilova", "web sahifa", "veb sahifa", "landing", "sayt",
    "portfolio", "vizitka", "kalkulyator", "konvertor", "taymer", "todo",
    "o'yin", "oyin", "menyu", "galereya", "dashboard", "interfeys", "ui karta",
)


@dataclass(frozen=True)
class RouteDecision:
    mode: RouteMode
    use_rag: bool
    tools_mode: ToolsMode
    skip_rag_reason: Optional[str]
    normalized_rag_query: str
    rag_target: RagTarget = "none"
    tech_categories: Tuple[str, ...] = ()
    knowledge_lane: KnowledgeLane = "direct_llm"


_LEGACY_DEFAULT_PROMPT_SIGNATURES = (
    "1. Faktik aniqlik va halollik:",
    "1. Savol kontekstini avval aniqlash va faktik aniqlik:",
    "1. Kontekst va faktik aniqlik:",
    "7. Mavjud faylni tahrirlaganda butun faylni qaytadan `write` qilma",
    "Vosita aniqligi: `write_file` chaqirganda har doim `path` va to'liq `content` maydoni bo'lishi",
    "`write_file` chaqirganda doim `path` va to'liq `content` ber — `content` siz bo'sh chaqiruv chiqarma.",
    "Kichik va o'rta fayllarda (200 qatorgacha) yangilangan to'liq faylni darhol <file path=\"index.html\">",
    "Yangi yoki kichik fayllarda (<80 qator) to'liq kodni",
    "o'rniga 'bilim bazasi' yoki 'manbalar' de",
    "2025 va 2026-yil voqealari bo'lib o'tgan haqiqiy faktlardir",
    "2025 va 2026-yil voqealari allaqachon bo'lib o'tgan haqiqiy faktdir",
)


def sanitize_system_prompt(raw: Optional[str], default_prompt: str = STATIC_LAYER1_SYSTEM_PROMPT) -> str:
    """
    1-BOSQICH & 5.4 & 11-BOSQICH & CORE FREEZE: Bazada saqlanib qolgan '.' kabi buzuq/qisqa (<30 belgi) yoki
    oldingi avlod standart system_prompt qiymatlarini avtomatik yangi `default_prompt`
    (DEFAULT_SYSTEM_PROMPT) ga yangilaydi; foydalanuvchining shaxsiy promptiga tegmaydi.
    """
    cleaned = (raw or "").strip()
    if len(cleaned) < MIN_VALID_SYSTEM_PROMPT_LEN:
        return default_prompt
    if (
        cleaned != default_prompt
        and (
            cleaned.startswith("Sen tajribali Senior dasturchi va aniq bilim beruvchi shaxsiy yordamchisan.")
            or cleaned.startswith("Sen Senior dasturchi va aniq bilim beruvchi yordamchisan.")
            or cleaned.startswith("Sen tajribali Senior dasturchi va ravon fikrlaydigan yordamchisan.")
            or cleaned.startswith("Sen aqlli, samimiy va aniq yordamchisan")
        )
        and (
            any(sig in cleaned for sig in _LEGACY_DEFAULT_PROMPT_SIGNATURES)
            or "taxminiy yoki buzilgan so'zga tarjima qilma" not in cleaned
            or "4. Toza yakuniy javob:" not in cleaned
            or "Bu shaxs haqida aniq ma'lumotim yo'q" not in cleaned
            or "hujjatlashtirilmagan" in cleaned
            or "2026 hali kelmagan" in cleaned
            or "harf tushirmay" in cleaned
            or "sof lotin imlosida" in cleaned
            or "Fikrlashda qoidalarni sanamay" not in cleaned
            or "web_search" not in cleaned
            or "shablon kirish" not in cleaned
            or "qo'shimchalarni to'g'ri" not in cleaned
            or "Jonli Preview" not in cleaned
            or "rasm OCR tahlili" not in cleaned
        )
    ):
        return default_prompt
    return cleaned


def ensure_studio_awareness_in_system_prompt(
    system_prompt: Optional[str],
    studio_rule: str = STUDIO_ENV_TOOLS_RULE,
    *,
    include_studio_rule: bool = True,
) -> str:
    """
    Faol loyiha / Ish muhiti rejimida (`include_studio_rule=True`) `messages[0]` ga ixcham
    Studio/Ish muhiti (`<file path="...">`, `SEARCH/REPLACE`, avtomatik saqlash) qoidasini
    dublikatsiyasiz va statik holda biriktiradi.
    Oddiy suhbat rejimida (`include_studio_rule=False`) `<file>` qoidasi qo'shilmaydi.
    """
    base = (system_prompt or "").strip()
    if not base:
        base = STATIC_LAYER1_SYSTEM_PROMPT
    if not include_studio_rule:
        return base
    low = base.lower()
    has_studio = "dasturchi studiyasi" in low and "ish muhiti" in low
    has_tools = (
        "<file" in low
        or (("write_file" in low or "write_or_patch_file" in low) and "read_file" in low)
    )
    if (has_studio and has_tools) or studio_rule.strip().lower() in low:
        return base
    return f"{base}\n\n{studio_rule.strip()}"


def _norm_clean(text: str) -> str:
    norm = normalize_uzbek_text(text or "").lower().strip()
    norm = re.sub(r"\s+", " ", norm)
    return norm


def is_simple_greeting_or_casual(message: str) -> bool:
    """1-4 so'zli sof salomlashish yoki qisqa ijtimoiy iborani aniqlaydi (mavzuli so'rovlarni kesmaydi)."""
    cleaned = _norm_clean(message)
    if not cleaned:
        return True
    stripped = re.sub(r"[!?.,:;\"()\[\]{}]+", " ", cleaned)
    stripped = re.sub(r"\s+", " ", stripped).strip()
    if not stripped:
        return True
    if stripped in _SIMPLE_GREETING_EXACT:
        return True
    words = [w.strip("'-_") for w in stripped.split() if w.strip("'-_")]
    if not words:
        return True
    if len(words) <= 6:
        # Masalan: "salom do'stim", "salom, qalaysan?", "Nima gaplar, ishlar qalay?", "assalomu alaykum aka"
        greeting_heads = {
            "salom", "assalom", "assalomu", "hello", "hi", "hey",
            "privet", "zdravstvuy", "zdravstvuyte",
            "xayr", "xayrli", "qalaysan", "qalaysiz", "rahmat", "raxmat", "spasibo",
            "tinchmisan", "tinchmisiz", "salomatmisiz", "yaxshimisan", "yaxshimisiz",
        }
        social_fillers = greeting_heads | {
            "alaykum", "do'stim", "dostim", "aka", "uka", "opa", "ustoz", "bro", "friend",
            "yaxshimisan", "yaxshimisiz", "ishlar", "ishlaring", "ishlaringiz", "qalay", "tinchmi",
            "nima", "gap", "gaplar", "ahvollar", "ahvol", "tong", "kun", "kech", "katta",
            "tashakkur", "murod", "bot", "ai", "yordamchi", "kak", "dela", "dobriy", "dobryy",
            "dobroye", "dobroe", "den", "utro", "vecher", "poka", "yaxshi", "bormisan", "bormisiz",
        }
        if (words[0] in greeting_heads or stripped.startswith(("nima gap", "ishlar qalay", "ishlaring qalay", "ishlaringiz qalay", "ahvollar qalay"))) and all(w in social_fillers for w in words):
            return True
    return False


_FORMAL_LETTER_PATTERNS = (
    "ariza yoz", "ariza namunasi", "ariza tayyorla", "ishga kirish arizasi",
    "ta'til arizasi", "tatil arizasi", "o'z hisobidan", "rasmiy xat",
    "tushuntirish xati", "bildirishnoma yoz", "tavsiya xati", "shikoyat xati",
    "taklifnoma yoz", "bayonnoma yoz", "tilxat yoz", "ishonchnoma yoz",
    "murojaatnoma yoz", "murojaatnoma tayyorla", "shartnoma yoz", "shartnoma namunasi",
    "shartnoma tayyorla", "buyruq yoz", "buyruq namunasi",
    "rezume yoz", "rezyume yoz", "cv yoz", "motivatsion xat", "cover letter",
)

_FORMAL_DOC_DIRECT_RE = re.compile(
    r"\b(?:"
    r"ariza\w*|murojaatnoma\w*|tushuntirish\s+xati|bildirishnoma\w*|tilxat\w*|"
    r"bayonnoma\w*|ishonchnoma\w*|rasmiy\s+xat|rasmiy\s+hujjat|"
    r"(?:shartnoma\w*|buyruq\w*)\s+(?:yoz\w*|tayyorla\w*|tuz\w*|namuna\w*|shablon\w*)"
    r")\b",
    re.IGNORECASE,
)

_TRANSLATION_PATTERNS = (
    "tarjima qil", "tarjima qilib", "inglizchaga", "ingliz tiliga",
    "ruschaga", "rus tiliga", "o'zbekchaga", "ozbekchaga", "o'zbek tiliga",
    "ozbek tiliga", "nemischaga", "arabchaga", "turkchaga", "koreyschaga",
    "translate to", "translate into", "translate this",
)

_PURE_CODING_INTENT_RE = re.compile(
    r"(?:```|\b(?:def\s+\w+\s*\(|function\s+\w+\s*\(|const\s+\w+\s*=|class\s+\w+[:{]|import\s+\w+|SELECT\s+.+\s+FROM)\b|"
    r"\b(?:funksiya(?:si)?(?:ni)?|skript(?:i)?(?:ni)?|dastur(?:i)?(?:ni)?|kod(?:i)?(?:ni)?|algoritm(?:i)?(?:ni)?|klass(?:i)?(?:ni)?)\s+(?:yoz\w*|tuz\w*)|"
    r"\bwrite\s+(?:a\s+)?(?:python|js|javascript|typescript|sql|bash|c\+\+|java)\s+(?:function|script|code|program)\b)",
    re.IGNORECASE,
)

_COMMON_LIVE_MEDIA_CUES = (
    "yangilik", "xabar", "xabarlar",
    "ob-havo", "ob havo",
    "dollar kursi", "yevro kursi", "rubl kursi", "funt kursi",
    "valyuta kursi", "markaziy bank kursi",
    "bugungi", "kechagi",
    "oxirgi xabar", "oxirgi yangilik", "so'nggi xabar", "so'nggi yangilik",
    "narxi qancha", "latest news", "current price", "oav",
    "kun.uz", "gazeta.uz", "daryo.uz", "uza.uz", "qalampir.uz", "spot.uz", "xabar.uz",
    "bbc", "ozodlik", "reuters", "apnews", "aljazeera", "euronews", "dw.com",
)

_LIVE_WEB_NEWS_CUES = _COMMON_LIVE_MEDIA_CUES + (
    "songgi xabar", "songgi yangilik", "bugun", "kecha",
    "rasmiy xabar", "rasmiy bayonot", "havo harorati",
    "yangi qonun", "yangi farmon", "yangi qaror", "hukumat qarori", "prezident qarori", "prezident farmoni",
    "bozor narxi", "eng so'nggi yangilik", "eng songgi yangilik",
    "gov.uz", "president.uz", "lex.uz",
    "2025", "2026", "bu yilgi", "bugun nima bo'ldi",
)

_REALTIME_STRONG_CUES = (
    "bugun", "kecha", "oav", "valyuta", "dollar kursi", "yevro kursi", "rubl kursi",
    "ob-havo", "ob havo", "oxirgi xabar", "oxirgi yangilik", "so'nggi xabar", "so'nggi yangilik",
    "2025", "2026", "2027", "bu yil", "kun.uz", "qalampir.uz", "daryo.uz", "gazeta.uz",
    "uza.uz", "spot.uz", "xabar.uz", "gov.uz", "president.uz", "lex.uz",
    "bbc", "ozodlik", "reuters", "apnews", "aljazeera", "euronews", "dw.com",
    "theguardian", "guardian", "cnn", "nytimes", "bloomberg",
    "bitcoin", "bitkoin", "ethereum", "efirium", "kripto", "narxi bugun", "narxi qancha",
    "oltin narxi", "neft narxi", "latest news", "current price",
)

_HISTORICAL_ENTITY_GUARD_RE = re.compile(
    r"\b(?:xonli[kg]\w*|amirli[kg]\w*|sulola\w*|saltanat\w*|imperiya\w*|qadimgi|o'?rta\s+asr\w*|"
    r"temuriylar\w*|somoniylar\w*|qoraxoniylar\w*|shayboniylar\w*|jadid\w*|hukmdor\w*|"
    r"amir\s+temur|alisher\s+navoiy|ulug'?bek|bobur|jaloliddin|spitamen|to'?maris)\b",
    re.IGNORECASE,
)

_HISTORICAL_YEAR_RE = re.compile(r"\b(?:1[0-9]{3})\b")
_RECENT_YEAR_RE = re.compile(r"\b(?:202[4-9]|203\d)\b")
_ASSISTANT_SELF_QUERY_RE = re.compile(
    r"(?:"
    r"\b(?:sen|siz|o'?zing)\s+(?:kimsan|kimsiz|nimasan|nimasisiz|qaysi\s+modelsan|qanday\s+modelsan)\b"
    r"|\b(?:kimsan|kimsiz)\s*\??$"
    r"|\b(?:isming(?:iz)?|noming(?:iz)?)\s+nima\b"
    r"|\b(?:nima|nimalar)\s+qila\s+(?:olasan|olasiz)\b"
    r"|\b(?:qanday|nima)\s+yordam\s+(?:bera\s+olasan|berasan|bera\s+olasiz)\b"
    r"|\b(?:imkoniyatlaring|imkoniyating|imkoniyatlaringiz)\b"
    r"|\b(?:kim\s+(?:yaratgan|tuzgan|yasagan)|qaysi\s+(?:ai|model)\s*(?:san|siz)?)\b"
    r"|\b(?:o'?zing\s+haqingda|o'?zingni\s+tanishtir)\b"
    r"|\b(?:sen|siz)?\s*(?:rasm\w*|skrinshot\w*|surat\w*|fayl\w*|pdf\w*|hujjat\w*|audio\w*|ovoz\w*)\s+(?:ni\s+)?(?:tushun\w*|o'?qi\w*|ko'?r\w*|tan\w*|tahlil\s+qil\w*)\s*(?:olasanmi|olasizmi|bilasanmi|bilasizmi|mumkinmi)\b"
    r"|\b(?:preview|ko'?rinish|terminal|jonli\s+qidiruv|web_search|ocr)\s+(?:bormi|ishlaydimi|qanday\s+ishlaydi)\b"
    r"|\b(?:qanday|qaysi|nima)\s+(?:fayl\w*|format\w*|rasm\w*|vosita\w*)\s+(?:ni\s+)?(?:o'?qi\w*|tushun\w*|qabul\s+qil\w*|ishlat\w*)\s*(?:olasan|olasiz|oladi)\b"
    r"|\b(?:who\s+are\s+you|what\s+are\s+you|what\s+can\s+you\s+do|can\s+you\s+(?:read|see|understand)\s+(?:images?|files?|screenshots?)|introduce\s+yourself|what\s+model\s+are\s+you)\b"
    r")",
    re.IGNORECASE,
)
_USER_SELF_QUERY_RE = re.compile(
    r"\b(?:men\s+kimman|mening\s+ismim\s+nima|men\s+haqimda\s+nima\s+bilasan|who\s+am\s+i|what\s+is\s+my\s+name)\b",
    re.IGNORECASE,
)
_META_SELF_QUERY_RE = re.compile(
    r"(?:"
    + _ASSISTANT_SELF_QUERY_RE.pattern
    + r"|"
    + _USER_SELF_QUERY_RE.pattern
    + r")",
    re.IGNORECASE,
)
_GENERAL_FACTUAL_LOOKUP_RE = re.compile(
    r"\b(?:kim|kimdir|kimlar|kim\s+bo'?lgan|nima|nima\s+degani|qachon|qayerda|qayerdan|qaysi|nechanchi|nechta|"
    r"hosil\s+bo'?ladi|sababi|farqi|kto\s+takoy|chto\s+takoy?e|kogda\s+rodil\w*|dvoichn\w+\s+poisk|slozhnost\w*\s+algoritm\w*)\b",
    re.IGNORECASE,
)
_TOPIC_ABOUT_LOOKUP_RE = re.compile(
    r"\b(?:haqida|haqda|to'?g'?risida|bo'?yicha\s+(?:ma'?lumot|fakt|sharh|qisqa)|"
    r"ma'?lumot\s+ber(?:ing)?|gapirib\s+ber(?:ing)?|aytib\s+ber(?:ing)?|tanishtir(?:ing)?)\b",
    re.IGNORECASE,
)
_TOPIC_ABOUT_EXCLUDED_TOKENS = frozenset({
    "o'zim", "ozim", "o'zimni", "ozimni", "men", "mening", "biz", "bizning",
    "sen", "sening", "siz", "sizning", "o'zing", "ozing", "o'zingiz", "ozingiz",
    "shu", "o'sha", "osha", "uni", "uning", "ular", "ularning",
    "haqida", "haqda", "to'g'risida", "togrisida", "bo'yicha", "boyicha",
    "ma'lumot", "malumot", "ber", "bering", "gapirib", "aytib",
    "tanishtir", "tanishtiring", "qisqa", "qisqacha", "batafsil",
    "to'liq", "toliq", "fakt", "faktlar", "sharh", "menga", "bizga",
    "senga", "sizga", "iltimos", "ham", "bilan", "uchun", "yoki",
    "nima", "nimadir", "shuni", "buni", "bular", "shular", "haqimda", "haqingda", "haqingizda",
    "dastur", "ilova", "sayt", "loyiha", "kod", "fayl", "sahifa",
})
_TOPIC_ABOUT_SELF_PREFIX_RE = re.compile(
    r"^(?:o'?zim|men|mening|sen|sening|siz|sizning|o'?zing|o'?zingiz|biz|bizning)\b",
    re.IGNORECASE,
)


def _is_topic_about_lookup(norm: str) -> bool:
    """
    O'zbek tilidagi eng ko'p uchraydigan «<shaxs/joy/mavzu> haqida / to'g'risida /
    ma'lumot ber / gapirib ber» savollarini aniqlaydi (lekin «o'zim haqimda»,
    «sen haqingda», «bu haqida», «mening hayotim haqida» kabi o'z/olmoshli
    murojaatlarni chetlab o'tadi).
    """
    if not norm or not _TOPIC_ABOUT_LOOKUP_RE.search(norm):
        return False
    if _META_SELF_QUERY_RE.search(norm) or _TOPIC_ABOUT_SELF_PREFIX_RE.search(norm):
        return False
    toks = re.findall(r"[a-z0-9']{3,}", norm)
    subject_toks = [
        t for t in toks
        if t not in _TOPIC_ABOUT_EXCLUDED_TOKENS
        and t not in _RAG_FILLER_WORDS
        and t not in _TOPIC_STOPWORDS
    ]
    return bool(subject_toks)
_CONVERSATIONAL_NO_SEARCH_RE = re.compile(
    r"(?:"
    r"\b(?:hazil|latifa|anekdot|motivatsiya|ilhom|zerikdim|charchadim|kayfiyatim|gaplashamiz|suhbatlash)\w*\b"
    r"|\b(?:ishlar\s+qalay|ishlaring(?:iz)?\s+(?:qalay|yaxshimi)|qalaysiz|qalaysan|ahvollar\s+qalay|tinchmisiz|salomatmisiz)\b"
    r"|\b(?:fikring\s+qanday|nima\s+deb\s+o'?ylaysan|maslahat\s+ber(?:ing)?|nima\s+qilsam\s+bo'?ladi|nima\s+qilay)\b"
    r"|\b(?:e'?tiroz\s+bildirmad\w*|etiroz\s+bildirmad\w*|xafa\s+bo'?lmad\w*|jahling\s+chiqmad\w*|"
    r"nega\s+[^\n?!]{0,40}\b(?:bildirmad\w*|demad\w*|aytmad\w*|javob\s+bermad\w*|qilmad\w*)|"
    r"senga\s+[^\n?!]{0,35}\b(?:dedim|desam|aytdim|yozdim))\b"
    r")",
    re.IGNORECASE,
)
_PURE_CURRENT_DATE_TIME_QUERY_RE = re.compile(
    r"^\s*(?:bugun|hozir|ertaga|kecha)?\s*(?:(?:haftaning|bugungi|hozirgi)\s+)?"
    r"(?:qaysi\s+(?:sana|kun|kuni|oy|yil)|nechanchi\s+(?:sana|kun|oy|yil|yilgi)|sana\s+necha|"
    r"soat\s+necha\w*|vaqt\s+necha\w*|vaqt\s+qancha\w*|bugun\s+nima\s+kun)\s*[?!.]*\s*$",
    re.IGNORECASE,
)
_ENTITY_CORRECTION_CUE_RE = re.compile(
    r"\b[a-zа-яё'ʻ’-]{3,40}\s+emas\b",
    re.IGNORECASE,
)
_PURE_ARITHMETIC_EXPR_RE = re.compile(r"\b\d+\s*[\+\-\*/\^=]\s*\d+\b")

_WORD_MATH_FACTUAL_GUARD_RE = re.compile(
    r"\b(?:o'?zbekiston|ozbekiston|toshkent|samarqand|buxoro|xiva|viloyat|tuman|shahar|poytaxt|davlat|mamlakat|"
    r"aholi\w*|prezident\w*|vazir\w*|qonun\w*|farmon\w*|qaror\w*|tarix\w*|olimpiada\w*|chempion\w*|medal\w*|"
    r"dollar\w*|yevro\w*|rubl\w*|funt\w*|valyuta\w*|kurs\w*|so'?m\b|narx\w*|ob[- ]?havo\w*|havo\s+harorat\w*|"
    r"metro\w*|bekat\w*|ko'?cha\w*|prospekt\w*|daryo\w*|tog'?\w*|wikipedia|kun\.uz|gazeta\.uz|daryo\.uz|"
    r"yangilik\w*|xabar\w*|amir\s+temur|navoiy|bobur|yurish\w*|jang\w*|sulola\w*|imperiya\w*)\b",
    re.IGNORECASE,
)
_WORD_MATH_QTY_RE = re.compile(r"(?<![a-z0-9_])\d+\s*ta\b", re.IGNORECASE)
_WORD_MATH_ASK_RE = re.compile(
    r"\b(?:nechta|necha|nechchi|qancha|jami|qoldi|qoladi|bo'?ladi|boladi|bor|teng|hisobla\w*|toping|top|yuradi|ketadi)\b",
    re.IGNORECASE,
)
_WORD_MATH_UNIT_CALC_RE = re.compile(
    r"(?<![a-z0-9_])\d+(?:[.,]\d+)?\s*(?:%|foiz\w*|marta|barobar|karra|km|metr|sm|kg|gramm|litr|soat|daqiqa|minut|soniya)\b",
    re.IGNORECASE,
)
_WORD_MATH_OP_VERB_RE = re.compile(
    r"\b(?:qo'?sh\w*|ayir\w*|ko'?paytir\w*|bo'?lsak|bo'?linsa|bo'?linganda|yig'?indi\w*|ko'?paytma\w*|bo'?linma\w*|qoldiq|kvadrat\w*|ildiz\w*)\b",
    re.IGNORECASE,
)
_WORD_MATH_ELEMENTARY_UNIT_RE = re.compile(
    r"\b(?:bir|1)\s+(?:sutka|kun|hafta|soat|daqiqa|minut|yil|asr|metr|kilometr|kg|kilogramm|tonna|litr)\w*\s+(?:necha|nechta|nechchi|qancha)\b",
    re.IGNORECASE,
)


def _is_word_math_or_counting_query(norm: str) -> bool:
    """
    Oddiy arifmetik, sanoq va birlik aylantirish matnli masalalarini ("120ta mushukning oyog'i nechta",
    "5 ta olmaga 3 ta qo'shsak nechta bo'ladi", "bir sutkada necha soniya bor") ensiklopedik RAG/Web
    qidiruvidan ajratib, to'g'ridan-to'g'ri `direct_llm` ga yo'naltiradi.
    Haqiqiy geografik/tarixiy/valyuta/yil/sport/texnik fakt savollarini hech qachon kesmaydi.
    """
    if not norm or len(norm) > 240:
        return False
    if (
        _RECENT_YEAR_RE.search(norm)
        or _HISTORICAL_YEAR_RE.search(norm)
        or _WORD_MATH_FACTUAL_GUARD_RE.search(norm)
        or _EXPLICIT_EXTERNAL_LOOKUP_RE.search(norm)
        or _TECH_SECURITY_RE.search(norm)
        or _TECH_BACKEND_RE.search(norm)
        or _TECH_FRONTEND_RE.search(norm)
        or _TECH_DEVOPS_RE.search(norm)
    ):
        return False
    if _WORD_MATH_ELEMENTARY_UNIT_RE.search(norm):
        return True
    has_digit = bool(re.search(r"\d", norm))
    if not has_digit:
        return False
    if _WORD_MATH_QTY_RE.search(norm) and _WORD_MATH_ASK_RE.search(norm):
        return True
    if _WORD_MATH_UNIT_CALC_RE.search(norm) and _WORD_MATH_ASK_RE.search(norm):
        return True
    if _WORD_MATH_OP_VERB_RE.search(norm):
        return True
    return False


# Salbiy filtr: tana harorati, isitma, kasallik, dori-darmon va shaxsiy ahvol haqidagi suhbat xabarlari
_MEDICAL_BODY_TEMP_CONTEXT_RE = re.compile(
    r"\b(?:tana\s+harorat\w*|isitma\w*|ibuprofen\w*|paratsetamol\w*|paracetamol\w*|aspirin\w*|nurofen\w*|"
    r"analgin\w*|sitramon\w*|teraflyu\w*|tabletka\w*|dori(?:-?darmon)?\w*|ukol\w*|sirop\w*|antibiotik\w*|"
    r"tomog'?[ia]m\w*|tomoq\s+og'?ri\w*|boshim\w*|bosh\s+og'?ri\w*|kasal\w*|shamolla\w*|gripp\w*|"
    r"yo'?tal\w*|tumov\w*|ahvol(?:im|ing|i)\w*|sog'?li[kg]\w*)\b",
    re.IGNORECASE,
)
_FEVER_TEMP_RANGE_CTX_RE = re.compile(
    r"(?:"
    r"\b(?:harorat\w*|isitma\w*)\b.{0,35}\b(?:3[6-9]|40|41)(?:[.,]\d)?\b"
    r"|\b(?:3[6-9](?:[.,]\d)?|40(?:[.,]\d)?|41(?:[.,]\d)?)\s*(?:°|daraja\w*|gradus\w*|ga\s+tush\w*|dan\s+tush\w*|ga\s+ko'?taril\w*)\b"
    r")",
    re.IGNORECASE,
)
_PERSONAL_HEALTH_STATUS_CUE_RE = re.compile(
    r"\b(?:ahvolim\w*|o'?zimni\s+(?:yaxshi|yomon|biroz)|yaxshilandi\w*|tuzaldi\w*|tuzalyap\w*|"
    r"pasaydi\w*|tushdi\w*|ko'?tarildi\w*|og'?riyap\w*|og'?rimayap\w*|og'?ridi\w*|"
    r"tomog'?im\w*|boshim\w*|haroratim\w*|isitmam\w*|kasalman|kasal\s+bo'?ldim|shamolladim|"
    r"ichdim|ichganim\w*|ichyapman|ichayapman|qabul\s+qildim|yordam\s+berdi)\b",
    re.IGNORECASE,
)
_EXPLICIT_WEATHER_DOMAIN_RE = re.compile(
    r"\b(?:ob[- ]?havo\w*|havo\s+harorat\w*|ertaga\s+havo\w*|bugun\s+havo\w*|yomg'?ir\s+yog\w*|qor\s+yog\w*|shamol\w*|weather|forecast|pogoda|погода)\b",
    re.IGNORECASE,
)
_EXPLICIT_EXTERNAL_LOOKUP_RE = re.compile(
    r"\b(?:kun\.uz|gazeta\.uz|daryo\.uz|wikipedia|dollar\s+kurs|yevro\s+kurs|valyuta\s+kurs|"
    r"yangilik\w*|so'?nggi\s+xabar|oxirgi\s+xabar|qidirib\s+ko'?r|internetdan\s+top)\b",
    re.IGNORECASE,
)


def is_meta_or_self_query(message: str) -> Tuple[bool, str]:
    """
    Assistentning o'zi ("sen kimsan?", "nima qila olasan?") yoki foydalanuvchi profiliga oid
    ("men kimman?") savollarni aniqlaydi — bunday so'rovlarga RAG ham, internet qidiruv ham ishlamasligi kerak.
    """
    raw = (message or "").strip()
    if not raw:
        return False, ""
    norm = _norm_clean(raw)
    if len(norm.split()) > 16:
        return False, ""
    # Agar savolda haqiqiy kod/loyiha fayli tahriri yoki loyiha ichini tekshirish so'ralgan bo'lsa
    if any(
        w in norm
        for w in (
            "index.html", "style.css", "app.js", "kod yoz", "kodni",
            "faylni tahrir", "faylda nima", "loyihani", "loyihada nima",
        )
    ):
        return False, ""
    if _USER_SELF_QUERY_RE.search(norm):
        return True, "meta:user_self"
    if _ASSISTANT_SELF_QUERY_RE.search(norm):
        return True, "meta:assistant_self"
    return False, ""


def is_medical_or_body_temp_context(message: str) -> bool:
    """Tana harorati, isitma, kasallik yoki dori-darmon kontekstini aniqlaydi."""
    raw = (message or "").strip()
    if not raw:
        return False
    norm = _norm_clean(raw)
    if _MEDICAL_BODY_TEMP_CONTEXT_RE.search(norm):
        return True
    if _FEVER_TEMP_RANGE_CTX_RE.search(norm) and not _EXPLICIT_WEATHER_DOMAIN_RE.search(norm):
        return True
    return False


def is_personal_health_or_status_update(message: str) -> bool:
    """
    Foydalanuvchining o'z sog'lig'i/ahvoli yaxshilangani yoki tana harorati/dori ichgani haqidagi
    shaxsiy suhbat xabarini aniqlaydi (bunday xabarlarda web/ob-havo/RAG qidiruvi ishlamaydi).
    """
    raw = (message or "").strip()
    if not raw:
        return False
    norm = _norm_clean(raw)
    if _EXPLICIT_EXTERNAL_LOOKUP_RE.search(norm):
        return False
    if _EXPLICIT_WEATHER_DOMAIN_RE.search(norm) and not _MEDICAL_BODY_TEMP_CONTEXT_RE.search(norm):
        return False
    if _MEDICAL_BODY_TEMP_CONTEXT_RE.search(norm) and _PERSONAL_HEALTH_STATUS_CUE_RE.search(norm):
        return True
    # "ahvolim yaxshilandi", "o'zimni yaxshi his qilyapman", "biroz tuzaldim" kabi sof holat xabarlari
    if re.search(
        r"\b(?:ahvolim\s+(?:yaxshi\w*|yomon\w*|ancha\s+yaxshi\w*|tuzuk\w*)|"
        r"o'?zimni\s+(?:yaxshi|yomon|ancha\s+yaxshi)\s+his|"
        r"tuzalib\s+qoldim|tuzalyapman)\b",
        norm,
        re.IGNORECASE,
    ):
        return True
    return False


_COMMONSENSE_DIRECT_RE = re.compile(
    r"(?:"
    r"\b(?:mushuk\w*|it\w*|ot\w*|sigir\w*|qo'?y\w*|tovuq\w*|qush\w*|o'?rgimchak\w*|chumoli\w*|asalari\w*)\s+"
    r"(?:da\s+|ning\s+)?(?:nechta|necha)\s+(?:oyoq|oyog'?i|qanot\w*|ko'?z\w*|quloq\w*|bosh\w*|dum\w*)\b"
    r"|\bodam(?:da|ning)\s+(?:nechta|necha)\s+(?:barmoq|qo'?l|oyoq|ko'?z|quloq|tish)\w*\b"
    r"|\bquyosh\s+(?:qaysi\s+tomon\w*|qayerdan|qayerga)\s+(?:chiq\w*|bot\w*)\b"
    r"|\b(?:bir|1)\s+(?:hafta(?:da)?|yil(?:da)?|oy(?:da)?|kun(?:da)?)\s+(?:nechta|necha|qancha)\s+(?:kun|oy|fasl|soat)\b"
    r"|\bsuv\s+(?:necha|nechchi|qaysi)\s+(?:gradus|daraja)\w*\s+(?:qayna\w*|muzla\w*)\b"
    r"|\b(?:muz|qor)\s+(?:necha|nechchi|qaysi)\s+(?:gradus|daraja)\w*\s+(?:eri\w*|eriy\w*)\b"
    r")",
    re.IGNORECASE,
)


def _is_basic_commonsense_query(norm: str) -> bool:
    """
    Kundalik mantiqiy / boshlang'ich tabiat bilimlari ("Mushukning nechta oyog'i bor?",
    "Quyosh qaysi tomondan chiqadi?") uchun RAG/Web qidiruvni o'chirib `direct_llm` ga beradi.
    """
    if not norm or len(norm) > 160:
        return False
    if (
        _RECENT_YEAR_RE.search(norm)
        or _HISTORICAL_YEAR_RE.search(norm)
        or _WORD_MATH_FACTUAL_GUARD_RE.search(norm)
        or _EXPLICIT_EXTERNAL_LOOKUP_RE.search(norm)
        or any(cue in norm for cue in _PURE_LIVE_NEWS_CUES)
    ):
        return False
    return bool(_COMMONSENSE_DIRECT_RE.search(norm))


def is_conversational_or_direct_llm_query(message: str) -> Tuple[bool, str]:
    """
    Qidiruv va ensiklopedik RAG talab qilmaydigan jonli suhbat, arifmetika, sanoq/matnli masala,
    kundalik mantiq, shaxsiy sog'liq holati va shaxsiy maslahat so'rovlarini ajratadi.
    """
    raw = (message or "").strip()
    if not raw:
        return False, ""
    is_meta, meta_reason = is_meta_or_self_query(raw)
    if is_meta:
        return True, meta_reason
    if is_personal_health_or_status_update(raw):
        return True, "intent:personal_health_chat"
    norm = _norm_clean(raw)
    if _PURE_CURRENT_DATE_TIME_QUERY_RE.search(norm):
        return True, "intent:current_datetime_direct"
    if _PURE_ARITHMETIC_EXPR_RE.search(norm) and not _RECENT_YEAR_RE.search(norm) and not _HISTORICAL_YEAR_RE.search(norm):
        return True, "intent:pure_arithmetic"
    if _is_word_math_or_counting_query(norm):
        return True, "intent:word_math"
    if _is_basic_commonsense_query(norm):
        return True, "intent:commonsense_direct"
    if _CONVERSATIONAL_NO_SEARCH_RE.search(norm) and not _EXPLICIT_EXTERNAL_LOOKUP_RE.search(norm):
        is_entity_correction = bool(
            _ENTITY_CORRECTION_CUE_RE.search(norm)
            and (
                re.search(r"\b(?:kim|qayerda|qachon|haqida)\b", norm)
                or len(re.findall(r"[A-ZА-ЯЁ][a-zа-яё'ʻ’-]{2,}", raw)) >= 2
                or re.search(r"\b[a-zа-яё]{3,}(?:ov|ev|ova|eva|zoda|dinov|darov|mov|nov)\b", norm)
            )
        )
        has_tech_or_fact = bool(
            is_entity_correction
            or _TECH_SECURITY_RE.search(norm)
            or _TECH_BACKEND_RE.search(norm)
            or _TECH_FRONTEND_RE.search(norm)
            or _TECH_DEVOPS_RE.search(norm)
            or _RECENT_YEAR_RE.search(norm)
            or _HISTORICAL_YEAR_RE.search(norm)
            or any(c in norm for c in ("tarix", "qonun", "iqtisod", "fizika", "kimyo", "biologiya", "shahar", "davlat", "wikipedia"))
        )
        if not has_tech_or_fact:
            return True, "intent:conversational_direct"
    return False, ""


_TECH_SECURITY_RE = re.compile(
    r"(?:"
    r"\b(?:owasp|sqli|sql\s+injection|sql\s+inyeksiy\w*|sql\s+in'?y?ekts\w*|xss|cross[- ]site\s+scripting|"
    r"csrf|xsrf|path\s+traversal|directory\s+traversal|ssrf|idor|bola|broken\s+auth\w*|"
    r"command\s+injection|os\.system|subprocess|deserialization|pickle\.loads|yaml\.safe_load|"
    r"pkce|code_verifier|open\s+redirect|prompt\s+injection|"
    r"secret\s+leak\w*|hardcoded\s+(?:secret|key|password)|"
    r"parol\w*\s+xesh\w*|xeshirov\w*\s+parol\w*|password\s+hash\w*|argon2\w*|bcrypt|pbkdf2|"
    r"rate\s+limit\w*|brute[- ]?force|security\s+header\w*|http\s+security\s+header\w*|"
    r"content[- ]security[- ]policy|\bcsp\b|\bhsts\b|x[- ]content[- ]type[- ]options|nosniff|"
    r"clickjacking|kiberxavfsizlik\w*|kod\s+audit\w*|kodni\s+audit\w*|security\s+audit\w*|"
    r"xavfsizlik\s+(?:audit\w*|tekshir\w*|tahlil\w*|sarlavha\w*|qoida\w*)|"
    r"zaiflik\w*|uyazvimost\w*|vulnerabilit\w*|exploit\w*|inyeksiya\w*|in'?y?ekts\w*|timing\s+attack|hmac\.compare_digest|"
    r"samesite|xss[- ]safe|magic\s+bytes|file\s+upload\s+security|token\s+revocation|\bjti\b|replay\s+attack)\b"
    r")",
    re.IGNORECASE,
)

_TECH_SECURITY_STRONG_AUDIT_RE = re.compile(
    r"\b(?:owasp|sqli|sql\s+injection|sql\s+inyeksiy\w*|sql\s+in'?y?ekts\w*|csrf|xsrf|path\s+traversal|"
    r"directory\s+traversal|ssrf|idor|bola|broken\s+auth\w*|secret\s+leak\w*|"
    r"command\s+injection|deserialization|pickle\.loads|prompt\s+injection|"
    r"parol\w*\s+xesh\w*|xeshirov\w*\s+parol\w*|password\s+hash\w*|argon2\w*|bcrypt|pbkdf2|"
    r"rate\s+limit\w*|brute[- ]?force|security\s+header\w*|kiberxavfsizlik\w*|"
    r"kod\s+audit\w*|kodni\s+audit\w*|security\s+audit\w*|zaiflik\w*|uyazvimost\w*|vulnerabilit\w*|"
    r"magic\s+bytes|token\s+revocation)\b",
    re.IGNORECASE,
)

_TECH_BACKEND_RE = re.compile(
    r"(?:\b(?:fastapi|pydantic|uvicorn|starlette|flask|django|express|sqlalchemy|"
    r"sqlite|postgres\w*|mysql|fts5|wal\s+rejim\w*|\bwal\b|parametrlangan\s+so'?rov\w*|parameterized\s+quer\w*|"
    r"explain\s+query\s+plan|n\+1\s+(?:query|so'?rov|muammo\w*|zapros\w*)|composite\s+index\w*|select_related|prefetch_related|selectinload|joinedload|jsonb|"
    r"baze?\s+dann\w*|bazi\s+dann\w*|obrabotk\w+\s+oshib\w*|"
    r"jwt|refresh\s+token|access\s+token|bearer\s+token|oauth|cors|"
    r"rest(?:\s+api)?|graphql|grpc|webhook\w*|redis|memcached|kafka|rabbitmq|celery|\borm\b|"
    r"python\s+gil|\bgil\b|global\s+interpreter\s+lock|multithreading|multiprocessing|concurrency|mutex|semaphore|deadlock|"
    r"\bhttp\b|\bhttps\b|\btcp\b|\budp\b|\bdns\b|microservices?|mikroservis\w*|monolit\w*|\bacid\b|cap\s+theorem|"
    r"endpoint\w*|middleware|backend|bekend\w*|websocket\w*|backpressure|streamingresponse|"
    r"asyncio|to_thread|async\s*/\s*sync|async\s+va\s+sync|event\s+loop|stream\.pipeline|"
    r"dataclass\w*|typeddict|redos|catastrophic\s+backtracking|idempotency|collections\.deque|heapq|"
    r"tuple|frozenset|list\s+comprehension|dict\s+comprehension|"
    r"oop|obyektga\s+yo'?naltirilgan|inheritance|vorislik|polymorphism|polimorfizm|encapsulation|inkapsulyatsiya|"
    r"pytest|unittest|monkeypatch|"
    r"httpexception|error\s+handling|dependency\s+injection|response_model|depends\(|pagination)\b"
    r"|\bpython\b.{0,28}\b(?:list|ro'?yxat\w*|dict|dictionary|set|decorator|dekorator|generator|closure|rekursiya|recursion|funksiyalar|sinf|class|async|await)\b)",
    re.IGNORECASE,
)

_TECH_FRONTEND_RE = re.compile(
    r"\b(?:frontend\w*|front[- ]end|vanilla\s+js|typescript|type\s+narrowing|type\s+guard|vite|"
    r"react\s+hook\w*|useeffect|usestate|usememo|usecallback|useref|stale\s+closure|"
    r"dom\s+(?:manipul|boshqar|render|element|tree|daraxt)?|rendy?ering\w*\s+dom|"
    r"queryselector|addeventlistener|event\s+delegation|delegirovan\w+\s+sobit\w*|documentfragment|formdata|"
    r"canvas\s+2d|devicepixelratio|hidpi|requestanimationframe|svg\s+chart\w*|pointerdown|es\s+module\w*|\besm\b|"
    r"aria[- ]label\w*|\ba11y\b|tabindex|wcag|"
    r"fetch\s+api|fetch\s*/\s*sse|\bsse\b|server[- ]sent\s+events|eventsource|readablestream|textdecoder|abortcontroller|"
    r"tailwind|flexbox|css\s+grid|css\s+variables|overflow[- ]x|min[- ]w[- ]0|responsive\s+dizayn|innerhtml|textcontent|createelement|"
    r"xss[- ]safe\s+render\w*|localstorage|debounce|throttle|optimistic\s+ui)\b",
    re.IGNORECASE,
)

_TECH_DEVOPS_RE = re.compile(
    r"\b(?:devops|docker\w*|dockerfile|docker[- ]compose|konteyner\w*|container\w*|kubernetes|k8s|"
    r"nginx|caddy|reverse\s+proxy|obratn\w+\s+proksi|proxy_buffering|x[- ]accel[- ]buffering|buferizats\w*|"
    r"structured\s+logging|exponential\s+backoff|circuit\s+breaker|"
    r"git\s+bisect|lsof|journalctl|npm\s+ci|"
    r"systemd|ci\s*/\s*cd|github\s+actions|graceful\s+shutdown|sigterm|12[- ]factor|healthcheck)\b",
    re.IGNORECASE,
)


def classify_rag_domain(message: str) -> Tuple[RagTarget, Tuple[str, ...]]:
    """
    2-BOSQICH TEXNIK RAG vs UZVIKIPEDIYA ROUTING KLASSIFIKATORI (<0.1ms):
    - Tarixiy / ensiklopedik / umumiy savollar -> `("general", ())` (faqat `uzvikipediya` / `rag_documents`)
    - Kiberxavfsizlik / OWASP / kod auditi     -> `("tech", ("security",))` (yoki `("frontend", "security")` DOM XSS uchun)
    - Backend dasturlash (FastAPI/SQL/JWT/CORS)-> `("tech", ("backend",))`
    - Frontend (Vanilla JS/DOM/Fetch/Tailwind) -> `("tech", ("frontend",))`
    - DevOps (Docker/Nginx/Proxy/Shutdown)     -> `("tech", ("devops",))`
    """
    raw = (message or "").strip()
    if len(raw) < 3:
        return "general", ()
    norm = _norm_clean(raw)

    sec_hits = {m.group(0).lower() for m in _TECH_SECURITY_RE.finditer(norm)}
    be_hits = {m.group(0).lower() for m in _TECH_BACKEND_RE.finditer(norm)}
    fe_hits = {m.group(0).lower() for m in _TECH_FRONTEND_RE.finditer(norm)}
    do_hits = {m.group(0).lower() for m in _TECH_DEVOPS_RE.finditer(norm)}

    sec_n, be_n, fe_n, do_n = len(sec_hits), len(be_hits), len(fe_hits), len(do_hits)
    if (sec_n + be_n + fe_n + do_n) == 0:
        return "general", ()

    # Kiberxavfsizlik va kod auditi ustuvorligi
    if sec_n > 0:
        has_strong_audit = bool(_TECH_SECURITY_STRONG_AUDIT_RE.search(norm))
        # Masalan "Vanilla JS da Fetch SSE va XSS-safe DOM rendering" -> frontend + security
        if not has_strong_audit and fe_n >= 2 and sec_n == 1:
            return "tech", ("frontend", "security")
        if has_strong_audit or sec_n >= max(be_n, fe_n, do_n):
            return "tech", ("security",)
        # Security + boshqa domen teng/ikkinchi bo'lsa: asosiy domen + security
        top_other = max((("backend", be_n), ("frontend", fe_n), ("devops", do_n)), key=lambda x: x[1])
        if top_other[1] >= 2:
            return "tech", ("security", top_other[0])
        return "tech", ("security",)

    # Backend / Frontend / DevOps saralash (qat'iy kategoriya izolyatsiyasi)
    ranked = sorted(
        (("backend", be_n), ("frontend", fe_n), ("devops", do_n)),
        key=lambda x: x[1],
        reverse=True,
    )
    top_cat, top_cnt = ranked[0]
    sec_cat, sec_cnt = ranked[1]
    if sec_cnt > 0 and sec_cnt >= top_cnt:
        return "tech", (top_cat, sec_cat)
    return "tech", (top_cat,)


_PURE_LIVE_NEWS_CUES = _COMMON_LIVE_MEDIA_CUES + (
    "havo harorat",
    "ertaga havo", "bugun havo", "hozir havo", "yomg'ir yog", "yomgir yog",
    "ertaga yomg'ir", "ertaga yomgir", "bugun yomg'ir", "bugun yomgir", "qor yog",
    "weather", "forecast", "pogoda", "погода",
    "yuan kursi", "tenge kursi", "valyuta qancha", "valyuta necha",
    "dollar qancha", "dollar necha", "dollar nechchi", "so'nggi kun", "songgi kun",
    "bugun nima",
    "jahon yangilik", "jahon xabar", "dunyo yangilik", "dunyo xabar", "dunyodagi yangilik", "dunyodagi xabar",
    "bitcoin", "bitkoin", "ethereum", "efirium", "kripto", "oltin narxi", "neft narxi",
    "narxi bugun", "bugungi narx",
    "theguardian", "guardian", "cnn", "nytimes", "bloomberg",
)

_CREATIVE_OR_EDITING_DIRECT_RE = re.compile(
    r"(?:"
    r"\b(?:insho|esse|she'?r|hikoya|ertak|tabrik|reklama\s+matni|post|scenariy|ssenariy)\s+"
    r"(?:yoz\w*|tayyorla\w*|tuz\w*|to'?qi\w*|yarat\w*)"
    r"|\b(?:matn(?:ni|imni)?|xat(?:ni|imni)?)\s+(?:tahrir\w*|qayta\s+yoz\w*|soddalashtir\w*|qisqartir\w*|yaxshila\w*|parafraz\w*)"
    r"|\b(?:imlo(?:sini)?\s+tekshir\w*|uslub(?:ini)?\s+yaxshila\w*|parafraz\w*|rewrite\s+this|proofread|edit\s+this\s+text)\b"
    r")",
    re.IGNORECASE,
)


def is_live_news_query(message: str) -> bool:
    """
    Joriy kunlik yangiliklar, ob-havo, valyuta kursi, OAV va 2025-2027 yilgi zamonaviy
    voqea/faktlarni (`live_news`) eskirgan oflayn `uzvikipediya` dan qat'iy ajratuvchi funksiya.
    """
    raw = (message or "").strip()
    if len(raw) < 6:
        return False
    norm = _norm_clean(raw)
    # Tana harorati / isitma / kasallik / shaxsiy ahvol suhbatlari hech qachon live_news / ob-havo bo'lmaydi
    if is_personal_health_or_status_update(raw):
        return False
    if is_medical_or_body_temp_context(raw) and not _EXPLICIT_EXTERNAL_LOOKUP_RE.search(norm):
        return False
    has_recent_year = bool(_RECENT_YEAR_RE.search(norm))
    has_pure_cue = any(cue in norm for cue in _PURE_LIVE_NEWS_CUES)
    if not has_pure_cue and not has_recent_year:
        # Shahar + havo ("Toshkentda havo issiqmi?", "Samarqandda havo qanday?") -> live_news (ob-havo)
        if re.search(
            r"\b(?:toshkent|tashkent|samarqand|samarkand|buxoro|bukhara|andijon|farg'?ona|namangan|xiva|urganch|nukus|navoiy|jizzax|guliston|qarshi|termiz|moskva|istanbul|dubay|london)\w*\b",
            norm,
        ) and re.search(r"\b(?:havo\w*|harorat\w*|issiq\w*|sovuq\w*)\b", norm):
            return True
        # Jonli tadbir/musobaqa/o'yin + vaqt belgisi ("olimpiadasi bugun bo'lib o'tadimi", "ertaga o'yin bormi")
        if re.search(
            r"\b(?:bugun|ertaga|kecha|hozir|hozirgi|shu\s+hafta|today|tomorrow|tonight|right\s+now|live)\b",
            norm,
        ) and re.search(
            r"\b(?:olimpiad\w*|chempion\w*|turnir\w*|musobaq\w*|match\w*|o'?yin\w*|final\w*|uchrashuv\w*|saylov\w*|sammit\w*|konsert\w*|bo'?lib\s+o'?t\w*|natija\w*|hisob\w*)\b",
            norm,
        ):
            return True
        return False
    # Tarixiy yil (1000-1999) bo'lib, kuchli joriy realtime belgi va zamonaviy yil yo'q bo'lsa live_news emas
    if (
        bool(_HISTORICAL_YEAR_RE.search(norm))
        and not has_recent_year
        and not any(rc in norm for rc in _REALTIME_STRONG_CUES)
    ):
        return False
    if is_creative_or_text_editing_request(raw):
        return False
    return True


def is_creative_or_text_editing_request(message: str) -> bool:
    """Ijodiy matn (insho, she'r, hikoya, tabrik) yoki tahrirlash/parafraz so'rovlarini aniqlaydi."""
    raw = (message or "").strip()
    if not raw:
        return False
    norm = _norm_clean(raw)
    return bool(_CREATIVE_OR_EDITING_DIRECT_RE.search(norm))


def should_use_general_knowledge_rag(message: str, *, explicit_use_rag: bool = False) -> bool:
    """
    `general_rag` yo'lagiga faqat haqiqiy faktik/ensiklopedik/ilmiy/tarixiy/shaxs/joy
    bilimi talab qiluvchi savollar kiradi. Oddiy suhbat, meta-identifikatsiya ('sen kimsan?')
    va umumiy maslahat/arifmetika `direct_llm` ga yo'naltiriladi.
    """
    if explicit_use_rag:
        return True
    raw = (message or "").strip()
    if len(raw) < 4:
        return False
    is_direct, _ = is_conversational_or_direct_llm_query(raw)
    if is_direct:
        return False
    norm = _norm_clean(raw)
    factual_signals = (
        "tarix", "asar", "shoir", "yozuvchi", "olim", "alloma", "davr", "sulola", "asr",
        "imperiya", "saltanat", "poytaxt", "aholi", "prezident", "vazir", "qonun", "farmon",
        "viloyat", "tuman", "shahar", "daryo", "tog'", "mamlakat", "davlat", "ko'cha", "kocha",
        "prospekt", "maydon", "madrasa", "maqbara", "fizika", "kimyo", "biologiya", "iqtisod",
        "inflyatsiya", "geografiya", "falsafa", "adabiyot", "xotira", "yomg'ir", "yomgir",
        "momaqaldiroq", "sivilizatsiya", "olimpiada", "chempion", "medal", "wikipedia", "maqola",
        "tug'ilgan", "tugilgan", "asoschisi", "joylashgan", "nomlangan", "tarjimai",
        "xalifa", "sahoba", "ibn ", "sulton", "amir", "podshoh", "sarkarda", "laqab", "unvon",
        "quddus", "yerusalim", "jerusalem", "makka", "madina", "bag'dod", "bagdod", "damashq",
        "qohira", "istanbul", "konstantinopol", "ozod qil", "egalla", "fath", "nazoratiga ol",
        "salib", "mamluk", "abbosiy", "umaviy", "usmonli", "salohiddin", "boyazid", "temur",
        "bobur", "jang", "urush", "yurish", "vafot", "qo'zg'olon", "qozgolon",
    )
    if any(sig in norm for sig in factual_signals):
        return True
    if _HISTORICAL_YEAR_RE.search(norm) or _RECENT_YEAR_RE.search(norm) or _PLACE_URBAN_FEATURE_RE.search(norm):
        return True
    if _GENERAL_FACTUAL_LOOKUP_RE.search(norm) or _is_topic_about_lookup(norm):
        return True
    if (
        len(norm.split()) >= 3
        and re.search(
            r"\b(?:emasmi|to'?g'?rimi|rostmi|shundaymi|bo'?lganmi|qilganmi|olganmi|etganmi)\b",
            norm,
            re.IGNORECASE,
        )
    ):
        return True
    # Bosh harfli aniq atoqli ot (2+ so'z yoki nomlangan hodisa/tushuncha)
    if re.search(r'(?:"[^"]{3,}"|[A-ZА-ЯЁ][a-zа-яё\']{2,}(?:\s+[A-ZА-ЯЁ0-9][a-zа-яё0-9\']{2,})+)', raw):
        return True
    return False


def classify_knowledge_lane(
    message: str,
    *,
    route_mode: str = "knowledge_rag",
    skip_rag_reason: Optional[str] = None,
    explicit_use_rag: bool = False,
) -> Tuple[KnowledgeLane, RagTarget, Tuple[str, ...]]:
    """
    CORE FREEZE — 4 ta bir-birini kesib o'tmaydigan aniq bilim yo'nalishi:
      1. `live_news`   — joriy yangiliklar/ob-havo/valyuta -> faqat web/RSS search (oflayn tarixiy RAG o'chiq).
      2. `tech_rag`    — dasturlash (backend/frontend/devops) va kiberxavfsizlik -> faqat `tech_docs_fts`.
      3. `general_rag` — tarix, fan, ensiklopedik savollar -> `uzvikipediya` (+ yetarli bo'lmasa Wikipedia fallback).
      4. `direct_llm`  — oddiy suhbat, meta-savol ('sen kimsan'), tarjima, tahrir, ijodiy matn, workspace -> RAG/Search siz to'g'ridan-to'g'ri generatsiya.
    """
    if route_mode in ("simple_chat", "workspace_read", "workspace_edit"):
        return "direct_llm", "none", ()
    if skip_rag_reason:
        return "direct_llm", "none", ()

    raw = (message or "").strip()
    if len(raw) < 4:
        return "direct_llm", "none", ()

    # 0. Meta/self va suhbat/arifmetika savollari hech qachon RAG/Web qidiruvga kirmaydi
    is_direct, _ = is_conversational_or_direct_llm_query(raw)
    if is_direct and not explicit_use_rag:
        return "direct_llm", "none", ()

    # 1. Texnik dasturlash / kiberxavfsizlik -> faqat tech_docs_fts
    rag_target, tech_cats = classify_rag_domain(raw)
    if rag_target == "tech":
        return "tech_rag", "tech", tech_cats

    # 2. Joriy kunlik yangiliklar / ob-havo / valyuta kursi -> faqat live_news (oflayn tarixiy RAG chaqirilmaydi)
    if not explicit_use_rag and is_live_news_query(raw):
        return "live_news", "none", ()

    # 3. Ijodiy matn (insho, she'r, hikoya) yoki tahrirlash -> direct_llm (RAG/Search chaqirilmaydi)
    if not explicit_use_rag and is_creative_or_text_editing_request(raw):
        return "direct_llm", "none", ()

    # 4. Faqat haqiqiy faktik/ensiklopedik savollar -> general_rag; qolgan suhbatlar -> direct_llm
    if should_use_general_knowledge_rag(raw, explicit_use_rag=explicit_use_rag):
        return "general_rag", "general", ()
    return "direct_llm", "none", ()


def is_formal_letter_or_translation_or_coding(message: str) -> Tuple[bool, str]:
    """
    Intent Routing Filter:
    Rasmiy xat/ariza/murojaatnoma/shartnoma, tarjima yoki sof kod yozish so'rovlarida oflayn RAG va
    jonli web qidiruvni o'chirib, ortiqcha/aloqasiz kontekst qo'shilishini oldini oladi.
    Istisno: kiberxavfsizlik / kod auditi so'rovlarida kod parchasi bo'lsa ham `tech_docs_fts` (`security`) faol qoladi.
    """
    raw = (message or "").strip()
    if not raw:
        return False, ""
    norm = _norm_clean(raw)
    if any(p in norm for p in _FORMAL_LETTER_PATTERNS) or _FORMAL_DOC_DIRECT_RE.search(norm):
        return True, "intent:formal_letter"
    if any(p in norm for p in _TRANSLATION_PATTERNS):
        return True, "intent:translation"
    if _PURE_CODING_INTENT_RE.search(raw):
        if _TECH_SECURITY_RE.search(norm):
            return False, ""
        return True, "intent:pure_coding"
    return False, ""


def should_skip_rag(message: str, mode: Optional[str] = None) -> Tuple[bool, str]:
    """
    2-BOSQICH RAG SKIP QOIDASI + INTENT ROUTING FILTER:
    - `workspace_read`, `workspace_edit`, `simple_chat` rejimlarida RAG umuman ishlamaydi.
    - Rasmiy xat/ariza, tarjima, ijodiy matn/tahrir va sof kod yozish so'rovlarida RAG ishlamaydi.
    - 4 belgidan qisqa xabarlarda va davomiy / formatlash buyruqlarida ("1", "2", "davom et",
      "batafsil", "qisqartir", "jadval qil") FTS5 qidiruvi umuman ishlamaydi.
    """
    if mode in ("workspace_read", "workspace_edit", "simple_chat"):
        return True, f"mode:{mode}"

    raw = (message or "").strip()
    if len(raw) < 4:
        return True, "too_short"

    norm = _norm_clean(raw)
    stripped = re.sub(r"[!?.,:;]+$", "", norm).strip()
    if len(stripped) < 4:
        return True, "too_short"

    if stripped in _RAG_SKIP_EXACT_COMMANDS:
        return True, f"continuation_cmd:{stripped}"

    if _RAG_SKIP_PREFIX_RE.match(stripped):
        return True, "continuation_pattern"

    if is_simple_greeting_or_casual(raw):
        return True, "simple_greeting"

    direct_skip, direct_reason = is_conversational_or_direct_llm_query(raw)
    if direct_skip:
        return True, direct_reason

    intent_skip, intent_reason = is_formal_letter_or_translation_or_coding(raw)
    if intent_skip:
        return True, intent_reason

    return False, ""


_PURE_TIME_DATE_CUES = (
    "soat necha", "soat nechchi", "bugun qaysi kun", "bugun sana",
    "bugungi sana", "hafta kuni", "bugun nechanchi", "qaysi yil",
)

_FACTUAL_DOMAIN_CUES = (
    "poytaxt", "aholisi", "prezident", "vazir", "vazirlik", "qonun", "qaror",
    "farmon", "kodeks", "tarix", "viloyat", "tuman", "shahar", "daryo",
    "tog'", "mamlakat", "davlat", "universitet", "markaziy bank", "statistika",
    "reyting", "chempion", "kun.uz", "gazeta.uz", "lex.uz", "wikipedia",
    "kim bo'lgan", "kim bolgan", "qachon tug'ilgan", "qachon tugilgan",
    "qachon tashkil", "qayerda joylashgan", "asoschisi kim",
    "kitob", "asar", "roman", "doston", "shoir", "yozuvchi", "olim", "alloma",
    "muallif", "biograf", "tarjimai", "imperiya", "sulola", "saltanat",
    "jang", "urush", "yurish", "hukmdor", "amir", "xon", "sulton", "podshoh",
    "sarkarda", "fath", "qo'zg'olon", "qozgolon", "vafot",
    "kashfiyot", "nazariya", "adabiyot", "falsafa",
    "geografiya", "fizika", "kimyo", "biologiya", "madaniyat", "sivilizatsiya",
    "ko'cha", "kocha", "shoh ko'cha", "shoh kocha", "prospekt", "maydon",
    "xiyobon", "mahalla", "metro", "metropoliten", "chegaradosh", "bekat", "ko'prik", "koprik", "bozor",
    "madrasa", "maqbara", "masjid", "qal'a", "qala", "minora", "saroy",
    "obida", "yodgorlik", "me'mor", "memor", "muzey", "davr", "davri",
    "asr", "xonlik", "amirlik", "oldingi nomi", "avvalgi nomi", "nomlangan",
    "qurilgan", "barpo", "xalifa", "sahoba", "ibn ", "quddus", "yerusalim",
    "jerusalem", "makka", "madina", "bag'dod", "damashq", "qohira", "istanbul",
    "ozod qil", "egalla", "nazoratiga ol", "salib", "mamluk", "salohiddin", "laqab",
)

_PURE_ARITHMETIC_RE = re.compile(r"\b\d+\s*[\+\-\*/\^=]\s*\d+\b")
_RAG_CONTENT_TOKEN_RE = re.compile(r"[a-z0-9']{4,}")
_INLINE_CODE_SNIPPET_RE = re.compile(
    r"```|\b(?:def\s+\w+\s*\(|class\s+\w+\s*[:\(]|SELECT\s+.+\s+FROM)\b",
    re.IGNORECASE,
)

_ADVICE_ARCH_MARKERS = (
    "maslahat", "tavsiya", "arxitektura", "qay biri yaxshi", "qaysi biri yaxshi",
    "qaysi birini", "solishtir", "taqqosla", "farqi", "afzalligi", "kamchiligi",
    "optimallashtir", "xavfsiz", "zaiflik", "struktura", "strategiya", "yo'l xaritasi",
    "reja tuz", "monolit", "mikroservis", "kesh", "cache", "scale", "review",
    "nima qilsam", "fikring", "qaysi texnologiya", "qaysi baza",
)

_EXPLICIT_CODE_WRITE_VERBS = (
    "kod yoz", "kodini yoz", "funksiya yoz", "skript yoz", "dastur yoz", "yaratib ber",
    "tuzatib ber", "xatosini tuzat", "debug", "refactor", "implement", "write a function",
    "write code", "fix the bug", "kod bilan",
)

_PURE_ACKS = frozenset({
    "rahmat", "raxmat", "katta rahmat", "tashakkur", "tushunarli", "tushundim",
    "zo'r", "zor", "yaxshi", "a'lo", "ajoyib", "ok", "hop", "xo'p", "mayli",
    "tugadimi", "tayyormi",
})

_PURE_SMALLTALK_MARKERS = (
    "charchadim", "kayfiyat", "zerikdim", "hazil", "latifa",
    "soat necha", "soat nechchi", "bugun sana", "isming nima", "kimsan", "kim san",
    "qalaysan", "qalaysiz", "ishlar qalay", "nima gap",
)

_FACTUAL_EXPLAIN_MARKERS = (
    "nima", "nega", "nimaga", "nima uchun", "qanday", "tushuntir", "izoh", "sabab",
    "ta'rif", "tarif", "qachon", "kim", "qayerda", "algoritm", "isbot", "tenglama",
    "hisobla", "batafsil", "to'liq tahlil", "misol", "prinsip", "afzallik", "kamchilik",
    "sql", "database", "baza", "server", "api", "http", "react", "python", "javascript",
)


def _safe_is_memory_recall(raw: str) -> bool:
    if not raw:
        return False
    try:
        from chat_memory import is_memory_recall_query as _cm_is_memory_recall
        return bool(_cm_is_memory_recall(raw))
    except Exception:
        return False


def _match_wg_mode(ctx: WebGateContext) -> Optional[Tuple[bool, str]]:
    if ctx.route_mode in ("simple_chat", "workspace_read", "workspace_edit"):
        return False, f"mode:{ctx.route_mode}"
    return None


def _match_wg_skip_reason(ctx: WebGateContext) -> Optional[Tuple[bool, str]]:
    if ctx.skip_rag_reason:
        return False, f"skipped:{ctx.skip_rag_reason}"
    return None


def _match_wg_too_short(ctx: WebGateContext) -> Optional[Tuple[bool, str]]:
    if len(ctx.raw) < 6:
        return False, "too_short"
    return None


def _match_wg_personal_health(ctx: WebGateContext) -> Optional[Tuple[bool, str]]:
    if is_personal_health_or_status_update(ctx.raw):
        return False, "intent:personal_health_chat"
    return None


def _match_wg_memory_recall(ctx: WebGateContext) -> Optional[Tuple[bool, str]]:
    if _safe_is_memory_recall(ctx.raw):
        return False, "memory_recall"
    return None


def _match_wg_lane_non_web(ctx: WebGateContext) -> Optional[Tuple[bool, str]]:
    if ctx.knowledge_lane in ("direct_llm", "tech_rag"):
        return False, f"lane:{ctx.knowledge_lane}"
    return None


def _match_wg_lane_live_news(ctx: WebGateContext) -> Optional[Tuple[bool, str]]:
    if ctx.knowledge_lane == "live_news":
        return True, "news_or_realtime"
    return None


def _match_wg_direct_llm(ctx: WebGateContext) -> Optional[Tuple[bool, str]]:
    direct_skip, direct_reason = is_conversational_or_direct_llm_query(ctx.raw)
    if direct_skip:
        return False, direct_reason
    return None


def _match_wg_formal_or_coding(ctx: WebGateContext) -> Optional[Tuple[bool, str]]:
    intent_skip, intent_reason = is_formal_letter_or_translation_or_coding(ctx.raw)
    if intent_skip:
        return False, intent_reason
    return None


def _match_wg_greeting(ctx: WebGateContext) -> Optional[Tuple[bool, str]]:
    if is_simple_greeting_or_casual(ctx.raw):
        return False, "simple_greeting"
    return None


def _match_wg_creative(ctx: WebGateContext) -> Optional[Tuple[bool, str]]:
    if is_creative_or_text_editing_request(ctx.raw):
        return False, "intent:creative_or_editing"
    return None


def _match_wg_live_news_classifier(ctx: WebGateContext) -> Optional[Tuple[bool, str]]:
    if ctx.knowledge_lane is None and is_live_news_query(ctx.raw):
        return True, "news_or_realtime"
    return None


def _match_wg_live_news_cue(ctx: WebGateContext) -> Optional[Tuple[bool, str]]:
    if any(cue in ctx.norm for cue in _LIVE_WEB_NEWS_CUES):
        is_historical_only = (
            (bool(_HISTORICAL_YEAR_RE.search(ctx.norm)) or bool(_HISTORICAL_ENTITY_GUARD_RE.search(ctx.norm)))
            and not bool(_RECENT_YEAR_RE.search(ctx.norm))
            and not any(rc in ctx.norm for rc in _REALTIME_STRONG_CUES)
        )
        if not is_historical_only:
            return True, "news_or_realtime"
    return None


def _match_wg_local_time(ctx: WebGateContext) -> Optional[Tuple[bool, str]]:
    if any(t in ctx.norm for t in _PURE_TIME_DATE_CUES):
        return False, "local_system_time"
    return None


def _match_wg_arithmetic(ctx: WebGateContext) -> Optional[Tuple[bool, str]]:
    if _PURE_ARITHMETIC_RE.search(ctx.norm):
        return False, "pure_arithmetic"
    return None


def _match_wg_rag_fallback(ctx: WebGateContext) -> Optional[Tuple[bool, str]]:
    rag_missing_or_weak = ctx.rag_hits_count <= 0 or int(ctx.rag_top_confidence or 0) < 72
    if not rag_missing_or_weak:
        return None
    fallback_reason = "rag_fallback" if ctx.rag_hits_count <= 0 else "rag_fallback_low_conf"
    if any(c in ctx.norm for c in _FACTUAL_DOMAIN_CUES) or bool(_HISTORICAL_YEAR_RE.search(ctx.norm)):
        return True, fallback_reason
    if _is_topic_about_lookup(ctx.norm):
        return True, fallback_reason
    if _GENERAL_FACTUAL_LOOKUP_RE.search(ctx.norm) and not _META_SELF_QUERY_RE.search(ctx.norm):
        content_toks = [
            t for t in _RAG_CONTENT_TOKEN_RE.findall(ctx.norm)
            if t not in _RAG_FILLER_WORDS and t not in _TOPIC_STOPWORDS
        ]
        if content_toks:
            return True, fallback_reason
    return None


WEB_GATE_RULES: Tuple[RoutingRule[Tuple[bool, str]], ...] = sort_rules((
    RoutingRule("mode_guard", 10, "Skip live web search for simple_chat/workspace modes", _match_wg_mode),
    RoutingRule("skip_reason_guard", 20, "Honor explicit skip_rag_reason", _match_wg_skip_reason),
    RoutingRule("too_short_guard", 30, "Skip live web search for queries under 6 chars", _match_wg_too_short),
    RoutingRule("personal_health_guard", 40, "Keep personal health/status chat offline", _match_wg_personal_health),
    RoutingRule("memory_recall_guard", 50, "Keep chat memory recall offline", _match_wg_memory_recall),
    RoutingRule("lane_non_web_guard", 60, "Isolate direct_llm and tech_rag from web search", _match_wg_lane_non_web),
    RoutingRule("lane_live_news_allow", 70, "Always search web for live_news lane", _match_wg_lane_live_news),
    RoutingRule("direct_llm_guard", 80, "Keep conversational/direct LLM prompts offline", _match_wg_direct_llm),
    RoutingRule("formal_or_coding_guard", 90, "Keep formal letters, translation, and coding offline", _match_wg_formal_or_coding),
    RoutingRule("simple_greeting_guard", 100, "Keep greetings and casual remarks offline", _match_wg_greeting),
    RoutingRule("creative_editing_guard", 110, "Keep creative writing/text editing offline", _match_wg_creative),
    RoutingRule("live_news_classifier_allow", 120, "Allow web search when unclassified query is live news", _match_wg_live_news_classifier),
    RoutingRule("live_news_cue_allow", 130, "Allow web search on live news cues unless strictly historical", _match_wg_live_news_cue),
    RoutingRule("local_system_time_guard", 140, "Answer current time/date from local system clock", _match_wg_local_time),
    RoutingRule("pure_arithmetic_guard", 150, "Keep pure arithmetic offline", _match_wg_arithmetic),
    RoutingRule("rag_fallback_allow", 160, "Fallback to web when offline RAG is missing or weak (<72)", _match_wg_rag_fallback),
))


def should_trigger_live_web_search(
    message: str,
    *,
    rag_hits_count: int = 0,
    rag_top_confidence: int = 100,
    route_mode: str = "knowledge_rag",
    skip_rag_reason: Optional[str] = None,
    knowledge_lane: Optional[KnowledgeLane] = None,
) -> Tuple[bool, str]:
    """
    Jonli internet qidiruvi (`web_search.py`) qachon ishga tushishini aniqlaydi (4-yo'nalishli qat'iy izolyatsiya):
    - `direct_llm` / `tech_rag` / workspace / salomlashish / meta-self / tarjima / ijodiy matn -> False.
    - `live_news` (yangiliklar, ob-havo, valyuta kursi, joriy voqealar) -> True ("news_or_realtime").
    - `general_rag` (tarix/fan/ensiklopediya) da oflayn `uzvikipediya` 0 natija yoki past moslik (`< 72`)
      bersa Wikipedia API / web fallback -> True ("rag_fallback" / "rag_fallback_low_conf").
    """
    raw = (message or "").strip()
    ctx = WebGateContext(
        raw=raw,
        norm=_norm_clean(raw) if raw else "",
        route_mode=route_mode,
        skip_rag_reason=skip_rag_reason,
        knowledge_lane=knowledge_lane,
        rag_hits_count=rag_hits_count,
        rag_top_confidence=rag_top_confidence,
    )
    return evaluate_web_gate_rules(ctx, WEB_GATE_RULES, default=(False, "covered_by_offline_rag"))


def normalize_rag_query(message: str) -> str:
    """
    QUERY NORMALIZER:
    FTS5 ga yuborishdan oldin ko'makchi iboralarni ("haqida", "tahlil qil",
    "gapirib ber", "tarjimai holini yozma" va h.k.) olib tashlab, faqat asosiy kalit so'zlarni qoldiradi.
    """
    norm = _norm_clean(message)
    if not norm:
        return ""

    cleaned = norm
    # 0) Foydalanuvchi tuzatishi ("men senga Hayot Shamsiddinov dedim faxriddin emas") -> faqat tuzatilgan obyekt
    m_corr = re.search(
        r"(?:men\s+)?(?:senga|sizga)?\s*([a-z0-9а-яё'’-]+(?:\s+[a-z0-9а-яё'’-]+){0,3})\s+(?:dedim|aytdim|yozdim|so'?radim)\s*,?\s*[a-z0-9а-яё'’-]+\s+emas\b",
        cleaned,
        flags=re.IGNORECASE,
    )
    if m_corr and m_corr.group(1).strip():
        cleaned = m_corr.group(1).strip()
    else:
        cleaned = re.sub(r",?\s*\b[a-z0-9а-яё'’-]{3,}\s+emas\b", " ", cleaned, flags=re.IGNORECASE)
    # 1) Ko'p so'zli ko'makchi iboralarni olib tashlash
    for phrase in _RAG_FILLER_PHRASES:
        cleaned = re.sub(
            rf"(?<![a-z0-9']){re.escape(phrase)}(?![a-z0-9'])",
            " ",
            cleaned,
            flags=re.IGNORECASE,
        )

    # 2) Tinish belgilarini bo'shliqqa aylantirish (o'zbek apostrofi ' va chiziqcha ichki bog'lanishni saqlab)
    cleaned = re.sub(r"[,.;:!?()\[\]{}\"«»<>]+", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    # 3) Yagona ko'makchi so'zlarni filtrlash
    tokens = []
    for tok in cleaned.split():
        t_clean = tok.strip("'-_")
        if not t_clean or len(t_clean) < 2:
            continue
        if t_clean in _RAG_FILLER_WORDS:
            continue
        tokens.append(t_clean)

    if tokens:
        return " ".join(tokens)

    # Xavfsiz fallback: agar barcha so'zlar ko'makchi bo'lib chiqsa, tinish belgisiz asl so'zlarni qaytarish
    fallback = re.sub(r"[,.;:!?()\[\]{}\"«»<>]+", " ", norm)
    return re.sub(r"\s+", " ", fallback).strip()


_UNDERSPECIFIED_CONCRETE_CUES = (
    "portfolio", "vizitka", "blog", "landing", "kafe", "restoran", "do'kon", "dokon",
    "internet", "kalkulyator", "taymer", "sekundomer", "konvertor", "konverter", "todo", "to-do",
    "dashboard", "galereya", "menyu", "o'yin", "oyin", "karta", "forma", "jadval", "modal",
    "navbar", "sidebar", "footer", "header", "html", "css", "js", "javascript", "typescript",
    "react", "vue", "python", "fastapi", "flask", "django", "sql", "sqlite", "api", "bot",
    "telegram", "chart", "grafik", "animatsiya", "dark", "responsive", "rang", "tugma",
    "dizayn", "interfeys", "test", "xato", "bug", "tuzat", "audit", "tekshir", "masala",
    "oddiy sahifa", "sodda sahifa",
)


def is_underspecified_creation_request(
    message: str,
    *,
    has_nonempty_files: bool = False,
) -> bool:
    """
    'menga sayt yasab ber', 'dastur yozib ber' kabi qisqa va tafsilotsiz yaratish so'rovlarini aniqlaydi.
    Aniq domenga/faylga ega so'rovlar ('portfolio sahifa yarat', 'index.html yarat') va bo'sh bo'lmagan
    mavjud loyihadagi tahrirlar False qaytaradi (ReAct Agent darhol ishlaydi).
    """
    if has_nonempty_files:
        return False
    raw = (message or "").strip()
    if not raw:
        return False
    norm = _norm_clean(raw)
    words = [w for w in norm.split() if w]
    if len(words) > 8 or len(norm) > 64:
        return False
    if re.search(
        r"\b[a-z0-9_\-./]+\.(?:html|htm|css|scss|js|jsx|ts|tsx|py|sql|json|md|yaml|yml|svg)\b",
        norm,
        re.IGNORECASE,
    ):
        return False
    if any(cue in norm for cue in _UNDERSPECIFIED_CONCRETE_CUES):
        return False
    has_generic_target = bool(
        re.search(
            r"\b(?:sayt|veb\s*sayt|web\s*sayt|web\s*ilova|veb\s*ilova|ilova|dastur|programma|loyiha|sahifa)\w*\b",
            norm,
            re.IGNORECASE,
        )
    )
    has_generic_build_verb = bool(
        re.search(r"\b(?:yarat\w*|yasa\w*|qil\w*|tuz\w*|yoz\w*)\b", norm, re.IGNORECASE)
    )
    return has_generic_target and has_generic_build_verb


# ==============================================================================
# 8-BOSQICH: YAGONA INTENT, WEB-APP, WORKSPACE VA PROFIL KLASSIFIKATORLARI
# (`app.py` va `pipeline_router.py` o'rtasidagi ziddiyatlarni yo'qotish uchun)
# ==============================================================================

WORKSPACE_CONTEXT_CUES: Tuple[str, ...] = (
    "loyiha", "fayl", "preview", "terminal", "snapshot", "orqaga qaytar", "rollback",
    "workspace", "papka", "index.html", "style.css", "app.js", "app.ts", "main.py",
    "tugma", "button", "sahifa", "dizayn", "layout", "modal", "navbar", "sidebar",
    "header", "footer", "forma", "rang", "tema", "dark mode", "responsive", "dom",
    "ishlamayapti", "buzildi", "xatoni tuzat", "xatosini tuzat", "kodni tuzat",
    "kodga qo'sh", "qo'shib ber", "qosh", "o'zgartir", "ozgartir", "yangila",
)

_WEBAPP_EXPLICIT_BUILD_PHRASES: Tuple[str, ...] = (
    "web ilova", "veb ilova", "ilova yarat", "ilovasini yarat", "ilovasini tuz",
    "sayt yarat", "sayt tuz", "sayt yasab", "sayt qilib", "veb-sayt", "veb sayt", "web sayt",
    "sahifa yarat", "sahifa yasa", "sahifa qilib", "sahifa tuz",
    "kalkulyator", "taymer", "sekundomer",
    "konvertor", "konverter", "to-do", "todo", "internet do'kon", "internet dokon", "onlayn do'kon",
    "landing", "dashboard", "portfolio", "portfel", "vizitka", "menyu", "galereya",
    "html css", "index.html", "style.css", "app.js",
    "loyiha yarat", "shu loyiha", "loyiha uchun", "loyihani", "loyihaga",
    "kodlarni yoz", "o'yin yarat", "oyin yarat", "forma yarat", "jadval yarat", "panel yarat",
)

_PURE_CONCEPT_QUESTION_RE = re.compile(
    r"\b(?:nima|nima\s+degani|qanday\s+ishlaydi|farqi\s+nima|afzalligi|kamchiligi|"
    r"ta'?rifi|tushuntir\w*|izohla\w*|tarixi|what\s+is|how\s+does|difference\s+between)\b",
    re.IGNORECASE,
)


_WORKSPACE_ADVISORY_PHRASES: Tuple[str, ...] = (
    "nimalar qo'sh", "nimalar qosh", "nima qo'sh", "nima qosh",
    "yana nima", "yana nimalar", "qanday qo'sh", "qanday qosh",
    "maslahat", "taklif", "g'oya", "goya", "fikring", "tavsiyang",
    "nima deysiz", "nima deysan", "nima yetishmayapti", "nima kam",
    "qanday yaxshila", "qanday rivojlantir", "qanday kengaytir",
    "qanday imkoniyat", "qanday funksiya", "qaysi funksiya",
    "nima qilsak", "nima qilsam", "qanday qilsak",
    "mumkinmi", "bo'ladimi", "boladimi", "kerakmi", "yaxshimi", "afzalmi",
    "what else", "what features", "what can we add", "suggestions",
    "any ideas", "how can we improve", "recommend",
)

_WORKSPACE_MODAL_Q_RE = re.compile(
    r"(?:\b\w+(?:ishimiz|sak|sam|sakmi|sammi)\s+(?:mumkin|yaxshi|kerak|bo'?ladi\w*|afzal)\b|"
    r"\bmumkin\s*\??$)",
    re.IGNORECASE,
)

_WORKSPACE_DIRECT_MUTATION_CMD_RE = re.compile(
    r"(?:"
    r"(?:yarat|yasa|qo'?sh|tuzat|to'?g'?rila|to'?g'?irla|o'?zgartir|yangila|o'?chir|almashtir|bezat|yoz|qil)(?:ib)?\s+(?:ber\w*|chiq\w*|qo'?y\w*|tashla\w*)"
    r"|\b(?:yarat|yasa|qo'?sh|tuzat|to'?g'?rila|to'?g'?irla|o'?zgartir|yangila|o'?chir|almashtir|bezat|refaktor|refactor|patch|implement|delete|remove|rewrite)(?:ing|la)?\b"
    r"|\b(?:index\.html|style\.css|app\.js)\s+(?:yarat|yoz|tuzat|yangila|tahrirla)\b"
    r")",
    re.IGNORECASE,
)


def is_workspace_advisory_or_discussion_query(query: str) -> bool:
    """
    Loyiha/sayt haqidagi maslahat, g'oya, taklif va muhokama savollarini
    ("loyihamizga yana nimalar qo'shishimiz mumkin?", "qanday yaxshilasak bo'ladi?",
    "taklif/g'oya/fikring nima?") kod yozish/tahrirlash buyrug'idan ajratadi.
    """
    raw = (query or "").strip()
    if not raw:
        return False
    norm = _norm_clean(raw)
    if not norm:
        return False

    has_direct_imperative = bool(_WORKSPACE_DIRECT_MUTATION_CMD_RE.search(norm))
    if any(p in norm for p in _WORKSPACE_ADVISORY_PHRASES) or _WORKSPACE_MODAL_Q_RE.search(norm):
        if not re.search(
            r"(?:qo'?sh|tuzat|o'?zgartir|yarat|yasa|yangila|yoz|qil)(?:ib)?\s+(?:ber|qo'?y|chiq)",
            norm,
        ):
            return True

    if raw.rstrip().endswith("?") and not has_direct_imperative:
        if not re.search(r"\b(?:yarat|yasa|qo'?sh|tuzat|o'?zgartir|yangila|o'?chir|yoz|qil)\b", norm):
            return True
    return False


_READONLY_NO_EDIT_CUES: Tuple[str, ...] = (
    "hech qanday faylni o'zgartirma",
    "hech qanday faylni ozgartirma",
    "faylni o'zgartirma",
    "faylni ozgartirma",
    "fayllarni o'zgartirma",
    "fayllarni ozgartirma",
    "kodni o'zgartirma",
    "kodni ozgartirma",
    "o'zgartirmasdan",
    "ozgartirmasdan",
    "faqat o'qi",
    "faqat oqi",
    "faqat tahlil",
    "read-only",
    "readonly",
    "do not modify",
    "don't modify",
    "without modifying",
)


def is_host_repo_inspection_query(query: str) -> bool:
    """
    Murod Studio'ning o'z kod bazasini (host repo: frontend + backend fayllar, arxitektura,
    real fayl/funksiya nomlari, terminal orqali o'qish/qidirish) READ-ONLY tekshirish so'rovini aniqlaydi.
    Inline tashlangan SQL/kod parchasini tahlil qilish so'rovlariga noto'g'ri ishlamasligi kerak.
    """
    q_low = _norm_clean(query)
    if not q_low:
        return False

    has_explicit_repo_anchor = bool(
        re.search(
            r"\b(?:repozitor\w*|kod\s+baza\w*|codebase|server\.ts|app\.py|react_agent|pipeline_router|murod\s+studio|src/|backend/)\b",
            q_low,
        )
    )
    has_frontend_and_backend = "frontend" in q_low and "backend" in q_low
    has_inspect_action = bool(
        re.search(
            r"\b(?:tahlil|audit|tekshir|o'qi|oqi|aniqla|ko'rib\s+chiq|korib\s+chiq|qidir|inspect|analyze|analyse|explore|read|list|tree)\b",
            q_low,
        )
    )
    has_file_or_terminal_ask = bool(
        re.search(
            r"\b(?:fayl\w*|terminal\w*|papka\w*|tuzil\w*|file\w*|directory|tree)\b",
            q_low,
        )
    )
    has_project_self_ref = bool(
        re.search(r"\b(?:loyiha\w*|project|repo)\b", q_low)
    )
    has_no_edit_cue = any(c in q_low for c in _READONLY_NO_EDIT_CUES)

    # Inline kiritilgan katta kod/SQL/log matnini tahlil qilish so'rovini host repo deb o'ylamaymiz
    is_inline_pasted_snippet = (
        len(query or "") > 1600
        and not has_explicit_repo_anchor
        and not has_frontend_and_backend
        and not has_no_edit_cue
    )
    if is_inline_pasted_snippet:
        return False

    if has_explicit_repo_anchor and (has_inspect_action or has_no_edit_cue or has_file_or_terminal_ask):
        return True
    if has_frontend_and_backend and (has_inspect_action or has_no_edit_cue):
        return True
    if has_project_self_ref and has_file_or_terminal_ask and (has_inspect_action or has_no_edit_cue):
        return True
    if has_no_edit_cue and has_file_or_terminal_ask and has_inspect_action:
        return True
    return False


def is_explicit_webapp_request(query: str) -> bool:
    """
    Yagona manba (Single Source of Truth): foydalanuvchi oddiy JS/Python masala yoki
    nazariy savol ("HTML nima?", "CSS grid qanday ishlaydi?") hamda maslahat/g'oya
    savollari emas, balki haqiqiy web-ilova / sayt / UI yaratishni so'raganini aniqlaydi.
    """
    q_low = _norm_clean(query)
    if not q_low:
        return False

    # Read-only tahlil / "hech qanday faylni o'zgartirma" / host kod bazasini o'qish so'rovlari
    # HECH QACHON yangi web-ilova yaratish (workspace_edit) deb noto'g'ri yo'naltirilmasin!
    if any(c in q_low for c in _READONLY_NO_EDIT_CUES) or is_host_repo_inspection_query(query):
        return False

    has_explicit_web_tech = bool(
        re.search(
            r"\b(?:veb|web|sayt|portfel|portfolio|html|css|ui|dom|brauzer|browser|frontend|landing|index\.html|style\.css)\b",
            q_low,
        )
        or any(
            w in q_low
            for w in ("web ilova", "veb ilova", "veb-sayt", "veb sayt", "web sayt", "sahifa yarat", "html css")
        )
    )
    is_non_web_script_ask = bool(
        re.search(r"\b(?:python|py|sql|sqlite|bash|shell|cli|konsol|terminal\s+skript|c\+\+|java|rust|golang)\b", q_low)
    )
    if is_non_web_script_ask and not has_explicit_web_tech:
        return False

    if is_workspace_advisory_or_discussion_query(query):
        return False

    has_build_or_edit_verb = any(cue in q_low for cue in _WORKSPACE_EDIT_CUES) or bool(
        re.search(r"\b(?:yoz\w*|tuz\w*|yas\w*|qil\w*|yarat\w*|build|create|make|generate)\b", q_low)
    )
    # "HTML nima?", "CSS flexbox qanday ishlaydi?", "UI va UX farqi nima?" kabi nazariy savollar web-ilova yaratish EMAS!
    if _PURE_CONCEPT_QUESTION_RE.search(q_low) and not has_build_or_edit_verb:
        return False

    if any(p in q_low for p in _WEBAPP_EXPLICIT_BUILD_PHRASES):
        return True
    if has_build_or_edit_verb and (
        any(n in q_low for n in ("sahifa", "karta", "blog", "dizayn", "interfeys"))
        or bool(re.search(r"\b(?:veb|web|sayt|portfel|html|css|ui)\b", q_low))
    ):
        return True
    return False


_WS_CONTEXT_NOUNS: Tuple[str, ...] = (
    "fayl", "loyiha", "kod", "index.html", "style.css", "app.js", "html", "css",
    "tugma", "sahifa", "rang", "fon", "dizayn", "ekran", "oyna", "menyu",
    "preview", "terminal", "xato", "bug", "komponent", "skript", "panel",
    "karta", "forma", "modal", "animatsiya", "shrift", "sayt", "ilova",
    "project", "file", "button", "page", "ui", "layout", "header", "footer",
)

_WS_EXACT_BOUNDARY_NOUNS_RE = re.compile(
    r"(?<![a-z0-9_])(?:index\.html|style\.css|app\.js|html|css|js|ui|bug|bugs|page|pages|file|files|project|projects|button|buttons|layout|header|footer|preview|terminal)(?![a-z0-9_])",
    re.IGNORECASE,
)
_WS_STEM_BOUNDARY_NOUNS_RE = re.compile(
    r"(?<![a-z0-9'ʻ`])(?:fayl|loyiha|kod|tugma|sahifa|rang|fon|dizayn|ekran|oyna|menyu|xato|komponent|skript|panel|karta|forma(?!t(?:\b|lar|i|ida|da|ga|dan))|modal|animatsiya|shrift|sayt|ilova)",
    re.IGNORECASE,
)
_WS_EDIT_CUE_BOUNDARY_RE = re.compile(
    r"(?<![a-z0-9'ʻ`])(?:"
    + "|".join(
        re.escape(c)
        for c in sorted(_WORKSPACE_EDIT_CUES, key=len, reverse=True)
    )
    + r")(?:(?![a-z0-9_])|(?=[a-z]*(?:la|lash|tir|ib|gin|ing|san|aylik|aman)))",
    re.IGNORECASE,
)


_WS_EXTENDED_BOUNDARY_NOUNS_RE = re.compile(
    r"(?<![a-z0-9_])(?:papka|workspace|navbar|sidebar|tema|theme|dom|app\.ts|main\.py)(?![a-z0-9_])",
    re.IGNORECASE,
)


def _has_ws_context_noun(norm: str) -> bool:
    if not norm:
        return False
    return bool(
        _WS_EXACT_BOUNDARY_NOUNS_RE.search(norm)
        or _WS_STEM_BOUNDARY_NOUNS_RE.search(norm)
        or _WS_EXTENDED_BOUNDARY_NOUNS_RE.search(norm)
    )


def has_explicit_workspace_cue_words(query: str) -> bool:
    """
    Foydalanuvchi savolida haqiqiy workspace/UI/fayl so'zlari borligini so'z chegarasi
    (`\\b`) bilan tekshiradi — "domla", "telefon", "qarang", "reforma", "informatsiya"
    kabi umumiy o'zbekcha so'zlarni yolg'on `dom`/`fon`/`rang`/`forma` deb adashtirmaydi.
    """
    norm = _norm_clean(query)
    if not norm:
        return False
    return _has_ws_context_noun(norm)


def _has_ws_edit_cue(norm: str) -> bool:
    if not norm:
        return False
    return bool(_WS_EDIT_CUE_BOUNDARY_RE.search(norm))


def _has_ui_edit_verb_and_noun(norm: str) -> bool:
    if not norm:
        return False
    return bool(
        re.search(r"\b(?:qil|qilib\s+ber|qo'?y)\b", norm)
        and any(
            ui in norm
            for ui in (
                "rang", "ko'k", "kok", "qizil", "yashil", "oq", "qora", "katta", "kichik",
                "tugma", "forma", "sarlavha", "fon", "dizayn", "shrift", "css", "html", "js",
            )
        )
    )


_PURE_ENCYCLOPEDIC_WS_BYPASS_RE = re.compile(
    r"\b(?:kim|kimdir|kimlar|kim\s+bo'?lgan|nima|nima\s+degani|qachon\s+tug'?ilgan|"
    r"qayerda\s+joylashgan|poytaxti|tarixi|formulasi|qonuni|farqi\s+nima(?:da)?|"
    r"nega\s+kerak|nima\s+uchun\s+kerak|qanday\s+ishlaydi|solishtir\w*|taqqosla\w*|"
    r"yaxshiroq\w*|afzalroq\w*|afzalmi|ustun\w*|qaysi\s+(?:biri|format|usul|texnologiya|til|kutubxona|freymvork)|vs\.?)\b",
    re.IGNORECASE,
)

_GENERIC_CONTINUATION_NO_WS_RE = re.compile(
    r"^(?:qo'?shimcha\s+ma'?lumot(?:\s+ber\w*|\s+ayt\w*)?|yana\s+ma'?lumot(?:\s+ber\w*|\s+ayt\w*)?|"
    r"batafsil(?:roq)?(?:\s+ayt\w*|\s+ber\w*|\s+tushuntir\w*)?)[\s.!?]*$",
    re.IGNORECASE,
)


def _is_pure_encyclopedic_workspace_bypass(norm: str) -> bool:
    """
    Ochiq loyihada ham loyiha/fayl/UI tahririga umuman aloqasi bo'lmagan
    sof ensiklopedik, nazariy yoki texnologiyalarni taqqoslash savollarini
    ("Ibn Sino kim?", "Closure nima?", "Python va Go ni solishtirib maslahat ber",
    "Png format yaxshiroqmi yoki SVG rasm bo'yicha", "SQLite WAL rejimi qanday ishlaydi?") aniqlaydi.
    Har qanday tahrirlash fe'li yoki workspace/UI atamasi bo'lsa False qaytaradi.
    """
    if not norm:
        return False
    if _has_ws_context_noun(norm):
        return False
    if _has_ws_edit_cue(norm):
        return False
    is_comparison_q = bool(
        re.search(
            r"\b(?:solishtir\w*|taqqosla\w*|farqi\s+nima(?:da)?|yaxshiroq\w*|afzalroq\w*|afzalmi|yaxshimi|ustun\w*|qaysi\s+(?:biri|format|usul|texnologiya|til|kutubxona)|vs\.?)\b",
            norm,
            re.IGNORECASE,
        )
    ) or bool(re.search(r"\b[a-z0-9'ʻ`]+\s+yoki\s+[a-z0-9'ʻ`]+\b", norm, re.IGNORECASE))
    if is_comparison_q:
        return True
    if any(p in norm for p in _WORKSPACE_ADVISORY_PHRASES) or bool(_WORKSPACE_MODAL_Q_RE.search(norm)):
        return False
    return bool(_PURE_ENCYCLOPEDIC_WS_BYPASS_RE.search(norm))


def is_query_relevant_to_workspace(
    query: str,
    *,
    session_id: str = "",
    active_proj: Optional[Dict[str, Any]] = None,
    workspace_files: Optional[Dict[str, str]] = None,
    terminal_context: str = "",
    preview_errors: Optional[List[str]] = None,
    is_webapp_req: bool = False,
    is_continue_last: bool = False,
    is_followup_edit: bool = False,
    is_standalone_code_problem: bool = False,
    has_live_workspace: bool = False,
    is_memory_recall: bool = False,
) -> bool:
    """
    Yagona workspace aloqadorlik tekshiruvi:
    Loyiha sessiyasi yoki ochiq ish muhiti mavjud bo'lganda oddiy salomlashish, xotira eslash,
    inline mustaqil kod parchalari hamda loyihaga aloqasiz sof ensiklopedik/nazariy/taqqoslash
    savollarini ish muhitiga olib kirmasdan ajratadi.
    """
    q_low = _norm_clean(query)
    if not q_low:
        return False

    q_words = re.findall(r"[a-z0-9'ʻ`]+", q_low)
    is_trivial_1_2_greeting = (
        1 <= len(q_words) <= 2 and is_simple_greeting_or_casual(q_low)
    )

    live_files = dict((active_proj.get("files") if active_proj else None) or {})
    if workspace_files:
        for fk, fv in workspace_files.items():
            if isinstance(fv, str) and fv.strip():
                live_files[fk] = fv
    has_nonempty_live_files = any(
        isinstance(fv, str)
        and fv.strip()
        and '<main id="app"></main>' not in fv
        and "Loyiha karkasi tayyor" not in fv
        and "interaktiv mantiqiy qismi" not in fv
        for fv in live_files.values()
    )
    mentions_named_project_file = any(
        isinstance(fn, str) and "." in fn and fn.lower() in q_low
        for fn in live_files.keys()
    )

    # Suhbat tarixini eslash / oddiy smalltalk so'rovlari loyiha fayllarini aniq nomlamasa
    # HECH QACHON `is_followup_edit` orqali ish muhitiga majburan kiritilmasin!
    if is_memory_recall and not mentions_named_project_file and not is_webapp_req and not (terminal_context or "").strip() and not preview_errors:
        return False
    if is_simple_greeting_or_casual(query) and not is_webapp_req and not is_continue_last and not (terminal_context or "").strip() and not preview_errors:
        return False

    if is_webapp_req or is_continue_last or is_followup_edit or (terminal_context or "").strip() or bool(preview_errors):
        return True

    # Mustaqil kiritilgan inline kod parchasini tushuntirish ("def f(x): return x * 2")
    # loyiha fayli/workspace atamasi bo'lmasa ochiq loyiha tahririga tortilmasin.
    has_inline_code_snippet = bool(_INLINE_CODE_SNIPPET_RE.search(query or ""))
    if (
        (is_standalone_code_problem or has_inline_code_snippet)
        and not mentions_named_project_file
        and not _has_ws_context_noun(q_low)
        and not _has_ws_edit_cue(q_low)
    ):
        return False

    is_meta_cached: Optional[bool] = None

    def _is_meta() -> bool:
        nonlocal is_meta_cached
        if is_meta_cached is None:
            is_meta_cached = bool(is_meta_or_self_query(query)[0])
        return is_meta_cached

    if session_id.startswith("project_") or active_proj is not None or has_live_workspace or bool(live_files):
        if is_trivial_1_2_greeting:
            return False
        has_read_signal = any(cue in q_low for cue in _WORKSPACE_READ_CUES)
        has_ws_signal = (
            mentions_named_project_file
            or _has_ws_context_noun(q_low)
            or _has_ws_edit_cue(q_low)
            or _has_ui_edit_verb_and_noun(q_low)
            or has_read_signal
        )
        if not has_ws_signal:
            if _is_meta():
                return False
            is_direct, _ = is_conversational_or_direct_llm_query(query)
            if is_direct:
                return False
            if is_live_news_query(query):
                return False
            if is_host_repo_inspection_query(query):
                return False
            if _GENERIC_CONTINUATION_NO_WS_RE.match(q_low):
                return False
            if is_creative_or_text_editing_request(query) or is_formal_letter_or_translation_or_coding(query)[0]:
                return False
            lane_ws, _, _ = classify_knowledge_lane(query, route_mode="knowledge_rag")
            if lane_ws in ("tech_rag", "general_rag"):
                return False
        if _is_pure_encyclopedic_workspace_bypass(q_low):
            return False
        if not has_nonempty_live_files and not has_ws_signal:
            return False
        return True

    if is_standalone_code_problem:
        return False

    if _is_pure_encyclopedic_workspace_bypass(q_low):
        return False
    if _is_meta() and not (_has_ws_context_noun(q_low) or _has_ws_edit_cue(q_low)):
        return False

    return any(cue in q_low for cue in WORKSPACE_CONTEXT_CUES)


def classify_chat_profile(
    query: str,
    nlp: Dict[str, Any],
    *,
    has_active_project: bool = False,
    is_webapp_req: bool = False,
    is_impl_task: bool = False,
    has_test_harness: bool = False,
    has_code_trace: bool = False,
    is_standalone_js_problem: bool = False,
    is_continue_last: bool = False,
    use_rag_doc: bool = False,
    route_mode: Optional[str] = None,
) -> str:
    """
    Yagona muhandislik profil klassifikatori (`route_user_request` bilan ziddiyatsiz):
    - 'casual': salomlashish, qisqa minnatdorchilik, kundalik smalltalk.
    - 'advisor_arch': arxitektura maslahati, solishtirish, afzallik/kamchilik, optimallashtirish.
    - 'coding_or_project': kod yozish, debug, algoritm yoki ochiq loyiha tahriri.
    - 'factual_or_general': aniq fakt, tarixiy/ilmiy/texnik tushuntirish yoki RAG savollari.
    """
    q_low = (nlp.get("normalized_query") or query).lower().strip()
    intent = nlp.get("intent", "general_chat")

    wants_advice_or_compare = bool(nlp.get("wants_advice_or_arch")) or any(m in q_low for m in _ADVICE_ARCH_MARKERS)
    has_explicit_code_action = (
        is_webapp_req
        or is_impl_task
        or has_test_harness
        or has_code_trace
        or is_continue_last
        or "```" in query
        or any(v in q_low for v in _EXPLICIT_CODE_WRITE_VERBS)
    )
    is_explicit_code_or_web = (
        has_explicit_code_action
        or (is_standalone_js_problem and not wants_advice_or_compare)
        or (bool(nlp.get("has_coding")) and not wants_advice_or_compare)
    )

    if route_mode == "workspace_edit":
        return "coding_or_project"
    if route_mode == "workspace_read":
        return "advisor_arch" if wants_advice_or_compare and not has_explicit_code_action else "coding_or_project"

    if not is_explicit_code_or_web and (intent == "greeting" and len(query.split()) <= 8):
        return "casual"

    cleaned_ack = re.sub(r"[?!.,:;\"()\[\]{}]+", "", q_low).strip()
    if not is_explicit_code_or_web and cleaned_ack in _PURE_ACKS:
        return "casual"

    is_meta_q = False if is_explicit_code_or_web else bool(is_meta_or_self_query(query)[0])
    if (
        not is_explicit_code_or_web
        and not has_active_project
        and not wants_advice_or_compare
        and (is_meta_q or any(m in q_low for m in _PURE_SMALLTALK_MARKERS))
        and len(query.split()) <= 16
    ):
        return "casual"

    if not is_explicit_code_or_web and is_meta_q:
        return "casual"

    if route_mode == "simple_chat" and not is_explicit_code_or_web and not wants_advice_or_compare:
        return "casual"

    if wants_advice_or_compare and not has_explicit_code_action and not has_active_project:
        return "advisor_arch"

    if has_active_project or is_explicit_code_or_web:
        return "coding_or_project"

    if wants_advice_or_compare:
        return "advisor_arch"

    if route_mode == "knowledge_rag":
        return "factual_or_general"

    if use_rag_doc or intent == "factual" or "?" in query or any(m in q_low for m in _FACTUAL_EXPLAIN_MARKERS):
        return "factual_or_general"

    if intent == "greeting" or (intent == "code_complaint" and len(query.split()) <= 10):
        return "casual"

    if intent == "general_chat" and len(query.split()) <= 3:
        return "casual"

    return "factual_or_general"


def _make_simple_route(
    skip_rag_reason: str,
    *,
    knowledge_lane: KnowledgeLane = "direct_llm",
) -> RouteDecision:
    return RouteDecision(
        mode="simple_chat",
        use_rag=False,
        tools_mode="none",
        skip_rag_reason=skip_rag_reason,
        normalized_rag_query="",
        rag_target="none",
        tech_categories=(),
        knowledge_lane=knowledge_lane,
    )


def _make_workspace_route(mode: Literal["workspace_read", "workspace_edit"]) -> RouteDecision:
    return RouteDecision(
        mode=mode,
        use_rag=False,
        tools_mode="full" if mode == "workspace_edit" else "read_only",
        skip_rag_reason=f"mode:{mode}",
        normalized_rag_query="",
        knowledge_lane="direct_llm",
    )


def _make_knowledge_route(
    lane: KnowledgeLane,
    *,
    use_rag: bool = False,
    skip_rag_reason: Optional[str] = None,
    normalized_rag_query: str = "",
    rag_target: RagTarget = "none",
    tech_categories: Tuple[str, ...] = (),
) -> RouteDecision:
    return RouteDecision(
        mode="knowledge_rag",
        use_rag=use_rag,
        tools_mode="none",
        skip_rag_reason=skip_rag_reason,
        normalized_rag_query=normalized_rag_query,
        rag_target=rag_target,
        tech_categories=tech_categories,
        knowledge_lane=lane,
    )


def _match_rr_continue_last(ctx: RouteContext) -> Optional[RouteDecision]:
    if ctx.is_continue_last:
        return _make_simple_route("continue_last")
    return None


def _match_rr_memory_recall(ctx: RouteContext) -> Optional[RouteDecision]:
    if ctx.workspace_active or ctx.is_webapp_request or ctx.explicit_use_rag:
        return None
    effective_memory_recall = ctx.is_memory_recall or _safe_is_memory_recall(ctx.raw)
    if effective_memory_recall:
        return _make_simple_route("memory_recall")
    return None


def _match_rr_host_repo(ctx: RouteContext) -> Optional[RouteDecision]:
    if ctx.is_host_repo and not ctx.workspace_active and not ctx.is_webapp_request:
        return _make_simple_route("host_repo")
    return None


def _match_rr_greeting_or_meta(ctx: RouteContext) -> Optional[RouteDecision]:
    if is_simple_greeting_or_casual(ctx.raw):
        return _make_simple_route(ctx.meta_q_reason or "mode:simple_chat")
    if ctx.is_meta_q and (
        ctx.meta_q_reason == "meta:user_self"
        or (not _has_ws_edit_cue(ctx.norm) and not ctx.has_read_cue)
    ):
        return _make_simple_route(ctx.meta_q_reason or "mode:simple_chat")
    return None


def _match_rr_underspecified_creation(ctx: RouteContext) -> Optional[RouteDecision]:
    if not ctx.is_standalone_code_problem and is_underspecified_creation_request(
        ctx.raw,
        has_nonempty_files=ctx.has_nonempty_files,
    ):
        return _make_simple_route("underspecified_clarify")
    return None


def _match_rr_ws_direct_llm_bypass(ctx: RouteContext) -> Optional[RouteDecision]:
    if not (ctx.workspace_active and not ctx.is_standalone_code_problem and not ctx.has_explicit_ws_cue):
        return None
    is_direct_q, direct_q_reason = is_conversational_or_direct_llm_query(ctx.raw)
    if is_direct_q:
        return _make_simple_route(direct_q_reason)
    return None


def _match_rr_ws_live_news_bypass(ctx: RouteContext) -> Optional[RouteDecision]:
    if not (ctx.workspace_active and not ctx.is_standalone_code_problem and not ctx.has_explicit_ws_cue):
        return None
    if is_live_news_query(ctx.raw):
        return _make_knowledge_route("live_news")
    return None


def _match_rr_ws_pure_encyclopedic(ctx: RouteContext) -> Optional[RouteDecision]:
    if not (ctx.workspace_active and not ctx.is_standalone_code_problem):
        return None
    if not _is_pure_encyclopedic_workspace_bypass(ctx.norm):
        return None
    skip_rag_ws, _skip_reason_ws = should_skip_rag(ctx.raw, mode="knowledge_rag")
    norm_q_ws = normalize_rag_query(ctx.raw)
    if skip_rag_ws or not norm_q_ws or len(norm_q_ws) < 3:
        return None
    ws_lane, ws_rag_target, ws_tech_cats = classify_knowledge_lane(
        ctx.raw, route_mode="knowledge_rag", explicit_use_rag=ctx.explicit_use_rag
    )
    use_ws_rag = ws_lane in ("tech_rag", "general_rag")
    return _make_knowledge_route(
        ws_lane,
        use_rag=use_ws_rag,
        normalized_rag_query=norm_q_ws if use_ws_rag else "",
        rag_target=ws_rag_target,
        tech_categories=ws_tech_cats,
    )


def _match_rr_ws_advisory(ctx: RouteContext) -> Optional[RouteDecision]:
    if (
        ctx.workspace_active
        and not ctx.is_standalone_code_problem
        and ctx.is_advisory_q
        and (ctx.has_nonempty_files or ctx.has_explicit_ws_cue)
    ):
        return _make_workspace_route("workspace_read")
    return None


def _match_rr_ws_edit_cue(ctx: RouteContext) -> Optional[RouteDecision]:
    if not ctx.workspace_active or ctx.is_standalone_code_problem:
        return None
    is_continue_phrase = any(
        p in ctx.norm
        for p in ("kelgan joyidan", "davom ettir", "davom et", "davomini yoz", "davomini ber", "uzilgan")
    )
    if ctx.has_edit_cue or is_continue_phrase:
        return _make_workspace_route("workspace_edit")
    return None


def _match_rr_ws_read_cue(ctx: RouteContext) -> Optional[RouteDecision]:
    if ctx.workspace_active and not ctx.is_standalone_code_problem and ctx.has_read_cue:
        return _make_workspace_route("workspace_read")
    return None


def _match_rr_ws_webapp_edit(ctx: RouteContext) -> Optional[RouteDecision]:
    if ctx.workspace_active and not ctx.is_standalone_code_problem and ctx.is_webapp_request:
        return _make_workspace_route("workspace_edit")
    return None


def _match_rr_ws_default_read(ctx: RouteContext) -> Optional[RouteDecision]:
    if (
        ctx.workspace_active
        and not ctx.is_standalone_code_problem
        and (ctx.has_nonempty_files or ctx.has_explicit_ws_cue)
    ):
        return _make_workspace_route("workspace_read")
    return None


def _match_rr_standalone_web_build(ctx: RouteContext) -> Optional[RouteDecision]:
    if ctx.is_standalone_code_problem:
        return None
    looks_like_web_build = ctx.is_webapp_request or (
        ctx.has_edit_cue and any(noun in ctx.norm for noun in _WEB_UI_BUILD_NOUNS)
    )
    if looks_like_web_build:
        return _make_workspace_route("workspace_edit")
    return None


def _match_rr_skip_rag_gate(ctx: RouteContext) -> Optional[RouteDecision]:
    skip_rag, skip_reason = should_skip_rag(ctx.raw, mode="knowledge_rag")
    if not skip_rag:
        return None
    if not ctx.explicit_use_rag:
        return _make_simple_route(skip_reason)
    return _make_knowledge_route("direct_llm", skip_rag_reason=skip_reason)


def _match_rr_knowledge_lane_dispatch(ctx: RouteContext) -> RouteDecision:
    lane, rag_target, tech_cats = classify_knowledge_lane(
        ctx.raw,
        route_mode="knowledge_rag",
        skip_rag_reason=None,
        explicit_use_rag=ctx.explicit_use_rag,
    )
    if lane == "direct_llm":
        return _make_simple_route("lane:direct_llm")
    if lane == "live_news":
        return _make_knowledge_route("live_news")
    norm_q = normalize_rag_query(ctx.raw)
    if not norm_q or (len(norm_q) < 3 and not ctx.explicit_use_rag):
        return _make_simple_route("empty_normalized_query")
    return _make_knowledge_route(
        lane,
        use_rag=True,
        normalized_rag_query=norm_q,
        rag_target=rag_target,
        tech_categories=tech_cats,
    )


ROUTE_RULES: Tuple[RoutingRule[RouteDecision], ...] = sort_rules((
    RoutingRule("continue_last", 10, "Skip RAG/tools when continuing the prior answer", _match_rr_continue_last),
    RoutingRule("memory_recall_direct", 20, "Keep chat memory recall outside workspace/RAG", _match_rr_memory_recall),
    RoutingRule("host_repo_direct", 30, "Keep host repo inspection outside knowledge RAG", _match_rr_host_repo),
    RoutingRule("greeting_or_meta_self", 40, "Route greetings and meta/self questions to simple_chat", _match_rr_greeting_or_meta),
    RoutingRule("underspecified_creation", 50, "Route vague creation requests to quick clarification", _match_rr_underspecified_creation),
    RoutingRule("ws_direct_llm_bypass", 60, "Bypass workspace for conversational/direct LLM prompts", _match_rr_ws_direct_llm_bypass),
    RoutingRule("ws_live_news_bypass", 65, "Bypass workspace for live news queries", _match_rr_ws_live_news_bypass),
    RoutingRule("ws_pure_encyclopedic_bypass", 70, "Bypass workspace for pure encyclopedic/comparison queries", _match_rr_ws_pure_encyclopedic),
    RoutingRule("ws_advisory_read", 80, "Route advisory/discussion queries in active workspace to read_only", _match_rr_ws_advisory),
    RoutingRule("ws_edit_cue", 90, "Route explicit edit cues in active workspace to workspace_edit", _match_rr_ws_edit_cue),
    RoutingRule("ws_read_cue", 100, "Route explicit read cues in active workspace to workspace_read", _match_rr_ws_read_cue),
    RoutingRule("ws_webapp_edit", 110, "Route webapp build requests in active workspace to workspace_edit", _match_rr_ws_webapp_edit),
    RoutingRule("ws_default_read", 120, "Default open workspace queries without edit verbs to read_only", _match_rr_ws_default_read),
    RoutingRule("standalone_web_build_edit", 130, "Route new web/UI build requests without active project to workspace_edit", _match_rr_standalone_web_build),
    RoutingRule("skip_rag_gate", 140, "Honor should_skip_rag for non-workspace requests", _match_rr_skip_rag_gate),
    RoutingRule("knowledge_lane_dispatch", 150, "Dispatch remaining queries into live_news/tech_rag/general_rag/direct_llm", _match_rr_knowledge_lane_dispatch),
))


def route_user_request(
    message: str,
    *,
    has_workspace: bool = False,
    has_project: bool = False,
    has_nonempty_files: bool = False,
    explicit_use_rag: bool = False,
    is_webapp_request: bool = False,
    is_continue_last: bool = False,
    is_standalone_code_problem: bool = False,
    is_memory_recall: bool = False,
    is_host_repo: bool = False,
) -> RouteDecision:
    """
    Har bir foydalanuvchi so'rovini Python darajasida 4 ta aniq rejimdan biriga ajratadi:
      1. `simple_chat`    — salomlashish, qisqa suhbat (RAG=False, Tools=none)
      2. `knowledge_rag`  — tarix, fan, faktlar va tahliliy savollar (RAG=True*, Tools=none)
      3. `workspace_read` — faol loyihada "nima bor", "xato qayerda", "tushuntir" (RAG=False, Tools=read_only)
      4. `workspace_edit` — faol loyihada "yarat", "qo'sh", "tuzat", "o'zgartir" (RAG=False, Tools=full)
    """
    raw = (message or "").strip()
    norm = _norm_clean(raw)
    workspace_active = bool(has_workspace or has_project)

    is_meta_q, meta_q_reason = (False, "") if is_continue_last else is_meta_or_self_query(raw)
    is_advisory_q = False if is_continue_last else is_workspace_advisory_or_discussion_query(raw)
    has_edit_cue = (not is_continue_last) and (not is_advisory_q) and (
        _has_ws_edit_cue(norm) or _has_ui_edit_verb_and_noun(norm)
    )
    has_read_cue = (not is_continue_last) and any(cue in norm for cue in _WORKSPACE_READ_CUES)
    has_explicit_ws_cue = (not is_continue_last) and (
        _has_ws_context_noun(norm) or has_edit_cue or has_read_cue
    )

    ctx = RouteContext(
        raw=raw,
        norm=norm,
        workspace_active=workspace_active,
        has_nonempty_files=bool(has_nonempty_files),
        explicit_use_rag=bool(explicit_use_rag),
        is_webapp_request=bool(is_webapp_request),
        is_continue_last=bool(is_continue_last),
        is_standalone_code_problem=bool(is_standalone_code_problem),
        is_memory_recall=bool(is_memory_recall),
        is_host_repo=bool(is_host_repo),
        is_meta_q=bool(is_meta_q),
        meta_q_reason=meta_q_reason,
        is_advisory_q=is_advisory_q,
        has_edit_cue=has_edit_cue,
        has_read_cue=has_read_cue,
        has_explicit_ws_cue=has_explicit_ws_cue,
    )
    decision = evaluate_route_rules(ctx, ROUTE_RULES)
    return decision if decision is not None else _make_simple_route("fallback")


_ENTITY_TITLE_PARTICLES = {
    "mirzo", "amir", "sulton", "shoh", "xon", "bek", "xoja", "xo'ja", "hoji",
    "shayx", "imom", "hazrat", "mavlono", "mullo", "ustoz", "domla", "ibn",
    "bin", "abu", "abdul", "mir", "al", "ar", "as", "ash", "az", "at", "an",
    "ul", "val",
}

_ENTITY_NON_NAME_WORDS = {
    "va", "hamda", "bilan", "yoki", "uchun", "ham", "bu", "shu", "o'sha", "osha",
    "uning", "ular", "ularning", "menga", "senga", "bizga", "sizga", "iltimos",
    "nima", "nimani", "kim", "kimlar", "kimdir", "qanday", "qaysi", "qachon",
    "qayer", "qayerda", "qayerdan", "necha", "nechta", "qancha", "nega", "nimaga",
    "haqida", "haqda", "bo'yicha", "boyicha", "to'g'risida", "togrisida", "orqali",
    "ma'lumot", "malumot", "xabar", "tarix", "tarixi", "tarixiy", "farq", "farqi",
    "misol", "misollar", "qoida", "qoidalar", "qoidasi", "uslub", "uslubi",
    "sabab", "sababi", "natija", "natijasi", "tavsif", "izoh", "tahlil", "ro'yxat",
    "royxat", "jadval", "qisqa", "qisqacha", "batafsil", "to'liq", "toliq", "aniq",
    "fakt", "faktlar", "tarjimai", "hol", "holi", "hayot", "hayoti", "ijod", "ijodi",
    "faoliyat", "faoliyati", "hissa", "hissasi", "rol", "roli", "ahamiyat", "ahamiyati",
    "kashfiyot", "kashfiyoti", "kashfiyotlar", "kashfiyotlari", "asar", "asari",
    "asarlar", "asarlari", "asarida", "asarlaridan", "kitob", "kitobi", "kitoblari",
    "she'r", "sher", "she'riyat", "sheriyat", "g'azal", "gazal", "doston", "dostonlari",
    "tug'ilgan", "tugilgan", "vafot", "yashagan", "yili", "yil", "yillar", "asr", "asrda",
    "sana", "sanasi", "joy", "joyi", "shahar", "shahri", "poytaxt", "poytaxti",
    "ota", "otasi", "ona", "onasi", "ustoz", "ustozi", "shogird", "shogirdi",
    "sulola", "sulolasi", "davlat", "davlati", "davr", "davri", "davrida", "zamon",
    "zamoni", "unvon", "unvoni", "taxallus", "taxallusi", "laqab", "laqabi",
    "imperiya", "imperiyasi", "saltanat", "saltanati", "xalifalik", "xalifaligi",
    "soha", "sohasi", "sohasida", "yo'nalish", "yonalish", "ilm", "ilmi", "fan", "fani",
    "meros", "merosi", "ta'limot", "talimot", "ta'limoti", "falsafa", "falsafasi",
    "siyosat", "siyosati", "qarash", "qarashlari", "g'oya", "goya", "g'oyalari",
    "asosiy", "muhim", "yangi", "eski", "buyuk", "mashhur", "atoqli", "oliy", "umumiy",
    "ilmiy", "adabiy", "zamonaviy", "qadimgi", "harbiy", "madaniy", "iqtisodiy",
    "bo'lgan", "bolgan", "bo'ladi", "boladi", "bo'lib", "bolib", "edi", "ekan", "esa",
    "degan", "degani", "ataladi", "nomli", "ega", "ber", "bering", "beradi", "oladi",
    "yoz", "yozing", "yozib", "yozgan", "yozilgan", "ayt", "ayting", "aytib",
    "gapir", "gapiring", "tushuntir", "tushuntirib", "izohla", "izohlab",
    "taqqosla", "solishtir", "yaratgan", "qilgan", "qiladi", "qurgan", "ochgan",
    "topgan", "tuzgan", "boshqargan", "ishlagan", "o'qigan", "oqigan", "o'rgangan",
    "o'rta", "orta", "osiyo", "o'zbek", "ozbek", "o'zbekiston", "ozbekiston",
    "turkiston", "arab", "fors", "turkiy", "ingliz", "rus", "keyin", "oldin", "avval",
    "so'ng", "song", "tomonidan", "xalq", "dunyo", "jahon",
    "jang", "jangi", "janglari", "jangda", "urush", "urushi", "asoschi", "asoschisi",
    "asoschilari", "hukmdor", "hukmdori", "hukmdorlari", "xonlik", "xonligi", "xonliklari",
    "amirlik", "amirligi", "podshoh", "podshohi", "qirol", "qiroli", "malika", "malikasi",
    "sarkarda", "sarkardasi", "qo'shin", "qoshin", "tashkil", "o'rtasida", "ortasida",
    "bosqin", "bosqini", "qo'zg'olon", "qozgolon", "qo'zg'oloni", "sulh", "shartnoma",
    "shartnomasi", "oxirgi", "birinchi", "ikkinchi", "uchinchi", "markaz", "markazi",
    "hudud", "hududi", "aholi", "aholisi",
}

_KNOWN_ENTITY_SYNONYMS: Dict[str, Tuple[str, ...]] = {
    "avitsenna": ("sino",),
    "fatih": ("fotih",),
    "mehmet": ("mehmed",),
    "sohibqiron": ("temur",),
    "taragay": ("ulugbek", "ulug'bek"),
    "tarag'ay": ("ulugbek", "ulug'bek"),
}

_NISBA_SURNAME_PATTERNS = re.compile(
    r"(?:^(?:al|ar|as|ash|az|at|an|ul)-|(?:iy|iyy|iylar|xoniylar|shohlar|ov|ev|ova|eva|zoda)$)",
    re.IGNORECASE,
)

_PLACE_URBAN_FEATURE_RE = re.compile(
    r"\b(?:ko'?cha\w*|kocha\w*|shoh\s+ko'?cha\w*|shoh\s+kocha\w*|prospekt\w*|"
    r"maydon\w*|xiyobon\w*|mahalla\w*|tuman\w*|metro\w*|bekat\w*|ko'?prik\w*|"
    r"bog'?i?|bozor\w*|muzey\w*|teatr\w*|universitet\w*|institut\w*|aeroport\w*|"
    r"vokzal\w*|stadion\w*|madrasa\w*|maqbara\w*|masjid\w*|qal'?a\w*|minora\w*)\b",
    re.IGNORECASE,
)


def _tokenize_doc_for_entity_check(text: str) -> set[str]:
    norm = normalize_uzbek_text(str(text or "")).lower()
    tokens: set[str] = set()
    for raw in re.findall(r"[a-z0-9'-]{2,}", norm):
        parts = [raw]
        if "-" in raw:
            parts.extend(p for p in raw.split("-") if len(p) >= 2)
        for part in parts:
            clean = part.strip("'-")
            if len(clean) < 2:
                continue
            tokens.add(clean)
            tokens.add(clean.replace("'", ""))
            stem = uzbek_stem_token(clean)
            if len(stem.replace("'", "")) >= 2:
                tokens.add(stem)
                tokens.add(stem.replace("'", ""))
    return tokens


def _token_matches_doc_entities(tok: str, doc_tokens: set[str]) -> bool:
    from uzbek_nlp import lookup_russian_tech_synonyms
    clean = tok.strip("'-")
    plain = clean.replace("'", "")
    stem = uzbek_stem_token(clean)
    stem_plain = stem.replace("'", "")
    candidates = {clean, plain, stem, stem_plain}
    for key in list(candidates):
        if key in _KNOWN_ENTITY_SYNONYMS:
            candidates.update(_KNOWN_ENTITY_SYNONYMS[key])
        ru_syns = lookup_russian_tech_synonyms(key)
        if ru_syns:
            candidates.update(s.replace("'", "") for s in ru_syns if len(s.replace("'", "")) >= 3)
    if candidates & doc_tokens:
        return True
    if len(stem_plain) >= 5:
        for dt in doc_tokens:
            dt_plain = dt.replace("'", "")
            if len(dt_plain) >= 5 and (dt_plain.startswith(stem_plain) or stem_plain.startswith(dt_plain)):
                if abs(len(dt_plain) - len(stem_plain)) <= 4:
                    return True
    return False


def evaluate_rag_entity_specificity(
    query: str,
    *,
    title: str = "",
    content: str = "",
    keywords: str = "",
) -> Dict[str, Any]:
    """
    10-BOSQICH: RAG shaxs/ism/joy/sulola/jang aniqlik filtri (partial keyword / nisba / shaxs-vs-ko'cha tuzog'iga qarshi):
    - Masalan, 'Mirzo Qutbiddin al-Xorazmiy' so'ralganda IX asr Muhammad al-Xorazmiy kartasi tushmaydi.
    - 'Somoniylar davlati', 'Shayboniylar davlati', 'Anqara jangi' so'ralganda oflayn bazadagi
      boshqa davlat yoki jang ('Xorazmshohlar', 'Parvon jangi') kartasi rad etiladi.
    - 'Amir Temur ko'chasi' / 'Alisher Navoiy prospekti' kabi joy/ko'cha so'rovlarida esa
      tarixiy shaxs biografiyasi (agar hujjatda ko'cha/maydon/prospekt so'zi bo'lmasa) rad etiladi.
    """
    from uzbek_nlp import RUSSIAN_STOPWORDS, lookup_russian_tech_synonyms

    raw_q = normalize_uzbek_text(str(query or "")).strip()
    if len(raw_q) < 4:
        return {"matched": True, "entity_mismatch": False, "confidence_cap": None, "reason": "short_query"}

    doc_tokens = _tokenize_doc_for_entity_check(f"{title} {keywords} {content}")
    if not doc_tokens:
        return {"matched": False, "entity_mismatch": True, "confidence_cap": 15, "reason": "empty_doc"}

    place_hits_in_q = [m.group(0).lower() for m in _PLACE_URBAN_FEATURE_RE.finditer(raw_q)]
    if place_hits_in_q:
        doc_blob_norm = normalize_uzbek_text(f"{title} {keywords} {content}").lower()
        doc_has_place = bool(_PLACE_URBAN_FEATURE_RE.search(doc_blob_norm))
        # Agar savolda ko'cha/maydon/prospekt/metro/bog' kabi urban/joy atamasi bo'lsa,
        # lekin oflayn hujjatda bu atamalarning birortasi uchramasa -> bu shaxs/boshqa mavzu kartasi!
        if not doc_has_place:
            return {
                "matched": False,
                "entity_mismatch": True,
                "confidence_cap": 18,
                "reason": f"place_vs_person_mismatch:{place_hits_in_q[0]}",
            }

    clauses = [
        c.strip()
        for c in re.split(r"\s+(?:va|hamda|bilan|vs|yoki)\s+|[,;/|]+", raw_q, flags=re.IGNORECASE)
        if c.strip()
    ]
    if not clauses:
        clauses = [raw_q]

    evaluated_clauses = 0
    matched_clauses = 0
    mismatch_reasons: List[str] = []

    for clause in clauses:
        raw_words = re.findall(r"[A-Za-z0-9'-]{2,}", clause)
        if not raw_words:
            continue
        clause_low = clause.lower()
        has_who_or_title = bool(
            re.search(
                r"\b(?:kim|kimdir|kimlar|shaxs\w*|olim\w*|shoir\w*|hukmdor\w*|asoschi\w*|"
                r"davlat\w*|sulola\w*|xonli[kg]\w*|amirli[kg]\w*|imperiya\w*|saltanat\w*|"
                r"jang\w*|qo'?zg'?olon\w*|urush\w*)\b",
                clause_low,
            )
        )

        # Nisba/unvon va bosh harf belgilarini tekshiramiz
        nisba_tokens: set[str] = set()
        proper_tokens: List[str] = []
        capitalized_proper: set[str] = set()
        saw_title_or_nisba = has_who_or_title

        for idx, rw in enumerate(raw_words):
            rw_low = rw.lower().strip("'-")
            if "-" in rw_low and rw_low.startswith(("al-", "ar-", "as-", "ash-", "az-", "at-", "an-", "ul-")):
                saw_title_or_nisba = True
                sub = rw_low.split("-", 1)[1].strip("'-")
                if len(sub) >= 3:
                    nisba_tokens.add(sub)
                    rw_low = sub
            elif rw_low in _ENTITY_TITLE_PARTICLES:
                saw_title_or_nisba = True
                continue

            if not rw_low or len(rw_low) < 3:
                continue
            stem_low = uzbek_stem_token(rw_low)
            if (
                rw_low in _ENTITY_NON_NAME_WORDS
                or stem_low in _ENTITY_NON_NAME_WORDS
                or rw_low in RUSSIAN_STOPWORDS
            ):
                continue
            is_ru_tech_term = bool(lookup_russian_tech_synonyms(rw_low))
            if _NISBA_SURNAME_PATTERNS.search(rw_low) and not is_ru_tech_term:
                nisba_tokens.add(rw_low)
                saw_title_or_nisba = True
            if rw[0].isupper() and (idx > 0 or len(raw_words) >= 2):
                capitalized_proper.add(rw_low)
            if rw_low not in proper_tokens:
                proper_tokens.append(rw_low)

        # Agar so'rovda aniq bosh harfli ism/sulola/joy/jang nomi bo'lsa,
        # kichik harfli oddiy mavzu so'zlarini emas, aynan proper-name tokenlarni tekshiramiz.
        if len(capitalized_proper) >= 2 or (len(capitalized_proper) >= 1 and saw_title_or_nisba):
            target_tokens = [t for t in proper_tokens if t in capitalized_proper or t in nisba_tokens]
        else:
            target_tokens = proper_tokens

        if not target_tokens:
            continue

        is_person_or_entity_clause = bool(
            saw_title_or_nisba
            or len(capitalized_proper) >= 2
            or bool(nisba_tokens)
        )
        if not is_person_or_entity_clause:
            continue

        evaluated_clauses += 1
        matched_toks = [t for t in target_tokens if _token_matches_doc_entities(t, doc_tokens)]
        missing_toks = [t for t in target_tokens if t not in matched_toks]

        if not matched_toks:
            mismatch_reasons.append(f"no_entity_match:{','.join(missing_toks[:3])}")
            continue

        # 2+ ism/entity tokenli shaxs/nom so'rovida asosiy ism tokeni hujjatda umuman bo'lmasa
        # (masalan faqat umumiy nisba 'al-Xorazmiy' yoki familiya mos kelgan bo'lsa) — rad et!
        if len(target_tokens) >= 2 and missing_toks:
            only_nisba_matched = all(
                (t in nisba_tokens or bool(_NISBA_SURNAME_PATTERNS.search(t)))
                for t in matched_toks
            )
            if only_nisba_matched or has_who_or_title or len(capitalized_proper) >= 1 or bool(nisba_tokens):
                mismatch_reasons.append(
                    f"partial_nisba_or_entity_mismatch:matched={','.join(matched_toks[:2])};missing={','.join(missing_toks[:2])}"
                )
                continue

        matched_clauses += 1

    if evaluated_clauses > 0 and matched_clauses == 0:
        return {
            "matched": False,
            "entity_mismatch": True,
            "confidence_cap": 18,
            "reason": mismatch_reasons[0] if mismatch_reasons else "entity_mismatch",
        }

    # Agar savolda aniq tarixiy/shaxs/sulola/jang subyekti bo'lsa, lekin u hujjat SARLAVHASIDA (title)
    # umuman uchramasa (faqat matn ichida yo'l-yo'lakay eslatilgan bo'lsa, masalan "Buxoro" maqolasida
    # "Ismoil Somoniy maqbarasi" yoki "O'zbek Xonliklari" da "Shayboniylar"), confidence ni 68 bilan
    # cheklaymiz — shunda oflayn karta zaxirada qoladi, lekin `should_trigger_live_web_search` (<72)
    # avtomatik ravishda Wikipedia'dan asosiy maqolani ham tortib keladi!
    if evaluated_clauses > 0 and title:
        title_tokens = _tokenize_doc_for_entity_check(title)
        all_query_entities: List[str] = []
        for rw in re.findall(r"[A-Za-z0-9'-]{3,}", raw_q):
            rw_low = rw.lower().strip("'-")
            stem_low = uzbek_stem_token(rw_low)
            if rw_low in _ENTITY_NON_NAME_WORDS or stem_low in _ENTITY_NON_NAME_WORDS or rw_low in _ENTITY_TITLE_PARTICLES:
                continue
            if rw[0].isupper() or _NISBA_SURNAME_PATTERNS.search(rw_low):
                all_query_entities.append(rw_low)
        if all_query_entities and not any(_token_matches_doc_entities(ent, title_tokens) for ent in all_query_entities):
            return {
                "matched": True,
                "entity_mismatch": False,
                "confidence_cap": 68,
                "reason": "body_only_entity_match",
            }

    return {
        "matched": True,
        "entity_mismatch": False,
        "confidence_cap": None,
        "reason": "ok",
    }


def apply_rag_entity_specificity_filter(
    query: str,
    hits: Sequence[Dict[str, Any]],
    *,
    min_confidence: int = 55,
) -> List[Dict[str, Any]]:
    """
    `hits` ro'yxatidagi har bir RAG maqolasini shaxs/nisba aniqligi bo'yicha tekshiradi;
    qisman nisba/familiya mosligidan kelib chiqqan noto'g'ri maqolalarning `confidence` ballini
    keskin pasaytiradi va `min_confidence` dan pastlarini chiqarib tashlaydi.
    """
    if not hits:
        return []
    q_clean = (query or "").strip()
    if len(q_clean) < 4:
        return list(hits)

    filtered: List[Dict[str, Any]] = []
    for raw_item in hits:
        item = dict(raw_item)
        # Texnik RAG (`tech_docs_fts`) hujjatlari tarixiy shaxs/nisba filtri ostiga tushmasligi shart
        if str(item.get("domain") or "").strip().lower() == "tech_rag":
            filtered.append(item)
            continue
        # Takroriy chaqiruvdan qochish: aynan shu so'rov bo'yicha allaqachon tekshirilgan bo'lsa qayta hisoblamaymiz
        if item.get("_entity_specificity_query") == q_clean:
            if float(item.get("confidence") or 70.0) >= min_confidence and not item.get("entity_mismatch"):
                filtered.append(item)
            continue
        spec = evaluate_rag_entity_specificity(
            q_clean,
            title=str(item.get("title") or ""),
            content=str(item.get("content") or ""),
            keywords=str(item.get("keywords") or ""),
        )
        item["_entity_specificity_query"] = q_clean
        if spec.get("entity_mismatch"):
            cap = int(spec.get("confidence_cap") or 18)
            orig_conf = float(item.get("confidence") or 70.0)
            item["confidence"] = min(orig_conf, float(cap))
            item["entity_mismatch"] = True
            item["entity_mismatch_reason"] = spec.get("reason")
            if item["confidence"] < min_confidence:
                continue
        elif spec.get("confidence_cap") is not None:
            cap_ok = int(spec["confidence_cap"])
            orig_conf = float(item.get("confidence") or 70.0)
            item["confidence"] = min(orig_conf, float(cap_ok))
            if item["confidence"] < min_confidence:
                continue
        filtered.append(item)
    return filtered


def filter_and_pack_rag_results(
    hits: Sequence[Dict[str, Any]],
    *,
    query: str = "",
    max_docs: int = MAX_RAG_DOCS,
    max_chars: int = MAX_RAG_CONTEXT_CHARS,
    min_confidence: int = 55,
) -> Tuple[List[Dict[str, Any]], str]:
    """
    SIFAT CHEGARASI VA IXCHAM LIMIT:
    - Eng yuqori moslikka ega ko'pi bilan `max_docs` (3 ta) maqolani oladi.
    - Past balli / aloqasiz / nisba-xato maqolalarni tashlab yuboradi.
    - Yakuniy RAG konteksti matni HECH QACHON `max_chars` (1200–1800) belgidan oshmaydi.
    """
    if not hits:
        return [], ""

    safe_hits: Sequence[Dict[str, Any]] = hits
    if (query or "").strip():
        safe_hits = apply_rag_entity_specificity_filter(
            query,
            hits,
            min_confidence=min_confidence,
        )
        if not safe_hits:
            return [], ""

    safe_max_docs = max(1, min(int(max_docs or MAX_RAG_DOCS), MAX_RAG_DOCS))
    safe_max_chars = max(200, min(int(max_chars or MAX_RAG_CONTEXT_CHARS), MAX_RAG_CONTEXT_CHARS))

    # Ball/moslik bo'yicha saralash (rrf_score + confidence, yoki BM25 score)
    def _sort_key(item: Dict[str, Any]) -> Tuple[float, float]:
        rrf = float(item.get("rrf_score") or 0.0)
        conf = float(item.get("confidence") or 70.0)
        bm25_neg = -float(item.get("score") or 0.0)
        return (rrf, conf + bm25_neg)

    ordered = sorted(safe_hits, key=_sort_key, reverse=True)
    selected: List[Dict[str, Any]] = []
    seen_parent_articles: set[str] = set()
    top_rrf = float(ordered[0].get("rrf_score") or 0.0) if ordered else 0.0
    top_conf = float(ordered[0].get("confidence") or 70.0) if ordered else 70.0

    requested_years = tuple(dict.fromkeys(re.findall(r"\b(?:1[0-9]{3}|20[0-3]\d)\b", query or "")))

    for item in ordered:
        content = (item.get("content") or "").strip()
        if not content:
            continue
        # RAG aniqlashtirish qadami:
        # 1) Zamonaviy aniq yil (>=2015) so'ralganda hujjatda faqat boshqa yillar bo'lsa rad etamiz.
        # 2) Tarixiy yil (<2015) so'ralganda esa hujjatdagi BARCHA yillar >120 yil uzoqda bo'lsa (boshqa davr!) rad etamiz.
        if requested_years:
            doc_text_yr = f"{item.get('title') or ''} {content}"
            doc_years = set(re.findall(r"\b(?:1[0-9]{3}|20[0-3]\d)\b", doc_text_yr))
            if doc_years and not any(ry in doc_years for ry in requested_years):
                has_modern_req = any(int(ry) >= 2015 for ry in requested_years if ry.isdigit())
                if has_modern_req:
                    continue
                req_nums = [int(ry) for ry in requested_years if ry.isdigit()]
                doc_nums = [int(dy) for dy in doc_years if dy.isdigit()]
                if req_nums and doc_nums:
                    min_gap = min(abs(rn - dn) for rn in req_nums for dn in doc_nums)
                    if min_gap > 120:
                        continue
        raw_parent = str(item.get("_parent_article_key") or item.get("parent_key") or "").strip()
        if not raw_parent:
            raw_title = str(item.get("title") or "").strip()
            raw_parent = re.sub(r"\s*\(Qism\s+\d+(?:\s*/\s*\d+)?\)\s*$", "", raw_title, flags=re.IGNORECASE).strip()
        if " — " in raw_parent:
            _hp, _tp = raw_parent.split(" — ", 1)
            _tp_clean = re.sub(r"\s*\((?:[^()]|\([^()]*\)){6,100}\)\s*$", "", _tp).strip()
            if _tp_clean:
                raw_parent = f"{_hp.strip()} — {_tp_clean}"
        item_section = normalize_uzbek_text(str(item.get("section") or "")).lower().strip()
        parent_norm = normalize_uzbek_text(raw_parent).lower() if raw_parent else ""
        if parent_norm and item_section and item_section not in parent_norm:
            parent_norm = f"{parent_norm}::{item_section}"
        if parent_norm and parent_norm in seen_parent_articles:
            continue
        conf = float(item.get("confidence") or 70.0)
        rrf = float(item.get("rrf_score") or 0.0)
        if conf < min_confidence:
            continue
        # Keyingi maqolalar 1-maqoladan ancha kuchsiz bo'lsa (aloqasiz shovqin), tashlab yuboramiz
        if selected:
            if top_rrf > 0 and rrf > 0 and rrf < top_rrf * 0.48:
                continue
            if conf < top_conf * 0.70 and conf < 72:
                continue
        if parent_norm:
            seen_parent_articles.add(parent_norm)
        selected.append(item)
        if len(selected) >= safe_max_docs:
            break

    if not selected:
        return [], ""

    header = "[TASDIQLANGAN OFLAYN MANBA (RAG):\n"
    footer = "\n]"
    budget_for_entries = max(120, safe_max_chars - len(header) - len(footer))
    per_entry_budget = max(100, (budget_for_entries - (len(selected) - 1)) // len(selected))
    top_entry_cap = (
        max(per_entry_budget, int(budget_for_entries * 0.62))
        if len(selected) > 1
        else budget_for_entries
    )

    lines: List[str] = []
    kept_hits: List[Dict[str, Any]] = []
    used_chars = 0

    for idx_sel, item in enumerate(selected):
        title = (item.get("title") or "Hujjat").strip()
        prefix = f"- [{title}]:\n  "
        remaining_total = budget_for_entries - used_chars - (1 if lines else 0)
        slot_budget = top_entry_cap if idx_sel == 0 else per_entry_budget
        allowed_for_this = min(slot_budget, remaining_total)
        if allowed_for_this <= len(prefix) + 24:
            break
        body_cap = allowed_for_this - len(prefix)
        body = (item.get("content") or "").strip()
        # Agar maqola matni aynan `[Title | ...]` bilan boshlansa, dublikat sarlavhani qisqartiramiz
        if body.startswith("[") and "]" in body[:220]:
            br_end = body.find("]")
            br_inner = body[1:br_end]
            if title[:18].lower() in br_inner.lower():
                body = body[br_end + 1 :].lstrip(" \t\r\n-")
        if len(body) > body_cap:
            body = body[: max(20, body_cap - 3)].rstrip() + "..."
        entry = prefix + body
        lines.append(entry)
        kept_hits.append(item)
        used_chars += len(entry) + (1 if len(lines) > 1 else 0)

    if not lines:
        return [], ""

    packed = header + "\n".join(lines) + footer
    if len(packed) > safe_max_chars:
        cut = safe_max_chars - len(footer) - 3
        packed = packed[: max(40, cut)].rstrip() + "..." + footer

    return kept_hits, packed


_OFFICIAL_API_DOMAINS = ("cbu.uz", "api.open-meteo.com")
_TRUSTED_VERIFY_DOMAINS = (
    "wikipedia.org", "kun.uz", "gazeta.uz", "uza.uz", "spot.uz",
    "reuters.com", "bbc.com", "euronews.com", "apnews.com", "aljazeera.com",
    "fide.com", "chess.com", "gov.uz",
)
_ASKS_PERSON_NAMES_RE = re.compile(
    r"\b(?:ism\s*[- ]?\s*(?:familiya|sharif)\w*|kimlar\s+bo'?ldi|tarkib\w*|o'?yinchilar\w*|shaxmatchilar\w*|ism\w*\s+ayt)\b",
    re.IGNORECASE,
)
_CAP_PERSON_NAME_RE = re.compile(r"\b[A-Z][a-z]{2,}\s+[A-Z][a-z]{2,}\b")


_EPHEMERAL_SOURCE_CANONICAL_MAP: Dict[str, str] = {
    "wikipedia-uz": "uz.wikipedia.org",
    "wikipedia-en": "en.wikipedia.org",
    "wikipedia-ru": "ru.wikipedia.org",
    "duckduckgo": "duckduckgo.com",
    "duckduckgo-html": "duckduckgo.com",
}


def _canonicalize_grounding_domain(hit: Dict[str, Any]) -> str:
    raw_dom = str(hit.get("domain") or hit.get("source") or "").strip().lower()
    if raw_dom in _EPHEMERAL_SOURCE_CANONICAL_MAP:
        return _EPHEMERAL_SOURCE_CANONICAL_MAP[raw_dom]
    if raw_dom.startswith("wikipedia-") and len(raw_dom) >= 12:
        lang_code = raw_dom.split("-", 1)[1].strip()
        if lang_code in ("uz", "en", "ru"):
            return f"{lang_code}.wikipedia.org"
    raw_url = str(hit.get("url") or "").strip().lower()
    if (not raw_dom or "." not in raw_dom) and raw_url.startswith("https://"):
        m_host = re.match(r"^https://([^/:?#]+)", raw_url)
        if m_host:
            return m_host.group(1).lower()
    return raw_dom


def verify_and_reconcile_grounding_sources(
    query: str,
    rag_hits: Sequence[Dict[str, Any]],
    web_hits: Sequence[Dict[str, Any]],
    *,
    knowledge_lane: str = "general_rag",
) -> Dict[str, Any]:
    """
    MANBA TEKSHIRUVI VA RAG/WEB MUVOFIQLASHTIRISH:
    1) Topilgan web va oflayn RAG manbalarini ishonchlilik darajasi (`official_api` / `trusted` / `web`)
       va mustaqil domenlar tasdig'i bo'yicha baholaydi (`wikipedia-uz` -> `uz.wikipedia.org` normallashtiriladi).
    2) Yangi yillar (2025-2027) yoki `live_news` so'rovlarida jonli web manbasi topilganda,
       eskirgan oflayn RAG hujjatlarini (`drop_stale_rag=True`) avtomatik chetlatadi.
    3) Foydalanuvchi aniq ism-familiya/tarkib so'raganda, topilgan matnlarda haqiqiy ismlar bor-yo'qligini
       (tarixiy davlat, ko'cha va tashkilot nomlarini chiqarib tashlab) tekshiradi va gallyutsinatsiyaga qarshi
       ixcham `verification_note` qaytaradi.
    4) Bir nechta manbada bir xil voqea yili bo'yicha ziddiyat (`has_year_conflict`) bo'lsa ogohlantiradi.
    """
    q_norm = normalize_uzbek_text(query or "").lower()
    requested_years = tuple(dict.fromkeys(re.findall(r"\b(?:1[0-9]{3}|20[0-3]\d)\b", q_norm)))
    has_recent_year = any(int(y) >= 2025 for y in requested_years if y.isdigit())

    domains: List[str] = []
    trust_level = "none"
    per_source_years: List[Tuple[str, set[int]]] = []
    for h in web_hits or ():
        dom = _canonicalize_grounding_domain(h)
        if dom and dom not in domains:
            domains.append(dom)
        if any(dom == od or dom.endswith("." + od) for od in _OFFICIAL_API_DOMAINS):
            trust_level = "official_api"
        elif trust_level != "official_api" and any(
            dom == td or dom.endswith("." + td) for td in _TRUSTED_VERIFY_DOMAINS
        ):
            trust_level = "trusted"
        elif trust_level == "none" and dom:
            trust_level = "web"

        h_blob = f"{h.get('title') or ''} {h.get('snippet') or ''} {h.get('table_snippet') or ''}"
        h_years = {
            int(y)
            for y in re.findall(r"\b(?:1[0-9]{3}|20[0-3]\d)\b", h_blob)
            if y.isdigit() and not (2024 <= int(y) <= 2027 and knowledge_lane != "live_news" and not has_recent_year)
        }
        if dom and h_years:
            per_source_years.append((dom, h_years))

    if trust_level == "none" and rag_hits:
        trust_level = "offline_rag"

    # Eskirgan oflayn RAG va jonli web ziddiyatini tekshirish
    drop_stale_rag = False
    if web_hits and rag_hits:
        if knowledge_lane == "live_news":
            drop_stale_rag = True
        elif has_recent_year:
            rag_blob = " ".join(
                f"{r.get('title') or ''} {r.get('content') or ''}" for r in rag_hits
            )
            if not any(y in rag_blob for y in requested_years):
                drop_stale_rag = True
        elif requested_years:
            rag_blob = " ".join(
                f"{r.get('title') or ''} {r.get('content') or ''}" for r in rag_hits
            )
            rag_nums = [int(dy) for dy in re.findall(r"\b(?:1[0-9]{3}|20[0-3]\d)\b", rag_blob) if dy.isdigit()]
            req_nums = [int(ry) for ry in requested_years if ry.isdigit()]
            if rag_nums and req_nums:
                min_gap = min(abs(rn - dn) for rn in req_nums for dn in rag_nums)
                if min_gap > 120:
                    drop_stale_rag = True
        elif trust_level in ("trusted", "official_api") and all(
            float(r.get("confidence") or 0) <= (76.0 if len(domains) >= 2 else 68.0) for r in rag_hits
        ):
            drop_stale_rag = True

    active_rag = [] if drop_stale_rag else list(rag_hits or ())
    _social_noise_domains = ("facebook.com", "instagram.com", "tiktok.com", "threads.net", "twitter.com", "x.com")
    combined_snippets = " ".join(
        [
            f"{h.get('title') or ''} {h.get('snippet') or ''} {h.get('table_snippet') or ''}"
            for h in (web_hits or ())
            if not any(
                _canonicalize_grounding_domain(h).endswith(sd)
                for sd in _social_noise_domains
            )
        ]
        + [
            f"{r.get('title') or ''} {r.get('content') or ''}"
            for r in active_rag
        ]
    )

    asks_names = bool(_ASKS_PERSON_NAMES_RE.search(q_norm))
    missing_requested_names = False
    if asks_names and (web_hits or active_rag):
        # Umumiy joy/tadbir/sarlavha/sulola/ko'cha/davlat nomlarini chiqarib tashlab, haqiqiy shaxs ismlari bor-yo'qligini tekshiramiz
        non_person_words = {
            "chess", "olympiad", "world", "championship", "united", "states", "open",
            "event", "champion", "silk", "road", "academy", "awards", "best", "picture",
            "markaziy", "bank", "central", "fide", "congress", "grand", "international",
            "federation", "people", "disabilities", "uzbekistan", "china", "chinese",
            "women", "men", "beats", "take", "sole", "lead", "points", "both", "win",
            "clinch", "olympic", "samarkand", "tashkent", "samarqand", "toshkent",
            "news", "concerns", "controversies", "related", "opening", "closing",
            "buxoro", "bukhara", "xiva", "khiva", "qoqon", "kokand", "andijon", "fargona",
            "namangan", "termiz", "qarshi", "navoiy", "xorazm", "movarounnahr", "turkiston",
            "amirligi", "amirlik", "xonligi", "xonlik", "imperiyasi", "imperiya", "saltanati",
            "sulolasi", "sulola", "davri", "davr", "davlat", "davlati", "respublikasi",
            "oliy", "majlis", "vazirlar", "mahkamasi", "prezident", "hokimligi", "universiteti",
            "instituti", "akademiyasi", "masjidi", "madrasasi", "maqbarasi", "maydoni",
            "kochasi", "prospekti", "xiyoboni", "metro", "bekati", "muzeyi", "teatri",
            "temuriylar", "shayboniylar", "ashtarkhaniylar", "mangitlar", "somoniylar",
            "qoraxoniylar", "xorazmshohlar", " boburiylar", "sovet", "ittifoqi", "jahon", "urushi",
        }
        found_pairs = []
        for m in _CAP_PERSON_NAME_RE.findall(combined_snippets):
            parts = [p.lower().strip("'’`ʻ") for p in m.split()]
            if any(p in non_person_words for p in parts):
                continue
            found_pairs.append(m)
        if not found_pairs:
            missing_requested_names = True

    # Manbalararo yil ziddiyatini aniqlash (faqat aniq yil so'ralmagan tarixiy/faktik savollarda
    # 2 ta manba bitta yil diapazonida bir-biridan 1..45 yil farqli bitta-ikkita yil bersa)
    has_year_conflict = False
    conflicting_years: List[int] = []
    if not requested_years and len(per_source_years) >= 2 and re.search(r"\b(?:qachon|nechanchi\s+yil\w*|qaysi\s+yil\w*)\b", q_norm):
        s1_years = per_source_years[0][1]
        s2_years = per_source_years[1][1]
        if 1 <= len(s1_years) <= 2 and 1 <= len(s2_years) <= 2 and s1_years.isdisjoint(s2_years):
            y1 = min(s1_years)
            y2 = min(s2_years)
            if 1 <= abs(y1 - y2) <= 45:
                has_year_conflict = True
                conflicting_years = sorted({y1, y2})

    corroborated = len(domains) >= 2 or trust_level == "official_api"
    verified = bool(
        (trust_level in ("official_api", "trusted"))
        or len(domains) >= 2
        or bool(active_rag)
    )

    verification_note = ""
    if missing_requested_names:
        verification_note = (
            "[Manba tekshiruvi: topilgan manbalarda aniq ism-familiya ro'yxati to'liq keltirilmagan — "
            "faqat manbada bor faktlarni yoz, ism yoki tarkibni taxminan to'qima]"
        )
    elif has_year_conflict and conflicting_years:
        yrs_str = " va ".join(str(y) for y in conflicting_years)
        verification_note = (
            f"[Manba tekshiruvi: manbalarda sanalar bo'yicha farq bor ({yrs_str}) — "
            f"eng ishonchli rasmiy/ensiklopedik manbaga tayan yoki ikkala sanani izohlab keltir]"
        )
    elif web_hits and trust_level == "official_api":
        verification_note = "[Manba tekshiruvi: rasmiy API ma'lumoti tasdiqlandi — aniq raqam va sanani aynan keltir]"
    elif web_hits and len(domains) >= 2:
        verification_note = (
            f"[Manba tekshiruvi: {len(domains)} ta mustaqil manba ({', '.join(domains[:3])}) tekshirildi — "
            f"faqat tasdiqlangan faktlarga tayan]"
        )

    return {
        "verified": verified,
        "trust_level": trust_level,
        "corroborated": corroborated,
        "corroborated_domains": domains[:4],
        "drop_stale_rag": drop_stale_rag,
        "missing_requested_names": missing_requested_names,
        "has_year_conflict": has_year_conflict,
        "verification_note": verification_note,
    }


def get_layer2_mode_rule(mode: RouteMode) -> str:
    """
    2-QATLAM: Faqat joriy rejim qoidasini qaytaradi (1-qatlam statik promptga tegmasdan).
    """
    if mode == "knowledge_rag":
        return LAYER2_KNOWLEDGE_RAG_RULE
    if mode == "workspace_read":
        return LAYER2_WORKSPACE_READ_RULE
    if mode == "workspace_edit":
        return LAYER2_WORKSPACE_EDIT_RULE
    return ""


def build_three_layer_prompt(
    *,
    mode: RouteMode,
    user_message: str,
    raw_system_prompt: Optional[str] = None,
    default_system_prompt: str = STATIC_LAYER1_SYSTEM_PROMPT,
    rag_context: str = "",
    workspace_context: str = "",
    chat_memory_context: str = "",
    extra_context: str = "",
) -> Dict[str, str]:
    """
    PREFIX-KESHNI BUZMAYDIGAN 3 QATLAMLI PROMPT KONSTRUKTORI:
    - layer1_system: Eng tepada, 100% statik (`messages[0]["content"]`), LlamaRAMCache prefix hit saqlanadi.
    - layer2_rule:   Rejim qoidasi (`knowledge_rag` yoki `workspace_*`).
    - layer3_context: Eng oxirida — faqat shu so'rovga tegishli RAG parchalari (<=1800 belgi)
                      yoki loyiha konteksti.
    - chat_memory_context: Faqat foydalanuvchi oldingi gaplarga ishora qilganda yoki kalit so'z
                           oxirgi 2 ta aktiv xabarda bo'lmay shu chat_id ning disk FTS5 tarixida
                           topilganda qo'shiladigan `<chat_memory>` bloki (<=600 belgi).
    - user_turn_content: Foydalanuvchi xabari + (Layer 2 + <chat_memory> + Layer 3) oxirida biriktirilgan tayyor matn.
    """
    sanitized_layer1 = sanitize_system_prompt(raw_system_prompt, default_prompt=default_system_prompt)
    if mode in ("workspace_read", "workspace_edit") and sanitized_layer1 != default_system_prompt:
        layer1 = ensure_studio_awareness_in_system_prompt(sanitized_layer1, include_studio_rule=True)
    else:
        layer1 = sanitized_layer1
    layer2 = get_layer2_mode_rule(mode)

    layer3_parts: List[str] = []
    if mode == "knowledge_rag" and rag_context.strip():
        layer3_parts.append(rag_context.strip()[:MAX_RAG_CONTEXT_CHARS])
    elif mode in ("workspace_read", "workspace_edit") and workspace_context.strip():
        layer3_parts.append(workspace_context.strip())

    if extra_context and extra_context.strip():
        layer3_parts.append(extra_context.strip())

    layer3 = "\n\n".join(layer3_parts)

    clean_chat_mem = (chat_memory_context or "").strip()
    if clean_chat_mem:
        if not clean_chat_mem.startswith("<chat_memory>"):
            clean_chat_mem = f"<chat_memory>\n{clean_chat_mem}\n</chat_memory>"
        if len(clean_chat_mem) > MAX_CHAT_MEMORY_CHARS:
            inner_cut = clean_chat_mem[len("<chat_memory>"): -len("</chat_memory>")].strip()
            inner_cut = inner_cut[: max(40, MAX_CHAT_MEMORY_CHARS - len("<chat_memory>\n...\n</chat_memory>"))].rstrip() + "..."
            if inner_cut.count("```") % 2 == 1:
                inner_cut += "\n```"
            clean_chat_mem = f"<chat_memory>\n{inner_cut}\n</chat_memory>"

    suffix_parts: List[str] = []
    if layer2:
        suffix_parts.append(f"[Rejim qoidasi: {layer2}]")
    if clean_chat_mem:
        suffix_parts.append(clean_chat_mem)
    if layer3:
        suffix_parts.append(f"<context>\n{layer3}\n</context>")

    suffix = ("\n\n" + "\n\n".join(suffix_parts)) if suffix_parts else ""
    user_turn_content = (user_message or "").strip() + suffix

    return {
        "layer1_system": layer1,
        "layer2_rule": layer2,
        "layer3_context": layer3,
        "chat_memory": clean_chat_mem,
        "suffix": suffix,
        "user_turn_content": user_turn_content,
    }


# ==============================================================================
# 5.1-PATCH: 8192 KONTEKST BYUDJETI (2500 TOKEN ZAXIRA),
# AKTIV OYNA (1-CHI BOSHLANG'ICH XABAR + OXIRGI 3 TA XABAR) VA 5 TA SODDA UI HOLATI
# ==============================================================================

CTX_WINDOW_8192: int = 8192
CTX_WINDOW_4096: int = 8192  # Backward-compatible alias (5.1-patch: n_ctx = 8192)
MIN_GENERATION_RESERVE_TOKENS: int = 2500  # Javob generatsiyasi uchun kamida ~2500 token zaxira
MAX_PROMPT_TOKENS_8192: int = CTX_WINDOW_8192 - MIN_GENERATION_RESERVE_TOKENS  # 5692 token
MAX_PROMPT_TOKENS_4096: int = MAX_PROMPT_TOKENS_8192
MAX_ACTIVE_HISTORY_TAIL: int = 3  # Oxirgi 3 ta xabar
MAX_ACTIVE_HISTORY_MESSAGES: int = 4  # 1-chi boshlang'ich xabar (asosiy reja) + oxirgi 3 ta xabar
MAX_CHAT_MEMORY_CHARS: int = 900  # <chat_memory> ko'pi bilan 900 belgi (kod bloklari bilan)

UI_SIMPLE_STATUS_NAMES: Tuple[str, ...] = (
    "Reading",
    "Editing",
    "Checking",
    "Deleting",
    "Error",
)


def format_concise_error_message(raw_error: Any, max_chars: int = 160) -> str:
    """
    Har qanday xatolik (backend, model, bazaga yozish yoki runtime xatosi) matnidan
    uzun stack-trace va ko'p qatorli shovqinlarni olib tashlab, 1 qatorlik qisqa va
    tushunarli `error_message` qaytaradi.
    """
    text = str(raw_error or "").strip()
    if not text:
        return "Amalni bajarishda xatolik yuz berdi."
    lines = [ln.strip() for ln in text.replace("\r\n", "\n").replace("\r", "\n").split("\n") if ln.strip()]
    if not lines:
        return "Amalni bajarishda xatolik yuz berdi."
    # Agar Python Traceback bo'lsa, eng oxirgi xato qatorini olamiz
    chosen = lines[0]
    if any(ln.startswith("Traceback (most recent call last)") or ln.startswith('File "') for ln in lines):
        for ln in reversed(lines):
            if not ln.startswith('File "') and not ln.startswith("Traceback"):
                chosen = ln
                break
    chosen = re.sub(r"^\[?\s*(?:Xatolik|Error|Exception)\s*:\s*", "", chosen, flags=re.IGNORECASE).rstrip("]")
    chosen = re.sub(r"\s+", " ", chosen).strip()
    if not chosen:
        chosen = "Amalni bajarishda xatolik yuz berdi."
    if len(chosen) > max_chars:
        chosen = chosen[: max(24, max_chars - 3)].rstrip() + "..."
    return chosen


def map_tool_or_event_to_ui_status(
    tool_or_phase: str,
    *,
    status: str = "running",
    ok: bool = True,
    args_preview: str = "",
    error_text: str = "",
) -> Dict[str, Any]:
    """
    5.1-PATCH (5 ta sodda UI va Tool holat nomi):
    Barcha ichki texnik tool va phase nomlarini (`analyze`, `read_file`, `write_or_patch_file`,
    `run_terminal`, `check`, `routing`, `searching`, `verifying` va h.k.) foydalanuvchiga
    ko'rinadigan qismda faqat 5 ta sodda nomga birlashtiradi:
      1) Reading  — fayllar, loyiha konteksti yoki xotirani o'qish
      2) Editing  — kod yozish va fayllarni tahrirlash (patch)
      3) Checking — kod, sintaksis va xatolarni tekshirish
      4) Deleting — chat, kesh va indekslarni tozalash
      5) Error    — xatolik + 1 qatorlik qisqa `error_message`
    """
    raw_name = (tool_or_phase or "").strip().lower()
    raw_status = (status or "").strip().lower()
    is_err = (not ok) or raw_status == "error" or raw_name in ("error", "exception", "fail", "failed") or bool((error_text or "").strip())

    if is_err:
        err_msg = format_concise_error_message(error_text or args_preview or "Amalni bajarishda xatolik yuz berdi.")
        return {
            "ui_status": "Error",
            "ui_label": "Error",
            "error_message": err_msg,
        }

    if raw_name in (
        "deleting",
        "delete",
        "delete_file",
        "delete_folder",
        "clear_chat",
        "clear_history",
        "clear_cache",
        "delete_session",
        "delete_project",
        "purge",
        "purge_session",
    ):
        return {
            "ui_status": "Deleting",
            "ui_label": "Deleting",
            "error_message": None,
        }

    if raw_name in (
        "editing",
        "write_or_patch_file",
        "write_file",
        "edit_file",
        "patch_file",
        "write_files",
        "multi_edit",
        "multi_patch",
        "append_file",
        "create_file",
        "create_folder",
        "rename_file",
        "rename_folder",
        "rollback_snapshot",
        "workspace_action",
        "workspace_edit",
        "patch",
        "write",
    ):
        return {
            "ui_status": "Editing",
            "ui_label": "Editing",
            "error_message": None,
        }

    if raw_name in (
        "checking",
        "check",
        "run_terminal",
        "verify_project",
        "check_syntax",
        "run_ephemeral_code",
        "verifying",
        "tools_check",
        "self_verification",
    ):
        return {
            "ui_status": "Checking",
            "ui_label": "Checking",
            "error_message": None,
        }

    return {
        "ui_status": "Reading",
        "ui_label": "Reading",
        "error_message": None,
    }


_TOPIC_STOPWORDS = {
    "nima", "qanday", "qaysi", "qachon", "qayer", "qayerda", "nega", "nimaga", "uchun",
    "haqida", "haqda", "bilan", "orqali", "kerak", "mumkin", "bor", "yoq", "edi", "ekan", "bormi",
    "menga", "senga", "uning", "bizga", "sizga", "shuni", "buni", "mana", "yana", "juda",
    "yozib", "bering", "tushuntir", "tushuntirib", "ayting", "aytib", "qilib", "batafsil",
    "qisqa", "qisqacha", "iltimos", "salom", "rahmat", "raxmat", "yaxshi", "mayli", "ham",
    "yangi", "eski", "katta", "kichik", "o'zbekiston", "ozbekiston", "toshkent", "tarix",
    "tarixi", "dastur", "dasturi", "tizim", "tizimi", "loyiha", "fayl", "sulton", "amir",
    "mirzo", "shoh", "xon", "davlat", "shahar", "viloyat", "tuman", "qonun", "qonuni",
    "kitob", "savol", "javob", "ishlar", "kuni", "yili", "vaqt", "soat", "bugun", "kecha", "ertaga",
    "this", "that", "with", "from", "about", "what", "when", "where", "which", "please",
    "write", "explain", "tell", "make", "give", "show", "help", "code",
}

_PRIOR_TOPIC_RECALL_CUES = (
    "avval", "oldingi", "boyagi", "yuqorida", "boshida", "boshidagi", "dastlabki",
    "reja", "rejaga", "shuni", "shu bo'yicha", "shu boyicha", "davom et", "davom ettir",
)


def _extract_topic_stems(text: str) -> set[str]:
    norm = normalize_uzbek_text(str(text or "")).lower()
    # [Tizim vaqti: ...] kabi meta-prefikslarni chiqarib tashlaymiz
    norm = re.sub(r"\[[^\]]+\]", " ", norm)
    tokens = re.findall(r"[a-z0-9_'.-]{4,}", norm)
    stems: set[str] = set()
    for tok in tokens:
        clean = tok.strip("'_-.")
        if len(clean) < 4 or clean in _TOPIC_STOPWORDS:
            continue
        stemmed = uzbek_stem_token(clean)
        if len(stemmed) >= 4 and stemmed not in _TOPIC_STOPWORDS:
            stems.add(stemmed)
        if len(clean) >= 4:
            stems.add(clean)
    return stems


def _is_distinctive_topic_token(tok: str) -> bool:
    return ("_" in tok) or ("." in tok) or any(ch.isdigit() for ch in tok) or len(tok) >= 9


def should_pin_first_message(
    first_msg_content: str,
    current_query: str,
    *,
    is_project_linked: bool = False,
) -> bool:
    """
    MAVZU ARALASHUVINI (TOPIC BLEED) TO'XTATISH QOIDASI:
    1-boshlang'ich xabarni FAQAT quyidagi hollarda pin qiladi:
    1) Chat aktiv loyihaga (`project_id`) bog'langan bo'lsa;
    2) Joriy so'rov oldingi suhbat/rejaga ishora qilsa ("avval", "oldingi", "davom et", "reja");
    3) Joriy so'rov 1-xabar bilan kamida 2 ta mazmuniy o'zakda yoki 1 ta o'ziga xos texnik/nomli
       identifikatorda kesishsa (umumiy bitta so'z sababli false topic bleed bo'lmaydi).
    """
    if is_project_linked:
        return True
    q_raw = str(current_query or "").strip()
    if not q_raw:
        return True
    q_norm = _norm_clean(q_raw)
    if any(cue in q_norm for cue in _PRIOR_TOPIC_RECALL_CUES):
        return True
    if is_explicit_continue_prompt(q_raw):
        return True

    first_stems = _extract_topic_stems(first_msg_content)
    query_stems = _extract_topic_stems(q_raw)
    if not first_stems or not query_stems:
        return False
    shared = first_stems & query_stems
    if len(shared) >= 2:
        return True
    if shared and len(first_stems) <= 2 and shared == first_stems:
        return True
    return any(_is_distinctive_topic_token(s) for s in shared)


_ABORTED_MARKER_RE = re.compile(
    r"(?:\n*\*\((?:To'?xtatildi|Javob\s+to'?xtatildi)\)\*\s*$)",
    re.IGNORECASE,
)
_LEAKED_THINK_ASSISTANT_RE = re.compile(
    r"(?:^\s*The\s+user\s+is\s+asking\s+about\b|^\s*Let\s+me\s+(?:analyze|check|provide\s+a\s+clear\s+answer)\b|"
    r"According\s+to\s+rule\s+1\s*-\s*Aniqlik:|I\s+should\s+follow\s+the\s+format\s+rules:)",
    re.IGNORECASE | re.MULTILINE,
)


def sanitize_history_messages_for_model(history_msgs: Sequence[Dict[str, Any]]) -> List[Dict[str, str]]:
    """
    Modelga uzatiladigan suhbat tarixini tozalaydi:
    - Oldingi to'xtatilgan (`*(To'xtatildi)*`, `*(Javob to'xtatildi)*`) belgilarini va ochiq qolgan
      `<think>...</` bo'laklarini olib tashlaydi.
    - Agar oldingi assistant javobi faqat chala fikrlash (`The user is asking about... </`) yoki
      bo'sh to'xtatilgan xabar bo'lsa, uni (va unga bog'liq yetim `user` xabarini) tarixdan chiqaradi,
      shunda model keyingi yangi savolda eski chala savolni davom ettirib yubormaydi.
    """
    cleaned: List[Dict[str, str]] = []
    for m in history_msgs:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role") or "user")
        raw_content = str(m.get("content") or "")
        if not raw_content.strip():
            continue
        if role == "assistant":
            c = re.sub(
                r"(?:<think>|<thought>|<\|thought\|>)[\s\S]*?(?:</think>|</thought>|<\|/thought\|>|$)",
                "",
                raw_content,
                flags=re.IGNORECASE,
            )
            # Agar ochiluvchi tegsiz yopiluvchi </think> bo'lsa, undan oldingi fikr qismini ham tozalaymiz
            stray_close_m = re.search(r"</think>|</thought>|<\|/thought\|>", c, flags=re.IGNORECASE)
            if stray_close_m:
                c = c[stray_close_m.end():]
            c = _ABORTED_MARKER_RE.sub("", c)
            c = re.sub(r"(?:\s*</(?:think|thought)?\s*)$", "", c, flags=re.IGNORECASE).strip()
            is_corrupted_abort = (
                len(c) < 3
                or (bool(_LEAKED_THINK_ASSISTANT_RE.search(c)) and (raw_content.rstrip().endswith("</") or "*(To'xtatildi)*" in raw_content))
            )
            if is_corrupted_abort:
                # Chala to'xtatilgan javobga tegishli oldingi yetim user xabarini ham tozalaymiz
                if cleaned and cleaned[-1].get("role") == "user":
                    cleaned.pop()
                continue
            cleaned.append({"role": role, "content": c})
        else:
            cleaned.append({"role": role, "content": raw_content})
    return cleaned


def _align_tail_without_orphan_assistant(
    cleaned_all: List[Dict[str, str]],
    safe_tail: int,
    *,
    allow_prepend_index_zero: bool,
) -> List[Dict[str, str]]:
    """
    Tail oynasi `assistant` xabari bilan boshlanib yetim qolmasligini ta'minlaydi:
    - Agar undan oldin juft `user` xabari mavjud bo'lsa (`prev_idx > 0` yoki `allow_prepend_index_zero`),
      o'sha `user` xabarini qo'shib to'liq `(user, assistant)` juftligini saqlaydi.
    - Aks holda (masalan, 1-xabar aloqasiz deb pin qilinmagan bo'lsa), yetim `assistant`
      xabarini boshidan olib tashlaydi, shunda ChatML tarixi doim `user` bilan boshlanadi.
    """
    tail = list(cleaned_all[-safe_tail:])
    if not tail or tail[0].get("role") != "assistant":
        return tail
    start_idx = len(cleaned_all) - len(tail)
    prev_idx = start_idx - 1
    if prev_idx >= 0 and cleaned_all[prev_idx].get("role") == "user":
        if prev_idx > 0 or allow_prepend_index_zero:
            return [cleaned_all[prev_idx], *tail]
    if len(tail) > 1:
        return tail[1:]
    return tail


def select_active_history_window(
    history_msgs: Sequence[Dict[str, Any]],
    *,
    tail_count: int = MAX_ACTIVE_HISTORY_TAIL,
    include_first: bool = True,
    current_query: str = "",
    is_project_linked: bool = False,
) -> List[Dict[str, str]]:
    """
    5.1 + STABILIZATION AKTIV OYNA QOIDASI:
    - Oxirgi 3 ta xabarni oladi (yetim `assistant` xabari bilan boshlanishiga yo'l qo'ymaydi).
    - 1-chi boshlang'ich xabarni FAQAT `include_first=True` va (`is_project_linked=True`
      yoki `current_query` 1-xabar mavzusiga aloqador bo'lsa) pin qiladi — mustaqil yangi
      mavzuda eski 1-xabar aralashib ketmaydi (zero topic bleed).
    """
    if not history_msgs:
        return []
    cleaned_all: List[Dict[str, str]] = sanitize_history_messages_for_model(history_msgs)
    if not cleaned_all:
        return []

    safe_tail = max(1, int(tail_count or MAX_ACTIVE_HISTORY_TAIL))
    if not include_first:
        return _align_tail_without_orphan_assistant(
            cleaned_all,
            safe_tail,
            allow_prepend_index_zero=False,
        )

    if len(cleaned_all) <= safe_tail:
        return list(cleaned_all)

    first_initial_msg = cleaned_all[0]
    pin_first = should_pin_first_message(
        first_initial_msg.get("content", ""),
        current_query,
        is_project_linked=is_project_linked,
    )
    if not pin_first:
        return _align_tail_without_orphan_assistant(
            cleaned_all,
            safe_tail,
            allow_prepend_index_zero=False,
        )

    if len(cleaned_all) <= safe_tail + 1:
        return list(cleaned_all)

    last_tail_msgs = list(cleaned_all[-safe_tail:])
    return [first_initial_msg, *last_tail_msgs]


def compact_prompt_text(text: str, *, strip_think: bool = True) -> str:
    """
    Ortiqcha bo'sh qatorlarni (3+ -> 2), satr oxiridagi bo'shliqlarni va ketma-ket
    aynan bir xil takrorlangan uzun qatorlarni zichlashtiradi.
    `strip_think=True` faqat eski assistant xabarlari uchun `<think>...</think>` ni olib tashlaydi.
    """
    raw = str(text or "")
    if not raw:
        return ""
    cleaned = (
        re.sub(r"<think>[\s\S]*?(?:</think>|$)", "", raw, flags=re.IGNORECASE)
        if strip_think
        else raw
    )
    lines = [ln.rstrip() for ln in cleaned.replace("\r\n", "\n").replace("\r", "\n").split("\n")]

    deduped_lines: List[str] = []
    prev_non_empty = None
    repeat_run = 0
    for ln in lines:
        stripped = ln.strip()
        if stripped and stripped == prev_non_empty and len(stripped) > 12:
            repeat_run += 1
            if repeat_run >= 2:
                continue
        else:
            repeat_run = 0
            if stripped:
                prev_non_empty = stripped
        deduped_lines.append(ln)

    joined = "\n".join(deduped_lines)
    joined = re.sub(r"\n{3,}", "\n\n", joined)
    joined = re.sub(r"[ \t]{3,}", "  ", joined)
    return joined.strip()


def _estimate_tokens_fallback(raw_text: str) -> int:
    if not raw_text:
        return 1
    # O'zbekcha va kod aralash matnda xavfsiz konservativ baholash (~2.85 belgi = 1 token)
    char_est = int(len(raw_text) / 2.85) + 16
    byte_est = int(len(raw_text.encode("utf-8", errors="ignore")) / 3.0) + 16
    return max(1, char_est, byte_est)


def _format_chatml_for_budget(
    messages: List[Dict[str, str]],
    assistant_prefix: str = "",
) -> str:
    parts: List[str] = []
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content", "")
        parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
    parts.append(f"<|im_start|>assistant\n{assistant_prefix}")
    return "".join(parts)


def _shrink_middle_preserving_head_and_tail(
    text: str,
    target_chars: int,
    *,
    strip_think: bool = True,
) -> str:
    clean = compact_prompt_text(text, strip_think=strip_think)
    if len(clean) <= target_chars:
        return clean
    marker = "\n...[uzun matn kontekst byudjetiga moslab zichlashtirildi]...\n"
    if target_chars <= len(marker) + 40:
        return clean[: max(16, target_chars - 3)].rstrip() + "..."
    usable = target_chars - len(marker)
    head_len = max(24, int(usable * 0.62))
    tail_len = max(16, usable - head_len)
    return clean[:head_len].rstrip() + marker + clean[-tail_len:].lstrip()


def enforce_4096_context_budget(
    messages: List[Dict[str, str]],
    *,
    count_tokens_fn: Optional[Any] = None,
    ctx_size: int = CTX_WINDOW_8192,
    min_gen_reserve_tokens: int = MIN_GENERATION_RESERVE_TOKENS,
    max_active_history: int = MAX_ACTIVE_HISTORY_MESSAGES,
    assistant_prefix: str = "",
    current_query: str = "",
    is_project_linked: bool = False,
    preserve_tail_messages: int = 1,
) -> Dict[str, Any]:
    """
    5.1-PATCH + Phase 3.1: `n_ctx = 8192` oynasida "Requested tokens exceed context window" xatosini
    100% bartaraf etuvchi aqlli kontekst byudjetlagich (Context Composer himoyasi bilan):
    1) `messages[0]` (`role == "system"`) 100% o'zgarmas saqlanadi (Prefix KV-Cache buzilmaydi).
    2) Aktiv suhbat tarixida (`pre_turn_history`) oxirgi burilishlar saqlanadi; ko'p qadamli
       tool siklidagi joriy foydalanuvchi xabari + barcha `<tool_call>` / `<tool_response>`
       natijalari (`preserved_tail`) hech qachon "eski tarix" sifatida tushirib qoldirilmaydi!
    3) Javob generatsiyasi uchun kamida `min_gen_reserve_tokens` (~2500 token) zaxira qoldiriladi
       (`prompt_tokens <= ctx_size - min_gen_reserve_tokens = 5692`).
    4) Byudjetdan oshsa:
       - Avval `<context>...</context>` (RAG/workspace qo'shimchasi) qisqartiriladi;
       - Keyin eski pre-turn `active_history` ixchamlashtiriladi;
       - Zarur bo'lsagina uzun `<tool_response>` bloklari (eng eskisidan boshlab) ixchamlashtiriladi,
         lekin joriy user xabari, `<project_memory>`, `<chat_memory>` va tool zanjiri saqlab qolinadi.
    """
    safe_ctx = max(2048, int(ctx_size or CTX_WINDOW_8192))
    default_reserve = MIN_GENERATION_RESERVE_TOKENS if safe_ctx >= 8192 else 1300
    requested_reserve = int(min_gen_reserve_tokens or default_reserve)
    safe_reserve = max(1200, min(requested_reserve, safe_ctx - 1024))
    max_prompt_tokens = safe_ctx - safe_reserve
    # Konservativ belgi chegarasi (~2.75 belgi/token)
    max_prompt_chars = int(max_prompt_tokens * 2.75)

    def _measure_tokens(msgs: List[Dict[str, str]]) -> Tuple[int, int, str]:
        raw_chatml = _format_chatml_for_budget(msgs, assistant_prefix=assistant_prefix)
        est_fallback = _estimate_tokens_fallback(raw_chatml)
        if callable(count_tokens_fn):
            try:
                counted = int(count_tokens_fn(raw_chatml))
            except Exception:
                counted = est_fallback
            toks = max(counted, int(len(raw_chatml) / 3.15) + 16)
        else:
            toks = est_fallback
        return toks, len(raw_chatml), raw_chatml

    if not messages:
        default_msgs = [{"role": "system", "content": STATIC_LAYER1_SYSTEM_PROMPT}]
        t_cnt, c_cnt, _ = _measure_tokens(default_msgs)
        return {
            "messages": default_msgs,
            "prompt_tokens": t_cnt,
            "prompt_chars": c_cnt,
            "max_prompt_tokens": max_prompt_tokens,
            "available_generation_tokens": max(safe_reserve, safe_ctx - t_cnt - 16),
            "reserved_generation_tokens": safe_reserve,
            "compacted": False,
            "active_history_count": 0,
        }

    # 1. System prompt (100% statik, aslo tahrirlanmaydi!)
    if messages[0].get("role") == "system":
        sys_msg = {"role": "system", "content": str(messages[0].get("content") or STATIC_LAYER1_SYSTEM_PROMPT)}
        rest_msgs = list(messages[1:])
    else:
        sys_msg = {"role": "system", "content": STATIC_LAYER1_SYSTEM_PROMPT}
        rest_msgs = list(messages)

    if not rest_msgs:
        only_sys = [sys_msg]
        t_cnt, c_cnt, _ = _measure_tokens(only_sys)
        return {
            "messages": only_sys,
            "prompt_tokens": t_cnt,
            "prompt_chars": c_cnt,
            "max_prompt_tokens": max_prompt_tokens,
            "available_generation_tokens": max(safe_reserve, safe_ctx - t_cnt - 16),
            "reserved_generation_tokens": safe_reserve,
            "compacted": False,
            "active_history_count": 0,
        }

    # Ko'p qadamli ReAct tool siklini avtomatik aniqlash + `preserve_tail_messages` himoyasi:
    # Agar oxirgi xabar(lar) `<tool_response>` / `<tool_call>` juftliklari bo'lsa, joriy turning
    # asosiy user xabari + barcha tool qadamlari `preserved_tail` sifatida saqlanadi!
    detected_tail_n = 1
    if len(rest_msgs) >= 3:
        idx_scan = len(rest_msgs) - 1
        while idx_scan >= 2:
            cur_m = rest_msgs[idx_scan]
            prev_m = rest_msgs[idx_scan - 1]
            cur_c = str(cur_m.get("content") or "")
            if (
                cur_m.get("role") == "user"
                and ("<tool_response" in cur_c or "[VOSITA NATIJASI" in cur_c)
                and prev_m.get("role") == "assistant"
            ):
                detected_tail_n += 2
                idx_scan -= 2
            else:
                break

    tail_n = max(1, int(preserve_tail_messages or 1), detected_tail_n)
    tail_n = min(tail_n, len(rest_msgs))

    preserved_tail_raw = rest_msgs[-tail_n:]
    raw_history = rest_msgs[:-tail_n]
    raw_user_msg = preserved_tail_raw[0]

    # 2. Aktiv tarix (joriy turdan OLDINGI suhbatlar): oxirgi 3 ta xabar (+ 1-chi xabar aloqador bo'lsa)
    safe_hist_cap = max(0, min(int(max_active_history), MAX_ACTIVE_HISTORY_MESSAGES))
    was_compacted = len(raw_history) > safe_hist_cap
    effective_query_for_pin = current_query or str(raw_user_msg.get("content") or "")
    if safe_hist_cap <= 0:
        selected_raw_hist: List[Dict[str, str]] = []
    elif safe_hist_cap >= 4:
        selected_raw_hist = select_active_history_window(
            raw_history,
            tail_count=safe_hist_cap - 1,
            include_first=True,
            current_query=effective_query_for_pin,
            is_project_linked=is_project_linked,
        )
    else:
        selected_raw_hist = select_active_history_window(
            raw_history,
            tail_count=safe_hist_cap,
            include_first=False,
        )

    active_history: List[Dict[str, str]] = []
    for hm in selected_raw_hist:
        hm_role = str(hm.get("role") or "user")
        c_comp = compact_prompt_text(hm.get("content", ""), strip_think=(hm_role == "assistant"))
        if c_comp != (hm.get("content") or "").strip():
            was_compacted = True
        if c_comp:
            active_history.append({"role": hm_role, "content": c_comp})

    preserved_tail: List[Dict[str, str]] = []
    for pm in preserved_tail_raw:
        pm_raw = str(pm.get("content") or "")
        pm_role = str(pm.get("role") or "user")
        pm_comp = compact_prompt_text(pm_raw, strip_think=(pm_role == "assistant"))
        if pm_comp != pm_raw.strip():
            was_compacted = True
        preserved_tail.append({"role": pm_role, "content": pm_comp})

    user_role = preserved_tail[0]["role"]
    user_content = preserved_tail[0]["content"]
    tool_step_tail = preserved_tail[1:]

    def _assemble_candidates() -> List[Dict[str, str]]:
        return [sys_msg, *active_history, {"role": user_role, "content": user_content}, *tool_step_tail]

    candidate_msgs = _assemble_candidates()
    cur_tokens, cur_chars, _ = _measure_tokens(candidate_msgs)

    dropped_sections: List[str] = []
    initial_user_raw = str(raw_user_msg.get("content") or "")
    initial_hist_len = len(raw_history)

    def _build_section_telemetry(cur_user_txt: str, cur_hist: List[Dict[str, str]], cur_tools: List[Dict[str, str]]) -> Dict[str, int]:
        def _tag_tok(tag_name: str, text: str) -> int:
            m = re.search(rf"<{tag_name}\b[^>]*>[\s\S]*?</{tag_name}>", text, flags=re.IGNORECASE)
            return _estimate_tokens_fallback(m.group(0)) if m else 0

        pm_t = _tag_tok("project_memory", cur_user_txt)
        cm_t = _tag_tok("chat_memory", cur_user_txt) + _tag_tok("conversation_memory", cur_user_txt)
        rc_t = _tag_tok("context", cur_user_txt)
        wc_t = _tag_tok("web_context", cur_user_txt)
        sys_t = _estimate_tokens_fallback(sys_msg.get("content", ""))
        hist_t = sum(_estimate_tokens_fallback(h.get("content", "")) for h in cur_hist)
        tool_t = sum(_estimate_tokens_fallback(t.get("content", "")) for t in cur_tools)
        user_total_t = _estimate_tokens_fallback(cur_user_txt)
        body_t = max(0, user_total_t - pm_t - cm_t - rc_t - wc_t)
        return {
            "system": sys_t,
            "history": hist_t,
            "user_body": body_t,
            "project_memory": pm_t,
            "chat_memory": cm_t,
            "rag_context": rc_t,
            "web_context": wc_t,
            "tool_steps": tool_t,
        }

    # Agar allaqachon byudjet ichida bo'lsa — darhol qaytaramiz
    if cur_tokens <= max_prompt_tokens and cur_chars <= max_prompt_chars:
        if initial_hist_len > len(active_history):
            dropped_sections.append("history_window")
        return {
            "messages": candidate_msgs,
            "prompt_tokens": cur_tokens,
            "prompt_chars": cur_chars,
            "max_prompt_tokens": max_prompt_tokens,
            "available_generation_tokens": max(safe_reserve, safe_ctx - cur_tokens - 16),
            "reserved_generation_tokens": safe_reserve,
            "compacted": was_compacted,
            "active_history_count": len(active_history),
            "preserved_tail_count": len(preserved_tail),
            "section_tokens": _build_section_telemetry(user_content, active_history, tool_step_tail),
            "dropped_sections": dropped_sections,
        }

    was_compacted = True
    if initial_hist_len > len(active_history):
        dropped_sections.append("history_window")

    # 3-A BOSQICH: User xabari ichidagi <context>...</context> blokini qisqartirish (900 -> 380 -> olib tashlash)
    for ctx_cap in (900, 380, 0):
        if "<context>" in user_content and "</context>" in user_content:
            def _trim_ctx_block(m: re.Match) -> str:
                inner = m.group(1).strip()
                if ctx_cap <= 0:
                    return ""
                if len(inner) <= ctx_cap:
                    return f"<context>\n{inner}\n</context>"
                return f"<context>\n{inner[:ctx_cap].rstrip()}...\n</context>"

            user_content = re.sub(
                r"<context>([\s\S]*?)</context>",
                _trim_ctx_block,
                user_content,
                flags=re.IGNORECASE,
            ).strip()
            if ctx_cap == 0 and "<context>" in initial_user_raw.lower():
                if "rag_context" not in dropped_sections:
                    dropped_sections.append("rag_context")
            elif ctx_cap in (900, 380) and "rag_context_trimmed" not in dropped_sections:
                dropped_sections.append("rag_context_trimmed")
            candidate_msgs = _assemble_candidates()
            cur_tokens, cur_chars, _ = _measure_tokens(candidate_msgs)
            if cur_tokens <= max_prompt_tokens and cur_chars <= max_prompt_chars:
                break

    # 3-B BOSQICH: Pre-turn aktiv tarixdagi xabarlarni qisqartirish (600 -> 260 belgi -> 1-chi + oxirgi 1 ta -> 0)
    if cur_tokens > max_prompt_tokens or cur_chars > max_prompt_chars:
        for per_hist_cap in (600, 260):
            if not active_history:
                break
            active_history = [
                {
                    "role": hm["role"],
                    "content": _shrink_middle_preserving_head_and_tail(hm["content"], per_hist_cap),
                }
                for hm in active_history
            ]
            if "history_trimmed" not in dropped_sections:
                dropped_sections.append("history_trimmed")
            candidate_msgs = _assemble_candidates()
            cur_tokens, cur_chars, _ = _measure_tokens(candidate_msgs)
            if cur_tokens <= max_prompt_tokens and cur_chars <= max_prompt_chars:
                break

    if (cur_tokens > max_prompt_tokens or cur_chars > max_prompt_chars) and len(active_history) > 2:
        active_history = [active_history[0], active_history[-1]]
        if "history_trimmed" not in dropped_sections:
            dropped_sections.append("history_trimmed")
        candidate_msgs = _assemble_candidates()
        cur_tokens, cur_chars, _ = _measure_tokens(candidate_msgs)

    if (cur_tokens > max_prompt_tokens or cur_chars > max_prompt_chars) and active_history:
        active_history = []
        if "history" not in dropped_sections:
            dropped_sections.append("history")
        candidate_msgs = _assemble_candidates()
        cur_tokens, cur_chars, _ = _measure_tokens(candidate_msgs)

    # 3-B2 BOSQICH: Ko'p qadamli tool siklida hali ham limitdan katta bo'lsa, oldingi uzun tool natijalarini
    # butunlay o'chirmasdan ixchamlashtiramiz (eng oxirgi tool natijasi ustuvor saqlanadi).
    if (cur_tokens > max_prompt_tokens or cur_chars > max_prompt_chars) and tool_step_tail:
        for step_cap in (1400, 750, 380):
            compacted_steps: List[Dict[str, str]] = []
            last_idx = len(tool_step_tail) - 1
            for s_i, sm in enumerate(tool_step_tail):
                cap_here = max(step_cap, 1200) if s_i == last_idx else step_cap
                compacted_steps.append(
                    {
                        "role": sm["role"],
                        "content": _shrink_middle_preserving_head_and_tail(sm["content"], cap_here),
                    }
                )
            tool_step_tail = compacted_steps
            if "tool_steps_trimmed" not in dropped_sections:
                dropped_sections.append("tool_steps_trimmed")
            candidate_msgs = _assemble_candidates()
            cur_tokens, cur_chars, _ = _measure_tokens(candidate_msgs)
            if cur_tokens <= max_prompt_tokens and cur_chars <= max_prompt_chars:
                break

    # 3-C BOSQICH: Agar foydalanuvchi yuborgan topshiriq/matnning o'zi juda uzun bo'lsa,
    # barcha tizimli XML bloklarning ochiluvchi/yopiluvchi teglarini yaxlit saqlab qolamiz.
    if cur_tokens > max_prompt_tokens or cur_chars > max_prompt_chars:
        proj_mem_match = re.search(r"(<project_memory\b[^>]*>[\s\S]*?</project_memory>)", user_content, flags=re.IGNORECASE)
        chat_mem_match = re.search(r"(<chat_memory\b[^>]*>[\s\S]*?</chat_memory>)", user_content, flags=re.IGNORECASE)
        conv_mem_match = re.search(r"(<conversation_memory\b[^>]*>[\s\S]*?</conversation_memory>)", user_content, flags=re.IGNORECASE)
        web_ctx_match = re.search(r"(<web_context\b[^>]*>[\s\S]*?</web_context>)", user_content, flags=re.IGNORECASE)
        rule_match = re.search(r"(\[Rejim qoidasi:[^\]]+\])", user_content)

        preserved_tail_parts: List[str] = []
        base_body = user_content
        if rule_match:
            preserved_tail_parts.append(rule_match.group(1))
            base_body = base_body.replace(rule_match.group(1), "").strip()
        if proj_mem_match:
            pm_block = proj_mem_match.group(1)
            if len(pm_block) > 700:
                pm_block = pm_block[:675].rstrip() + "...\n</project_memory>"
                if "project_memory_trimmed" not in dropped_sections:
                    dropped_sections.append("project_memory_trimmed")
            preserved_tail_parts.append(pm_block)
            base_body = base_body.replace(proj_mem_match.group(1), "").strip()
        if conv_mem_match:
            cvm_block = conv_mem_match.group(1)
            if len(cvm_block) > 650:
                cvm_block = cvm_block[:620].rstrip() + "...\n</conversation_memory>"
                if "conversation_memory_trimmed" not in dropped_sections:
                    dropped_sections.append("conversation_memory_trimmed")
            preserved_tail_parts.append(cvm_block)
            base_body = base_body.replace(conv_mem_match.group(1), "").strip()
        if chat_mem_match:
            cm_block = chat_mem_match.group(1)
            if len(cm_block) > MAX_CHAT_MEMORY_CHARS:
                cm_block = cm_block[: MAX_CHAT_MEMORY_CHARS - 21].rstrip() + "...\n</chat_memory>"
                if "chat_memory_trimmed" not in dropped_sections:
                    dropped_sections.append("chat_memory_trimmed")
            preserved_tail_parts.append(cm_block)
            base_body = base_body.replace(chat_mem_match.group(1), "").strip()
        if web_ctx_match:
            wc_block = web_ctx_match.group(1)
            if len(wc_block) > 950:
                wc_block = wc_block[:925].rstrip() + "...\n</web_context>"
                if "web_context_trimmed" not in dropped_sections:
                    dropped_sections.append("web_context_trimmed")
            preserved_tail_parts.append(wc_block)
            base_body = base_body.replace(web_ctx_match.group(1), "").strip()

        preserved_suffix = ("\n\n" + "\n\n".join(preserved_tail_parts)) if preserved_tail_parts else ""

        other_toks, other_chars, _ = _measure_tokens([sys_msg, *active_history, *tool_step_tail])
        rem_tokens_for_user = max(320, max_prompt_tokens - other_toks - 24)
        rem_chars_for_user = min(
            max(800, max_prompt_chars - other_chars - 64),
            int(rem_tokens_for_user * 2.65),
        )

        body_target_chars = max(240, rem_chars_for_user - len(preserved_suffix))
        for shrink_factor in (1.0, 0.82, 0.65, 0.50, 0.35):
            scaled_target = max(180, int(body_target_chars * shrink_factor))
            shrunk_body = _shrink_middle_preserving_head_and_tail(base_body, scaled_target)
            user_content = (shrunk_body + preserved_suffix).strip()
            if len(shrunk_body) < len(base_body) and "user_body_trimmed" not in dropped_sections:
                dropped_sections.append("user_body_trimmed")
            candidate_msgs = _assemble_candidates()
            cur_tokens, cur_chars, _ = _measure_tokens(candidate_msgs)
            if cur_tokens <= max_prompt_tokens and cur_chars <= max_prompt_chars:
                break

    return {
        "messages": candidate_msgs,
        "prompt_tokens": cur_tokens,
        "prompt_chars": cur_chars,
        "max_prompt_tokens": max_prompt_tokens,
        "available_generation_tokens": max(safe_reserve, safe_ctx - cur_tokens - 16),
        "reserved_generation_tokens": safe_reserve,
        "compacted": was_compacted,
        "active_history_count": len(active_history),
        "preserved_tail_count": len(preserved_tail),
        "section_tokens": _build_section_telemetry(user_content, active_history, tool_step_tail),
        "dropped_sections": dropped_sections,
    }


enforce_8192_context_budget = enforce_4096_context_budget

# -----------------------------------------------------------------------------
# 5.3-BOSQICH: 4096 TOKENDAN KEYIN YUMSHOQ TO'XTATISH (+300..+500 MARGIN, +120 KOD GRACE)
# VA "DAVOM ET" KV-CACHE ORQALI TAKRORLASHLARSIZ DAVOM ETTIRISH
# -----------------------------------------------------------------------------
SOFT_STOP_BASE_TOKENS = 4096
SOFT_STOP_MARGIN_MIN = 300
SOFT_STOP_MARGIN_MAX = 500
UNCLOSED_CODE_GRACE_TOKENS = 120

SOFT_STOP_CONTINUE_OFFER_TEXT = "Davom et desangiz qolganini ham yozaman."
SOFT_STOP_REMINDER_NOTE = (
    "[Hajm eslatmasi: agar javob hajmi katta bo'lsa, mantiqiy nuqtada to'xtab, "
    "oxirida «Davom et desangiz qolganini ham yozaman» deb taklif qil.]"
)
DAVOM_ET_CONTINUE_HINT = (
    "[Davom ettirish: oldingi javobda yozilgan qismlarni takrorlamasdan, "
    "aynan to'xtagan joyidan keyingi qismini davom ettirib yoz.]"
)

_EXPLICIT_CONTINUE_EXACT = {
    "davom et",
    "davom ettir",
    "davom eting",
    "davom ettiring",
    "davomini yoz",
    "davomini ber",
    "davomini yozing",
    "davomi",
    "qolganini yoz",
    "qolganini ham yoz",
    "qolganini yozing",
    "qolganini ham yozing",
    "qolganini davom ettir",
    "davom qil",
    "davom qiling",
    "continue",
    "continue please",
}

_CONTINUE_OFFER_TAIL_RE = re.compile(
    r"(?:davom\s+et(?:tir)?\w*[\s\S]{0,60}(?:yozaman|davom|qolgan|beraman|desangiz|xohlasangiz|istaysizmi|\?)|"
    r"qolgan(?:ini| qismini)[\s\S]{0,40}(?:yozaman|davom|beraman|yozib)|"
    r"davom\s+ettiraymi|say\s+['\"]?continue['\"]?)",
    re.IGNORECASE,
)


def is_explicit_continue_prompt(message: str) -> bool:
    """
    Foydalanuvchi tugma yoki qo'lda qisqa 'Davom et' / 'qolganini ham yoz' so'rovini yuborganini aniqlaydi.
    """
    raw = (message or "").strip()
    if not raw or len(raw) > 48:
        return False
    norm = _norm_clean(raw)
    stripped = re.sub(r"[!?.,:;\"'«»()]+", "", norm)
    stripped = re.sub(r"\s+", " ", stripped).strip()
    return stripped in _EXPLICIT_CONTINUE_EXACT


def has_continue_offer_text(text: str) -> bool:
    """
    Assistant javobi oxirida 'Davom et desangiz qolganini ham yozaman' kabi taklif borligini tekshiradi.
    """
    raw = str(text or "")
    if not raw.strip():
        return False
    cleaned = re.sub(r"<think>[\s\S]*?(?:</think>|$)", "", raw, flags=re.IGNORECASE).strip()
    if not cleaned:
        return False
    tail = _norm_clean(cleaned[-280:])
    return bool(_CONTINUE_OFFER_TAIL_RE.search(tail))


def compute_soft_stop_4096_limit(
    prompt_tokens: int,
    requested_answer_budget: int,
    *,
    is_code_or_workspace: bool = False,
    is_deep_or_long: bool = False,
    ctx_size: int = CTX_WINDOW_8192,
) -> Dict[str, Any]:
    """
    `n_ctx=8192` zaxirasi ichida jami kontekst + javob 4096 tokendan oshganda
    vaziyatga qarab +300..+500 tokenlik yumshoq chegarani hisoblaydi.
    Kod bloki yopilmagan holat uchun alohida +120 tokenlik grace buffer zaxirasini saqlaydi.
    """
    safe_ctx = max(SOFT_STOP_BASE_TOKENS, int(ctx_size or CTX_WINDOW_8192))
    safe_prompt = max(0, int(prompt_tokens or 0))
    safe_budget = max(64, int(requested_answer_budget or 64))
    projected_total = safe_prompt + safe_budget

    if projected_total <= SOFT_STOP_BASE_TOKENS:
        return {
            "soft_stop_active": False,
            "margin_tokens": 0,
            "soft_total_limit": SOFT_STOP_BASE_TOKENS,
            "effective_max_tokens": safe_budget,
            "grace_tokens": UNCLOSED_CODE_GRACE_TOKENS,
        }

    if is_code_or_workspace:
        margin = SOFT_STOP_MARGIN_MAX  # +500
    elif is_deep_or_long:
        margin = 400
    else:
        margin = SOFT_STOP_MARGIN_MIN  # +300

    hard_cap_total = max(SOFT_STOP_BASE_TOKENS, safe_ctx - UNCLOSED_CODE_GRACE_TOKENS - 32)
    if safe_prompt < SOFT_STOP_BASE_TOKENS:
        soft_total_limit = min(hard_cap_total, SOFT_STOP_BASE_TOKENS + margin)
    else:
        soft_total_limit = min(hard_cap_total, safe_prompt + margin)

    effective_max = min(safe_budget, max(256, soft_total_limit - safe_prompt))
    return {
        "soft_stop_active": True,
        "margin_tokens": margin,
        "soft_total_limit": soft_total_limit,
        "effective_max_tokens": effective_max,
        "grace_tokens": UNCLOSED_CODE_GRACE_TOKENS,
    }



