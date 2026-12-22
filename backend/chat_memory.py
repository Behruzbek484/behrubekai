"""
Yaxlit Chat Tarixi, Tuzilmali Suhbat Xotirasi (Session Memory) va Uzoq Muddatli Eslash (Recall) Moduli.

Barcha chat -> tarix -> xotira -> eslash -> kontekst yig'ish zanjiri bitta izchil qoidalar asosida ishlaydi:
1. `build_smart_chat_history`: ketma-ket bir xil rollarni yo'qotmasdan birlashtiradi, takroriy qisqa
   xabarlar ("ha", "davom et") sababli eski suhbatni o'chirib yubormaydi, 8K kontekst oynasidan
   oqilona foydalanadi va juftlik (user+assistant) bo'yicha barqaror qisqartiradi.
2. `extract_structured_session_memory`: foydalanuvchi profili (ism, kasb/stek), aniq qoida va
   cheklovlar ("eslab qol: ...", "endi ... deb chaqirma"), loyiha/maqsad faktlari, e'lon qilingan
   kod identifikatorlari va oynadan chiqib ketgan eski burilishlarning qisqa xronologik zanjirini tuzadi.
3. `search_history_rows_for_recall`: oddiy kalit so'zlardan tashqari o'zbekcha o'zaklar,
   harf n-gram o'xshashligi hamda xronologik eslash so'rovlarini ("boshida nima degandim?",
   "avval nima haqida gaplashdik?") to'liq qo'llab-quvvatlaydi.
4. `build_unified_memory_block`: faol oyna + tuzilmali xotira + SQLite qidiruv natijalarini
   bitta ixcham, ziddiyatsiz `<conversation_memory>` blokiga birlashtiradi.
"""

from __future__ import annotations

import re
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from uzbek_nlp import (
    UZBEK_STOPWORDS,
    is_trivial_greeting_or_noise,
    normalize_uzbek_text,
    stem_uzbek_word,
)

CONVERSATIONAL_NOISE_WORDS: Set[str] = {
    "olasanmi", "olasizmi", "bilasanmi", "bilasizmi", "bera", "berasanmi",
    "tekshirib", "tekshirish", "yordam", "masala", "masalalarimni", "masalalarni",
    "savol", "savolim", "javob", "tahlil", "qila", "qilasanmi", "demadim",
    "dedim", "so'ramadim", "soramadim", "nega", "nimaga", "qanday", "salom",
    "qalaysan", "qalaysiz", "rahmat", "tashakkur", "mohiyat", "asosiy",
}

MEMORY_RECALL_FILLER_WORDS: Set[str] = {
    "esingdami", "eslaysanmi", "eslab", "avval", "avvalgi", "oldingi", "oldin",
    "boyagi", "boya", "boshida", "birinchi", "yuqorida", "yuqoridagi", "nima",
    "degandim", "degan", "aytgan", "aytgandim", "yozgandim", "yozgan", "haqida",
    "qanday", "qaysi", "suhbat", "suhbatda", "gaplashdik", "gaplashgan",
    "gaplashgandik", "xabar", "tarix", "eslat", "eslatib", "topib", "qidir",
    "qidirib", "ber", "edi", "edik", "edim", "ekan", "uchun", "bilan", "mana",
    "o'sha", "osha", "men", "menga", "senga", "biz", "remember", "earlier",
    "before", "previous", "said", "about", "what", "did",
}

MEMORY_RECALL_TRIGGERS: Tuple[str, ...] = (
    "ismim", "avvalgi", "oldingi", "boyagi", "boya", "yuqorida", "yuqoridagi",
    "eslaysanmi", "esingdami", "avval degan edim", "avval degandim", "degan edim",
    "avval nima", "oldingi suhbat", "boshida nima", "birinchi nima", "oldin aytgan",
    "eslatib", "eslat", "nima haqida gaplash", "nimalar haqida gaplash",
    "nima degandim", "nima degan edim", "nima aytgandim", "nima yozgandim",
    "suhbat xulosasi", "suhbat tarixi", "eslab qolgan", "what did i say",
    "do you remember", "earlier we", "from the beginning",
)

CHRONOLOGICAL_START_TRIGGERS: Tuple[str, ...] = (
    "boshida", "eng boshida", "birinchi savol", "birinchi xabar", "birinchi nima",
    "eng avval", "avvaliga", "dastlab nima", "from the beginning", "first message",
)

OVERVIEW_RECALL_TRIGGERS: Tuple[str, ...] = (
    "nima haqida gaplash", "nimalar haqida gaplash", "suhbat xulosasi", "suhbatni eslat",
    "oldingi suhbat", "avvalgi suhbat", "shu paytgacha", "nimalarni muhokama",
    "what did we discuss", "summarize our chat", "recap",
)

_REVOCATION_RE = re.compile(
    r"\b(chaqirma|atama|murojaat\s+qilma|taqiqlayman|bunday\s+dema|shunday\s+dema|"
    r"kerak\s+emas\s+bundan\s+keyin|stop\s+calling|don['’]?t\s+call)\b",
    flags=re.IGNORECASE,
)
_ADDRESS_DIRECTIVE_RE = re.compile(
    r"\b(deb\s+chaqir\w*|deb\s+ata\w*|deb\s+murojaat\w*|call\s+me)\b",
    flags=re.IGNORECASE,
)
_EXPLICIT_REMEMBER_RE = re.compile(
    r"(?:eslab\s+qol|esingda\s+tut|unutma|yodingda\s+tut|remember\s+that|note\s+that)\s*[:,\-—]?\s*(.+)",
    flags=re.IGNORECASE,
)
_NAME_STOPWORDS: Set[str] = {
    "dasturchi", "talaba", "o'quvchi", "oquvchi", "muhandis", "yordamchi", "inson",
    "odam", "foydalanuvchi", "admin", "user", "nima", "kim", "qanday", "ham", "juda",
    "hozir", "bugun", "kecha", "ertaga", "yaxshi", "yomon", "tayyor", "band", "bo'sh",
    "o'zbek", "ozbek", "backend", "frontend", "fullstack", "developer", "student",
    "bilan", "uchun", "orqali", "haqida", "bo'yicha", "boyicha", "edi", "esa", "emas",
    "deb", "yo'q", "yoq", "bor", "ayt", "ayting", "chaqir", "yoz", "kirit",
    "esingdami", "eslaysanmi", "qayerda", "qaysi", "nimalar", "oddiy", "boshqa",
}

_SYCOPHANTIC_OPENER_RE = re.compile(
    r"^\s*(?:🎉|👏|✨|🌟|🔥)?\s*(?:"
    r"tabriklayman[!.,:\s—–-]*|"
    r"ajoyib\s+(?:savol|tanlov|fikr|g['’]oya)[!.,:\s—–-]*|"
    r"juda\s+(?:yaxshi|zo['’]r)\s+(?:savol|tanlov|fikr)[!.,:\s—–-]*|"
    r"barakalla[!.,:\s—–-]*|"
    r"congratulations[!.,:\s—–-]*|"
    r"great\s+question[!.,:\s—–-]*"
    r")+\s*",
    re.IGNORECASE,
)


def strip_think_blocks(text: str) -> str:
    """Oldingi assistant javoblaridan barcha <think>...</think> va ochiq qolgan <think> bloklarini butunlay olib tashlaydi."""
    raw = text or ""
    cleaned = re.sub(r"<think>[\s\S]*?</think>", "", raw, flags=re.IGNORECASE)
    cleaned = re.sub(r"<think>[\s\S]*$", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"</think>", "", cleaned, flags=re.IGNORECASE)
    return cleaned.strip()


def scrub_sycophantic_opener(text: str) -> str:
    raw = (text or "").strip()
    if not raw or len(raw) < 24:
        return raw
    cleaned = _SYCOPHANTIC_OPENER_RE.sub("", raw, count=1).strip()
    return cleaned if len(cleaned) >= 12 else raw


_MEMORY_RECALL_EXACT_WORD_RE = re.compile(
    r"\b(?:"
    r"ismim|avvalgi|avvalroq|oldingi|oldinroq|boyagi|boya|yuqorida|yuqoridagi|"
    r"eslaysanmi|esingdami|eslat(?:ib|gin|ing|chi)?|"
    r"chatdagi|suhbatdagi|bergandim|soragandim|so['’]ragandim|"
    r"degandim|aytgandim|yozgandim"
    r")\b",
    re.IGNORECASE,
)
_MEMORY_RECALL_PHRASE_TRIGGERS: Tuple[str, ...] = (
    "avval degan edim", "avval degandim", "degan edim", "deganim",
    "avval nima", "oldingi suhbat", "avvalgi suhbat", "boshida nima", "birinchi nima",
    "oldin aytgan", "oldin yozgan", "oldin bergan", "oldin so'ragan", "oldin soragan",
    "savol bergan edim", "savol bergandim", "savol berdim", "savollar berdim",
    "bergan savolim", "bergan savol", "qanday savol bergan", "qaysi savol",
    "so'ragan edim", "soragan edim", "yozgan edim", "aytgan edim",
    "shu chatda", "bu chatda", "shu suhbatda", "bu suhbatda", "chat tarixi",
    "nechta savol", "barcha savollarim", "hamma savollarim", "savollarim ro'yxati",
    "savollarim royxati", "esingda bormi", "eslay olasanmi", "eslab qolgan",
    "nima haqida gaplash", "nimalar haqida gaplash",
    "nima degandim", "nima degan edim", "nima aytgandim", "nima yozgandim",
    "nima so'ragandim", "nima soragandim", "nima so'ragan edim", "nima soragan edim",
    "suhbat xulosasi", "suhbat tarixi", "sal oldin", "boshidan ayt",
    "what did i say", "what did i ask", "what questions did i", "my previous question",
    "do you remember", "earlier we", "from the beginning", "in this chat",
    "какой вопрос я зада", "какие вопросы я зада", "что я спрашивал", "что я писал",
)

_ORDINAL_WORD_MAP: Dict[str, int] = {
    # Uzbek
    "birinchi": 1, "ikkinchi": 2, "uchinchi": 3, "to'rtinchi": 4, "tortinchi": 4,
    "beshinchi": 5, "oltinchi": 6, "yettinchi": 7, "sakkizinchi": 8,
    "to'qqizinchi": 9, "toqqizinchi": 9, "o'ninchi": 10, "oninchi": 10,
    "oxirgi": -1, "so'nggi": -1, "songgi": -1,
    # English
    "first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5,
    "sixth": 6, "seventh": 7, "eighth": 8, "ninth": 9, "tenth": 10,
    "last": -1, "latest": -1, "previous": -1,
    # Russian (stems/inflections)
    "первый": 1, "первом": 1, "первую": 1, "первого": 1,
    "второй": 2, "втором": 2, "вторую": 2, "второго": 2,
    "третий": 3, "третьем": 3, "третью": 3, "третьего": 3,
    "четвертый": 4, "четвёртый": 4, "четвертом": 4, "четвёртом": 4,
    "пятый": 5, "пятом": 5, "шестой": 6, "шестом": 6,
    "седьмой": 7, "седьмом": 7, "восьмой": 8, "восьмом": 8,
    "девятый": 9, "девятом": 9, "десятый": 10, "десятом": 10,
    "последний": -1, "последнем": -1, "последнюю": -1, "предыдущий": -1, "предыдущем": -1,
}

_USER_TURN_NOUN_PATTERN = (
    r"savol(?:im|ing|larim|lar)?(?:da|ga|ni|dan|i)?|"
    r"xabar(?:im|ing|larim)?(?:da|ga|ni|dan|i)?|"
    r"gap(?:im|ing)?(?:da|ga|ni|dan|i)?|"
    r"so['’]?rov(?:im|ing)?(?:da|ga|ni|dan|i)?|"
    r"murojaat(?:im|ing)?(?:da|ga|ni|dan|i)?|"
    r"burilish(?:da|ga|ni)?|"
    r"question|questions|prompt|prompts|message|messages|turn|"
    r"вопрос[а-я]*|сообщени[а-я]*"
)
_ASSISTANT_TURN_NOUN_PATTERN = (
    r"javob(?:ing|ingiz|im|lar)?(?:da|ga|ni|dan|i)?|"
    r"answer|reply|response|ответ[а-я]*"
)
_ALL_TURN_NOUN_PATTERN = f"(?:{_USER_TURN_NOUN_PATTERN}|{_ASSISTANT_TURN_NOUN_PATTERN})"

_NUMERIC_ORDINAL_BEFORE_RE = re.compile(
    rf"(?:^|[\s#(№])(\d{{1,3}})\s*(?:[-–—.]\s*(?:chi|inchi|nchi|й|е|я|м|ю)?|(?:\s*(?:chi|inchi|nchi|st|nd|rd|th)))\s*(?:[-–—]\s*)?({_ALL_TURN_NOUN_PATTERN})\b",
    re.IGNORECASE,
)
_NUMERIC_ORDINAL_SPACED_RE = re.compile(
    rf"(?:^|[\s#(№])(\d{{1,3}})\s+({_ALL_TURN_NOUN_PATTERN})\b",
    re.IGNORECASE,
)
_NUMERIC_ORDINAL_AFTER_RE = re.compile(
    rf"\b({_ALL_TURN_NOUN_PATTERN})\s*(?:#|№|raqam\w*)?\s*(\d{{1,3}})\b",
    re.IGNORECASE,
)
_WORD_ORDINAL_KEYS_SORTED = "|".join(
    sorted((re.escape(k) for k in _ORDINAL_WORD_MAP.keys()), key=len, reverse=True)
)
_WORD_ORDINAL_RE = re.compile(
    rf"\b({_WORD_ORDINAL_KEYS_SORTED})\s+({_ALL_TURN_NOUN_PATTERN})\b",
    re.IGNORECASE,
)
_SECOND_TO_LAST_RE = re.compile(
    rf"\b(?:oxirgidan\s+oldingi|so['’]?nggidan\s+oldingi|second\s+to\s+last|penultimate|предпоследн[а-я]*)\s+({_ALL_TURN_NOUN_PATTERN})\b",
    re.IGNORECASE,
)
_LIST_ALL_QUESTIONS_RE = re.compile(
    r"(?:"
    r"(?:barcha|hamma|qanday|qaysi|nechta)\s+(?:savol(?:lar)?(?:im|larni|larimni|larim)?|xabar(?:lar)?(?:im|larim)?)|"
    r"(?:shu|bu)\s+(?:chatda|suhbatda)\s+(?:nima(?:lar)?|qanday|qaysi|nechta)\s+(?:savol|so['’]?ra|yoz|ber)|"
    r"savollarim(?:ni)?\s+(?:sanab|aytib|ko['’]?rsatib|eslatib|ro['’]?yxat)|"
    r"(?:what|which|all|list|how\s+many)\s+(?:my\s+)?(?:questions|messages|prompts)\s+(?:did\s+i|have\s+i|in\s+this\s+chat)?|"
    r"(?:какие|все|сколько)\s+(?:вопрос[а-я]*|сообщени[а-я]*)\s+(?:я\s+)?(?:зада|напис|было)"
    r")",
    re.IGNORECASE,
)
_RECALL_CONTEXT_CUE_RE = re.compile(
    r"(?:"
    r"\b(?:savolim\w*|xabarim\w*|gapim\w*|javobing\w*|murojaatim\w*|so['’]?rovim\w*|"
    r"chatda\w*|suhbatda\w*|senga|menga|bergan\w*|edim|edi|edik|degandim|degan|"
    r"aytgan\w*|yozgan\w*|so['’]?ragan\w*|soragan\w*|avval\w*|oldin\w*|eslat\w*|esingda\w*|eslaysan\w*|"
    r"qanday|qaysi|nima|nechta|boshida|boshidan|"
    r"my|did\s+i|was|were|earlier|previous|remember|chat|history|"
    r"мой|моем|моём|мо[июя]\w*|зада\w*|писал\w*|спрашивал\w*|был[аои]?|чат[аеу]?)\b"
    r")",
    re.IGNORECASE,
)
_MULTI_NUMBERED_ITEM_RE = re.compile(
    r"(?:^|\s)1\s*[-–—.):]\s*(?:savol|masala|question)?.*(?:^|\s)2\s*[-–—.):]",
    re.IGNORECASE | re.DOTALL,
)


def _infer_turn_role_from_noun(noun: str) -> str:
    low = normalize_uzbek_text(noun or "").lower().strip()
    if re.match(r"^(?:javob|answer|reply|response|ответ)", low):
        return "assistant"
    return "user"


def extract_ordinal_turn_request(query: str, *, allow_bare: bool = False) -> Optional[Dict[str, Any]]:
    """
    Foydalanuvchi suhbatdagi aniq N-chi savol/xabar/javobni yoki barcha savollar ro'yxatini
    so'rayotganini aniqlaydi.
    Misollar:
    - "senga bergan chatdagi 3-savolimda qanday savol bergan edim" -> {"kind": "ordinal", "index": 3, "role": "user"}
    - "uchinchi savolim nima edi?" -> {"kind": "ordinal", "index": 3, "role": "user"}
    - "oxirgi savolim nima edi?" -> {"kind": "ordinal", "index": -1, "role": "user"}
    - "2-javobingda nima deganding?" -> {"kind": "ordinal", "index": 2, "role": "assistant"}
    - "shu chatda qanday savollar berdim?" -> {"kind": "list_all", "role": "user"}
    Imtihon/test uslubidagi "1-savol: ... 2-savol: ..." so'rovlarini soxta ushlamaydi.
    """
    raw = (query or "").strip()
    if not raw:
        return None
    q_norm = normalize_uzbek_text(raw)
    q_low = q_norm.lower()

    # Ko'p punktli test/imtihon savollarini (masalan "1-savol: ... 2-savol: ...") eslash deb adashtirmaymiz
    if not allow_bare and _MULTI_NUMBERED_ITEM_RE.search(q_low):
        return None

    has_recall_cue = allow_bare or bool(_RECALL_CONTEXT_CUE_RE.search(q_low))

    # 1. "oxirgidan oldingi savol" -> index = -2
    m_penult = _SECOND_TO_LAST_RE.search(q_low)
    if m_penult and has_recall_cue:
        return {
            "kind": "ordinal",
            "index": -2,
            "role": _infer_turn_role_from_noun(m_penult.group(1)),
            "raw_match": m_penult.group(0).strip(),
        }

    # 2. Raqamli tartib: "3-savolimda", "3-chi savol", "3rd question", "3-й вопрос"
    m_num = _NUMERIC_ORDINAL_BEFORE_RE.search(q_low)
    if m_num:
        idx_val = int(m_num.group(1))
        noun_txt = m_num.group(2)
        if 1 <= idx_val <= 200 and (has_recall_cue or allow_bare):
            # Agar "3-savol: x^2=4 ni yech" kabi ko'rinishda bo'lsa (recall cue yo'q, ikki nuqta bor) -> skip
            if not allow_bare and ":" in raw and not re.search(r"\b(?:savolim|xabarim|chatda|suhbatda|bergan|edim|edi|degandim|so['’]?ragan)\b", q_low):
                return None
            return {
                "kind": "ordinal",
                "index": idx_val,
                "role": _infer_turn_role_from_noun(noun_txt),
                "raw_match": m_num.group(0).strip(),
            }

    # 3. Bo'shliqli raqam: "3 savolimda", "question 3", "savol #3"
    m_sp = _NUMERIC_ORDINAL_SPACED_RE.search(q_low)
    if m_sp and has_recall_cue:
        idx_val = int(m_sp.group(1))
        noun_txt = m_sp.group(2)
        if 1 <= idx_val <= 200:
            # "3 savol berdim" ("nechta" emas, miqdor aytish) ni ajratish: agar "berdim" bo'lib "savolim/da/chi" bo'lmasa skip
            if not allow_bare and re.search(r"\b\d+\s+savol\s+(?:bermoqchiman|yozmoqchiman|bor)\b", q_low):
                return None
            return {
                "kind": "ordinal",
                "index": idx_val,
                "role": _infer_turn_role_from_noun(noun_txt),
                "raw_match": m_sp.group(0).strip(),
            }

    m_aft = _NUMERIC_ORDINAL_AFTER_RE.search(q_low)
    if m_aft and has_recall_cue:
        noun_txt = m_aft.group(1)
        idx_val = int(m_aft.group(2))
        if 1 <= idx_val <= 200:
            return {
                "kind": "ordinal",
                "index": idx_val,
                "role": _infer_turn_role_from_noun(noun_txt),
                "raw_match": m_aft.group(0).strip(),
            }

    # 4. So'zli tartib: "uchinchi savolim", "birinchi savol", "oxirgi savolim", "third question"
    m_word = _WORD_ORDINAL_RE.search(q_low)
    if m_word and has_recall_cue:
        ord_word = m_word.group(1).lower()
        noun_txt = m_word.group(2)
        idx_val = _ORDINAL_WORD_MAP.get(ord_word)
        if idx_val is not None:
            return {
                "kind": "ordinal",
                "index": idx_val,
                "role": _infer_turn_role_from_noun(noun_txt),
                "raw_match": m_word.group(0).strip(),
            }

    # 5. Barcha savollar ro'yxati / soni: "shu chatda qanday savollar berdim", "barcha savollarim"
    if _LIST_ALL_QUESTIONS_RE.search(q_low):
        return {
            "kind": "list_all",
            "index": None,
            "role": "user",
            "raw_match": q_low[:80],
        }

    return None


def select_ordinal_turns_from_rows(
    rows: List[Dict[str, Any]],
    ordinal_req: Dict[str, Any],
    *,
    exclude_current_query: str = "",
) -> Dict[str, Any]:
    """
    Xronologik tartibdagi (`ORDER BY id ASC`) suhbat qatorlaridan foydalanuvchi so'ragan
    aniq N-chi savol/javobni (yoki barcha raqamlangan savollar ro'yxatini) ajratib oladi.
    Joriy foydalanuvchi savoli bazaga oldindan yozilgan bo'lsa, oxirgi bir xil user qatorini
    avtomatik chiqarib tashlaydi.
    """
    target_role = str(ordinal_req.get("role") or "user")
    kind = str(ordinal_req.get("kind") or "ordinal")
    req_idx = ordinal_req.get("index")
    norm_excl = strip_think_blocks(exclude_current_query or "").strip()

    cleaned_rows: List[Dict[str, Any]] = []
    for r in rows or []:
        c_txt = strip_think_blocks(str(r.get("content") or "")).strip()
        if not c_txt:
            continue
        cleaned_rows.append({
            "id": int(r.get("id") or 0),
            "session_id": str(r.get("session_id") or ""),
            "role": str(r.get("role") or "user"),
            "content": c_txt,
            "created_at": str(r.get("created_at") or ""),
        })

    # Agar eng oxirgi user xabari hozirgina yuborilgan joriy so'rovning o'zi bo'lsa, uni olib tashlaymiz
    if norm_excl and cleaned_rows:
        for i in range(len(cleaned_rows) - 1, -1, -1):
            if cleaned_rows[i]["role"] == "user":
                if cleaned_rows[i]["content"] == norm_excl:
                    cleaned_rows.pop(i)
                break

    role_entries: List[Dict[str, Any]] = []
    for pos, r in enumerate(cleaned_rows):
        if r["role"] != target_role:
            continue
        paired_reply = ""
        if target_role == "user" and pos + 1 < len(cleaned_rows) and cleaned_rows[pos + 1]["role"] == "assistant":
            paired_reply = cleaned_rows[pos + 1]["content"]
        elif target_role == "assistant" and pos - 1 >= 0 and cleaned_rows[pos - 1]["role"] == "user":
            paired_reply = cleaned_rows[pos - 1]["content"]
        role_entries.append({
            **r,
            "turn_number": len(role_entries) + 1,
            "paired_content": paired_reply,
        })

    total_turns = len(role_entries)
    if total_turns == 0:
        return {
            "found": False,
            "kind": kind,
            "role": target_role,
            "requested_index": req_idx,
            "resolved_turn_number": None,
            "total_turns": 0,
            "target": None,
            "all_turns": [],
            "out_of_range": False,
        }

    if kind == "list_all":
        return {
            "found": True,
            "kind": "list_all",
            "role": target_role,
            "requested_index": None,
            "resolved_turn_number": None,
            "total_turns": total_turns,
            "target": None,
            "all_turns": role_entries,
            "out_of_range": False,
        }

    idx_int = int(req_idx) if req_idx is not None else 1
    if idx_int < 0:
        zero_based = total_turns + idx_int
    else:
        zero_based = idx_int - 1

    if 0 <= zero_based < total_turns:
        picked = role_entries[zero_based]
        return {
            "found": True,
            "kind": "ordinal",
            "role": target_role,
            "requested_index": idx_int,
            "resolved_turn_number": picked["turn_number"],
            "total_turns": total_turns,
            "target": picked,
            "all_turns": role_entries,
            "out_of_range": False,
        }

    return {
        "found": False,
        "kind": "ordinal",
        "role": target_role,
        "requested_index": idx_int,
        "resolved_turn_number": None,
        "total_turns": total_turns,
        "target": None,
        "all_turns": role_entries,
        "out_of_range": True,
    }


def is_memory_recall_query(query: str) -> bool:
    q_low = normalize_uzbek_text(query or "").lower().strip()
    if not q_low:
        return False
    if extract_ordinal_turn_request(query, allow_bare=False) is not None:
        return True
    if _MEMORY_RECALL_EXACT_WORD_RE.search(q_low):
        return True
    return any(tok in q_low for tok in _MEMORY_RECALL_PHRASE_TRIGGERS)


def _compact_code_for_old_turn(text: str, max_chars: int) -> str:
    """Eski burilishlardagi juda uzun kod bloklarini ixchamlashtiradi, lekin tushuntirish va faktlarni saqlaydi."""
    if len(text) <= max_chars:
        return text

    def _trim_fence(m: re.Match) -> str:
        full = m.group(0)
        if len(full) <= 520:
            return full
        lines = full.splitlines()
        head = "\n".join(lines[:8])
        tail = "\n".join(lines[-3:]) if len(lines) > 11 else "```"
        return f"{head}\n// ... ({len(lines)} qator kod qisqartirildi)\n{tail}"

    shrunk = re.sub(r"```[\s\S]*?```", _trim_fence, text)
    if len(shrunk) <= max_chars:
        return shrunk
    cut = shrunk[:max_chars].rstrip() + "..."
    if cut.count("```") % 2 == 1:
        cut += "\n```"
    return cut


_EPHEMERAL_CONTEXT_BLOCK_RE = re.compile(
    r"<(?:web_context|session_search_notes|image_text|tool_response(?:\s+[^>]*)?)>[\s\S]*?</(?:web_context|session_search_notes|image_text|tool_response)>",
    re.IGNORECASE,
)


def strip_ephemeral_context_blocks(text: str) -> str:
    """Oldingi burilishlarda qolib ketgan <web_context>, <session_search_notes>, <image_text> va <tool_response> bloklarini tozalaydi."""
    low = (text or "").lower()
    if not text or (
        "<web_context" not in low
        and "<session_search_notes" not in low
        and "<image_text" not in low
        and "<tool_response" not in low
    ):
        return (text or "").strip()
    cleaned = _EPHEMERAL_CONTEXT_BLOCK_RE.sub("", text)
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


def build_smart_chat_history(
    prior_turns: List[Dict[str, str]],
    current_user_query: str = "",
    max_history_chars: int = 9600,
    is_continue_mode: bool = False,
    max_window_turns: int = 20,
) -> List[Dict[str, str]]:
    """
    Suhbat tarixini yo'qotishsiz va KV-cache barqarorligini saqlab shakllantiradi:
    - Oldingi barcha assistant javoblaridagi <think>...</think> bloklarini hamda
      vaqtinchalik <web_context>/<tool_response> bloklarini butunlay olib tashlaydi.
    - Oxirgi 5 ta juftlikni (10 ta xabar: user+assistant) to'liq saqlaydi;
      undan eski uzun javoblarni ixchamlashtiradi.
    - O'rtadagi qisqa xabarlarni ASLO o'chirmaydi (faqat eng oxirgi aynan dublikat user xabari chiqariladi).
    - Ketma-ket bir xil rollar uchrasa, eski javobni ustidan o'chirmasdan tartib bilan birlashtiradi.
    - Byudjetdan oshganda 2 talik (user+assistant) juftlik bilan eng eskisidan qisqartiradi.
    """
    if not prior_turns:
        return []

    turns = list(prior_turns)
    cur_clean = (current_user_query or "").strip()

    if not is_continue_mode and cur_clean:
        # Faqat oxiridagi aynan hozirgi current_user_query dublikatini olib tashlaymiz;
        # avvalgi javobsiz qolgan boshqa user xabarlarini aslo o'chirmaymiz.
        while turns and turns[-1].get("role") == "user":
            tail_content = (turns[-1].get("content") or "").strip()
            if tail_content == cur_clean:
                turns.pop()
            else:
                break

    normalized_turns: List[Dict[str, str]] = []
    for t in turns:
        role = t.get("role", "user")
        if role not in ("user", "assistant"):
            continue
        content = strip_ephemeral_context_blocks((t.get("content") or "").strip())
        if role == "assistant":
            # Barcha oldingi assistant xabarlaridan <think>...</think> bloklarini butunlay tozalaymiz
            content = strip_think_blocks(content)
            content = scrub_sycophantic_opener(content)
        if not content:
            continue

        if normalized_turns and normalized_turns[-1]["role"] == role:
            prev_c = normalized_turns[-1]["content"]
            if content == prev_c:
                continue
            # Ketma-ket bir xil rollarni (jumladan ketma-ket user xabarlarini) o'chirmasdan birlashtiramiz
            merged = (prev_c + "\n\n" + content).strip()
            normalized_turns[-1]["content"] = merged
        else:
            normalized_turns.append({"role": role, "content": content})

    if is_continue_mode and normalized_turns and normalized_turns[-1]["role"] == "assistant":
        normalized_turns = normalized_turns[:-1]

    if not normalized_turns:
        return []

    # Juftliklar bo'yicha oyna (oxirgi `max_window_turns` ta xabar)
    start_idx = 0
    if len(normalized_turns) > max_window_turns:
        overflow = len(normalized_turns) - max_window_turns
        # 2 talik (user+assistant) blokda surish -> KV-cache prefiksini saqlaydi
        start_idx = ((overflow + 1) // 2) * 2

    window_raw = normalized_turns[start_idx:]
    if window_raw and window_raw[0]["role"] == "assistant":
        window_raw = window_raw[1:]

    # Oxirgi 5 ta juftlik (10 ta xabar) to'liq saqlanadi; undan eski uzun javoblar ixchamlashtiriladi
    formatted_turns: List[Dict[str, str]] = []
    recent_cutoff = max(0, len(window_raw) - 10)
    for idx_f, turn in enumerate(window_raw):
        c_text = turn.get("content", "").strip()
        is_active_continue_tail = is_continue_mode and idx_f == len(window_raw) - 1
        if not is_active_continue_tail:
            if idx_f < recent_cutoff:
                old_cap = 320 if turn["role"] == "assistant" else 420
                if len(c_text) > old_cap:
                    c_text = _compact_code_for_old_turn(c_text, old_cap)
            else:
                # Oxirgi 5 ta juftlikni to'liq saqlaymiz (faqat bitta xabar yakka o'zi byudjetdan katta bo'lsagina cheklanadi)
                recent_cap = max(2600, max_history_chars)
                if len(c_text) > recent_cap:
                    c_text = _compact_code_for_old_turn(c_text, recent_cap)
        formatted_turns.append({"role": turn["role"], "content": c_text})

    # Byudjetdan oshsa 2 talik juftlik bilan eng eskisidan chiqaramiz (kamida oxirgi 2 xabar qoladi)
    while len(formatted_turns) > 2 and sum(len(m["content"]) for m in formatted_turns) > max_history_chars:
        drop_n = min(2, len(formatted_turns) - 2)
        formatted_turns = formatted_turns[drop_n:]
        if formatted_turns and formatted_turns[0]["role"] == "assistant":
            formatted_turns = formatted_turns[1:]

    return formatted_turns


def extract_structured_session_memory(
    history_turns: List[Dict[str, Any]],
    *,
    active_window_count: int = 0,
) -> Dict[str, Any]:
    """
    Suhbat davomidagi barcha muhim faktlarni tuzilmali ko'rinishda chiqarib oladi:
    - user_profile: ism, kasb/rol, texnologiya steki
    - preferences: foydalanuvchi uslub/til/format talablari va taqiqlar (eng so'nggisi ustuvor)
    - pinned_facts: 'eslab qol / unutma' kabi to'g'ridan-to'g'ri buyruqlar va maqsadlar
    - declared_symbols: suhbatda yaratilgan funksiya/klass/fayl nomlari
    - timeline: suhbatning xronologik qisqa yo'nalishi (ayniqsa oynadan chiqib ketgan eski qismlar)
    """
    if not history_turns:
        return {
            "user_profile": [],
            "preferences": [],
            "prohibitions": [],
            "pinned_facts": [],
            "declared_symbols": [],
            "timeline": [],
            "summary_text": "",
            "has_persistent_directives": False,
        }

    user_name: Optional[str] = None
    user_roles: List[str] = []
    preferences: List[str] = []
    prohibitions: List[str] = []
    pinned_facts: List[str] = []
    declared_symbols: List[str] = []
    timeline_pairs: List[str] = []

    pending_user_line: Optional[str] = None
    evict_boundary = (
        max(0, len(history_turns) - active_window_count)
        if active_window_count > 0
        else max(0, len(history_turns) - 6)
    )

    for idx, turn in enumerate(history_turns):
        role = turn.get("role", "")
        raw_text = (turn.get("content") or "").strip()
        if not raw_text:
            continue
        text = strip_think_blocks(raw_text) if role == "assistant" else raw_text
        if not text:
            continue

        if role == "user":
            # 1. Ism aniqlash (eng so'nggi aytilgan ism ustuvor)
            m_name = re.search(
                r"(?:mening\s+ismim|ismim\s*(?:esa)?\s*[:\-]?|my\s+name\s+is)\s+([A-ZА-ЯЁa-zа-яёO'o'G'g'ʻʼ\-]{2,26})",
                text,
                flags=re.IGNORECASE,
            )
            if not m_name:
                m_name = re.search(
                    r"\bmen\s+([A-ZА-ЯЁ][a-zа-яёO'o'G'g'ʻʼ\-]{2,22})(?:man|m)\b",
                    text,
                )
            if m_name:
                cand = m_name.group(1).strip(".,!?:;\"'")
                cand_low = cand.lower()
                if (
                    cand
                    and len(cand) >= 2
                    and cand_low not in _NAME_STOPWORDS
                    and cand_low not in UZBEK_STOPWORDS
                ):
                    user_name = cand

            # 2. Kasb / rol / asosiy stek
            m_role = re.search(
                r"\bmen\s+([a-zA-Z0-9\+\#\.\-'\s]{2,40}?(?:dasturchi|developer|muhandis|talaba|dizayner|tahlilchi|o'qituvchi|menedjer)(?:man|siman|iman)?)\b",
                text,
                flags=re.IGNORECASE,
            )
            if m_role:
                role_str = re.sub(r"\s+", " ", m_role.group(1)).strip(".,!?:;")
                if role_str and role_str not in user_roles:
                    user_roles.append(role_str)

            # 3. To'g'ridan-to'g'ri "eslab qol / unutma" faktlari
            m_rem = _EXPLICIT_REMEMBER_RE.search(text)
            if m_rem:
                fact_line = m_rem.group(1).split("\n")[0].strip(" .")[:160]
                if fact_line and len(fact_line) >= 4 and fact_line not in pinned_facts:
                    pinned_facts.append(fact_line)

            # 4. Uslub / format talablari va murojaat qoidalari
            if _REVOCATION_RE.search(text):
                clean_rule = text.split("\n")[0].strip()[:120]
                if clean_rule and clean_rule not in prohibitions:
                    prohibitions.append(clean_rule)
                # Bekor qilingan murojaat/qoida qoldiqlarini barcha ro'yxatlardan (jumladan timeline_pairs) tozalash
                revoked_phrases: List[str] = [
                    m.strip().lower()
                    for m in re.findall(r"['\"«]([^'\"»]{2,40})['\"»]", text)
                    if m.strip()
                ]
                def _is_revoked_entry(entry_txt: str) -> bool:
                    if _ADDRESS_DIRECTIVE_RE.search(entry_txt):
                        return True
                    low_e = entry_txt.lower()
                    return any(rp in low_e for rp in revoked_phrases)
                preferences = [p for p in preferences if not _is_revoked_entry(p)]
                pinned_facts = [pf for pf in pinned_facts if not _is_revoked_entry(pf)]
                timeline_pairs = [tp for tp in timeline_pairs if not _is_revoked_entry(tp)]
            elif _ADDRESS_DIRECTIVE_RE.search(text):
                pref_line = text.split("\n")[0].strip()[:120]
                if pref_line and pref_line not in preferences:
                    preferences.append(pref_line)

            if re.search(
                r"\b(?:doim|doimo|har\s+doim|har\s+safar|bundan\s+keyin|faqat\s+o'zbekcha|faqat\s+ruscha|faqat\s+inglizcha)\b",
                text,
                flags=re.IGNORECASE,
            ):
                pref_line = text.split("\n")[0].strip()[:120]
                if pref_line and pref_line not in preferences and not _REVOCATION_RE.search(pref_line):
                    preferences.append(pref_line)

            # 5. Xronologik mavzular (ayniqsa eski burilishlar) — qisqa shikoyat/qayta-qidiruv buyruqlari kiritilmaydi
            first_line = re.sub(r"\s+", " ", text.split("\n")[0]).strip()[:95]
            _is_retry_or_complaint_turn = bool(
                re.search(
                    r"^(?:qidirib\s+ko'?r|internetdan\s+(?:top|qidir)|bergan\s+ma'?lumot\w*\s+xato|qaytadan\s+qidir)",
                    first_line,
                    flags=re.IGNORECASE,
                )
            )
            if (
                first_line
                and len(first_line) >= 8
                and not is_trivial_greeting_or_noise(first_line)
                and not is_memory_recall_query(first_line)
                and not _is_retry_or_complaint_turn
            ):
                pending_user_line = first_line
                if idx < evict_boundary:
                    entry = f"Savol: {first_line}"
                    if entry not in timeline_pairs:
                        timeline_pairs.append(entry)
            else:
                pending_user_line = None

        elif role == "assistant":
            # Eski savolga qisqa natija bog'lash (to'xtatilgan/bekor qilingan javoblar xotirani ifloslamasin)
            if pending_user_line and idx <= evict_boundary:
                clean_ans = re.sub(r"```[\s\S]*?```", "[kod]", text)
                first_ans = re.sub(r"\s+", " ", clean_ans.split("\n")[0]).strip()[:85]
                if "javob to'xtatildi" in first_ans.lower() or "javob toxtatildi" in first_ans.lower():
                    if timeline_pairs and timeline_pairs[-1].startswith(f"Savol: {pending_user_line}"):
                        timeline_pairs.pop()
                elif first_ans and timeline_pairs and timeline_pairs[-1].startswith(f"Savol: {pending_user_line}"):
                    timeline_pairs[-1] = f"Savol: {pending_user_line} -> Javob: {first_ans}"
            pending_user_line = None

        # 6. Kod identifikatorlari va fayl nomlari
        for sym in re.findall(
            r"(?:function\s+([a-zA-Z_][a-zA-Z0-9_]*)|"
            r"(?:const|let|var)\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*=\s*(?:async\s*)?(?:\([^)]*\)|[a-zA-Z_][a-zA-Z0-9_]*)\s*=>|"
            r"def\s+([a-zA-Z_][a-zA-Z0-9_]*)|"
            r"class\s+([a-zA-Z_][a-zA-Z0-9_]*))",
            text,
        ):
            name = next((s for s in sym if s), "")
            if name and name not in declared_symbols:
                declared_symbols.append(name)

    user_profile: List[str] = []
    if user_name:
        user_profile.append(f"Ismi: {user_name}")
    if user_roles:
        user_profile.append(f"Kasbi/roli: {user_roles[-1]}")

    summary_parts: List[str] = []
    if user_profile:
        summary_parts.append("Foydalanuvchi profili: " + "; ".join(user_profile))
    if pinned_facts:
        summary_parts.append("Eslab qolingan muhim faktlar: " + " | ".join(pinned_facts[-5:]))
    if prohibitions:
        summary_parts.append("Qat'iy taqiq/tuzatish (eng so'nggisi ustuvor): " + prohibitions[-1])
    if preferences:
        summary_parts.append("Uslub/murojaat talabi: " + " | ".join(preferences[-3:]))
    if declared_symbols:
        summary_parts.append("Muhokama qilingan funksiyalar/klasslar: " + ", ".join(declared_symbols[-10:]))
    if timeline_pairs:
        summary_parts.append("Avvalgi suhbat yo'nalishi: " + " || ".join(timeline_pairs[-6:]))

    summary_text = "\n".join(f"- {p}" for p in summary_parts)
    has_persistent_directives = bool(user_profile or pinned_facts or prohibitions or preferences)

    return {
        "user_profile": user_profile,
        "preferences": preferences[-3:],
        "prohibitions": prohibitions[-2:],
        "pinned_facts": pinned_facts[-5:],
        "declared_symbols": declared_symbols[-10:],
        "timeline": timeline_pairs[-6:],
        "summary_text": summary_text,
        "has_persistent_directives": has_persistent_directives,
    }


def _extract_memory_search_tokens(text: str) -> Tuple[Set[str], Set[str], Set[str]]:
    """
    Matndan:
    - aniq so'zlar (exact_terms)
    - o'zbekcha o'zaklar (stem_terms)
    - 3-harfli n-gramlar (char_ngrams — qo'shimcha va imlo xatolariga chidamli)
    ajratib beradi.
    """
    norm = normalize_uzbek_text(text or "").lower()
    raw_tokens = re.findall(r"[a-z0-9_#.\-']{2,}", norm)
    exact_terms: Set[str] = set()
    stem_terms: Set[str] = set()
    char_ngrams: Set[str] = set()

    def _add_term(term: str) -> None:
        exact_terms.add(term)
        st_info = stem_uzbek_word(term)
        st = st_info.get("stem", "") if isinstance(st_info, dict) else str(st_info or "")
        if st and len(st) >= 2:
            stem_terms.add(st)
        core = st if len(st) >= 3 else term
        clean_core = re.sub(r"[^a-z0-9]", "", core)
        if len(clean_core) >= 4:
            for i in range(len(clean_core) - 2):
                char_ngrams.add(clean_core[i : i + 3])

    for tok in raw_tokens:
        cleaned = tok.strip("'.-_")
        if len(cleaned) < 2:
            continue
        if (
            cleaned in UZBEK_STOPWORDS
            or cleaned in CONVERSATIONAL_NOISE_WORDS
            or cleaned in MEMORY_RECALL_FILLER_WORDS
        ):
            continue
        _add_term(cleaned)
        if "." in cleaned or "_" in cleaned or "-" in cleaned:
            for part in re.split(r"[._\-]+", cleaned):
                if (
                    len(part) >= 2
                    and part not in UZBEK_STOPWORDS
                    and part not in MEMORY_RECALL_FILLER_WORDS
                ):
                    _add_term(part)

    return exact_terms, stem_terms, char_ngrams


def search_history_rows_for_recall(
    rows: List[Dict[str, Any]],
    query: str,
    *,
    top_k: int = 5,
    exclude_recent: int = 0,
    threshold: float = 0.25,
    evaluate_gate_fn: Optional[Callable[[float, float], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Suhbat qatorlari ustida gibrid eslash qidiruvi:
    1. Agar foydalanuvchi suhbat boshini ("boshida nima degandim?") yoki umumiy xulosasini
       ("avval nima haqida gaplashdik?") so'rasa, kalit so'zlar qirqilib ketib bo'sh qolmaydi —
       to'g'ridan-to'g'ri xronologik boshlang'ich/muhim xabarlarni qaytaradi!
    2. Aks holda exact + stem + char 3-gram o'xshashligi bilan mos xabarlarni Relevance Gate orqali saralaydi.
    """
    q_clean = (query or "").strip()
    safe_limit = max(1, min(int(top_k or 5), 10))

    if not rows or not q_clean:
        return {
            "ok": True,
            "query": q_clean,
            "matches": [],
            "total_scanned": 0,
            "passed_count": 0,
            "rejected_count": 0,
            "threshold": threshold,
            "mode": "empty",
        }

    if exclude_recent > 0 and len(rows) > exclude_recent:
        candidates = rows[:-exclude_recent]
    else:
        candidates = rows

    ordinal_req = extract_ordinal_turn_request(q_clean, allow_bare=True)
    if ordinal_req is not None:
        ord_res = select_ordinal_turns_from_rows(
            candidates,
            ordinal_req,
            exclude_current_query=q_clean,
        )
        picked_ord: List[Dict[str, Any]] = []
        if ord_res.get("found") and ord_res.get("kind") == "ordinal" and ord_res.get("target"):
            t_row = ord_res["target"]
            t_content = str(t_row.get("content") or "")
            snippet = t_content if len(t_content) <= 520 else (t_content[:517].rstrip() + "...")
            picked_ord.append({
                "id": t_row.get("id", 0),
                "session_id": t_row.get("session_id", ""),
                "role": t_row.get("role", "user"),
                "turn_number": t_row.get("turn_number"),
                "total_turns": ord_res.get("total_turns", 0),
                "content": snippet,
                "created_at": t_row.get("created_at", ""),
                "score": 1.0,
                "percent": 100,
                "gate_status": f"Aniq #{t_row.get('turn_number')}-xabar",
            })
        elif ord_res.get("found") and ord_res.get("kind") == "list_all":
            for item in (ord_res.get("all_turns") or [])[:safe_limit]:
                t_content = str(item.get("content") or "")
                snippet = t_content if len(t_content) <= 320 else (t_content[:317].rstrip() + "...")
                picked_ord.append({
                    "id": item.get("id", 0),
                    "session_id": item.get("session_id", ""),
                    "role": item.get("role", "user"),
                    "turn_number": item.get("turn_number"),
                    "total_turns": ord_res.get("total_turns", 0),
                    "content": snippet,
                    "created_at": item.get("created_at", ""),
                    "score": 0.96,
                    "percent": 96,
                    "gate_status": f"#{item.get('turn_number')}-savol",
                })
        return {
            "ok": True,
            "query": q_clean,
            "matches": picked_ord,
            "total_scanned": len(candidates),
            "passed_count": len(picked_ord),
            "rejected_count": 0,
            "threshold": threshold,
            "mode": "ordinal_lookup",
            "ordinal_meta": {
                "kind": ord_res.get("kind"),
                "role": ord_res.get("role"),
                "requested_index": ord_res.get("requested_index"),
                "resolved_turn_number": ord_res.get("resolved_turn_number"),
                "total_turns": ord_res.get("total_turns", 0),
                "out_of_range": bool(ord_res.get("out_of_range")),
            },
        }

    q_norm_low = normalize_uzbek_text(q_clean).lower()
    asks_beginning = any(t in q_norm_low for t in CHRONOLOGICAL_START_TRIGGERS)
    asks_overview = any(t in q_norm_low for t in OVERVIEW_RECALL_TRIGGERS)

    q_exact, q_stems, q_ngrams = _extract_memory_search_tokens(q_clean)

    # 1. Sof xronologik yoki umumiy eslash so'rovlari (masalan: "boshida nima degandim?", "nima haqida gaplashdik?")
    if asks_beginning or (asks_overview and len(q_exact) <= 1) or (not q_exact and not q_stems and is_memory_recall_query(q_clean)):
        picked: List[Dict[str, Any]] = []
        pool = candidates if asks_beginning else candidates
        for row in pool:
            clean_c = strip_think_blocks(row.get("content") or "")
            if not clean_c or clean_c == q_clean:
                continue
            if row.get("role") == "user" and is_trivial_greeting_or_noise(clean_c):
                continue
            if asks_overview and row.get("role") != "user":
                continue
            snippet = clean_c if len(clean_c) <= 460 else (clean_c[:457].rstrip() + "...")
            picked.append({
                "id": row.get("id", 0),
                "session_id": row.get("session_id", ""),
                "role": row.get("role", "user"),
                "content": snippet,
                "created_at": row.get("created_at", ""),
                "score": 0.92 if asks_beginning else 0.85,
                "percent": 92 if asks_beginning else 85,
                "gate_status": "Xronologik eslash",
            })
            if len(picked) >= safe_limit:
                break
        return {
            "ok": True,
            "query": q_clean,
            "matches": picked,
            "total_scanned": len(candidates),
            "passed_count": len(picked),
            "rejected_count": 0,
            "threshold": threshold,
            "mode": "chronological_start" if asks_beginning else "chronological_overview",
        }

    if not q_exact and not q_stems:
        return {
            "ok": True,
            "query": q_clean,
            "matches": [],
            "total_scanned": len(candidates),
            "passed_count": 0,
            "rejected_count": 0,
            "threshold": threshold,
            "mode": "no_terms",
        }

    denom_exact = max(1, len(q_exact))
    denom_stems = max(1, len(q_stems))
    denom_ngrams = max(1, len(q_ngrams))

    scored_matches: List[Dict[str, Any]] = []
    rejected_count = 0

    for row in candidates:
        raw_content = (row.get("content") or "").strip()
        if not raw_content:
            continue
        clean_content = strip_think_blocks(raw_content)
        if not clean_content or clean_content == q_clean:
            continue

        c_norm_low = normalize_uzbek_text(clean_content).lower()
        c_exact, c_stems, c_ngrams = _extract_memory_search_tokens(clean_content)
        if not c_exact and not c_stems:
            rejected_count += 1
            continue

        exact_overlap = len(q_exact & c_exact)
        stem_overlap = len(q_stems & c_stems)
        ngram_overlap = len(q_ngrams & c_ngrams) if q_ngrams else 0
        substring_hits = sum(1 for tok in q_exact if len(tok) >= 4 and tok in c_norm_low)

        exact_ratio = exact_overlap / denom_exact
        stem_ratio = stem_overlap / denom_stems
        ngram_ratio = (ngram_overlap / denom_ngrams) if q_ngrams else 0.0
        sub_ratio = substring_hits / denom_exact

        score = (0.42 * exact_ratio) + (0.30 * stem_ratio) + (0.16 * ngram_ratio) + (0.12 * sub_ratio)

        if len(q_norm_low) >= 8 and q_norm_low in c_norm_low:
            score = min(1.0, score + 0.25)
        if exact_overlap == 0 and stem_overlap == 0 and substring_hits == 0 and ngram_ratio < 0.35:
            score = min(score, 0.15)

        if evaluate_gate_fn is not None:
            gate = evaluate_gate_fn(score, threshold)
        else:
            clamped = max(0.0, min(1.0, float(score)))
            passed = clamped >= threshold
            pct = int(round(clamped * 100))
            gate = {
                "passed": passed,
                "score": round(clamped, 4),
                "percent": pct,
                "status_label": f"O'tdi ({pct}%)" if passed else f"Rad etildi ({pct}%)",
            }

        if gate["passed"]:
            snippet = clean_content if len(clean_content) <= 520 else (clean_content[:517].rstrip() + "...")
            scored_matches.append({
                "id": row.get("id", 0),
                "session_id": row.get("session_id", ""),
                "role": row.get("role", "user"),
                "content": snippet,
                "created_at": row.get("created_at", ""),
                "score": gate["score"],
                "percent": gate["percent"],
                "gate_status": gate["status_label"],
            })
        else:
            rejected_count += 1

    scored_matches.sort(key=lambda item: (item["score"], item["id"]), reverse=True)
    return {
        "ok": True,
        "query": q_clean,
        "matches": scored_matches[:safe_limit],
        "total_scanned": len(candidates),
        "passed_count": len(scored_matches),
        "rejected_count": rejected_count,
        "threshold": threshold,
        "mode": "lexical_hybrid",
    }


_TECHNICAL_MEMORY_CUES_RE = re.compile(
    r"(?:```|\b(?:python|javascript|typescript|html|css|sql|sqlite|fts5|lru|cache|react|vite|"
    r"fastapi|flask|django|node\.?js|api|json|http|docker|git|linux|bash|regex|algoritm|"
    r"funksiya|klass|kod|fayl|loyiha|server|baza|database|endpoint|component|hook|state|"
    r"index\.html|style\.css|app\.js|main\.py|def\s+\w+|function\s+\w+|class\s+\w+)\b)",
    re.IGNORECASE,
)


def is_technical_or_coding_query(query: str) -> bool:
    """So'rov dasturlash, kod, loyiha yoki texnik arxitekturaga oidligini aniqlaydi."""
    raw = (query or "").strip()
    if not raw:
        return False
    return bool(_TECHNICAL_MEMORY_CUES_RE.search(raw))


def build_unified_memory_block(
    *,
    structured_memory: Dict[str, Any],
    recalled_matches: List[Dict[str, Any]],
    has_evicted_turns: bool,
    explicit_recall: bool,
    user_profile_block: str = "",
    profile_in_system: bool = False,
    include_technical_memory: bool = True,
) -> str:
    """
    Yaxlit foydalanuvchi profili, joriy suhbat xotirasi va SQLite eslash natijalarini
    bitta toza, ziddiyatsiz blokda birlashtiradi.
    `profile_in_system=True` bo'lsa profil allaqachon `system` prefiksida joylashgani uchun
    user xabariga qayta qo'shilmaydi va KV-kesh prefiksi buzilmaydi.
    `include_technical_memory=False` bo'lsa (tarixiy/umumiy faktik savollarda) texnik
    kod/SQLite/LRU eslatmalari va e'lon qilingan dasturlash identifikatorlari qo'shilmaydi.
    """
    clean_profile = (user_profile_block or "").strip()
    has_external_profile = bool(clean_profile) or bool(profile_in_system)
    sections: List[str] = []

    if has_external_profile:
        session_only_parts: List[str] = []
        raw_pinned = structured_memory.get("pinned_facts") or []
        pinned = (
            raw_pinned
            if include_technical_memory
            else [p for p in raw_pinned if not _TECHNICAL_MEMORY_CUES_RE.search(str(p or ""))]
        )
        symbols = (structured_memory.get("declared_symbols") or []) if include_technical_memory else []
        raw_timeline = structured_memory.get("timeline") or []
        timeline = (
            raw_timeline
            if include_technical_memory
            else [t for t in raw_timeline if not _TECHNICAL_MEMORY_CUES_RE.search(str(t or ""))]
        )
        if pinned:
            session_only_parts.append("- Eslab qolingan joriy suhbat faktlari: " + " | ".join(pinned[-4:]))
        if symbols:
            session_only_parts.append("- Muhokama qilingan funksiyalar/klasslar: " + ", ".join(symbols[-10:]))
        if timeline and (has_evicted_turns or explicit_recall):
            session_only_parts.append("- Avvalgi suhbat yo'nalishi: " + " || ".join(timeline[-6:]))
        if session_only_parts and (pinned or has_evicted_turns or explicit_recall):
            sections.append("Joriy suhbat xotirasi:\n" + "\n".join(session_only_parts))
    else:
        summary_text = (structured_memory.get("summary_text") or "").strip()
        if summary_text:
            kept_sum_lines: List[str] = []
            for ln in summary_text.splitlines():
                ls = ln.lstrip()
                if ls.startswith("- Avvalgi suhbat yo'nalishi:"):
                    if not (has_evicted_turns or explicit_recall):
                        continue
                    if not include_technical_memory:
                        prefix, _, body = ln.partition(":")
                        items = [it.strip() for it in body.split("||") if it.strip()]
                        clean_items = [it for it in items if not _TECHNICAL_MEMORY_CUES_RE.search(it)]
                        if clean_items:
                            kept_sum_lines.append(f"{prefix}: " + " || ".join(clean_items))
                    else:
                        kept_sum_lines.append(ln)
                    continue
                if not include_technical_memory:
                    if ls.startswith((
                        "- Muhokama qilingan funksiyalar/klasslar:",
                        "- Muhokama qilingan kod identifikatorlari:",
                    )):
                        continue
                    if ls.startswith((
                        "- Foydalanuvchi profili:",
                        "- Foydalanuvchi ismi:",
                        "- Qat'iy taqiq",
                        "- Uslub/murojaat talabi:",
                        "- Afzal murojaat",
                    )):
                        kept_sum_lines.append(ln)
                        continue
                    if ls.startswith("- Eslab qolingan muhim faktlar:"):
                        prefix, _, body = ln.partition(":")
                        items = [it.strip() for it in body.split("|") if it.strip()]
                        clean_items = [it for it in items if not _TECHNICAL_MEMORY_CUES_RE.search(it)]
                        if clean_items:
                            kept_sum_lines.append(f"{prefix}: " + " | ".join(clean_items))
                        continue
                    if not _TECHNICAL_MEMORY_CUES_RE.search(ln):
                        kept_sum_lines.append(ln)
                else:
                    kept_sum_lines.append(ln)
            summary_text = "\n".join(kept_sum_lines).strip()
        has_directives = bool(structured_memory.get("has_persistent_directives"))
        if summary_text and (has_directives or has_evicted_turns or explicit_recall):
            sections.append("Suhbat xotirasi (aniq saqlangan faktlar va qoidalar):\n" + summary_text)

    if recalled_matches:
        lines: List[str] = []
        for hm in recalled_matches[:4]:
            role_uz = "Foydalanuvchi" if hm.get("role") == "user" else "Assistent"
            ts = hm.get("created_at") or ""
            ts_part = f"{ts} | " if ts else ""
            lines.append(
                f"- [{ts_part}{role_uz}]: {(hm.get('content') or '')[:340]}"
            )
        sections.append("Oldingi suhbatdan topilgan aniq parcha(lar):\n" + "\n".join(lines))

    blocks: List[str] = []
    if clean_profile and not profile_in_system:
        blocks.append(clean_profile)
    if sections:
        blocks.append(
            "<conversation_memory>\n"
            "[Eslatma: bu faqat oldingi suhbat xotirasi; tashqi faktik manba emas.]\n"
            + "\n\n".join(sections)
            + "\n</conversation_memory>"
        )

    if not blocks:
        return ""

    return "\n\n" + "\n\n".join(blocks)


