"""
Jonli Internet Qidiruvi (backend/web_search.py) — Faqat Tezkor RAM Keshli (15 daqiqa TTL).

Arxitektura qoidalari:
1. `offline_rag.db` (doimiy fundamental bilimlar) bilan qat'iy ajratilgan:
   kunlik yangiliklar va internet natijalari HECH QACHON `offline_rag.db` yoki `data.db` ga yozilmaydi!
2. Natijalar faqat vaqtinchalik Python RAM keshida (`TTL = 15 daqiqa`, maks 64 ta yozuv) saqlanadi.
3. Haqiqiy CAPTCHA'siz manbalar:
   - Yangiliklar va OAV uchun: Google News RSS qidiruvi (`news.google.com/rss/search`) +
     to'g'ridan-to'g'ri O'zbekiston OAV RSS lentalari (`kun.uz`, `gazeta.uz`, `daryo.uz`) —
     15 ta ishonchli OAV ustuvorligi bilan.
   - Ensiklopedik va ilmiy savollar uchun: Wikimedia siyosatiga mos `User-Agent` bilan
     `uz.wikipedia.org` va `en.wikipedia.org` API.
4. Internet yo'q yoki tarmoq javob bermasa — xato tashlamasdan ovozsiz bo'sh natija qaytaradi
   (tizim avtomatik oflayn `offline_rag.db` bilan ishlashda davom etadi).
5. Xavfsizlik (SSRF + XXE himoyasi): faqat HTTP/HTTPS, allowlist hostlar, ichki/lokal IP bloklangan,
   XML parser DTD/ENTITY deklaratsiyalarini rad etadi.
"""

from __future__ import annotations

import email.utils
import html as _html
import ipaddress
import json
import os
import re
from search_providers import (
    EXTERNAL_ADAPTER_BY_NAME,
    GENERAL_API_ADAPTERS,
    SearchStrategy,
    SearchStrategyContext,
    SearchTask,
    get_configured_adapter_names,
    run_configured_adapters,
    select_search_strategy,
)
import socket
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zlib
from typing import Any, Dict, List, Optional, Sequence, Tuple

WEB_CACHE_TTL_SEC: int = 15 * 60  # 15 daqiqa standart RAM kesh
WEB_CACHE_TTL_REALTIME_SEC: int = 5 * 60  # Valyuta, ob-havo va tezkor yangiliklar uchun 5 daqiqa
WEB_CACHE_TTL_ENCYCLOPEDIA_SEC: int = 60 * 60  # Barqaror ensiklopedik maqolalar uchun 60 daqiqa
WEB_CACHE_MAX_ENTRIES: int = 64
RSS_FEED_CACHE_TTL_SEC: int = 5 * 60  # OAV RSS lentalari uchun 5 daqiqalik RAM kesh
MAX_WEB_CONTEXT_CHARS: int = 1950
MAX_WEB_TABLE_CONTEXT_CHARS: int = 2800
MIN_WEB_SEARCH_TIMEOUT_SEC: float = 2.0
MAX_WEB_SEARCH_TIMEOUT_SEC: float = 8.0
WEB_SEARCH_TOTAL_TIMEOUT_SEC: float = 2.5
DEFAULT_WEB_TIMEOUT_SEC: float = 3.0
WEB_CIRCUIT_BREAKER_TTL_SEC: float = 180.0

EMPTY_WEB_SEARCH_WEB_CONTEXT: str = (
    "<web_context>\n"
    "[QIDIRUV_NATIJA_YOQ: Aniq fakt topilmadi. Qat'iy qoida: Ism, sana, unvon yoki g'olib to'qima. "
    "Agar savolda so'ralgan shaxs bunday unvon/natijaga erishmagan bo'lsa (yoki bo'lmagan voqea so'ralsa), "
    "noto'g'ri taxminni qabul qilma — shaxs bu unvonga ega emasligini ayt yoki "
    "\"Bu bo'yicha ishonchli ma'lumot topa olmadim\" deb qisqa javob ber]\n"
    "</web_context>"
)


def normalize_web_timeout_sec(raw: Any) -> float:
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return DEFAULT_WEB_TIMEOUT_SEC
    if val != val:  # NaN guard
        return DEFAULT_WEB_TIMEOUT_SEC
    clamped = max(MIN_WEB_SEARCH_TIMEOUT_SEC, min(MAX_WEB_SEARCH_TIMEOUT_SEC, val))
    return round(clamped, 1)


# 15 ta ustuvor ishonchli OAV va rasmiy manbalar (mahalliy + xalqaro)
TRUSTED_NEWS_DOMAINS: Tuple[str, ...] = (
    # Mahalliy va rasmiy
    "kun.uz",
    "qalampir.uz",
    "daryo.uz",
    "gazeta.uz",
    "uza.uz",
    "spot.uz",
    "xabar.uz",
    "gov.uz",
    "president.uz",
    # Xalqaro
    "bbc.com",
    "bbc.co.uk",
    "ozodlik.org",
    "reuters.com",
    "apnews.com",
    "aljazeera.com",
    "dw.com",
    "euronews.com",
    "theguardian.com",
    "nytimes.com",
    "cnn.com",
    "bloomberg.com",
    "cnbc.com",
    "techcrunch.com",
    "theverge.com",
)

TRUSTED_UZ_DOMAINS: Tuple[str, ...] = (
    "kun.uz",
    "qalampir.uz",
    "daryo.uz",
    "gazeta.uz",
    "uza.uz",
    "spot.uz",
    "xabar.uz",
    "lex.uz",
    "uz.wikipedia.org",
    "gov.uz",
    "president.uz",
    "cbu.uz",
)

_TRUSTED_SECONDARY_DOMAINS: Tuple[str, ...] = (
    "lex.uz",
    "uz.wikipedia.org",
    "en.wikipedia.org",
    "ru.wikipedia.org",
    "cbu.uz",
    "api.open-meteo.com",
    "api.coingecko.com",
    "my.gov.uz",
)

_OFFICIAL_STRUCTURED_DOMAINS: Tuple[str, ...] = (
    "cbu.uz",
    "api.open-meteo.com",
    "api.coingecko.com",
)

_UZ_OAV_RSS_FEEDS: Tuple[Tuple[str, str], ...] = (
    ("kun.uz", "https://kun.uz/news/rss"),
    ("gazeta.uz", "https://www.gazeta.uz/oz/rss/"),
    ("daryo.uz", "https://daryo.uz/rss/"),
    ("uza.uz", "https://uza.uz/oz/rss"),
    ("spot.uz", "https://www.spot.uz/oz/rss/"),
)

_WORLD_NEWS_RSS_FEEDS: Tuple[Tuple[str, str], ...] = (
    ("bbc.com", "https://feeds.bbci.co.uk/news/world/rss.xml"),
    ("aljazeera.com", "https://www.aljazeera.com/xml/rss/all.xml"),
    ("theguardian.com", "https://www.theguardian.com/world/rss"),
    ("bbc.com", "https://feeds.bbci.co.uk/uzbek/rss.xml"),
)

_SITE_DIRECT_RSS_MAP: Dict[str, Tuple[Tuple[str, str], ...]] = {
    "kun.uz": (("kun.uz", "https://kun.uz/news/rss"),),
    "gazeta.uz": (("gazeta.uz", "https://www.gazeta.uz/oz/rss/"),),
    "daryo.uz": (("daryo.uz", "https://daryo.uz/rss/"),),
    "uza.uz": (("uza.uz", "https://uza.uz/oz/rss"),),
    "spot.uz": (("spot.uz", "https://www.spot.uz/oz/rss/"),),
    "bbc.com": (
        ("bbc.com", "https://feeds.bbci.co.uk/uzbek/rss.xml"),
        ("bbc.com", "https://feeds.bbci.co.uk/news/world/rss.xml"),
    ),
    "aljazeera.com": (("aljazeera.com", "https://www.aljazeera.com/xml/rss/all.xml"),),
    "theguardian.com": (("theguardian.com", "https://www.theguardian.com/world/rss"),),
}

_REQUESTED_NEWS_SITE_PATTERNS: Tuple[Tuple[str, re.Pattern], ...] = (
    ("kun.uz", re.compile(r"\bkun\.uz(?:['’]?(?:dagi|dan|da|ga|ni|ning))?\b", re.IGNORECASE)),
    ("gazeta.uz", re.compile(r"\bgazeta\.uz(?:['’]?(?:dagi|dan|da|ga|ni|ning))?\b", re.IGNORECASE)),
    ("daryo.uz", re.compile(r"\bdaryo\.uz(?:['’]?(?:dagi|dan|da|ga|ni|ning))?\b", re.IGNORECASE)),
    ("uza.uz", re.compile(r"\buza\.uz(?:['’]?(?:dagi|dan|da|ga|ni|ning))?\b", re.IGNORECASE)),
    ("spot.uz", re.compile(r"\bspot\.uz(?:['’]?(?:dagi|dan|da|ga|ni|ning))?\b", re.IGNORECASE)),
    ("qalampir.uz", re.compile(r"\bqalampir\.uz(?:['’]?(?:dagi|dan|da|ga|ni|ning))?\b", re.IGNORECASE)),
    ("xabar.uz", re.compile(r"\bxabar\.uz(?:['’]?(?:dagi|dan|da|ga|ni|ning))?\b", re.IGNORECASE)),
    ("bbc.com", re.compile(r"\bbbc(?:\.(?:com|co\.uk))?(?:['’]?(?:dagi|dan|da|ga|ni|ning))?\b", re.IGNORECASE)),
    ("reuters.com", re.compile(r"\breuters(?:\.com)?(?:['’]?(?:dagi|dan|da|ga|ni|ning))?\b", re.IGNORECASE)),
    ("aljazeera.com", re.compile(r"\bal\s*jazeera(?:\.com)?(?:['’]?(?:dagi|dan|da|ga|ni|ning))?\b|\baljazeera(?:\.com)?(?:['’]?(?:dagi|dan|da|ga|ni|ning))?\b", re.IGNORECASE)),
    ("theguardian.com", re.compile(r"\b(?:the\s*)?guardian(?:\.com)?(?:['’]?(?:dagi|dan|da|ga|ni|ning))?\b", re.IGNORECASE)),
    ("euronews.com", re.compile(r"\beuronews(?:\.com)?(?:['’]?(?:dagi|dan|da|ga|ni|ning))?\b", re.IGNORECASE)),
    ("ozodlik.org", re.compile(r"\bozodlik(?:\.org)?(?:['’]?(?:dagi|dan|da|ga|ni|ning))?\b", re.IGNORECASE)),
    ("dw.com", re.compile(r"\bdw\.com(?:['’]?(?:dagi|dan|da|ga|ni|ning))?\b", re.IGNORECASE)),
)

_NON_NEWS_ADMIN_NOTICE_RE = re.compile(
    r"(?:falsafa\s+doktori\s*\(phd\)|fan\s+doktori\s*\(dsc\)|dissertatsiyasi\w*\s+himoya\w*|avtoreferat\w*)",
    re.IGNORECASE,
)

_UZ_CURRENT_REALTIME_OVERRIDE_CUES: Tuple[str, ...] = (
    "lex.uz", "kun.uz", "qalampir.uz", "daryo.uz", "gazeta.uz", "uza.uz", "spot.uz", "xabar.uz",
    "gov.uz", "president.uz", "my.gov.uz", "oav", "yangilik", "xabar",
    "so'nggi xabar", "songgi xabar", "so'nggi yangilik", "songgi yangilik",
    "oxirgi xabar", "oxirgi yangilik", "eng so'nggi yangilik", "eng songgi yangilik",
    "rasmiy xabar", "rasmiy bayonot", "rasmiy munosabat",
    "bugun", "kecha", "ertaga", "valyuta kursi", "dollar kursi", "yevro kursi", "rubl kursi",
    "markaziy bank kursi", "dollar", "valyuta", "ob-havo", "ob havo", "havo harorat",
    "yangi qonun", "yangi farmon", "yangi qaror", "prezident qarori", "hukumat qarori",
    "bozor narxi", "bitcoin", "bitkoin", "kripto", "2025", "2026", "2027",
    "bbc", "ozodlik", "reuters", "apnews", "aljazeera", "dw.com", "euronews", "guardian",
)

_UZ_STRICT_NEWS_OR_LAW_CUES: Tuple[str, ...] = _UZ_CURRENT_REALTIME_OVERRIDE_CUES + (
    "hokim", "vazir", "prezident", "oliy majlis",
    "qonun", "farmon", "qaror", "kodeks", "konstitutsiya",
    "so'm", "soliq", "pensiya", "stipendiya", "markaziy bank",
    "narxi qancha", "benzin narxi", "oltin narxi", "dollar narxi",
)

_UZ_GEO_ONLY_CUES: Tuple[str, ...] = (
    "o'zbekiston", "ozbekiston", "uzbekistan", "toshkent", "samarqand", "buxoro",
    "viloyat", "qoraqalpog", "xiva", "andijon", "farg'ona", "fargona", "namangan", "qo'qon", "qoqon",
)

_UZ_GEO_NEWS_ACTION_CUES: Tuple[str, ...] = (
    "voqea", "hodisa", "nima bo'ldi", "nima boldi", "nima bo'lyapti", "nima bolyapti",
    "ochildi", "yopildi", "tayinlandi", "ishdan olindi", "qabul qilindi", "tasdiqlandi",
    "hukumat", "parlament", "senat", "vazirlik", "hokimlik", "matbuot", "bayonot",
)

_UZ_NEWS_OR_LAW_CUES: Tuple[str, ...] = _UZ_GEO_ONLY_CUES + _UZ_STRICT_NEWS_OR_LAW_CUES

_ENCYCLOPEDIC_HIST_PLACE_RE = re.compile(
    r"\b(?:tarix\w*|davr\w*|asr\w*|sulola\w*|saltanat\w*|imperiya\w*|xonli[kg]\w*|amirli[kg]\w*|"
    r"qadimgi|o'rta\s+asr\w*|temuriylar\w*|somoniylar\w*|qoraxoniylar\w*|shayboniylar\w*|jadid\w*|"
    r"hukmdor\w*|amiri\b|xoni\b|sulton\w*|podshoh\w*|sarkarda\w*|yurish\w*|jang\w*|qo'?zg'?olon\w*|"
    r"ko'?cha\w*|kocha\w*|shoh\s+ko'?cha\w*|prospekt\w*|maydon\w*|xiyobon\w*|mahalla\w*|"
    r"madrasa\w*|maqbara\w*|masjid\w*|qal'?a\w*|minora\w*|saroy\w*|yodgorli[kg]\w*|obida\w*|me'?mor\w*|"
    r"metropoliten\w*|chegaradosh\w*|aholi(?:si)?\b|geografiya\w*|iqlim\w*|poytaxt\w*|"
    r"oldingi\s+nomi|avvalgi\s+nomi|qanday\s+nomlan\w*|qachon\s+qurilgan|qachon\s+ochilgan|qachon\s+tashkil|"
    r"asos\s+solingan|kim\s+qurdirgan|shakllan\w*|etimolog\w*|1[0-9]{3})\b",
    re.IGNORECASE,
)

_GENERIC_NEWS_STOPWORDS = frozenset({
    "o'zbekiston", "ozbekiston", "o'zbekistonda", "ozbekistonda", "o'zbekistondagi", "ozbekistondagi",
    "uzbekistan", "yurt", "yurtimiz", "yurtimizda", "mamlakat", "mamlakatimizda", "respublika",
    "respublikamizda", "davlatimizda",
    "bugun", "bugungi", "kecha", "kechagi", "so'nggi", "songgi", "oxirgi", "yangi", "hozirgi", "hozir",
    "kun", "kuni", "kunlar", "kunlarda", "kunlardagi", "kunlik", "hafta", "haftada", "haftalik",
    "oyda", "oylik", "yil", "yilda", "yilgi", "2025", "2026", "2027",
    "yangilik", "yangiliklar", "yangiliklari", "yangiliklarni", "yangiliklarini", "yangiliklardan",
    "xabar", "xabarlar", "xabarlari", "xabarlarni", "xabarlarini", "xabarlardan",
    "voqea", "voqealar", "voqealari", "voqealarni", "voqealarini",
    "hodisa", "hodisalar", "hodisalari", "hodisalarni", "hodisalarini",
    "eng", "muhim", "asosiy", "dolzarb", "katta", "yirik", "tezkor", "shoshilinch", "barcha", "hamma", "nechta", "bir",
    "qisqa", "qisqacha", "batafsil", "manba", "manbalar", "manbalari", "manbasi", "asosida",
    "nima", "nimalar", "qanday", "qancha", "bo'ldi", "boldi", "bo'lyapti", "bolyapti",
    "bo'lgan", "bolgan", "bo'layotgan", "bolayotgan", "bor", "ekan", "kerak",
    "haqida", "haqidagi", "bo'yicha", "boyicha", "uchun", "bilan", "ham", "dan", "uzdan", "comdan",
    "sayt", "sayti", "saytida", "saytidan", "saytdan", "saytidagi", "kanalidan",
    "ayt", "ayting", "aytingchi", "aytib", "ber", "bering", "beringchi", "yoz", "yozib", "sanab", "keltir", "keltiring",
    "ko'rsat", "korsat", "ko'r", "kor", "ko'ring", "koring", "tushuntir", "top", "topib", "toping", "qidir", "qidirib", "qidirib", "iltimos", "menga", "bizga",
    "oav", "rasmiy", "matbuot", "dunyo", "dunyoda", "dunyodagi", "dunyoning", "jahon", "jahonda", "jahondagi", "jahonning",
    "xalqaro", "global", "world", "international", "internetdan", "internetda", "internet", "webdan",
    "kimga", "kimni", "kimning", "kimdan", "berilgan", "atalgan", "tanilgan",
    "mashhur", "laqab", "laqabi", "laqabli", "unvon", "unvoni", "deyiladi", "ataladi",
    "tarixda", "tarixdagi", "deb", "news", "latest", "today", "headlines", "breaking", "major",
    "agar", "agarda", "bo'lib", "bolib", "o'tadimi", "otadimi", "o'tadi", "otadi",
    "o'tadigan", "otadigan", "bo'ladi", "boladi", "bo'ladimi", "boladimi",
    "yutsa", "yutadimi", "yutganmi", "qilsa", "qiladi", "keladimi", "ketadimi",
    "mumkinmi", "mumkin", "deyarli", "juda", "hozirda", "o'zi", "ozi",
    "javob", "javobi", "javobni", "javoblar", "belgi", "belgili", "maxsimal", "maksimal", "minimal",
    "harf", "so'z", "soz", "jumla", "qator", "satr", "raqam", "faqat",
})

# Keng tarqalgan o'zbekcha imlo/fonetik xatolarni faqat qidiruv qatlamida me'yorlashtirish
_UZ_SEARCH_TYPO_MAP: Tuple[Tuple[str, str], ...] = (
    (r"\bshahma[dt](\w*)\b", r"shaxmat\1"),
    (r"\bshaxmad(\w*)\b", r"shaxmat\1"),
    (r"\bolimpiyada(\w*)\b", r"olimpiada\1"),
    (r"\bchempiyon(\w*)\b", r"chempion\1"),
    (r"\bo'?zbeksiotn(\w*)\b", r"o'zbekiston\1"),
    (r"\bozbeksiotn(\w*)\b", r"o'zbekiston\1"),
    (r"\bprizident(\w*)\b", r"prezident\1"),
    (r"\btoshken\b", "toshkent"),
)

_EN_NING_PROTECT_WORDS = frozenset({
    "morning", "evening", "meaning", "learning", "training", "winning", "running",
    "planning", "beginning", "opening", "warning", "turning", "burning", "shining",
    "signing", "dining", "lining", "mining", "tuning", "banning", "scanning",
    "spanning", "stunning", "spinning", "thinning", "cleaning", "leaning", "groaning",
    "draining", "gaining", "raining", "straining", "remaining", "containing", "explaining",
})

_UZ_ENTITY_CASE_SUFFIXES: Tuple[str, ...] = (
    "larining", "laridan", "larida", "lariga", "lardagi", "larning", "lardan", "larni", "larga", "larda",
    "sining", "sidan", "sida", "siga", "ining", "idan", "ida", "iga",
    "dagi", "ning", "dan", "da", "ga", "ni",
)

_RELAX_GENERIC_EVENT_TOKENS = frozenset({
    "olimpiada", "olimpiadasi", "olympiad", "olympics",
    "chempionat", "chempionati", "championship", "turnir", "turniri", "tournament",
    "kubok", "kubogi", "cup", "musobaqa", "musobaqasi", "match", "matchi", "o'yin", "oyin", "o'yini", "oyini",
    "shaxmat", "chess", "futbol", "football", "boks", "boxing", "sport",
    "yangilik", "xabar", "narx", "kurs", "film", "kino", "kitob", "maqola",
})


def _normalize_uz_search_typos(text: str) -> str:
    """Faqat qidiruv iborasidagi keng tarqalgan o'zbekcha imlo xatolarini (`shahmad` -> `shaxmat`) tuzatadi."""
    out = re.sub(r"[ʻ’‘`´ʼ]", "'", (text or ""))
    if not out.strip():
        return ""
    for pat, repl in _UZ_SEARCH_TYPO_MAP:
        out = re.sub(pat, repl, out, flags=re.IGNORECASE)
    return out


def _strip_uz_case_suffix_preserve_root(tok: str) -> str:
    """
    Atoqli ot va asosiy otlardagi o'zbekcha kelishik qo'shimchalarini (`sindarovning` -> `sindarov`,
    `olimpiadasi` -> `olimpiada`) so'zni o'chirmasdan ildiziga qaytaradi.
    """
    raw = (tok or "").strip()
    low = raw.lower()
    if len(low) < 6 or low in _EN_NING_PROTECT_WORDS:
        return raw
    for suf in _UZ_ENTITY_CASE_SUFFIXES:
        if low.endswith(suf) and len(low) - len(suf) >= 4:
            if suf == "ning" and low in _EN_NING_PROTECT_WORDS:
                continue
            return raw[: -len(suf)]
    if low.endswith("si") and len(low) >= 8 and not low.endswith("ssi"):
        return raw[:-2]
    return raw


def _extract_relaxed_entity_query(query: str) -> str:
    """
    Uzun yoki qisman noto'g'ri nomlangan savoldan (`javohir sindarovning shahmad olimpiadasi ...`)
    0 natija chiqqanda kengaytirilgan qidiruv uchun faqat asosiy shaxs/obyekt nomini (`javohir sindarov`) ajratadi.
    """
    norm = _normalize_uz_search_typos(_URL_OR_DOMAIN_RE.sub(" ", strip_user_meta_instructions_for_search(query or "")))
    norm = _cyrillic_to_latin(norm)
    raw_tokens = re.findall(r"[A-Za-z0-9']{3,}", norm)
    clean_tokens: List[str] = []
    seen: set[str] = set()
    for t in raw_tokens:
        tl = t.lower()
        if tl in _GENERIC_NEWS_STOPWORDS or _EN_FALLBACK_FILLER_RE.fullmatch(tl):
            continue
        root = _strip_uz_case_suffix_preserve_root(t)
        rl = root.lower()
        if len(rl) < 3 or rl in _GENERIC_NEWS_STOPWORDS or _EN_FALLBACK_FILLER_RE.fullmatch(rl):
            continue
        if rl not in seen:
            seen.add(rl)
            clean_tokens.append(root)
    if len(clean_tokens) <= 2:
        return ""
    entity_only = [t for t in clean_tokens if t.lower() not in _RELAX_GENERIC_EVENT_TOKENS]
    if len(entity_only) >= 2:
        return " ".join(entity_only[:3]).strip()
    if len(entity_only) == 1 and len(clean_tokens) >= 2:
        return " ".join(clean_tokens[:2]).strip()
    return " ".join(clean_tokens[:3]).strip()

_QUERY_CLEAN_SUFFIX_RE = re.compile(
    r"\b(?:haqida\s+ma'?lumot\s+ber\w*|haqida\s+aytib\s+ber\w*|haqida\s+gapirib\s+ber\w*|"
    r"to'?g'?risida\s+ma'?lumot\s+ber\w*|manbalari?\s+bilan|manbasi\s+bilan|qisqacha|eng\s+muhim|"
    r"so'?nggi\s+kunlardagi?|bo'?lib\s+o'?t\w*|tashkil\s+etil\w*|o'?tkazil\w*|otkazil\w*|"
    r"oldingi\s+nom\w*|avvalgi\s+nom\w*|qanday\s+nomlan\w*|qachon\s+quril\w*|shakllan\w*|barpo\s+etil\w*|"
    r"haqida|to'?g'?risida|togrisida|ma'?lumot\w*|malumot\w*|nima\s+degani|kim\s+bo'?lgan|"
    r"saytidagi|saytida|saytdan|maqolasidan|maqolasiga|asoslanib|sahifasidan|"
    r"kimga|kimni|kimning|kimdan|berilgan|atalgan|tanilgan|mashhur|laqab\w*|unvon\w*|deyil\w*|atal\w*|deb|"
    r"kimdir|kim|nimalar|nima|qachon\s+tug'?ilgan|qayerda\s+joylashgan|qanday\s+ishlaydi|"
    r"aytib\s+ber\w*|yozib\s+ber\w*|sanab\s+ber\w*|tushuntir\w*|qidir\w*|bering|ber|iltimos)\b",
    re.IGNORECASE,
)

# Wikimedia Robot Policy talabiga mos aniq ilova User-Agent (HTTP 429 ni oldini oladi)
_APP_USER_AGENT = "MurodStudio/1.0 (https://murodstudio.uz; mailto:contact@murodstudio.uz)"
_USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)

_CACHE_LOCK = threading.Lock()
# key -> (expires_at_monotonic, payload_dict)
_RAM_CACHE: Dict[str, Tuple[float, Dict[str, Any]]] = {}

_RSS_CACHE_LOCK = threading.Lock()
# feed_url -> (expires_at_monotonic, parsed_items)
_RSS_FEED_CACHE: Dict[str, Tuple[float, List[Dict[str, Any]]]] = {}

_DNS_SAFETY_CACHE_TTL_SEC: float = 5 * 60.0
_DNS_CACHE_LOCK = threading.Lock()
# host -> (expires_at_monotonic, is_safe_public)
_DNS_SAFE_HOST_CACHE: Dict[str, Tuple[float, bool]] = {}

_CIRCUIT_LOCK = threading.Lock()
_CIRCUIT_OPEN_UNTIL: float = 0.0


def is_uzbekistan_news_or_law_query(query: str) -> bool:
    """
    Yangiliklar, OAV yoki joriy O'zbekiston/qonunchilik so'rovlarini ajratadi;
    tarixiy davr, sulola, xonlik/amirlik, geografiya, ko'cha/maydon/yodgorlik va ensiklopedik savollarda esa
    (hatto Toshkent/Samarqand/Buxoro/O'zbekiston tilga olinsa ham) Wikipedia (`uz`/`en`/`ru`) ustuvor bo'ladi.
    """
    norm = re.sub(r"[ʻ’‘`´ʼ]", "'", (query or "").lower())
    if not norm.strip():
        return False
    has_realtime_override = any(cue in norm for cue in _UZ_CURRENT_REALTIME_OVERRIDE_CUES)
    if _ENCYCLOPEDIC_HIST_PLACE_RE.search(norm) and not has_realtime_override:
        return False
    has_strict_news = any(cue in norm for cue in _UZ_STRICT_NEWS_OR_LAW_CUES)
    if has_strict_news:
        return True
    has_uz_geo = any(cue in norm for cue in _UZ_GEO_ONLY_CUES)
    if has_uz_geo and any(act in norm for act in _UZ_GEO_NEWS_ACTION_CUES):
        return True
    return False


_GLOBAL_TOPIC_CUES: Tuple[str, ...] = (
    "oskar", "oscar", "academy award", "nobel", "grammy", "emmy", "golden globe", "bafta", "cannes",
    "fifa", "uefa", "champions league", "chempionlar ligasi", "world cup", "jahon chempionati",
    "olimpiada", "olympiad", "olympic", "chess", "shaxmat", "fide", "championship", "tournament",
    "premier league", "la liga", "nba", "ufc", "formula 1", "formula-1",
    "nasa", "spacex", "esa", "cern", "openai", "anthropic", "deepseek", "google", "apple",
    "microsoft", "nvidia", "tesla", "meta", "amazon", "iphone", "android", "chatgpt", "claude",
    "gemini", "qwen", "llama", "hollywood", "netflix", "disney", "marvel", "bitcoin", "ethereum",
    "crypto", "kripto", "bmt", "nato", "g7", "g20", "brics", "yevropa", "europe", "aqsh", "usa",
    "amerika", "xitoy", "china", "rossiya", "russia", "yaponiya", "japan", "koreya", "korea",
    "germaniya", "fransiya", "britaniya", "hindiston", "india", "turkiya", "isroil", "eron",
    "ukraina", "dunyo", "jahon", "xalqaro", "global", "world", "international", "best picture",
    "winner", "award", "film", "movie", "kino", "aktyor", "rejissyor", "director",
    "en.wikipedia.org", "wikipedia.org", "wikipedia",
)

_LOCAL_UZ_ONLY_CUES: Tuple[str, ...] = (
    "o'zbekiston", "ozbekiston", "uzbekistan", "toshkent", "samarqand", "buxoro",
    "farg'ona", "andijon", "namangan", "qoraqalpog", "xorazm", "navoiy", "jizzax",
    "sirdaryo", "qashqadaryo", "surxondaryo", "markaziy bank", "oliy majlis",
    "lex.uz", "kun.uz", "gazeta.uz", "uza.uz", "so'm", "hokim",
)

_EN_STOP_OR_SIGNAL_WORDS = frozenset({
    "who", "what", "when", "where", "which", "how", "won", "winner", "best", "latest",
    "news", "president", "release", "date", "award", "movie", "film", "price", "world",
})

_UZ_TO_EN_PHRASE_MAP: Tuple[Tuple[str, str], ...] = (
    (r"\b(\d+)\s*[-]?\s*(?:butunjahon\s+|jahon\s+|xalqaro\s+)?shaxmat\s+olimpiada\w*\b", r"\1th Chess Olympiad"),
    (r"\bshaxmat\s+olimpiada\w*\b", "Chess Olympiad"),
    (r"\bbutunjahon\s+shaxmat\b", "World Chess"),
    (r"\beng\s+yaxshi\s+film\b", "Best Picture"),
    (r"\bchempionlar\s+ligasi\b", "Champions League"),
    (r"\bjahon\s+chempionati\b", "World Cup"),
    (r"\bnobel\s+mukofot\w*\b", "Nobel Prize"),
    (r"\boskar\s+mukofot\w*\b", "Oscar"),
    (r"\boskar\w*\b", "Oscar"),
    (r"\bshoh\s+ko'?cha\w*\b", "Avenue"),
    (r"\bprospekt\w*\b", "Avenue"),
    (r"\bko'?cha\w*\b", "Street"),
    (r"\bkocha\w*\b", "Street"),
    (r"\bmaydon\w*\b", "Square"),
    (r"\bxiyobon\w*\b", "Park"),
    (r"\bmadrasa\w*\b", "Madrasa"),
    (r"\bmaqbara\w*\b", "Mausoleum"),
    (r"\bmasjid\w*\b", "Mosque"),
    (r"\bqal'?a\w*\b", "Fortress"),
    (r"\bminora\w*\b", "Minaret"),
    (r"\btemuriylar\s+davr\w*\b", "Timurid Empire"),
    (r"\bshayboniylar\s+davr\w*\b", "Shaybanids"),
    (r"\bsomoniylar\s+davr\w*\b", "Samanid Empire"),
    (r"\bqoraxoniylar\s+davr\w*\b", "Kara-Khanid Khanate"),
    (r"\bashtarxoniylar\s+davr\w*\b", "Janid dynasty"),
    (r"\btemuriylar\w*\b|\btemuriy\w*\b", "Timurid"),
    (r"\bsomoniylar\w*\b", "Samanid"),
    (r"\bqoraxoniylar\w*\b", "Kara-Khanid"),
    (r"\bshayboniylar\w*\b|\bshayboniy\w*\b", "Shaybanids"),
    (r"\bashtarxoniylar\w*\b", "Janid dynasty"),
    (r"\bxorazmshoh\w*\b", "Khwarazmian"),
    (r"\bamirli(?:k|gi)\w*\b", "Emirate"),
    (r"\bxonli(?:k|gi)\w*\b", "Khanate"),
    (r"\bsaltanat\w*\b", "Empire"),
    (r"\bimperiya\w*\b", "Empire"),
    (r"\bsulola\w*\b", "Dynasty"),
    (r"\btemir\s+xonim\w*\b", "Iron Lady"),
    (r"\bqizil\s+sulton\w*\b", "Red Sultan"),
    (r"\byovuz\s+sulton\w*\b", "Yavuz Sultan"),
    (r"\bqonuniy\s+sulton\w*\b", "Suleiman the Magnificent"),
    (r"\boltin\s+o'?rda\w*\b", "Golden Horde"),
    (r"\bsovuq\s+urush\w*\b", "Cold War"),
    (r"\bipak\s+yo'?li\w*\b", "Silk Road"),
    (r"\bqora\s+o'?lim\w*\b", "Black Death"),
    (r"\buyg'?onish\s+davr\w*\b", "Renaissance"),
    (r"\bsalib\s+yurish\w*\b", "Crusades"),
    (r"\banqara\s+jang\w*\b", "Battle of Ankara"),
    (r"\banqara\w*\b", "Ankara"),
    (r"\busmon(?:li|iy)(?:lar)?\s+imperiya\w*\b", "Ottoman Empire"),
    (r"\busmon(?:li|iy)\w*\b", "Ottoman"),
    (r"\babdulhamid\w*\b", "Abdul Hamid"),
    (r"\bsaljuqiy\w*\b", "Seljuk"),
    (r"\bsafaviy\w*\b", "Safavid"),
    (r"\bboburiy\w*\b", "Mughal"),
    (r"\bvizantiya\w*\b", "Byzantine"),
    (r"\brim\s+imperiya\w*\b", "Roman Empire"),
    (r"\bsosoniy\w*\b", "Sasanian"),
    (r"\bg'?aznaviy\w*\b", "Ghaznavid"),
    (r"\bchig'?atoy\w*\b", "Chagatai"),
    (r"\bqrim\w*\b", "Crimea"),
    (r"\bkavkaz\w*\b", "Caucasus"),
    (r"\bbolqon\w*\b", "Balkans"),
    (r"\bjahon\s+urush\w*\b", "World War"),
    (r"\bfuqarolar\s+urush\w*\b", "Civil War"),
    (r"\bmustaqillik\w*\b", "independence"),
    (r"\bislohot\w*\b", "reform"),
    (r"\bkonstitutsiya\w*\b", "constitution"),
    (r"\biqtisodiy\s+inqiroz\w*\b", "economic crisis"),
    (r"\binqiroz\w*\b", "crisis"),
    (r"\bumar\s+ibn\s+(?:al[- ]?)?(?:hattob|xattob)\w*\b", "Umar ibn al-Khattab"),
    (r"\bsalohiddin(?:\s+ayyubiy)?\w*\b", "Saladin"),
    (r"\bquddus\w*\b", "Jerusalem"),
    (r"\byerusalim\w*\b", "Jerusalem"),
    (r"\bmakka\w*\b", "Mecca"),
    (r"\bmadina\w*\b", "Medina"),
    (r"\bbag'?dod\w*\b|\bbagdod\w*\b", "Baghdad"),
    (r"\bdamashq\w*\b", "Damascus"),
    (r"\bqohira\w*\b", "Cairo"),
    (r"\bkonstantinopol\w*\b", "Constantinople"),
    (r"\bxalifa\w*\b", "Caliph"),
    (r"\bsahoba\w*\b", "Sahabah"),
    (r"\bmusulmon\w*\b", "Muslim"),
    (r"\bmamluk\w*\b", "Mamluk"),
    (r"\babbosiy\w*\b", "Abbasid"),
    (r"\bumaviy\w*\b", "Umayyad"),
    (r"\bozod\s+qil\w*\b", "conquest"),
    (r"\bfath\s+(?:et|qil)\w*\b", "conquest"),
    (r"\bnazoratiga\s+ol\w*\b", "conquest"),
    (r"\begallagan\b|\begalladi\b", "conquest"),
    (r"\bamirmi\b", "Emir"),
    (r"\bqizil\b", "Red"),
    (r"\boq\b", "White"),
    (r"\bqora\b", "Black"),
    (r"\byashil\b", "Green"),
    (r"\bsariq\b", "Yellow"),
    (r"\boltin\b", "Golden"),
    (r"\btemir\b", "Iron"),
    (r"\bbuyuk\b", "Great"),
    (r"\bsulton\w*\b", "Sultan"),
    (r"\bqirolicha\w*\b", "Queen"),
    (r"\bqirol\w*\b", "King"),
    (r"\bimperator\w*\b", "Emperor"),
    (r"\bshoh\b", "Shah"),
    (r"\bxon\b", "Khan"),
    (r"\bxonim\w*\b", "Lady"),
    (r"\bshahzoda\w*\b", "Prince"),
    (r"\bmalika\w*\b", "Princess"),
    (r"\bmo'?g'?ul\w*|\bmogul\w*\b", "Mongol"),
    (r"\byunon\w*\b", "Greek"),
    (r"\bmisr\w*\b", "Egypt"),
    (r"\bfors\w*\b", "Persian"),
    (r"\bjang\w*\b", "Battle"),
    (r"\burush\w*\b", "War"),
    (r"\binqilob\w*\b", "Revolution"),
    (r"\bo'?rta\s+asr\w*\b", "Middle Ages"),
    (r"\bdavr\w*\b", ""),
    (r"\btarixda(?:gi)?\b", ""),
    (r"\btarix\w*\b", "history"),
    (r"\bshaxmat\w*\b", "chess"),
    (r"\btoj(?:i|ini|iga|ida|idan|ning)?\b", "title"),
    (r"\bfutbol\w*\b", "football"),
    (r"\bboks\w*\b", "boxing"),
    (r"\bbutunjahon\b", "World"),
    (r"\bxalqaro\b", "International"),
    (r"\bolimpiada\w*\b", "Olympics"),
    (r"\bg'?olib\w*\b", "winner"),
    (r"\beng\s+yaxshi\b", "best"),
    (r"\bprezident\w*\b", "president"),
    (r"\brejissyor\w*\b", "director"),
    (r"\baktyor\w*\b", "actor"),
    (r"\bsamarqand\w*\b", "Samarkand"),
    (r"\btoshkent\w*\b", "Tashkent"),
    (r"\bo'?zbekiston\w*\b", "Uzbekistan"),
    (r"\bbuxoro\w*\b", "Bukhara"),
    (r"\bxiva\w*\b", "Khiva"),
    (r"\bqo'?qon\w*\b", "Kokand"),
    (r"\bfarg'?ona\w*\b", "Fergana"),
    (r"\bandijon\w*\b", "Andijan"),
    (r"\bshahrisabz\w*\b", "Shakhrisabz"),
    (r"\btermiz\w*\b", "Termez"),
    (r"\bqozog'?iston\w*\b", "Kazakhstan"),
    (r"\bqirg'?iziston\w*\b", "Kyrgyzstan"),
    (r"\btojikiston\w*\b", "Tajikistan"),
    (r"\baqsh\b", "US"),
    (r"\bxitoy\w*\b", "China"),
    (r"\brossiya\w*\b", "Russia"),
    (r"\byevropa\w*\b", "Europe"),
    (r"\byaponiya\w*\b", "Japan"),
    (r"\bsun'?iy\s+intellekt\w*\b", "artificial intelligence"),
    (r"\btexnologiya\w*\b", "technology"),
    (r"\biqtisod(?:iyot)?\w*\b", "economy"),
    (r"\bsiyosat\w*|\bsiyosiy\b", "politics"),
    (r"\bmunosabat\w*\b", "relations"),
    (r"\bmojaro\w*\b", "conflict"),
    (r"\btinchlik\w*\b", "peace"),
    (r"\bbitkoin\w*|\bbitcoin\w*\b", "bitcoin"),
    (r"\bkripto\w*\b", "crypto"),
    (r"\bnarx\w*\b", "price"),
    (r"\bneft\w*\b", "oil"),
    (r"\biqlim\w*\b", "climate"),
    (r"\bsaylov\w*\b", "election"),
    (r"\bharbiy\w*\b", "military"),
    (r"\byangilik\w*\b", "news"),
    (r"\bxabar\w*\b", "news"),
    (r"\b(\d{4})\s*[-]?\s*yil(?:gi|da|dagi|ning|i)?\b", r"\1"),
)

_EN_FALLBACK_FILLER_RE = re.compile(
    r"\b(?:qaysi|qanday|qachon|qayerda|qancha|kim|kimlar|kimga|kimni|kimning|kimdan|nima|nimalar|bo'?ldi|boldi|bo'?lgan\w*|bolgan\w*|"
    r"bo'?lib|bolib|o'?tgan\w*|otgan\w*|o'?tadigan\w*|otadigan\w*|o'?tkazil\w*|otkazil\w*|tashkil|topgan\w*|etil\w*|"
    r"berilgan\w*|atalgan\w*|tanilgan\w*|mashhur|laqab\w*|unvon\w*|deyil\w*|atal\w*|deb|tarixda(?:gi)?|"
    r"asoschi\w*|poytaxt\w*|hukmdor\w*|hukmron\w*|o'?rtasida|ortasida|"
    r"nazorat\w*|boshqaruv\w*|boshqar\w*|egalik\w*|egalla\w*|qo'?lga|qolga|kirit\w*|topshir\w*|hudud\w*|natija\w*|ta'?sir\w*|tasir\w*|"
    r"qilgan\w*|qildi\w*|olgan\w*|oldi\w*|yutdi\w*|yutgan\w*|kelgan\w*|ketgan\w*|bergan\w*|"
    r"haqida|haqidagi|to'?g'?risida|togrisida|bo'?yicha|boyicha|"
    r"ma'?lumot\w*|malumot\w*|uchun|bilan|va|hamda|yoki|ham|edi|ekan|aniq|unda|o'?sha|barcha|hamma|"
    r"oldingi|avvalgi|oldin|nomlangan|nomlari|nomi|shakllangan|qurilgan|barpo|joylashgan|orasidagi|o'?rtasidagi|farq\w*|asosiy|to'?g'?ri|keladi|asr\w*|"
    r"kerak|aytib|ayting|aytingchi|ayt|yozib|sanab|ber|bering|beringchi|top|topib|qidir|qidirib|tekshir|ko'?r|kor|"
    r"iltimos|menga|bizga|qisqacha|batafsil|manbalari?|manbasi|internetdan|internetda|so'?nggi|songgi|"
    r"oxirgi|eng|yangi|yirik|muhim|dolzarb|bugungi|bugun|kechagi|kecha|hozirgi|hozir|dunyodagi|dunyoda|jahondagi|jahon|voqea\w*|hodisa\w*|"
    r"sayt\w*|maqola\w*|asoslan\w*|erkak\w*|ayol\w*|jamoa\w*|tarkib\w*|"
    r"yana|bir|biri|kimdir|nimadir|bor|ediku|edimi|emasmi|emas|shundaymi|to'?g'?rimi|rostmi|yo'?q|yoq|boshqa|boshqasi|r|a|"
    r"o'?ta|ota|juda|ancha|nihoyatda|murakkab\w*|qiyin\w*|oson\w*|og'?ir\w*|ogir\w*|yaxshi\w*|yomon\w*|"
    r"bundan|keyin|endi|o'?rniga|orniga|aytma\w*|dema\w*|yozma\w*|ishlatma\w*|tushunarli|oddiy|tilda|"
    r"nechanchi|nechan|sana\w*|yili|yilda|yilgi|dedim|desam|aytdim|yozdim|"
    r"ism\w*|familiya\w*|sharif\w*|shaxmatchi\w*|o'?yinchi\w*|sportchi\w*|oltin|kumush|bronza|medal\w*|"
    r"agarda|agar|o'?tadimi|otadimi|o'?tadi|otadi|bo'?ladimi|boladimi|bo'?ladi|boladi|"
    r"yutsa|yutadimi|yutganmi|qilsa|qiladi|mumkinmi|mumkin|u)\b",
    re.IGNORECASE,
)

# Foydalanuvchining suhbat uslubi / atama haqidagi yon buyruqlari qidiruv kalit so'zlarini buzmasligi uchun
# faqat qidiruv qatlamida olib tashlanadi (modelga boradigan asl savolda 100% saqlanadi).
_USER_META_DIRECTIVE_CLAUSE_RE = re.compile(
    r"(?:"
    r"\bbundan\s+keyin\b[^?!.\n]{0,110}?(?:\b(?:deb\s+(?:ayt\w*|yoz\w*|ishlat\w*|nomla\w*|ata\w*)|ayt\w*|yoz\w*|ishlat\w*|de\w*)\b|$)"
    r"|\bendi\s+[^?!.\n]{1,75}?\b(?:emas|o'?rniga)\b[^?!.\n]{0,55}?\b(?:deb\s+)?(?:ayt\w*|yoz\w*|ishlat\w*|de\w*)\b"
    r"|\b(?:faqat\s+(?:o'?zbek|ingliz|rus)\s*(?:cha|tilida)|oddiy\s+tilda|qisqa\s+qilib|lo'?nda\s+qilib)\s+(?:javob\s+ber\w*|yoz\w*|ayt\w*|tushuntir\w*)\b"
    r"|(?:(?<![a-z0-9_])\d+\s*(?:ta\s+)?(?:belgi|harf|so'?z|jumla|qator|satr)\w*(?:\s+(?:maxsimal|maksimal|minimal|gacha|ichida|bilan|da))*|\b(?:maxsimal|maksimal|eng\s+ko'?pi|ko'?pi\s+bilan)\s+\d+\s*(?:ta\s+)?(?:belgi|harf|so'?z|jumla|qator|satr)\w*)(?:\s+(?:bilan|da|ichida))?(?:\s+(?:javob\s+ber\w*|yoz\w*|ayt\w*))?"
    r"|\b(?:faqat\s+(?:raqam|son|bitta\s+so'?z|javob(?:ni)?)\s*(?:bilan)?|(?:qisqa|qisqacha|lo'?nda|aniq)\s+qilib?)\s*(?:javob\s+ber\w*|yoz\w*|ayt\w*)\b"
    r"|\bjavob\s+ber(?:ing|chi)?\b"
    r")",
    re.IGNORECASE,
)


def strip_user_meta_instructions_for_search(query: str) -> str:
    """
    Savol ichidagi uslub/atama bo'yicha yon ko'rsatmalarni ('bundan keyin ottomon emas
    usmoniylar deb ayt', 'faqat o'zbek tilida javob ber') faqat qidiruv so'rovidan tozalaydi.
    """
    raw = re.sub(r"[ʻ’‘`´ʼ]", "'", (query or "").strip())
    if not raw:
        return ""
    cleaned = _USER_META_DIRECTIVE_CLAUSE_RE.sub(" ", raw)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ,;:-")
    return cleaned if len(cleaned) >= 4 else raw

_UNTRANSLATED_UZ_INFLECTION_RE = re.compile(
    r"(?:o'|g'|ganmi|gani|dimi|dagi|lardagi|larning|lardan|larni|larga|larda|iga|idan|ida|ning|moq|shga)$",
    re.IGNORECASE,
)

_URL_OR_DOMAIN_RE = re.compile(
    r"(?:https?://)?(?:www\.)?[a-z0-9-]+(?:\.[a-z0-9-]+)*\.(?:org|com|uz|net|ru|io|gov)(?:['’]?(?:dagi|dan|da|ga|ni|ning))?\b(?:/\S*)?",
    re.IGNORECASE,
)
_WIKI_URL_SLUG_RE = re.compile(
    r"(?:https?://)?(?:[a-z]{2,3}\.)?wikipedia\.org/wiki/([^\s?#]+)",
    re.IGNORECASE,
)
_QUOTED_TITLE_RE = re.compile(r'["«“]([^"»”]{3,80})["»”]')

_FOLLOWUP_SEARCH_COMMAND_RE = re.compile(
    r"\b(?:"
    r"(?:(?:internetdan|internetda|webdan|tarmoqdan|batafsil(?:roq)?|qayta|qaytadan|boshqatdan|boshqattan|yangidan|yana)\s+)?"
    r"(?:qidirib|tekshirib|aniqlab|topib)\s+(?:ko'?r\w*|kor\w*|ber\w*)|"
    r"(?:internetdan|internetda|webdan|tarmoqdan)\s+(?:top\w*|qidir\w*|tekshir\w*|aniqla\w*)|"
    r"(?:batafsil(?:roq)?|qayta|qaytadan|boshqatdan|boshqattan|yangidan|yana)\s+(?:qidir\w*|tekshir\w*|top\w*)|"
    r"search\s+it|search\s+online|look\s+it\s+up|check\s+online|check\s+it|google\s+it|"
    r"qidir(?:chi|ing)?|tekshir(?:chi|ing)?|aniqla(?:chi|ng)?"
    r")\b",
    re.IGNORECASE,
)

_FOLLOWUP_FILLER_TOKENS = frozenset({
    "iltimos", "shuni", "buni", "o'shani", "oshani", "uni", "hozir", "bir", "yana", "endi",
    "menga", "bizga", "aniq", "aniqroq", "haqiqatdan", "rostdan", "o'zi", "ozi", "ham",
    "qani", "chi", "internetdan", "internetda", "internet", "webdan", "webda", "tarmoqdan",
    "batafsil", "batafsilroq", "qayta", "qaytadan", "boshqatdan", "boshqattan", "yangidan",
    "manbasini", "manbalarini", "manba", "bilan",
    "bergan", "berding", "aytgan", "yozgan", "javob", "javobing", "javobingiz", "javoblar", "javoblaring",
    "malumot", "ma'lumot", "malumotlar", "ma'lumotlar", "malumotlarin", "ma'lumotlarin",
    "malumotlaring", "ma'lumotlaring", "malumoting", "ma'lumoting", "malumotingiz", "ma'lumotingiz",
    "xato", "xatolik", "noto'g'ri", "notogri", "yolg'on", "yolgon", "to'g'ri", "togri", "emas",
    "sen", "sening", "siz", "sizning", "bu", "ishonchli",
    "please", "now", "again", "online", "web", "this", "that", "it",
    "wrong", "incorrect", "false", "recheck", "retry", "answer", "info", "information", "thats",
})

_NON_SUBSTANTIVE_HISTORY_MSGS = frozenset({
    "salom", "assalomu alaykum", "rahmat", "raxmat", "ok", "okay", "ha", "yo'q", "yoq",
    "davom et", "davom ettir", "tushunarli", "zo'r", "zor", "yaxshi", "mayli",
})


def is_global_or_international_topic(query: str) -> bool:
    """
    Mavzu xalqaro/global ekanligini (Oskar, Nobel, UEFA/FIFA, texnologiya, kino, fan, jahon voqealari)
    aniqlaydi — bunday holatlarda o'zbek manbalari yetarli bo'lmasa avtomatik inglizcha zaxira yoqiladi.
    """
    norm = re.sub(r"[ʻ’‘`´ʼ]", "'", (query or "").lower())
    if not norm.strip():
        return False
    if any(cue in norm for cue in _GLOBAL_TOPIC_CUES):
        return True
    if any(re.search(r"[a-z]{3,}", m) for m in _QUOTED_TITLE_RE.findall(norm)):
        return True
    # Agar savol asosan ingliz tilida yozilgan bo'lsa ham global deb hisoblaymiz
    words = re.findall(r"[a-z]{2,}", norm)
    if len(words) >= 3 and sum(1 for w in words if w in _EN_STOP_OR_SIGNAL_WORDS) >= 2:
        if not any(lc in norm for lc in _LOCAL_UZ_ONLY_CUES):
            return True
    return False


def _build_english_fallback_query(query: str) -> str:
    """
    O'zbekcha yoki aralash so'rovni `en.wikipedia.org` va Google News (`hl=en`) uchun
    toza, yil va asosiy nomlarni saqlaydigan (<=6 token) inglizcha qidiruv iborasiga aylantiradi.
    Agar so'rovda qo'shtirnoq ichida aniq sarlavha ("46th Chess Olympiad") bo'lsa, uni ustuvor oladi.
    """
    raw_text = strip_user_meta_instructions_for_search(query)
    if not raw_text:
        return ""
    quoted_hits = [m.strip() for m in _QUOTED_TITLE_RE.findall(raw_text) if len(m.strip().split()) >= 2]
    if quoted_hits:
        return quoted_hits[0][:120]
    wiki_slug_m = _WIKI_URL_SLUG_RE.search(raw_text)
    if wiki_slug_m:
        slug = urllib.parse.unquote(wiki_slug_m.group(1)).replace("_", " ").strip()
        if len(slug) >= 3:
            return slug[:120]

    text = _URL_OR_DOMAIN_RE.sub(" ", raw_text)
    if _has_cyrillic(text):
        text = _cyrillic_to_latin(text)
    text = _normalize_uz_search_typos(text)
    for pattern, repl in _UZ_TO_EN_PHRASE_MAP:
        text = re.sub(pattern, repl, text, flags=re.IGNORECASE)
    text = _EN_FALLBACK_FILLER_RE.sub(" ", text)
    text = re.sub(r"[?!.,:;\"()\[\]{}<>]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = [_strip_uz_case_suffix_preserve_root(t) for t in text.split() if t]
    tokens = [t for t in tokens if t and len(t) >= 2 and not _EN_FALLBACK_FILLER_RE.fullmatch(t.lower())]
    # Tarjima qilinmay qolgan o'zbekcha fe'l/qo'shimchali so'zlar en.wikipedia.org `srsearch` AND qidiruvini
    # 0 natijaga tushirmasligi uchun tozalaymiz (atoqli otlarning `-ning`/`-da` ildizi yuqorida saqlanib qolgan!)
    non_uz_tokens = [
        t for t in tokens
        if not (len(t) >= 5 and _UNTRANSLATED_UZ_INFLECTION_RE.search(t))
    ]
    if len(non_uz_tokens) >= 2:
        tokens = non_uz_tokens
    # MediaWiki AND-qidiruvini buzmaslik uchun 5+ so'zda qo'shimcha "winner"/"Uzbekistan" kabi ikkilamchi so'zlarni qisqartiramiz
    if len(tokens) > 5:
        core_tokens = [t for t in tokens if t.lower() not in ("winner", "winners", "news")]
        if len(core_tokens) >= 3:
            tokens = core_tokens
    # Takroriy tokenlarni olib tashlab maksimal 5 ta asosiy kalit so'zni qoldiramiz
    dedup_toks: List[str] = []
    seen_low: set[str] = set()
    for t in tokens:
        tl = t.lower()
        if tl in seen_low:
            continue
        seen_low.add(tl)
        dedup_toks.append(t)
        if len(dedup_toks) >= 5:
            break
    final_q = " ".join(dedup_toks).strip()
    if len(final_q) < 2:
        return _clean_search_query_terms(query)
    return final_q[:140]


def extract_requested_news_sites(query: str) -> List[str]:
    """
    So'rovda foydalanuvchi aniq ko'rsatgan OAV domenlarini ('kun.uzdan', 'gazeta.uz dan',
    'bbc dan', 'reuters dan') o'zbekcha kelishik qo'shimchalari bilan birga aniqlaydi.
    """
    norm = re.sub(r"[ʻ’‘`´ʼ]", "'", (query or "").strip().lower())
    if not norm:
        return []
    found: List[str] = []
    for canonical_dom, pat in _REQUESTED_NEWS_SITE_PATTERNS:
        if pat.search(norm) and canonical_dom not in found:
            found.append(canonical_dom)
    return found


def strip_requested_news_site_mentions(query: str) -> str:
    """So'rov matnidan OAV sayt/domen nomlarini (kelishiklari bilan) olib tashlaydi."""
    text = re.sub(r"[ʻ’‘`´ʼ]", "'", (query or ""))
    text = _URL_OR_DOMAIN_RE.sub(" ", text)
    for _dom, pat in _REQUESTED_NEWS_SITE_PATTERNS:
        text = pat.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


def is_explicit_news_search_query(query: str) -> bool:
    """
    So'rov jonli kunlik yangiliklar, jahon/mahalliy OAV xabarlari, aniq OAV sayti yoki
    bugungi kripto/bozor narxi ekanligini (ensiklopediya savollaridan qat'iy ajratib) aniqlaydi.
    """
    raw = (query or "").strip()
    if len(raw) < 4:
        return False
    norm = re.sub(r"[ʻ’‘`´ʼ]", "'", _cyrillic_to_latin(raw).lower())
    if extract_requested_news_sites(norm):
        return True
    if re.search(
        r"\b(?:yangilik\w*|xabar\w*|oav|breaking\s+news|latest\s+news|headlines|"
        r"world\s+news|top\s+stories|so'?nggi\s+voqea\w*|songgi\s+voqea\w*|"
        r"bugungi\s+(?:asosiy\s+|muhim\s+|yirik\s+)?(?:voqea\w*|hodisa\w*|xabar\w*|yangilik\w*)|"
        r"(?:bitcoin|bitkoin|ethereum|kripto\w*|oltin|neft|benzin)\s+narx\w*|"
        r"narxi\s+(?:bugun|hozir|qancha|necha))\b",
        norm,
        re.IGNORECASE,
    ):
        # Tarixiy/ensiklopedik istisno: "xabar" so'zi o'tgan asr/tarixda bo'lmasa
        if re.search(r"\b1[0-9]{3}\b", norm) and not re.search(r"\b(?:bugun|hozir|kecha|202[5-9]|yangilik|oav)\b", norm):
            return False
        return True
    return False


def is_followup_search_command(text: str) -> bool:
    """
    "qidirib ko'r", "internetdan top", "tekshir", "batafsil qidir", "kun.uzdan qidirib ko'r"
    kabi qisqa/ishoraviy qidiruv buyruqlarini aniqlaydi. Agar foydalanuvchi yangi mavzuni o'zi
    yozgan bo'lsa (masalan "Amir Temur haqida qidirib ber" yoki "kodni tekshir"), False qaytaradi.
    """
    norm = re.sub(r"[ʻ’‘`´ʼ]", "'", (text or "").strip().lower())
    if not norm or len(norm) > 90:
        return False
    if not _FOLLOWUP_SEARCH_COMMAND_RE.search(norm):
        return False
    # Buyruq qismini va OAV sayti ko'rsatmasini ("kun.uzdan") olib tashlab, mustaqil mavzu qolganini tekshiramiz
    stripped = strip_requested_news_site_mentions(norm)
    stripped = _FOLLOWUP_SEARCH_COMMAND_RE.sub(" ", stripped)
    leftover_tokens = [
        tok for tok in re.findall(r"[a-z0-9']+", stripped)
        if tok not in _FOLLOWUP_FILLER_TOKENS and len(tok) >= 2
    ]
    return len(leftover_tokens) == 0


_IMPLICIT_FOLLOWUP_SEARCH_RE = re.compile(
    r"\b(?:kim\s+g'?olib|kimlar\s+bo'?ldi|kim\s+yutdi|g'?olib\s+kim|chempion\w*\s+kim|"
    r"ism\s*[- ]?\s*(?:familiya|sharif)\w*|tarkib\w*|o'?yinchilar\w*|shaxmatchilar\w*|"
    r"unda\s+|u\s+yerda\b|uning\s+|u\s+(?:qachon|qayerda|qaysi|kim|nechanchi)\b|"
    r"(?:bu|shu)\s+(?:ko'?cha|maydon|bino|shahar|davr|sulola|xonlik|amirlik)\w*|"
    r"o'?sha\s+|ular\s+|ularning\s+|qaysi\s+yilda|nechanchi\s+o'?rin|"
    r"necht[ae]\s+medal|erkaklar\s+jamoa\w*|ayollar\s+jamoa\w*)\b",
    re.IGNORECASE,
)

_ANCHOR_EVENT_RE = re.compile(
    r"\b(?:19|20)\d{2}\b|\b\d{1,3}-(?:butunjahon|jahon|shaxmat|osiyo|yozgi|qishki)\b",
    re.IGNORECASE,
)


def _extract_topic_anchor_from_turn(turn_text: str) -> str:
    """Oldingi foydalanuvchi xabaridan ixcham (<=8 so'z) mavzu/tadbir tayanchini ajratadi."""
    cleaned = _clean_search_query_terms(turn_text or "")
    if not cleaned:
        return ""
    tokens = [t for t in cleaned.split() if len(t) >= 2]
    return " ".join(tokens[:8]).strip()


_FACTUAL_DISAGREEMENT_FOLLOWUP_RE = re.compile(
    r"(?:"
    r"\b(?:yo'?q|yoq)\s+(?:u\s+)?(?:boshqa|boshqasi|emas|xato|noto'?g'?ri|adashd\w*)\b"
    r"|\b(?:u\s+boshqa|boshqa\s+(?:edi|shaxs|sulton|amir|xalifa|odam|kishi|hukmdor|podshoh)|"
    r"boshqasi\s+edi|u\s+emas|o'?sha\s+emas|yana\s+biri?\s+bor)\b"
    r")",
    re.IGNORECASE,
)


def is_factual_disagreement_followup(message: str) -> bool:
    """'yo'q u boshqa edi', 'boshqasi edi', 'u emas' kabi qisqa faktik tuzatish/aniqlashtirish xabarlarini taniydi."""
    clean = re.sub(r"\s+", " ", (message or "").strip())
    if not clean or len(clean.split()) < 2 or len(clean.split()) > 9:
        return False
    norm = re.sub(r"[ʻ’‘`´ʼ]", "'", clean.lower())
    return bool(_FACTUAL_DISAGREEMENT_FOLLOWUP_RE.search(norm))


def resolve_contextual_search_query(
    current_message: str,
    history_messages: Sequence[Dict[str, Any]],
) -> Tuple[str, bool]:
    """
    1) Agar joriy xabar "qidirib ko'r", "internetdan top", "tekshir", "batafsil qidir" kabi
       qisqa ishoraviy buyruq yoki "yo'q u boshqa edi" kabi qisqa faktik tuzatish bo'lsa,
       suhbat tarixidagi oxirgi mazmunli foydalanuvchi savolini qidiruv so'rovi sifatida qaytaradi.
    2) Agar joriy xabar oldingi mavzuga tayangan aniqlashtiruvchi savol bo'lsa (masalan:
       "aniq kim g'olib bo'ldi o'zbekiston erkaklar jamoasi bo'yicha ism familiyasini ayt" yoki
       "jahon chempioni kimlar bo'ldi"), lekin o'zida yil/tadbir nomi bo'lmasa, oldingi mazmunli
       savolning mavzu tayanchini qo'shib to'liq qidiruv so'rovi tuzadi.
    Qaytish: `(resolved_query, is_followup_resolved)`.
    """
    clean_cur = re.sub(r"\s+", " ", (current_message or "").strip())
    cur_norm = re.sub(r"[ʻ’‘`´ʼ]", "'", clean_cur.lower())

    def _find_prev_substantive_user_turn(require_anchor: bool = False) -> str:
        for msg in reversed(list(history_messages or ())):
            if not isinstance(msg, dict) or msg.get("role") != "user":
                continue
            cand = re.sub(r"\s+", " ", str(msg.get("content") or "").strip())
            if len(cand) < 4:
                continue
            cand_low = re.sub(r"[ʻ’‘`´ʼ]", "'", cand.lower()).strip(" ?!.,")
            if cand_low == cur_norm.strip(" ?!.,"):
                continue
            if cand_low in _NON_SUBSTANTIVE_HISTORY_MSGS:
                continue
            if is_followup_search_command(cand) or is_factual_disagreement_followup(cand):
                continue
            if require_anchor:
                if _IMPLICIT_FOLLOWUP_SEARCH_RE.search(cand_low) and not _ANCHOR_EVENT_RE.search(cand_low):
                    continue
                if len(cand.split()) < 3:
                    continue
            return cand
        return ""

    if is_followup_search_command(clean_cur) or is_factual_disagreement_followup(clean_cur):
        req_sites = extract_requested_news_sites(clean_cur)
        prev_q = _find_prev_substantive_user_turn(require_anchor=False)
        if prev_q:
            if req_sites:
                # Foydalanuvchi aniq sayt so'radi ("kun.uzdan qidirib ko'r"):
                # agar oldingi savolda aniq mavzu bo'lsa uni sayt bilan birlashtiramiz;
                # aks holda (oldingi savol umumiy kunlik yangilik bo'lsa) o'sha saytning eng yangi xabarlarini olamiz.
                prev_topics = _extract_news_topic_tokens(prev_q)
                site_prefix = " ".join(req_sites[:2])
                if prev_topics:
                    return f"{site_prefix} {prev_q}".strip()[:260], True
                return f"{site_prefix} bugungi yangiliklar".strip(), True
            return prev_q, True
        return clean_cur, False

    # Yashirin/aniqlashtiruvchi davomiy savol: "aniq kim g'olib bo'ldi ... ism familiyasini ayt"
    if (
        len(clean_cur) <= 180
        and _IMPLICIT_FOLLOWUP_SEARCH_RE.search(cur_norm)
        and not _ANCHOR_EVENT_RE.search(cur_norm)
    ):
        prev_anchor_turn = _find_prev_substantive_user_turn(require_anchor=True)
        if prev_anchor_turn:
            anchor = _extract_topic_anchor_from_turn(prev_anchor_turn)
            if anchor and anchor.lower() not in cur_norm:
                combined = f"{anchor} {clean_cur}".strip()[:260]
                return combined, True

    return clean_cur, False


def is_web_search_circuit_open() -> bool:
    with _CIRCUIT_LOCK:
        return time.monotonic() < _CIRCUIT_OPEN_UNTIL


def _trip_web_search_circuit_breaker(ttl_sec: float = WEB_CIRCUIT_BREAKER_TTL_SEC) -> None:
    global _CIRCUIT_OPEN_UNTIL
    with _CIRCUIT_LOCK:
        _CIRCUIT_OPEN_UNTIL = time.monotonic() + max(1.0, float(ttl_sec))


def reset_web_search_circuit_breaker() -> None:
    global _CIRCUIT_OPEN_UNTIL
    with _CIRCUIT_LOCK:
        _CIRCUIT_OPEN_UNTIL = 0.0


ALLOWED_SEARCH_HOSTS = frozenset({
    "news.google.com",
    "www.bing.com",
    "kun.uz",
    "www.gazeta.uz",
    "gazeta.uz",
    "uza.uz",
    "www.uza.uz",
    "www.spot.uz",
    "spot.uz",
    "daryo.uz",
    "feeds.bbci.co.uk",
    "www.aljazeera.com",
    "aljazeera.com",
    "www.theguardian.com",
    "theguardian.com",
    "uz.wikipedia.org",
    "en.wikipedia.org",
    "ru.wikipedia.org",
    "www.wikidata.org",
    "api.openalex.org",
    "developer.mozilla.org",
    "cbu.uz",
    "api.open-meteo.com",
    "api.coingecko.com",
    "lite.duckduckgo.com",
    # Ixtiyoriy bepul-tarif (free-tier) umumiy veb-qidiruv API'lari (faqat server .env kaliti bo'lganda faollashadi)
    "www.googleapis.com",
    "api.search.brave.com",
    "api.tavily.com",
    "google.serper.dev",
})
_WIKIMEDIA_HOSTS = frozenset({
    "uz.wikipedia.org",
    "en.wikipedia.org",
    "ru.wikipedia.org",
    "www.wikidata.org",
})
_MAX_WEB_REDIRECTS = 3

_CYRILLIC_TO_LATIN_MAP: Dict[str, str] = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "yo", "ж": "j",
    "з": "z", "и": "i", "й": "y", "к": "k", "л": "l", "м": "m", "н": "n", "о": "o",
    "п": "p", "р": "r", "с": "s", "т": "t", "у": "u", "ф": "f", "х": "x", "ц": "ts",
    "ч": "ch", "ш": "sh", "щ": "shch", "ъ": "'", "ы": "i", "ь": "", "э": "e", "ю": "yu",
    "я": "ya", "ў": "o'", "қ": "q", "ғ": "g'", "ҳ": "h",
}
_HAS_CYRILLIC_RE = re.compile(r"[\u0400-\u04ff]")


def _has_cyrillic(text: str) -> bool:
    return bool(_HAS_CYRILLIC_RE.search(text or ""))


def _cyrillic_to_latin(text: str) -> str:
    """O'zbek va rus kirill yozuvini qidiruv va moslik baholash uchun lotincha normal ko'rinishga o'tkazadi."""
    if not text or not _has_cyrillic(text):
        return text or ""
    out_chars: List[str] = []
    for ch in text:
        low = ch.lower()
        repl = _CYRILLIC_TO_LATIN_MAP.get(low)
        if repl is None:
            out_chars.append(ch)
        else:
            out_chars.append(repl.capitalize() if ch.isupper() and repl else repl)
    return "".join(out_chars)


_UZ_TO_RU_PHRASE_MAP: Tuple[Tuple[str, str], ...] = (
    (r"\bshoh\s+ko'?cha\w*\b", "проспект"),
    (r"\bprospekt\w*\b", "проспект"),
    (r"\bko'?cha\w*\b", "улица"),
    (r"\bkocha\w*\b", "улица"),
    (r"\bmaydon\w*\b", "площадь"),
    (r"\bxiyobon\w*\b", "сквер"),
    (r"\btuman\w*\b", "район"),
    (r"\bmetropoliten\w*|\bmetro\w*\b", "метро"),
    (r"\bmadrasa\w*\b", "медресе"),
    (r"\bmaqbara\w*\b", "мавзолей"),
    (r"\bmasjid\w*\b", "мечеть"),
    (r"\bqal'?a\w*\b", "крепость"),
    (r"\bminora\w*\b", "минарет"),
    (r"\btemuriylar\s+davr\w*\b", "Империя Тимуридов"),
    (r"\bshayboniylar\s+davr\w*\b", "Шейбаниды"),
    (r"\bsomoniylar\s+davr\w*\b", "Саманиды"),
    (r"\bqoraxoniylar\s+davr\w*\b", "Караханиды"),
    (r"\bashtarxoniylar\s+davr\w*\b", "Аштарханиды"),
    (r"\btemuriylar\w*\b|\btemuriy\w*\b", "Тимуриды"),
    (r"\bsomoniylar\w*\b", "Саманиды"),
    (r"\bqoraxoniylar\w*\b", "Караханиды"),
    (r"\bshayboniylar\w*\b|\bshayboniy\w*\b", "Шейбаниды"),
    (r"\bashtarxoniylar\w*\b", "Аштарханиды"),
    (r"\bxorazmshoh\w*\b", "Хорезмшахи"),
    (r"\bbuxoro\s+amirli(?:k|gi)\w*\b", "Бухарский эмират"),
    (r"\bqo'?qon\s+xonli(?:k|gi)\w*\b", "Кокандское ханство"),
    (r"\bxiva\s+xonli(?:k|gi)\w*\b", "Хивинское ханство"),
    (r"\bamirli(?:k|gi)\w*\b", "эмират"),
    (r"\bxonli(?:k|gi)\w*\b", "ханство"),
    (r"\btoshkent\w*\b", "Ташкент"),
    (r"\bsamarqand\w*\b", "Самарканд"),
    (r"\bbuxoro\w*\b", "Бухара"),
    (r"\bxiva\w*\b", "Хива"),
    (r"\bqo'?qon\w*\b", "Коканд"),
    (r"\bo'?zbekiston\w*\b", "Узбекистан"),
    (r"\bmustaqillik\w*\b", "Мустакиллик"),
    (r"\bamir\s+temur\w*\b", "Амир Темур"),
    (r"\balisher\s+navoiy\w*\b", "Алишер Навои"),
    (r"\bmirzo\s+ulug'?bek\w*\b", "Улугбек"),
    (r"\bchorsu\w*\b", "Чорсу"),
    (r"\bregiston\w*\b", "Регистан"),
    (r"\bshoxizinda\w*\b", "Шахи-Зинда"),
    (r"\bgur\s*[-]?\s*amir\w*\b", "Гур-Эмир"),
    (r"\banqara\s+jangi\w*\b", "Ангорская битва"),
    (r"\bqizil\s+sulton\w*\b", "Красный султан"),
    (r"\btemir\s+xonim\w*\b", "Железная леди"),
    (r"\boltin\s+o'?rda\w*\b", "Золотая Орда"),
    (r"\busmonli(?:lar)?\s+imperiya\w*\b", "Османская империя"),
    (r"\busmonli\w*\b", "Османский"),
    (r"\bqizil\b", "Красный"),
    (r"\boq\b", "Белый"),
    (r"\bqora\b", "Чёрный"),
    (r"\boltin\b", "Золотой"),
    (r"\btemir\b", "Железный"),
    (r"\bbuyuk\b", "Великий"),
    (r"\bsulton\w*\b", "султан"),
    (r"\bqirolicha\w*\b", "королева"),
    (r"\bqirol\w*\b", "король"),
    (r"\bimperator\w*\b", "император"),
    (r"\bdavr\w*\b", ""),
    (r"\btarixda(?:gi)?\b", ""),
    (r"\btarix\w*\b", "история"),
    (r"\b(\d{4})\s*[-]?\s*yil(?:gi|da|dagi|ning|i)?\b", r"\1"),
)

_LATIN_TO_RU_DIGRAPHS: Tuple[Tuple[str, str], ...] = (
    ("sh", "ш"), ("ch", "ч"), ("yo", "ё"), ("yu", "ю"), ("ya", "я"),
    ("o'", "у"), ("g'", "г"), ("ts", "ц"),
)
_LATIN_TO_RU_CHARS: Dict[str, str] = {
    "a": "а", "b": "б", "d": "д", "e": "е", "f": "ф", "g": "г", "h": "х",
    "i": "и", "j": "ж", "k": "к", "l": "л", "m": "м", "n": "н", "o": "о",
    "p": "п", "q": "к", "r": "р", "s": "с", "t": "т", "u": "у", "v": "в",
    "x": "х", "y": "й", "z": "з",
}


def _latin_token_to_cyrillic_ru(tok: str) -> str:
    low = re.sub(r"[ʻ’‘`´ʼ]", "'", (tok or "").lower())
    out: List[str] = []
    i = 0
    n = len(low)
    while i < n:
        matched_dg = False
        for dg, cyr in _LATIN_TO_RU_DIGRAPHS:
            if low.startswith(dg, i):
                out.append(cyr)
                i += len(dg)
                matched_dg = True
                break
        if matched_dg:
            continue
        ch = low[i]
        if ch in _LATIN_TO_RU_CHARS:
            out.append(_LATIN_TO_RU_CHARS[ch])
        elif ch.isdigit() or ch in ("-", " "):
            out.append(ch)
        i += 1
    return "".join(out)


def _build_russian_fallback_query(query: str) -> str:
    """
    Lotin o'zbekcha yoki aralash so'rovni `ru.wikipedia.org` uchun toza kirillcha
    kalit so'zlarga (Toshkent/Samarqand ko'chalari, maydonlar, tarixiy davrlar) aylantiradi.
    """
    raw_text = strip_user_meta_instructions_for_search(query)
    if not raw_text:
        return ""
    if _has_cyrillic(raw_text):
        ru_raw = raw_text.translate(str.maketrans("қҚғҒҳҲўЎ", "кКгГхХуУ"))
        return _clean_search_query_terms(ru_raw)[:120]
    quoted_hits = [m.strip() for m in _QUOTED_TITLE_RE.findall(raw_text) if len(m.strip().split()) >= 2]
    if quoted_hits:
        return quoted_hits[0][:120]
    text = _URL_OR_DOMAIN_RE.sub(" ", raw_text)
    for pattern, repl in _UZ_TO_RU_PHRASE_MAP:
        text = re.sub(pattern, repl, text, flags=re.IGNORECASE)
    text = _EN_FALLBACK_FILLER_RE.sub(" ", text)
    text = re.sub(r"[?!.,:;\"()\[\]{}<>]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    out_toks: List[str] = []
    seen_t: set[str] = set()
    for t in text.split():
        if t.lower() in ("история", "период") and len(text.split()) >= 4:
            continue
        cyr_t = t if _has_cyrillic(t) else _latin_token_to_cyrillic_ru(t)
        cyr_t = cyr_t.strip()
        if not cyr_t or len(cyr_t) < 2:
            continue
        if cyr_t.lower() in seen_t:
            continue
        seen_t.add(cyr_t.lower())
        out_toks.append(cyr_t)
        if len(out_toks) >= 4:
            break
    return " ".join(out_toks).strip()[:120] or _clean_search_query_terms(raw_text)[:120]


# ---------------------------------------------------------------------------
# RASMIY STRUKTURALI REAL-VAQT API'LAR: MARKAZIY BANK (cbu.uz) VA OB-HAVO (open-meteo.com)
# ---------------------------------------------------------------------------

_CURRENCY_QUERY_RE = re.compile(
    r"\b(?:dollar\w*|usd|yevro\w*|evro\w*|eur|rubl\w*|rub|funt\w*|gbp|yuan\w*|cny|"
    r"tenge\w*|kzt|lira\w*|try|iyena\w*|jpy|von\w*|krw|dirham\w*|aed|"
    r"valyuta\s+kurs\w*|kursi\s+qancha|kursi\s+necha|kursi\s+nechchi|markaziy\s+bank\s+kurs\w*|"
    r"exchange\s+rate|currency\s+rate)\b",
    re.IGNORECASE,
)

_CURRENCY_CODE_ALIASES: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("USD", ("dollar", "usd", "aqsh dollar", "доллар")),
    ("EUR", ("yevro", "evro", "eur", "евро")),
    ("RUB", ("rubl", "rub", "рубл")),
    ("GBP", ("funt", "gbp", "pound", "фунт")),
    ("CNY", ("yuan", "cny", "юан")),
    ("KZT", ("tenge", "kzt", "тенге")),
    ("TRY", ("lira", "try", "лира")),
    ("JPY", ("iyena", "yena", "jpy", "иена")),
    ("KRW", ("von", "krw", "вон")),
    ("AED", ("dirham", "aed", "дирхам")),
)

# Aniq ob-havo / yog'ingarchilik / shamol so'zlari (yolg'iz "harorat", "daraja", "issiq", "sovuq" kiritilmaydi!)
_WEATHER_EXPLICIT_RE = re.compile(
    r"\b(?:ob[- ]?havo\w*|havo\s+harorat\w*|havo\s+(?:qanday|issiq\w*|sovuq\w*|iliq\w*|salqin\w*|o'?zgar\w*|ochiq|bulut\w*)|"
    r"(?:ertaga|bugun|hozir|kechqurun|hafta\w*)\s+havo\w*|yomg'?ir\w*|qor\s+yog\w*|shamol\w*|"
    r"weather|forecast|pogoda|prognoz\s+pogod\w*|погода|прогноз\s+погоды)\b",
    re.IGNORECASE,
)

# Noaniq harorat/issiq/sovuq so'zlari faqat ma'lum shahar + ob-havo konteksti bilan birga bo'lgandagina ob-havo bo'ladi
_WEATHER_AMBIGUOUS_TEMP_RE = re.compile(
    r"\b(?:harorat\w*|daraja\w*|gradus\w*|issiq\w*|sovuq\w*|temperature)\b",
    re.IGNORECASE,
)

# 1-daraja Salbiy filtr (Qat'iy tibbiy/tana harorati/dori-darmon/ahvol konteksti — DOIM Open-Meteo ni bloklaydi!)
_MEDICAL_BODY_TEMP_NEGATIVE_RE = re.compile(
    r"\b(?:tana\s+harorat\w*|isitma\w*|harorat(?:im|ing|i)?\s+(?:tush\w*|pasay\w*|ko'?taril\w*|chiq\w*|bor|baland|yuqori)|"
    r"ibuprofen\w*|paratsetamol\w*|paracetamol\w*|aspirin\w*|nurofen\w*|analgin\w*|sitramon\w*|teraflyu\w*|"
    r"tabletka\w*|dori(?:-?darmon)?\w*|ukol\w*|sirop\w*|antibiotik\w*|"
    r"tomog'?[ia]m\w*|tomoq\s+og'?ri\w*|boshim\w*|bosh\s+og'?ri\w*|og'?ri\w*|"
    r"kasal\w*|shamolla\w*|gripp\w*|yo'?tal\w*|tumov\w*|ahvol(?:im|ing|i)\w*|sog'?li[kg]\w*|"
    r"bemor\w*|shifokor\w*|vrach\w*|poliklinik\w*|kasalxon\w*|"
    r"ichdim|ichgan\w*|ichyapman|ichayapman|qabul\s+qildim|"
    r"fever\b|body\s+temp\w*|sore\s+throat|medicine|pill\b|температура\s+тела|болею|таблетк\w*|лекарств\w*)\b",
    re.IGNORECASE,
)

# 2-daraja Salbiy filtr (36.5-41°C tana harorati oralig'i — aniq shahar+havo konteksti bo'lmasa isitma hisoblanadi)
_FEVER_TEMP_RANGE_RE = re.compile(
    r"(?:"
    r"\b(?:3[6-9](?:[.,]\d)?|40(?:[.,]\d)?|41(?:[.,]\d)?)\s*(?:°|daraja\w*|gradus\w*|ga\s+tush\w*|dan\s+tush\w*|ga\s+chiq\w*|ga\s+ko'?taril\w*)\b"
    r"|\b(?:harorat\w*|isitma\w*)\b.{0,35}\b(?:3[6-9]|40|41)(?:[.,]\d)?\b"
    r")",
    re.IGNORECASE,
)

# Fizika / texnika harorati yoki ilmiy tushuntirish ("yomg'ir qanday hosil bo'ladi?") ham jonli ob-havo emas
_NON_WEATHER_TEMP_NEGATIVE_RE = re.compile(
    r"\b(?:protsessor\w*|cpu|gpu|video\s*karta|dvigatel\w*|motor\w*|pech\w*|duxovka\w*|"
    r"suv\w*\s+qayna\w*|qaynash\s+harorat\w*|erish\s+harorat\w*|muzlatgich\w*|xolodilnik\w*|"
    r"qanday\s+hosil\s+bo'?l\w*|qanday\s+paydo\s+bo'?l\w*|hosil\s+bo'?lish\w*|nima\s+degani)\b",
    re.IGNORECASE,
)

# O'zbekistonning barcha viloyatlari va yirik xalqaro shaharlar koordinatalari
_WEATHER_CITY_COORDS: Tuple[Tuple[Tuple[str, ...], str, float, float, str], ...] = (
    (("toshkent", "tashkent"), "Toshkent", 41.2995, 69.2401, "Asia/Tashkent"),
    (("samarqand", "samarkand"), "Samarqand", 39.6542, 66.9597, "Asia/Tashkent"),
    (("buxoro", "bukhara"), "Buxoro", 39.7747, 64.4286, "Asia/Tashkent"),
    (("andijon", "andijan"), "Andijon", 40.7821, 72.3442, "Asia/Tashkent"),
    (("farg'ona", "fargona", "fergana"), "Farg'ona", 40.3864, 71.7864, "Asia/Tashkent"),
    (("namangan",), "Namangan", 40.9983, 71.6726, "Asia/Tashkent"),
    (("qo'qon", "qoqon", "kokand"), "Qo'qon", 40.5286, 70.9425, "Asia/Tashkent"),
    (("xiva", "khiva"), "Xiva", 41.3775, 60.3639, "Asia/Tashkent"),
    (("urganch", "urgench", "xorazm", "khorezm"), "Urganch (Xorazm)", 41.5500, 60.6333, "Asia/Tashkent"),
    (("nukus", "qoraqalpog", "karakalpak"), "Nukus", 42.4619, 59.6166, "Asia/Tashkent"),
    (("navoiy", "navoi"), "Navoiy", 40.0844, 65.3792, "Asia/Tashkent"),
    (("jizzax", "jizzakh"), "Jizzax", 40.1158, 67.8422, "Asia/Tashkent"),
    (("guliston", "sirdaryo", "syrdarya"), "Guliston (Sirdaryo)", 40.4897, 68.7842, "Asia/Tashkent"),
    (("qarshi", "karshi", "qashqadaryo"), "Qarshi (Qashqadaryo)", 38.8606, 65.7891, "Asia/Tashkent"),
    (("termiz", "termez", "surxondaryo"), "Termiz (Surxondaryo)", 37.2242, 67.2783, "Asia/Tashkent"),
    (("moskva", "moscow"), "Moskva", 55.7558, 37.6173, "Europe/Moscow"),
    (("istanbul", "stambul"), "Istanbul", 41.0082, 28.9784, "Europe/Istanbul"),
    (("dubay", "dubai"), "Dubay", 25.2048, 55.2708, "Asia/Dubai"),
    (("london",), "London", 51.5074, -0.1278, "Europe/London"),
    (("nyu-york", "nyu york", "new york"), "Nyu-York", 40.7128, -74.0060, "America/New_York"),
    (("parij", "paris"), "Parij", 48.8566, 2.3522, "Europe/Paris"),
    (("pekin", "beijing"), "Pekin", 39.9042, 116.4074, "Asia/Shanghai"),
    (("seul", "seoul"), "Seul", 37.5665, 126.9780, "Asia/Seoul"),
    (("tokio", "tokyo"), "Tokio", 35.6762, 139.6503, "Asia/Tokyo"),
    (("olmaota", "almaty"), "Olmaota", 43.2220, 76.8512, "Asia/Almaty"),
    (("ostona", "astana"), "Ostona", 51.1694, 71.4491, "Asia/Almaty"),
)

_WMO_WEATHER_UZ: Dict[int, str] = {
    0: "ochiq, quyoshli",
    1: "asosan ochiq",
    2: "qisman bulutli",
    3: "bulutli",
    45: "tuman",
    48: "qirovli tuman",
    51: "yengil mayda yomg'ir",
    53: "mayda yomg'ir",
    55: "kuchli mayda yomg'ir",
    61: "yengil yomg'ir",
    63: "o'rtacha yomg'ir",
    65: "kuchli yomg'ir",
    71: "yengil qor",
    73: "o'rtacha qor",
    75: "kuchli qor",
    80: "qisqa muddatli yomg'ir",
    81: "jala yomg'ir",
    82: "kuchli jala",
    95: "momaqaldiroqli yomg'ir",
    96: "do'l va momaqaldiroq",
    99: "kuchli do'l va momaqaldiroq",
}


def is_currency_rate_query(query: str) -> bool:
    norm = re.sub(r"[ʻ’‘`´ʼ]", "'", _cyrillic_to_latin(query or "").lower())
    if not norm.strip():
        return False
    # Tarixiy/nazariy valyuta savollarini emas, joriy kurs savollarini ushlaymiz
    has_rate_word = any(
        w in norm
        for w in ("kurs", "qancha", "necha", "nechchi", "bugun", "hozir", "so'm", "som", "markaziy bank", "rate", "narx")
    )
    return bool(_CURRENCY_QUERY_RE.search(norm) and has_rate_word)


def _extract_requested_currency_codes(query: str) -> List[str]:
    norm = re.sub(r"[ʻ’‘`´ʼ]", "'", _cyrillic_to_latin(query or "").lower())
    found: List[str] = []
    for code, aliases in _CURRENCY_CODE_ALIASES:
        if any(a in norm for a in aliases):
            found.append(code)
    return found


def _fetch_cbu_currency_rates(query: str, timeout: float = DEFAULT_WEB_TIMEOUT_SEC) -> List[Dict[str, Any]]:
    """
    O'zbekiston Markaziy bankining rasmiy JSON API (`cbu.uz`) dan joriy aniq valyuta kurslarini oladi.
    Bitta valyuta so'ralsa (masalan USD), yengil `/json/USD/` endpointini chaqiradi.
    """
    codes = _extract_requested_currency_codes(query)
    if len(codes) == 1:
        url = f"https://cbu.uz/uz/arkhiv-kursov-valyut/json/{codes[0]}/"
        target_codes = codes
    else:
        url = "https://cbu.uz/uz/arkhiv-kursov-valyut/json/"
        target_codes = codes if codes else ["USD", "EUR", "RUB", "GBP", "CNY"]

    raw = _http_get_text(url, timeout=timeout, max_bytes=120_000, user_agent=_USER_AGENT)
    if not raw:
        return []
    try:
        data = json.loads(raw)
    except Exception:
        return []
    if not isinstance(data, list) or not data:
        return []

    by_ccy = {str(item.get("Ccy") or "").upper(): item for item in data if isinstance(item, dict)}
    parts: List[str] = []
    rate_date = ""
    for code in target_codes[:6]:
        row = by_ccy.get(code)
        if not row:
            continue
        nom = str(row.get("Nominal") or "1").strip()
        rate = str(row.get("Rate") or "").strip()
        diff = str(row.get("Diff") or "0").strip()
        name_uz = str(row.get("CcyNm_UZ") or code).strip()
        if not rate_date:
            rate_date = str(row.get("Date") or "").strip()
        diff_str = f"+{diff}" if diff and not diff.startswith(("-", "+")) and diff != "0" else diff
        parts.append(f"{nom} {code} ({name_uz}) = {rate} so'm (o'zgarish: {diff_str} so'm)")
    if not parts:
        return []

    date_tag = f" ({rate_date})" if rate_date else ""
    snippet = f"O'zbekiston Markaziy banki rasmiy valyuta kursi{date_tag}: " + "; ".join(parts) + "."
    return [
        {
            "title": f"Markaziy bank rasmiy valyuta kurslari{date_tag}",
            "url": "https://cbu.uz/uz/arkhiv-kursov-valyut/json/",
            "snippet": snippet[:520],
            "source": "cbu.uz",
            "domain": "cbu.uz",
            "pub_ts": time.time(),
            "pub_date": rate_date,
        }
    ]


def is_medical_or_body_temp_query(query: str) -> bool:
    """Tana harorati, isitma, kasallik yoki dori-darmon kontekstini aniqlovchi salbiy filtr."""
    norm = re.sub(r"[ʻ’‘`´ʼ]", "'", _cyrillic_to_latin(query or "").lower())
    if not norm.strip():
        return False
    if _MEDICAL_BODY_TEMP_NEGATIVE_RE.search(norm):
        return True
    if _FEVER_TEMP_RANGE_RE.search(norm) and not (
        _has_explicit_weather_city(norm) and re.search(r"\b(?:ob[- ]?havo\w*|havo\w*)\b", norm)
    ):
        return True
    return False


def _has_explicit_weather_city(norm_query: str) -> bool:
    for aliases, _name, _lat, _lon, _tz in _WEATHER_CITY_COORDS:
        if any(a in norm_query for a in aliases):
            return True
    return False


def is_weather_query(query: str) -> bool:
    """
    Ob-havo API (`open-meteo.com`) faqat aniq ob-havo yoki shahar+havo kontekstida ishga tushadi.
    Tana harorati, isitma, kasallik, dori-darmon ("ibuprofen", "paratsetamol", "tabletka",
    "tomog'im", "ahvolim", "37-40 daraja") yoki texnik/fizik harorat kontekstida DOIM False qaytaradi.
    """
    norm = re.sub(r"[ʻ’‘`´ʼ]", "'", _cyrillic_to_latin(query or "").lower())
    if not norm.strip():
        return False
    # 1. Salbiy filtr (Negative Context Guard) har doim ustuvor
    if is_medical_or_body_temp_query(query):
        return False
    if _NON_WEATHER_TEMP_NEGATIVE_RE.search(norm):
        return False
    # 2. Aniq ob-havo iboralari ("ob-havo", "havo harorati", "yomg'ir", "qor yog'...", "shamol", "ertaga havo")
    if _WEATHER_EXPLICIT_RE.search(norm):
        return True
    # 3. Noaniq "harorat"/"daraja"/"issiq"/"sovuq" so'zlari faqat ma'lum shahar (+ ob-havo/kun ishorasi) bilan kelsa
    if _WEATHER_AMBIGUOUS_TEMP_RE.search(norm) and _has_explicit_weather_city(norm):
        if re.search(r"\b(?:havo\w*|bugun\w*|ertaga\w*|hozir\w*|kun\w*|qancha|necha|nechchi|qanday)\b", norm):
            return True
    return False


def _resolve_weather_city(query: str) -> Tuple[str, float, float, str]:
    norm = re.sub(r"[ʻ’‘`´ʼ]", "'", _cyrillic_to_latin(query or "").lower())
    for aliases, name, lat, lon, tz in _WEATHER_CITY_COORDS:
        if any(a in norm for a in aliases):
            return name, lat, lon, tz
    return "Toshkent", 41.2995, 69.2401, "Asia/Tashkent"


def _fetch_open_meteo_weather(query: str, timeout: float = DEFAULT_WEB_TIMEOUT_SEC) -> List[Dict[str, Any]]:
    """
    Bepul va API-kalitsiz `api.open-meteo.com` orqali so'ralgan shahar uchun
    hozirgi aniq harorat, namlik, shamol va 3 kunlik ob-havo prognozini oladi.
    """
    if not is_weather_query(query):
        return []
    city_name, lat, lon, tz = _resolve_weather_city(query)
    tz_enc = urllib.parse.quote(tz, safe="")
    url = (
        f"https://api.open-meteo.com/v1/forecast"
        f"?latitude={lat}&longitude={lon}"
        f"&current=temperature_2m,relative_humidity_2m,wind_speed_10m,weather_code"
        f"&daily=temperature_2m_max,temperature_2m_min,weather_code"
        f"&forecast_days=3&timezone={tz_enc}"
    )
    raw = _http_get_text(url, timeout=timeout, max_bytes=32_000, user_agent=_USER_AGENT)
    if not raw:
        return []
    try:
        data = json.loads(raw)
    except Exception:
        return []
    cur = data.get("current") if isinstance(data, dict) else None
    if not isinstance(cur, dict) or cur.get("temperature_2m") is None:
        return []

    temp = cur.get("temperature_2m")
    hum = cur.get("relative_humidity_2m")
    wind = cur.get("wind_speed_10m")
    wcode = int(cur.get("weather_code") or 0)
    wdesc = _WMO_WEATHER_UZ.get(wcode, "o'zgaruvchan")
    cur_time = str(cur.get("time") or "").replace("T", " ")

    summary = f"{city_name} hozirgi ob-havo ({cur_time}): {temp}°C, {wdesc}"
    if hum is not None:
        summary += f", namlik {hum}%"
    if wind is not None:
        summary += f", shamol {wind} km/soat"

    daily = data.get("daily") if isinstance(data.get("daily"), dict) else {}
    dates = daily.get("time") or []
    tmaxs = daily.get("temperature_2m_max") or []
    tmins = daily.get("temperature_2m_min") or []
    dcodes = daily.get("weather_code") or []
    day_bits: List[str] = []
    for idx in range(min(3, len(dates), len(tmaxs), len(tmins))):
        d_desc = _WMO_WEATHER_UZ.get(int(dcodes[idx] or 0), "") if idx < len(dcodes) else ""
        day_bits.append(f"{dates[idx]}: {tmins[idx]}..{tmaxs[idx]}°C ({d_desc})" if d_desc else f"{dates[idx]}: {tmins[idx]}..{tmaxs[idx]}°C")
    if day_bits:
        summary += ". 3 kunlik prognoz: " + "; ".join(day_bits) + "."

    return [
        {
            "title": f"{city_name} jonli ob-havo ma'lumoti",
            "url": f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}",
            "snippet": summary[:520],
            "source": "api.open-meteo.com",
            "domain": "api.open-meteo.com",
            "pub_ts": time.time(),
            "pub_date": cur_time[:10],
        }
    ]


def _is_public_ip_address(ip_str: str) -> bool:
    try:
        ip_obj = ipaddress.ip_address(ip_str)
    except ValueError:
        return False
    return bool(
        ip_obj.is_global
        and not (
            ip_obj.is_private
            or ip_obj.is_loopback
            or ip_obj.is_link_local
            or ip_obj.is_multicast
            or ip_obj.is_reserved
            or ip_obj.is_unspecified
        )
    )


def _is_safe_public_url(url: str, *, resolve_dns: bool = True) -> bool:
    """SSRF himoyasi: faqat ommaviy HTTP/HTTPS hostlar va global IP manzillarga ruxsat beradi."""
    raw = (url or "").strip()
    if not raw or len(raw) > 2048:
        return False
    try:
        parsed = urllib.parse.urlparse(raw)
    except Exception:
        return False
    if parsed.scheme not in ("http", "https"):
        return False
    if parsed.username or parsed.password:
        return False
    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host:
        return False
    if host in ("localhost", "127.0.0.1", "0.0.0.0", "::1", "metadata.google.internal"):
        return False
    if host.endswith((".local", ".internal", ".localhost", ".lan", ".home.arpa")):
        return False
    try:
        ipaddress.ip_address(host)
        return _is_public_ip_address(host)
    except ValueError:
        if host.startswith(("169.254.", "10.", "192.168.", "127.")):
            return False
    if not resolve_dns:
        return True
    now_m = time.monotonic()
    if host in ALLOWED_SEARCH_HOSTS:
        with _DNS_CACHE_LOCK:
            cached_dns = _DNS_SAFE_HOST_CACHE.get(host)
            if cached_dns is not None and cached_dns[0] > now_m and cached_dns[1]:
                return True
    try:
        infos = socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)
    except OSError:
        return False
    if not infos:
        return False
    for info in infos:
        sockaddr = info[4]
        if not sockaddr:
            return False
        if not _is_public_ip_address(str(sockaddr[0])):
            return False
    if host in ALLOWED_SEARCH_HOSTS:
        with _DNS_CACHE_LOCK:
            _DNS_SAFE_HOST_CACHE[host] = (now_m + _DNS_SAFETY_CACHE_TTL_SEC, True)
    return True


def _sanitize_external_snippet(text: str) -> str:
    """Tashqi veb-sahifadan kelgan matndagi prompt-injection va tizim teglarini zararsizlantiradi."""
    cleaned = re.sub(r"<\|[^|>]{1,40}\|>", " ", text or "")
    cleaned = re.sub(
        r"</?(?:web_context|session_search_notes|conversation_memory|image_text|ocr_text|system|assistant|user|think|tool|tool_call|tool_response|file|chat_memory)\b[^>]*>",
        " ",
        cleaned,
        flags=re.IGNORECASE,
    )
    return re.sub(r"\s+", " ", cleaned).strip()


class _SafeWebRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Har bir 3xx yo'naltirish manzilini ulanishdan OLDIN SSRF va host allowlist bo'yicha tekshiradi."""

    def __init__(self, allowed_hosts: Optional[frozenset] = None, max_redirects: int = _MAX_WEB_REDIRECTS):
        super().__init__()
        self._allowed_hosts = allowed_hosts
        self._max_redirects = max_redirects
        self._hops = 0

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        self._hops += 1
        if self._hops > self._max_redirects:
            raise urllib.error.URLError("Juda ko'p HTTP yo'naltirish (redirect) aniqlandi")
        resolved = urllib.parse.urljoin(req.full_url, str(newurl or ""))
        if not _is_safe_public_url(resolved, resolve_dns=True):
            raise urllib.error.URLError("Xavfsiz bo'lmagan redirect manzili bloklandi")
        if self._allowed_hosts is not None:
            r_host = (urllib.parse.urlparse(resolved).hostname or "").strip().lower().rstrip(".")
            if r_host not in self._allowed_hosts:
                raise urllib.error.URLError("Ruxsat etilmagan redirect hosti bloklandi")
        return super().redirect_request(req, fp, code, msg, headers, resolved)


def _clean_html_text(raw: str) -> str:
    txt = re.sub(r"<script[\s\S]*?</script>", " ", raw or "", flags=re.IGNORECASE)
    txt = re.sub(r"<style[\s\S]*?</style>", " ", txt, flags=re.IGNORECASE)
    txt = re.sub(r"<[^>]+>", " ", txt)
    txt = _html.unescape(txt)
    txt = re.sub(r"\s+", " ", txt).strip()
    return txt


def _extract_domain(url: str) -> str:
    try:
        host = (urllib.parse.urlparse(url).hostname or "").lower()
        return host[4:] if host.startswith("www.") else host
    except Exception:
        return ""


def _decode_ddg_redirect(href: str) -> str:
    raw = _html.unescape((href or "").strip())
    if not raw:
        return ""
    if raw.startswith("//"):
        raw = "https:" + raw
    parsed = urllib.parse.urlparse(raw)
    qs = urllib.parse.parse_qs(parsed.query)
    if "uddg" in qs and qs["uddg"]:
        return urllib.parse.unquote(qs["uddg"][0])
    return raw


def _http_request_text(
    url: str,
    *,
    method: str = "GET",
    body_bytes: Optional[bytes] = None,
    extra_headers: Optional[Dict[str, str]] = None,
    timeout: float = DEFAULT_WEB_TIMEOUT_SEC,
    max_bytes: int = 260_000,
    user_agent: Optional[str] = None,
) -> str:
    """
    Allowlist + DNS/IP SSRF himoyasi va xavfsiz redirect tekshiruvi bilan HTTP GET/POST bajaradi.
    Barcha ixtiyoriy umumiy qidiruv API'lari ham aynan shu himoyalangan qatlamdan o'tadi.
    """
    parsed_host = (urllib.parse.urlparse(url).hostname or "").strip().lower().rstrip(".")
    if parsed_host not in ALLOWED_SEARCH_HOSTS:
        return ""
    if not _is_safe_public_url(url, resolve_dns=True):
        return ""
    ua = user_agent or (_APP_USER_AGENT if parsed_host in _WIKIMEDIA_HOSTS else _USER_AGENT)
    headers: Dict[str, str] = {
        "User-Agent": ua,
        "Accept": "application/rss+xml,application/xml,application/json,text/xml,text/html;q=0.9,*/*;q=0.8",
        "Accept-Language": "uz-UZ,uz;q=0.9,ru;q=0.7,en;q=0.6",
        "Accept-Encoding": "gzip",
    }
    if extra_headers:
        for hk, hv in extra_headers.items():
            if isinstance(hk, str) and isinstance(hv, str) and "\r" not in hk and "\n" not in hk and "\r" not in hv and "\n" not in hv:
                headers[hk] = hv
    req = urllib.request.Request(
        url,
        data=body_bytes,
        headers=headers,
        method=(method or "GET").upper(),
    )
    opener = urllib.request.build_opener(_SafeWebRedirectHandler(allowed_hosts=ALLOWED_SEARCH_HOSTS))
    with opener.open(req, timeout=timeout) as resp:
        final_url = resp.geturl() or url
        final_host = (urllib.parse.urlparse(final_url).hostname or "").strip().lower().rstrip(".")
        if final_host not in ALLOWED_SEARCH_HOSTS or not _is_safe_public_url(final_url, resolve_dns=True):
            return ""
        raw_bytes = resp.read(max_bytes)
        enc_hdr = (resp.headers.get("Content-Encoding") or "").lower()
        if "gzip" in enc_hdr and raw_bytes:
            try:
                raw_bytes = zlib.decompressobj(16 + zlib.MAX_WBITS).decompress(raw_bytes, max_bytes * 4)
            except Exception:
                pass
        return raw_bytes.decode("utf-8", errors="ignore")


def _http_get_text(
    url: str,
    timeout: float = DEFAULT_WEB_TIMEOUT_SEC,
    max_bytes: int = 260_000,
    user_agent: Optional[str] = None,
) -> str:
    return _http_request_text(
        url,
        method="GET",
        timeout=timeout,
        max_bytes=max_bytes,
        user_agent=user_agent,
    )


def _clean_search_query_terms(query: str) -> str:
    norm = strip_user_meta_instructions_for_search(query)
    # Qo'shtirnoq ichida aniq sarlavha ("46th Chess Olympiad") yoki /wiki/Slug bo'lsa va domen tilga olinsa to'g'ridan-to'g'ri olamiz
    quoted_hits = [m.strip() for m in _QUOTED_TITLE_RE.findall(norm) if len(m.strip().split()) >= 2]
    has_domain_or_page = bool(_URL_OR_DOMAIN_RE.search(norm))
    if quoted_hits and has_domain_or_page:
        return quoted_hits[0][:120]
    wiki_slug_m = _WIKI_URL_SLUG_RE.search(norm)
    if wiki_slug_m:
        slug = urllib.parse.unquote(wiki_slug_m.group(1)).replace("_", " ").strip()
        if len(slug) >= 3:
            return slug[:120]
    norm = _URL_OR_DOMAIN_RE.sub(" ", norm)
    # "2026-yilda", "2025-yilgi" kabi yil qo'shimchalarini ixchamlashtiramiz
    norm = re.sub(r"\b(\d{4})\s*[-]?\s*yil(?:gi|da|dagi|ning|i)?\b", r"\1", norm, flags=re.IGNORECASE)
    stripped = _QUERY_CLEAN_SUFFIX_RE.sub(" ", norm)
    stripped = re.sub(r"[?!.,;:\"]+", " ", stripped)
    stripped = re.sub(r"\s+", " ", stripped).strip()
    return stripped if len(stripped) >= 3 else norm


def _build_uz_wiki_search_query(query: str) -> str:
    """
    `uz.wikipedia.org` (MediaWiki AND-qidiruvi) uchun ortiqcha yil/o'rin/savol qo'shimchalaridan
    tozalangan 3-5 ta asosiy kalit so'zni tayyorlaydi.
    Masalan: "2026-yilda Samarqandda o'tkazilgan 46-Butunjahon shaxmat olimpiadasi haqida ma'lumot ber"
          -> "Samarqand 46-Butunjahon shaxmat olimpiadasi"
    """
    pre_clean = strip_user_meta_instructions_for_search(query)
    raw_in = _cyrillic_to_latin(pre_clean) if _has_cyrillic(pre_clean or "") else (pre_clean or "")
    quoted_hits = [m.strip() for m in _QUOTED_TITLE_RE.findall(raw_in) if len(m.strip().split()) >= 2]
    if quoted_hits:
        return quoted_hits[0][:120]
    wiki_slug_m = _WIKI_URL_SLUG_RE.search(raw_in)
    if wiki_slug_m:
        slug = urllib.parse.unquote(wiki_slug_m.group(1)).replace("_", " ").strip()
        if len(slug) >= 3:
            return slug[:120]

    raw_q = _URL_OR_DOMAIN_RE.sub(" ", raw_in)
    raw_q = _EN_FALLBACK_FILLER_RE.sub(" ", raw_q)
    base = _clean_search_query_terms(raw_q)
    if not base:
        return ""
    # O'zbek shahar/davlat/ko'cha/maydon/davr nomlaridagi -da/-dagi/-ning/-ga kelishiklarini asosga qaytaramiz
    base = re.sub(
        r"\b(Samarqand|Toshkent|Buxoro|Xiva|Qo'?qon|Farg'?ona|Andijon|Namangan|O'?zbekiston)(?:dagi|da|dan|ga|ning)\b",
        r"\1",
        base,
        flags=re.IGNORECASE,
    )
    base = re.sub(
        r"\b(ko'?cha|maydon|xiyobon|prospekt|tuman|davr|asr|sulola|madrasa|maqbara|masjid)(?:sining|sidan|sida|siga|ining|idan|ida|iga|ning|dan|da|ga|si|i)\b",
        r"\1",
        base,
        flags=re.IGNORECASE,
    )
    base = re.sub(
        r"\b(xonligi|amirligi|davlati|saltanati|imperiyasi|jangi)(?:ning|dan|da|ga)\b",
        r"\1",
        base,
        flags=re.IGNORECASE,
    )
    # Savol so'zlaridan keyingi ikkilamchi fe'l/so'zlarni title-qidiruvdan olib tashlaymiz,
    # lekin ko'cha/maydon/xonlik/amirlik/madrasa kabi joy va davlat nomlarini saqlaymiz.
    base = re.sub(
        r"\b(?:g'?olib\w*|tarix\w*|farq\w*|nom(?:i|lari|langan|lanishi)?|oldingi|avvalgi|"
        r"oxirgi|so'?nggi|songgi|birinchi|qaysi\w*|qachon|qayerda\w*|bo'?lgan|bolgan|edi)\b",
        " ",
        base,
        flags=re.IGNORECASE,
    )
    # "Temuriylar davri" -> "Temuriylar" (chunki uz.wikipedia da maqola "Temuriylar imperiyasi" / "Shayboniylar")
    base = re.sub(
        r"\b([A-Za-z'\-]+lar)\s+davr(?:i|ining|ida|idan|iga)?\b",
        r"\1",
        base,
        flags=re.IGNORECASE,
    )
    tokens = [t for t in base.split() if len(t) >= 2]
    # MediaWiki AND-qidiruvi ko'p so'zli so'rovlarda yil tufayli 0 natija berishi mumkin;
    # 4+ so'z bo'lsa va boshqa aniq son/nom bor bo'lsa, yilni chetlatamiz.
    if len(tokens) >= 4:
        non_year = [t for t in tokens if not re.fullmatch(r"(?:1[0-9]{3}|20\d{2})", t)]
        if len(non_year) >= 3:
            tokens = non_year
    has_urban_head = any(
        re.match(r"^(?:shoh|ko'?cha|kocha|prospekt|maydon|xiyobon|madrasa|maqbara|masjid|xonli[kg]|amirli[kg])\b", t, re.IGNORECASE)
        for t in tokens[:6]
    )
    cap_tokens = 5 if has_urban_head else 4
    return " ".join(tokens[:cap_tokens]).strip() or base


def _extract_comparison_subqueries(query: str, max_items: int = 2) -> List[str]:
    """
    Taqqoslash/ikkita sulola/joyli savollarda ("Temuriylar davri va Shayboniylar davri farqi")
    alohida sub-so'rovlarni ajratib beradi, toki Wikipedia AND-qidiruvi ikkalasini ham yo'qotmasin.
    """
    raw = re.sub(r"[ʻ’‘`´ʼ]", "'", (query or "").strip())
    if not raw or _QUOTED_TITLE_RE.search(raw):
        return []
    if not re.search(r"\b(?:va|hamda|bilan|vs|versus)\b", raw, re.IGNORECASE):
        return []
    has_comp_or_era = bool(
        re.search(
            r"\b(?:farq\w*|taqqos\w*|solishtir\w*|o'?rtasida\w*|orasida\w*|"
            r"davr\w*|sulola\w*|xonli\w*|amirli\w*|imperiya\w*|asr\w*|vs|versus)\b",
            raw,
            re.IGNORECASE,
        )
    )
    if not has_comp_or_era:
        return []
    chunks = re.split(r"\b(?:va|hamda|bilan|vs|versus)\b|[,;?!]+", raw, flags=re.IGNORECASE)
    subqueries: List[str] = []
    seen: set[str] = set()
    for chunk in chunks:
        c = _EN_FALLBACK_FILLER_RE.sub(" ", chunk)
        c = re.sub(r"\s+", " ", c).strip()
        words = [w for w in c.split() if len(w) >= 2]
        if 1 <= len(words) <= 4:
            cand = " ".join(words)
            sig = cand.lower()
            if sig not in seen and any(ch.isalpha() for ch in cand):
                seen.add(sig)
                subqueries.append(cand)
                if len(subqueries) >= max_items:
                    break
    return subqueries if len(subqueries) >= 2 else []


def _parse_pub_date(raw_date: str) -> Tuple[float, str]:
    raw = (raw_date or "").strip()
    if not raw:
        return 0.0, ""
    try:
        dt = email.utils.parsedate_to_datetime(raw)
        if dt is not None:
            return dt.timestamp(), dt.strftime("%d.%m.%Y")
    except Exception:
        pass
    return 0.0, ""


_UZ_RSS_LATIN_TRANS_MAP: Tuple[Tuple[str, str], ...] = (
    ("Ö", "O'"),
    ("ö", "o'"),
    ("Ğ", "G'"),
    ("ğ", "g'"),
    ("Ş", "Sh"),
    ("ş", "sh"),
    ("Ç", "Ch"),
    ("ç", "ch"),
    ("ʼ", "'"),
    ("ʻ", "'"),
    ("’", "'"),
    ("‘", "'"),
)


def normalize_uzbek_rss_text(text: str) -> str:
    """
    O'zbek OAV RSS lentalaridagi (xususan `kun.uz`) turkiy harflarni (`ö`, `ğ`, `ş`, `ç`)
    standart o'zbek lotin imlosiga (`o'`, `g'`, `sh`, `ch`) o'tkazadi.
    """
    out = str(text or "")
    if not out:
        return ""
    for src_ch, dst_ch in _UZ_RSS_LATIN_TRANS_MAP:
        if src_ch in out:
            out = out.replace(src_ch, dst_ch)
    return out


_CRYPTO_COIN_ALIASES: Tuple[Tuple[str, str, str, Tuple[str, ...]], ...] = (
    ("bitcoin", "Bitcoin", "BTC", ("bitcoin", "bitkoin", "btc")),
    ("ethereum", "Ethereum", "ETH", ("ethereum", "efirium", "eth")),
    ("solana", "Solana", "SOL", ("solana",)),
    ("the-open-network", "Toncoin", "TON", ("toncoin", "tonkoin")),
    ("tether", "Tether", "USDT", ("tether", "usdt")),
    ("binancecoin", "BNB", "BNB", ("bnb", "binance coin")),
    ("ripple", "XRP", "XRP", ("xrp", "ripple")),
    ("dogecoin", "Dogecoin", "DOGE", ("dogecoin", "dogekoin")),
)

_CRYPTO_PRICE_INTENT_RE = re.compile(
    r"\b(?:narx\w*|kurs\w*|qancha|necha|nechchi|bugun\w*|hozir\w*|price|rate|cost|dollar|usd|\$)\b",
    re.IGNORECASE,
)

_CRYPTO_CACHE_LOCK = threading.Lock()
_CRYPTO_PRICE_CACHE: Dict[str, Tuple[float, Dict[str, Any]]] = {}


def _detect_requested_crypto_coins(query: str) -> List[Tuple[str, str, str]]:
    norm = re.sub(r"[ʻ’‘`´ʼ]", "'", (query or "").lower())
    matched: List[Tuple[str, str, str]] = []
    seen: set[str] = set()
    for cid, cname, sym, aliases in _CRYPTO_COIN_ALIASES:
        if any(re.search(rf"\b{re.escape(al)}\w*\b", norm) for al in aliases):
            if cid not in seen:
                seen.add(cid)
                matched.append((cid, cname, sym))
    if not matched and re.search(r"\bkripto(?:valyuta)?\w*\b", norm):
        matched = [("bitcoin", "Bitcoin", "BTC"), ("ethereum", "Ethereum", "ETH")]
    return matched


def is_crypto_price_query(query: str) -> bool:
    """Jonli kriptovalyuta narxi so'rovlarini (`bitcoin narxi bugun qancha`) aniqlaydi."""
    raw = (query or "").strip()
    if len(raw) < 5:
        return False
    norm = re.sub(r"[ʻ’‘`´ʼ]", "'", raw.lower())
    if re.search(r"\b(?:qanday\s+ishlaydi|nima\s+degani|tarix\w*|kim\s+yaratgan|blokcheyn\s+nima)\b", norm):
        return False
    coins = _detect_requested_crypto_coins(norm)
    if not coins:
        return False
    return bool(_CRYPTO_PRICE_INTENT_RE.search(norm))


def _fetch_coingecko_crypto_prices(
    query: str,
    *,
    timeout: float = 2.2,
) -> List[Dict[str, Any]]:
    """
    Rasmiy CoinGecko public API (`api.coingecko.com`) orqali deterministik jonli kripto narxini
    (USD + 24 soatlik foiz o'zgarishi) 0.3s atrofida olib keladi.
    """
    coins = _detect_requested_crypto_coins(query)
    if not coins:
        return []
    ids_csv = ",".join(cid for cid, _, _ in coins[:4])
    now_m = time.monotonic()
    with _CRYPTO_CACHE_LOCK:
        cached = _CRYPTO_PRICE_CACHE.get(ids_csv)
        if cached is not None and cached[0] > now_m:
            data = cached[1]
        else:
            data = None
    if data is None:
        url = (
            f"https://api.coingecko.com/api/v3/simple/price?"
            f"ids={urllib.parse.quote(ids_csv)}&vs_currencies=usd&include_24hr_change=true"
        )
        raw_txt = _http_get_text(url, timeout=timeout, max_bytes=32_000, user_agent=_APP_USER_AGENT)
        if not raw_txt:
            return []
        try:
            parsed = json.loads(raw_txt)
        except Exception:
            return []
        if not isinstance(parsed, dict) or not parsed:
            return []
        data = parsed
        with _CRYPTO_CACHE_LOCK:
            _CRYPTO_PRICE_CACHE[ids_csv] = (now_m + WEB_CACHE_TTL_REALTIME_SEC, data)

    now_ts = time.time()
    today_label = time.strftime("%d.%m.%Y", time.gmtime(now_ts + 5 * 3600))
    parts: List[str] = []
    for cid, cname, sym in coins[:4]:
        row = data.get(cid)
        if not isinstance(row, dict) or row.get("usd") is None:
            continue
        usd_val = float(row["usd"])
        chg = row.get("usd_24h_change")
        price_str = f"${usd_val:,.2f}" if usd_val >= 1.0 else f"${usd_val:.4f}"
        if isinstance(chg, (int, float)):
            sign = "+" if chg >= 0 else ""
            parts.append(f"{cname} ({sym}): {price_str} USD (24 soat: {sign}{chg:.2f}%)")
        else:
            parts.append(f"{cname} ({sym}): {price_str} USD")
    if not parts:
        return []
    lead_name = coins[0][1]
    lead_sym = coins[0][2]
    summary = f"[{today_label}] Rasmiy jonli kripto bozor narxi (CoinGecko): " + "; ".join(parts) + "."
    return [
        {
            "title": f"{lead_name} ({lead_sym}) joriy narxi — {today_label}",
            "url": f"https://api.coingecko.com/api/v3/simple/price?ids={ids_csv}&vs_currencies=usd",
            "snippet": summary,
            "source": "api.coingecko.com",
            "domain": "api.coingecko.com",
            "provider": "coingecko_api",
            "pub_ts": now_ts,
            "pub_date": today_label,
        }
    ]


def _extract_item_dict_from_element(item_el: ET.Element, fallback_source: str = "") -> Optional[Dict[str, Any]]:
    raw_title = (item_el.findtext("title") or "").strip()
    raw_link = (item_el.findtext("link") or "").strip()
    raw_desc = (item_el.findtext("description") or "").strip()
    raw_pub = (item_el.findtext("pubDate") or "").strip()
    src_el = item_el.find("source")
    src_url = (src_el.attrib.get("url") or "").strip() if src_el is not None else ""
    src_name = _clean_html_text(src_el.text or "") if src_el is not None else ""

    title = _clean_html_text(raw_title)[:160]
    if src_name and title.endswith(f" - {src_name}"):
        title = title[: -(len(src_name) + 3)].strip()

    target_url = raw_link or src_url
    if not target_url or not _is_safe_public_url(target_url, resolve_dns=False):
        if src_url and _is_safe_public_url(src_url, resolve_dns=False):
            target_url = src_url
        else:
            return None

    domain = _extract_domain(src_url) or _extract_domain(target_url) or fallback_source or "web"
    pub_ts, date_label = _parse_pub_date(raw_pub)
    desc = _clean_html_text(raw_desc)[:260]
    is_uz_oav_dom = any(_domain_matches(domain, td) for td in TRUSTED_UZ_DOMAINS) or any(
        _domain_matches(fallback_source, td) for td in TRUSTED_UZ_DOMAINS
    )
    if is_uz_oav_dom:
        title = normalize_uzbek_rss_text(title)
        desc = normalize_uzbek_rss_text(desc)
    # Google News <description> ko'pincha faqat sarlavhani takrorlaydi — sana va manba bilan boyitamiz
    if not desc or desc.lower().startswith(title[:40].lower()):
        meta_bits = [b for b in (date_label, src_name or domain) if b]
        snippet = f"({', '.join(meta_bits)}) {title}" if meta_bits else title
    else:
        snippet = f"[{date_label}] {desc}" if date_label else desc

    if not title and not snippet:
        return None
    return {
        "title": title or domain,
        "url": target_url,
        "snippet": snippet[:280],
        "source": domain,
        "domain": domain,
        "pub_ts": pub_ts,
        "pub_date": date_label,
    }


def _parse_rss_xml(raw_xml: str, *, fallback_source: str = "", max_items: int = 30) -> List[Dict[str, Any]]:
    """
    XXE'dan himoyalangan (<!DOCTYPE>/<!ENTITY> tozalangan) RSS XML parser.
    Agar yirik RSS oqimi bayt limitida kesilib qolsa ham, to'liq `<item>...</item>` bloklarini
    yo'qotmasdan ajratib oladi.
    """
    if not raw_xml or "<item" not in raw_xml.lower():
        return []
    # XXE himoyasi: DTD / ENTITY deklaratsiyalarini qat'iy olib tashlash
    safe_xml = re.sub(r"<!(?:DOCTYPE|ENTITY)[^>]*>", "", raw_xml, flags=re.IGNORECASE)
    elements: List[ET.Element] = []
    try:
        root = ET.fromstring(safe_xml)
        elements = root.findall(".//item")
    except ET.ParseError:
        # Kesilgan RSS oxiri tufayli to'liq parse bo'lmasa, har bir yopilgan <item>...</item> ni alohida o'qiymiz
        for m in re.finditer(r"<item\b[^>]*>[\s\S]*?</item>", safe_xml, flags=re.IGNORECASE):
            try:
                elements.append(ET.fromstring(m.group(0)))
            except ET.ParseError:
                continue
            if len(elements) >= max_items:
                break

    out: List[Dict[str, Any]] = []
    seen_urls: set[str] = set()
    for el in elements[:max_items]:
        parsed = _extract_item_dict_from_element(el, fallback_source=fallback_source)
        if not parsed:
            continue
        u = str(parsed["url"])
        if u in seen_urls:
            continue
        seen_urls.add(u)
        out.append(parsed)
    return out


def _build_google_news_query(query: str) -> str:
    """
    Foydalanuvchining uzun savolidan ortiqcha so'zlarni ("qisqacha manbalari bilan aytib ber")
    va domen nomlarini (`en.wikipedia.org`, `kun.uz`) olib tashlab, Google News RSS uchun
    ixcham va aniq qidiruv iborasi tuzadi.
    """
    raw_in = query or ""
    quoted_hits = [m.strip() for m in _QUOTED_TITLE_RE.findall(raw_in) if len(m.strip().split()) >= 2]
    if quoted_hits:
        return quoted_hits[0][:120]
    cleaned_no_dom = _URL_OR_DOMAIN_RE.sub(" ", raw_in)
    topic_tokens = _extract_news_topic_tokens(cleaned_no_dom)
    norm_q = re.sub(r"[ʻ’‘`´ʼ]", "'", cleaned_no_dom.lower())
    has_uz_geo = any(
        c in norm_q
        for c in ("o'zbekiston", "ozbekiston", "uzbekistan", "yurtimiz", "respublikamiz", "toshkent")
    )
    if topic_tokens:
        stemmed_core: List[str] = []
        seen_c: set[str] = set()
        for t in topic_tokens:
            root = _strip_uz_case_suffix_preserve_root(t)
            rl = root.lower()
            if rl in _GENERIC_NEWS_STOPWORDS or rl in seen_c:
                continue
            seen_c.add(rl)
            stemmed_core.append(root)
            if len(stemmed_core) >= 6:
                break
        if stemmed_core:
            if has_uz_geo and not any("zbek" in t.lower() or "toshkent" in t.lower() for t in stemmed_core):
                return "O'zbekiston " + " ".join(stemmed_core[:5])
            return " ".join(stemmed_core)
    if has_uz_geo:
        return "O'zbekiston"
    return _clean_search_query_terms(cleaned_no_dom)


def _detect_google_news_topic(query: str) -> Optional[str]:
    """Keng toifali yangilik so'rovlarini Google News rasmiy bo'limlariga (WORLD/TECHNOLOGY/SPORTS/BUSINESS/SCIENCE) bog'laydi."""
    norm = re.sub(r"[ʻ’‘`´ʼ]", "'", _cyrillic_to_latin(query or "").lower())
    if not norm:
        return None
    if re.search(r"\b(?:texnologiya\w*|sun'?iy\s+intellekt\w*|technology|\bai\b|it\s+yangilik|gadjet\w*|smartfon\w*)\b", norm):
        return "TECHNOLOGY"
    if re.search(r"\b(?:sport\w*|futbol\w*|football|soccer|boks\w*|shaxmat\w*|tennis\w*|ufc|nba|chempionat\w*)\b", norm):
        return "SPORTS"
    if re.search(r"\b(?:iqtisod\w*|biznes\w*|moliya\w*|bozor\w*|birja\w*|bitcoin|bitkoin|kripto\w*|business|economy|finance)\b", norm):
        return "BUSINESS"
    if re.search(r"\b(?:fan\s+va\s+texnik|kosmos\w*|nasa|spacex|ilmiy\s+yangilik|science)\b", norm):
        return "SCIENCE"
    if re.search(r"\b(?:dunyo\w*|jahon\w*|xalqaro|global|world|international)\b", norm):
        return "WORLD"
    return None


def _search_google_news_rss(
    query: str,
    max_results: int = 4,
    timeout: float = DEFAULT_WEB_TIMEOUT_SEC,
    *,
    recent_days: Optional[int] = None,
    hl: str = "uz",
    gl: str = "UZ",
    ceid: str = "UZ:uz",
    use_top_headlines: bool = False,
    topic: Optional[str] = None,
    site_filter: Optional[str] = None,
) -> List[Dict[str, str]]:
    """
    CAPTCHA'siz rasmiy Google News RSS qidiruvi (`news.google.com/rss/search`, top headlines va topic bo'limlari).
    O'zbekiston va xalqaro OAV manbalaridan (kun.uz, gazeta.uz, uza.uz, daryo.uz, bbc.com, reuters.com va b.)
    eng yangi xabarlarni olib, ishonchlilik va sana bo'yicha saralaydi.
    """
    if topic and use_top_headlines:
        safe_topic = re.sub(r"[^A-Z]", "", topic.upper())
        url = f"https://news.google.com/rss/headlines/section/topic/{safe_topic}?hl={hl}&gl={gl}&ceid={ceid}"
    elif use_top_headlines:
        url = f"https://news.google.com/rss?hl={hl}&gl={gl}&ceid={ceid}"
    else:
        if hl == "en":
            clean_terms = _build_english_fallback_query(query)
        elif hl == "ru":
            clean_terms = _build_russian_fallback_query(query)
        else:
            clean_terms = _build_google_news_query(query)
        clean_terms = (clean_terms or "").strip()
        if site_filter:
            dom_f = re.sub(r"[^a-z0-9.-]", "", site_filter.lower())
            if dom_f:
                clean_terms = f"site:{dom_f} {clean_terms}".strip() if clean_terms else f"site:{dom_f}"
        if not clean_terms:
            return []
        # Eslatma: Google News `hl=uz` indeksida `when:Nd` operatori bo'sh XML (0 item) qaytaradi;
        # shuning uchun `hl != "uz"` bo'lgandagina `when:Nd` qo'llaymiz, `hl == "uz"` da esa sana bo'yicha o'zimiz saralaymiz.
        apply_when = bool(recent_days and recent_days > 0 and hl != "uz")
        q_expr = f"{clean_terms} when:{int(recent_days)}d" if apply_when else clean_terms
        encoded = urllib.parse.quote(q_expr)
        url = f"https://news.google.com/rss/search?q={encoded}&hl={hl}&gl={gl}&ceid={ceid}"
    body = _http_get_text(url, timeout=timeout, max_bytes=180_000, user_agent=_USER_AGENT)
    if not body:
        return []
    parsed = _parse_rss_xml(body, fallback_source="news.google.com", max_items=24)
    if not parsed:
        return []

    now_ts = time.time()

    def _sort_key(item: Dict[str, Any]) -> Tuple[int, int, float]:
        dom = str(item.get("domain") or "")
        if any(_domain_matches(dom, td) for td in TRUSTED_NEWS_DOMAINS):
            tier = 0
        elif any(_domain_matches(dom, td) for td in _TRUSTED_SECONDARY_DOMAINS):
            tier = 1
        else:
            tier = 2
        pub_ts = float(item.get("pub_ts") or 0.0)
        age_days = max(0.0, (now_ts - pub_ts) / 86400.0) if pub_ts > 0 else 999.0
        recency_bucket = 0 if age_days <= 7.0 else (1 if age_days <= 45.0 else 2)
        return (recency_bucket, tier, -pub_ts)

    parsed.sort(key=_sort_key)
    out: List[Dict[str, Any]] = []
    for item in parsed[: max(1, max_results)]:
        out.append(
            {
                "title": str(item["title"]),
                "url": str(item["url"]),
                "snippet": str(item["snippet"]),
                "source": str(item["source"]),
                "domain": str(item["domain"]),
                "pub_ts": float(item.get("pub_ts") or 0.0),
                "pub_date": str(item.get("pub_date") or ""),
            }
        )
    return out


def _fetch_cached_oav_rss_feed(source_domain: str, feed_url: str, timeout: float) -> List[Dict[str, Any]]:
    now_m = time.monotonic()
    with _RSS_CACHE_LOCK:
        cached = _RSS_FEED_CACHE.get(feed_url)
        if cached is not None and cached[0] > now_m:
            return list(cached[1])
    raw = _http_get_text(feed_url, timeout=timeout, max_bytes=180_000, user_agent=_USER_AGENT)
    if not raw:
        return []
    items = _parse_rss_xml(raw, fallback_source=source_domain, max_items=20)
    if items:
        with _RSS_CACHE_LOCK:
            _RSS_FEED_CACHE[feed_url] = (now_m + RSS_FEED_CACHE_TTL_SEC, items)
    return items


_NEWS_UZ_SUFFIXES = (
    "lardagi", "larning", "lardan", "larni", "larga", "larda",
    "dagi", "lari", "larni", "ning", "dan", "lar", "da", "ga", "ni",
)


def _stem_news_token(tok: str) -> str:
    for suf in _NEWS_UZ_SUFFIXES:
        if tok.endswith(suf) and len(tok) - len(suf) >= 3:
            return tok[: -len(suf)]
    return tok


def _extract_news_topic_tokens(query: str) -> List[str]:
    cleaned = strip_requested_news_site_mentions(query or "")
    norm_q = _normalize_uz_search_typos(_cyrillic_to_latin(cleaned).lower())
    raw_tokens = re.findall(r"[a-z0-9']{3,}", norm_q)
    out: List[str] = []
    for t in raw_tokens:
        if t in _GENERIC_NEWS_STOPWORDS:
            continue
        stem = _stem_news_token(t)
        if stem in _GENERIC_NEWS_STOPWORDS:
            continue
        out.append(t)
    return out


def _search_rss_feeds_pool(
    query: str,
    feeds: Sequence[Tuple[str, str]],
    *,
    max_results: int = 4,
    timeout: float = DEFAULT_WEB_TIMEOUT_SEC,
    filter_admin_spam: bool = True,
    allow_unmatched_fallback: bool = False,
) -> List[Dict[str, str]]:
    """Berilgan RSS lentalar to'plamidan parallel ravishda eng yangi va mavzuga mos xabarlarni oladi."""
    if not feeds:
        return []
    budget = max(0.35, float(timeout or DEFAULT_WEB_TIMEOUT_SEC))
    lock = threading.Lock()
    all_items: List[Dict[str, Any]] = []
    net_errors = 0

    def _fetch_one(dom: str, feed_url: str) -> None:
        nonlocal net_errors
        try:
            items = _fetch_cached_oav_rss_feed(dom, feed_url, timeout=budget)
            if items:
                with lock:
                    all_items.extend(items)
        except (OSError, socket.timeout, TimeoutError, urllib.error.URLError):
            with lock:
                net_errors += 1
        except Exception:
            pass

    threads = [
        threading.Thread(target=_fetch_one, args=(dom, feed_url), daemon=True)
        for dom, feed_url in feeds
    ]
    for t in threads:
        t.start()
    deadline = time.monotonic() + budget
    for t in threads:
        rem = max(0.01, deadline - time.monotonic())
        t.join(timeout=rem)

    with lock:
        collected = list(all_items)
        failed_cnt = net_errors

    if not collected:
        if failed_cnt >= len(feeds):
            raise OSError("OAV RSS lentalariga ulanib bo'lmadi")
        return []

    q_low = (query or "").lower()
    wants_dissertation = any(k in q_low for k in ("dissertatsiya", "phd", "doktorant", "himoya", "avtoreferat"))
    if filter_admin_spam and not wants_dissertation:
        non_spam = [
            it for it in collected
            if not _NON_NEWS_ADMIN_NOTICE_RE.search(f"{it.get('title', '')} {it.get('snippet', '')}")
        ]
        if non_spam:
            collected = non_spam

    topic_tokens = _extract_news_topic_tokens(query)
    # Inglizcha tarjima kalitlarini ham qo'shamiz (BBC World / Al Jazeera / Guardian RSS uchun)
    en_topic_str = _build_english_fallback_query(strip_requested_news_site_mentions(query)) if topic_tokens else ""
    en_extra_toks = [
        t for t in re.findall(r"[a-z0-9]{3,}", (en_topic_str or "").lower())
        if t not in _GENERIC_NEWS_STOPWORDS and t not in topic_tokens
    ]
    match_tokens = list(dict.fromkeys(topic_tokens + en_extra_toks))
    min_required_hits = 2 if len(topic_tokens) >= 2 else 1

    scored: List[Tuple[int, float, Dict[str, Any]]] = []
    loose_scored: List[Tuple[int, float, Dict[str, Any]]] = []
    for item in collected:
        title_norm = re.sub(r"[ʻ’‘`´ʼ]", "'", _cyrillic_to_latin(str(item.get("title") or "")).lower())
        hay = re.sub(
            r"[ʻ’‘`´ʼ]",
            "'",
            _cyrillic_to_latin(f"{item.get('title', '')} {item.get('snippet', '')}").lower(),
        )
        if topic_tokens:
            hits = 0
            title_hits = 0
            for tok in match_tokens:
                if len(tok) <= 6:
                    pat = rf"(?<![a-z0-9]){re.escape(tok)}(?![a-z0-9])"
                else:
                    pat = rf"(?<![a-z0-9]){re.escape(tok[:6])}"
                if re.search(pat, hay):
                    hits += 1
                    if re.search(pat, title_norm):
                        title_hits += 1
            if hits >= min_required_hits:
                scored.append((hits * 2 + title_hits, float(item.get("pub_ts") or 0.0), item))
            elif hits >= 1:
                loose_scored.append((hits * 2 + title_hits, float(item.get("pub_ts") or 0.0), item))
        else:
            # Umumiy "bugungi yangiliklar / so'nggi xabarlar" so'rovi -> eng yangi xabarlar
            scored.append((1, float(item.get("pub_ts") or 0.0), item))

    if not scored and loose_scored:
        scored = loose_scored
    if not scored and allow_unmatched_fallback:
        scored = [(0, float(item.get("pub_ts") or 0.0), item) for item in collected]

    scored.sort(key=lambda t: (-t[0], -t[1]))
    limit = max(1, max_results)
    picked_items: List[Dict[str, Any]] = []
    if not topic_tokens and len(scored) > 1:
        # Umumiy kunlik xabarlarda turli OAV manbalaridan tengroq ulush olish
        seen_src: set[str] = set()
        leftover: List[Dict[str, Any]] = []
        for _, _, item in scored:
            src = str(item.get("source") or "")
            if src not in seen_src and len(picked_items) < limit:
                seen_src.add(src)
                picked_items.append(item)
            else:
                leftover.append(item)
        for item in leftover:
            if len(picked_items) >= limit:
                break
            picked_items.append(item)
    else:
        picked_items = [item for _, _, item in scored[:limit]]

    out: List[Dict[str, Any]] = []
    for item in picked_items:
        out.append(
            {
                "title": str(item["title"]),
                "url": str(item["url"]),
                "snippet": str(item["snippet"]),
                "source": str(item["source"]),
                "domain": str(item["domain"]),
                "pub_ts": float(item.get("pub_ts") or 0.0),
                "pub_date": str(item.get("pub_date") or ""),
            }
        )
    return out


def _search_uz_oav_rss(
    query: str,
    max_results: int = 4,
    timeout: float = DEFAULT_WEB_TIMEOUT_SEC,
) -> List[Dict[str, str]]:
    """
    To'g'ridan-to'g'ri O'zbekiston OAV RSS lentalaridan (`kun.uz`, `gazeta.uz`, `daryo.uz`, `uza.uz`, `spot.uz`)
    parallel ravishda eng yangi rasmiy xabarlarni o'qib, so'rov kalit so'zlari bo'yicha saralaydi.
    """
    return _search_rss_feeds_pool(
        query,
        _UZ_OAV_RSS_FEEDS,
        max_results=max_results,
        timeout=timeout,
        filter_admin_spam=True,
        allow_unmatched_fallback=False,
    )


def _search_world_news_rss(
    query: str,
    max_results: int = 4,
    timeout: float = DEFAULT_WEB_TIMEOUT_SEC,
) -> List[Dict[str, str]]:
    """
    Xalqaro ishonchli OAV RSS lentalaridan (BBC World, BBC Uzbek, Al Jazeera, The Guardian)
    eng yirik jahon yangiliklarini parallel ravishda oladi.
    """
    return _search_rss_feeds_pool(
        query,
        _WORLD_NEWS_RSS_FEEDS,
        max_results=max_results,
        timeout=timeout,
        filter_admin_spam=True,
        allow_unmatched_fallback=False,
    )


def _search_requested_site_news(
    sites: Sequence[str],
    query: str,
    max_results: int = 4,
    timeout: float = DEFAULT_WEB_TIMEOUT_SEC,
) -> List[Dict[str, str]]:
    """Foydalanuvchi aniq ko'rsatgan OAV sayt(lar)idan (`kun.uz`, `gazeta.uz`, `bbc`, ...) bevosita RSS/yangilik oladi."""
    direct_feeds: List[Tuple[str, str]] = []
    for s in sites:
        direct_feeds.extend(_SITE_DIRECT_RSS_MAP.get(s, ()))
    if not direct_feeds:
        return []
    return _search_rss_feeds_pool(
        query,
        direct_feeds,
        max_results=max_results,
        timeout=timeout,
        filter_admin_spam=True,
        allow_unmatched_fallback=not bool(_extract_news_topic_tokens(query)),
    )


def _search_duckduckgo_lite(query: str, max_results: int = 4, timeout: float = DEFAULT_WEB_TIMEOUT_SEC) -> List[Dict[str, str]]:
    encoded = urllib.parse.quote_plus(query)
    url = f"https://lite.duckduckgo.com/lite/?q={encoded}"
    body = _http_get_text(url, timeout=timeout, user_agent=_USER_AGENT)
    if not body:
        return []

    links = re.findall(
        r'<a[^>]*class=["\'][^"\']*result-link[^"\']*["\'][^>]*href=["\']([^"\']+)["\'][^>]*>([\s\S]*?)</a>',
        body,
        flags=re.IGNORECASE,
    )
    if not links:
        # DuckDuckGo CAPTCHA / anomaly challenge sahifasini xavfsiz bo'sh natija deb qaytaramiz
        return []
    snippets = re.findall(
        r'<td[^>]*class=["\'][^"\']*result-snippet[^"\']*["\'][^>]*>([\s\S]*?)</td>',
        body,
        flags=re.IGNORECASE,
    )
    results: List[Dict[str, str]] = []
    seen_urls: set[str] = set()
    for idx, (raw_href, raw_title) in enumerate(links):
        target_url = _decode_ddg_redirect(raw_href)
        if not _is_safe_public_url(target_url, resolve_dns=False) or target_url in seen_urls:
            continue
        title = _clean_html_text(raw_title)[:150]
        snippet = _clean_html_text(snippets[idx] if idx < len(snippets) else "")[:260]
        if not title and not snippet:
            continue
        seen_urls.add(target_url)
        dom = _extract_domain(target_url) or "web"
        results.append(
            {
                "title": title or dom,
                "url": target_url,
                "snippet": snippet,
                "source": dom,
                "domain": dom,
            }
        )
        if len(results) >= max_results:
            break
    return results


def _decode_bing_news_url(href: str) -> str:
    """Bing News RSS `apiclick.aspx?...&url=<encoded>` havolasidan asl maqola URL'ini xavfsiz ajratib oladi."""
    raw = _html.unescape((href or "").strip())
    if not raw:
        return ""
    if raw.startswith("//"):
        raw = "https:" + raw
    parsed = urllib.parse.urlparse(raw)
    qs = urllib.parse.parse_qs(parsed.query)
    if "url" in qs and qs["url"]:
        return urllib.parse.unquote(qs["url"][0]).strip()
    return raw


def _search_bing_news_rss(
    query: str,
    max_results: int = 4,
    timeout: float = DEFAULT_WEB_TIMEOUT_SEC,
    *,
    use_english_query: bool = False,
) -> List[Dict[str, Any]]:
    """
    100% bepul, API kalitsiz va CAPTCHA'siz Bing News RSS qidiruvi (`www.bing.com/news/search?format=rss`).
    O'zbekiston va global OAV yangiliklarini (shu jumladan Google News/DDG qamramagan maqolalarni) oladi.
    """
    clean_terms = (
        _build_english_fallback_query(query)
        if use_english_query
        else (_build_google_news_query(query) or _clean_search_query_terms(query))
    )
    clean_terms = (clean_terms or "").strip()
    if not clean_terms:
        return []
    encoded = urllib.parse.quote_plus(clean_terms[:160])
    url = f"https://www.bing.com/news/search?q={encoded}&format=rss"
    body = _http_get_text(url, timeout=timeout, max_bytes=180_000, user_agent=_USER_AGENT)
    if not body:
        return []
    parsed = _parse_rss_xml(body, fallback_source="bing.com", max_items=24)
    if not parsed:
        return []

    now_ts = time.time()
    cleaned_items: List[Dict[str, Any]] = []
    seen_urls: set[str] = set()
    for item in parsed:
        target_url = _decode_bing_news_url(str(item.get("url") or ""))
        if not _is_safe_public_url(target_url, resolve_dns=False) or target_url in seen_urls:
            continue
        seen_urls.add(target_url)
        dom = _extract_domain(target_url) or str(item.get("domain") or "bing.com")
        cleaned_items.append(
            {
                "title": str(item.get("title") or dom)[:160],
                "url": target_url,
                "snippet": str(item.get("snippet") or "")[:280],
                "source": dom,
                "domain": dom,
                "pub_ts": float(item.get("pub_ts") or 0.0),
                "pub_date": str(item.get("pub_date") or ""),
            }
        )

    def _sort_key(it: Dict[str, Any]) -> Tuple[int, int, float]:
        dom = str(it.get("domain") or "")
        if any(_domain_matches(dom, td) for td in TRUSTED_NEWS_DOMAINS):
            tier = 0
        elif any(_domain_matches(dom, td) for td in _TRUSTED_SECONDARY_DOMAINS):
            tier = 1
        else:
            tier = 2
        pub_ts = float(it.get("pub_ts") or 0.0)
        age_days = max(0.0, (now_ts - pub_ts) / 86400.0) if pub_ts > 0 else 999.0
        recency_bucket = 0 if age_days <= 7.0 else (1 if age_days <= 45.0 else 2)
        return (recency_bucket, tier, -pub_ts)

    cleaned_items.sort(key=_sort_key)
    return cleaned_items[: max(1, max_results)]


def _run_external_api_adapter(
    adapter_name: str,
    query: str,
    max_results: int = 4,
    timeout: float = DEFAULT_WEB_TIMEOUT_SEC,
) -> List[Dict[str, str]]:
    adapter = EXTERNAL_ADAPTER_BY_NAME.get(adapter_name)
    if adapter is None:
        return []
    return adapter.search(
        query,
        max_results=max_results,
        timeout=timeout,
        request_fn=_http_request_text,
        normalize_fn=_normalize_external_api_items,
    )


def get_configured_general_search_providers() -> Tuple[str, ...]:
    """
    Server muhitida (`.env`) sozlangan ixtiyoriy bepul-tarif (free-tier) umumiy web-qidiruv provayderlari ro'yxatini qaytaradi.
    Kalit qiymatlari hech qachon tashqariga chiqarilmaydi va loglanmaydi.
    """
    return get_configured_adapter_names(GENERAL_API_ADAPTERS)


def _normalize_external_api_items(
    raw_items: Sequence[Tuple[str, str, str]],
    *,
    max_results: int,
) -> List[Dict[str, str]]:
    """Tashqi web-qidiruv API javoblaridan faqat SSRF-xavfsiz, tozalangan natijalarni yig'adi."""
    out: List[Dict[str, str]] = []
    seen_urls: set[str] = set()
    for raw_url, raw_title, raw_snippet in raw_items:
        target_url = (raw_url or "").strip()
        if not _is_safe_public_url(target_url, resolve_dns=False) or target_url in seen_urls:
            continue
        title = _clean_html_text(raw_title)[:160]
        snippet = _clean_html_text(raw_snippet)[:300]
        if not title and not snippet:
            continue
        seen_urls.add(target_url)
        dom = _extract_domain(target_url) or "web"
        out.append(
            {
                "title": title or dom,
                "url": target_url,
                "snippet": snippet,
                "source": dom,
                "domain": dom,
            }
        )
        if len(out) >= max(1, max_results):
            break
    return out


def _search_google_cse(
    query: str,
    max_results: int = 4,
    timeout: float = DEFAULT_WEB_TIMEOUT_SEC,
) -> List[Dict[str, str]]:
    """Ixtiyoriy Google Programmable Search JSON API (server-side `GOOGLE_CSE_API_KEY` + `GOOGLE_CSE_CX`)."""
    return _run_external_api_adapter("google_cse", query, max_results=max_results, timeout=timeout)


def _search_brave_web(
    query: str,
    max_results: int = 4,
    timeout: float = DEFAULT_WEB_TIMEOUT_SEC,
) -> List[Dict[str, str]]:
    """Ixtiyoriy Brave Search Web API (server-side `BRAVE_SEARCH_API_KEY`, bepul free-tier)."""
    return _run_external_api_adapter("brave", query, max_results=max_results, timeout=timeout)


def _search_tavily_web(
    query: str,
    max_results: int = 4,
    timeout: float = DEFAULT_WEB_TIMEOUT_SEC,
) -> List[Dict[str, str]]:
    """Ixtiyoriy Tavily Search API (server-side `TAVILY_API_KEY`, bepul free-tier)."""
    return _run_external_api_adapter("tavily", query, max_results=max_results, timeout=timeout)


def _search_serper_web(
    query: str,
    max_results: int = 4,
    timeout: float = DEFAULT_WEB_TIMEOUT_SEC,
) -> List[Dict[str, str]]:
    """Ixtiyoriy Serper.dev Google Search API (server-side `SERPER_API_KEY`, bepul free-tier)."""
    return _run_external_api_adapter("serper", query, max_results=max_results, timeout=timeout)


def _search_configured_web_apis(
    query: str,
    max_results: int = 4,
    timeout: float = DEFAULT_WEB_TIMEOUT_SEC,
) -> List[Dict[str, str]]:
    """
    Server `.env` da sozlangan bepul-tarif umumiy qidiruv provayderlaridan natija oladi.
    Hech bir kalit o'rnatilmagan bo'lsa, 0 ms ichida bo'sh ro'yxat qaytaradi.
    Bepul kvotani tejash uchun birinchi muvaffaqiyatli provayder natijasida to'xtaydi.
    """
    if not get_configured_general_search_providers():
        return []
    clean_terms = (_build_google_news_query(query) or _clean_search_query_terms(query) or "").strip()
    if not clean_terms:
        return []
    return run_configured_adapters(
        clean_terms,
        max_results=max_results,
        timeout=timeout,
        request_fn=_http_request_text,
        normalize_fn=_normalize_external_api_items,
        adapters=GENERAL_API_ADAPTERS,
    )


def _trim_to_clean_boundary(text: str, max_chars: int) -> str:
    """Matnni yil/so'z o'rtasidan (masalan, '202...') kesmasdan, gap yoki so'z chegarasida qisqartiradi."""
    s = (text or "").strip()
    if len(s) <= max_chars:
        return s
    limit = max(12, int(max_chars))
    if limit <= 16:
        return s[:limit].rstrip()
    cut_budget = limit - 3
    window = s[: limit + 1]
    # 1) Avval oxirgi to'liq gap chegarasini qidiramiz (>= 55% byudjet saqlansa).
    sent_ends = [m.end() for m in re.finditer(r"[.!?](?=\s|$)", window[: limit]) if m.end() >= int(limit * 0.55)]
    if sent_ends:
        return window[: sent_ends[-1]].rstrip()
    # 2) Gap chegarasi bo'lmasa, yil/raqam/so'zni bo'lmaslik uchun oxirgi bo'shliqda kesamiz.
    space_idx = s[: cut_budget + 1].rfind(" ")
    if space_idx >= int(cut_budget * 0.40):
        candidate = s[:space_idx].rstrip(" ,;:-—–(")
        if candidate:
            return candidate + "..."
    return s[:cut_budget].rstrip() + "..."


def _extract_wiki_intro_paragraphs(raw_extract: str, max_paragraphs: int = 3, max_chars: int = 680) -> str:
    """Wikipedia `exintro=1` matnidan birinchi 2-3 abzasni toza gap/so'z chegarasida ajratadi."""
    if not raw_extract:
        return ""
    paras = [
        re.sub(r"\s+", " ", p).strip()
        for p in re.split(r"\n+", raw_extract)
        if p and p.strip()
    ]
    if not paras:
        return ""
    joined = " ".join(paras[:max_paragraphs]).strip()
    return _trim_to_clean_boundary(joined, max_chars)


_DEEP_WIKI_DETAIL_RE = re.compile(
    r"\b(?:g'?olib\w*|golib\w*|yutdi|yutgan|medal\w*|oltin|kumush|bronza|natija\w*|hisob\w*|"
    r"ball\w*|o'?rin\w*|reyting\w*|ro'?yxat\w*|statistika\w*|tarkib\w*|ishtirokchi\w*|"
    r"ism\w*|familiya\w*|sharif\w*|o'?yinchi\w*|shaxmatchi\w*|jamoa\w*|erkak\w*|ayol\w*|"
    r"murabbiy\w*|kapitan\w*|chempion\w*|nechta|nechanchi|qancha|"
    r"tarix\w*|davr\w*|asr\w*|sulola\w*|quril\w*|barpo|nom\w*|oldingi|avvalgi|o'?zgartiril\w*|laqab\w*|unvon\w*|"
    r"ko'?cha\w*|kocha\w*|shoh\s+ko'?cha\w*|prospekt\w*|maydon\w*|xiyobon\w*|madrasa\w*|maqbara\w*|masjid\w*|me'?mor\w*|"
    r"winner\w*|won|result\w*|medal\w*|score\w*|ranking\w*|list|squad|roster|player\w*|captain|board|"
    r"history|etymology|renaming|renamed|founded|built|architecture|period|era|dynasty|nickname|epithet|"
    r"best\s+actor|best\s+actress|best\s+director|победител\w*|результат\w*|медал\w*|состав\w*|"
    r"история|переименован\w*|название|архитектур\w*|прозвищ\w*)\b",
    re.IGNORECASE,
)

_PERSON_NAME_PAIR_RE = re.compile(r"\b[A-Z][a-z]{2,}\s+[A-Z][a-z]{2,}\b")


_WIKI_TABLE_DETAIL_RE = re.compile(
    r"\b(?:tarkib\w*|ism\w*|familiya\w*|sharif\w*|g'?olib\w*|golib\w*|ro'?yxat\w*|royxat\w*|"
    r"jadval\w*|reyting\w*|medal\w*|o'?rin\w*|orin\w*|natija\w*|hisob\w*|chempion\w*|"
    r"o'?yinchi\w*|shaxmatchi\w*|sportchi\w*|jamoa\w*|kapitan\w*|murabbiy\w*|yutdi|yutgan|"
    r"squad|roster|player\w*|winner\w*|list|table|standing\w*|board\w*|lineup|rank\w*|"
    r"состав\w*|победител\w*|таблица|список)\b",
    re.IGNORECASE,
)


_EPITHET_NICKNAME_QUERY_RE = re.compile(
    r"\b(?:laqab\w*|unvon\w*|nickname\w*|epithet\w*|sobriquet|прозвищ\w*|титул\w*|"
    r"deb\s+atal\w*|nomi\s+bilan\s+tanilgan)\b",
    re.IGNORECASE,
)

_NICKNAME_CONTEXT_SNIPPET_RE = re.compile(
    r"\b(?:nicknamed|dubbed|epithet|sobriquet|known\s+as|called\s+the|called\s+\"|styled\s+the|"
    r"laqab\w*|unvon\w*|deb\s+atal\w*|прозван\w*|прозвищ\w*)\b",
    re.IGNORECASE,
)


def _is_epithet_or_nickname_query(query: str) -> bool:
    norm = re.sub(r"[ʻ’‘`´ʼ]", "'", _cyrillic_to_latin(query or "").lower())
    return bool(_EPITHET_NICKNAME_QUERY_RE.search(norm))


def _needs_deep_wiki_sections(query: str) -> bool:
    norm = re.sub(r"[ʻ’‘`´ʼ]", "'", _cyrillic_to_latin(query or "").lower())
    return bool(_DEEP_WIKI_DETAIL_RE.search(norm))


def _needs_wiki_tables(query: str) -> bool:
    norm = re.sub(r"[ʻ’‘`´ʼ]", "'", _cyrillic_to_latin(query or "").lower())
    return bool(_WIKI_TABLE_DETAIL_RE.search(norm))


def _salvage_truncated_wiki_extract(raw_json: str) -> str:
    """Agar katta Wikipedia maqolasi max_bytes chegarasida kesilgan bo'lsa, extract matnini qutqaradi."""
    marker = '"extract":"'
    idx = raw_json.find(marker)
    if idx < 0:
        return ""
    body = raw_json[idx + len(marker):]
    out_chars: List[str] = []
    esc = False
    for ch in body:
        if esc:
            if ch == "n":
                out_chars.append("\n")
            elif ch == "t":
                out_chars.append(" ")
            elif ch in ('"', "\\", "/"):
                out_chars.append(ch)
            esc = False
            continue
        if ch == "\\":
            esc = True
            continue
        if ch == '"':
            break
        out_chars.append(ch)
    return "".join(out_chars)


def _fetch_wiki_best_section_snippet(
    host: str,
    title: str,
    query: str,
    *,
    timeout: float = 1.15,
    max_chars: int = 740,
) -> str:
    """
    Top Wikipedia maqolasining TO'LIQ matnidan (exchars cheklovisiz, <=160KB) savol kalit so'zlariga
    (g'olib, natija, jamoa tarkibi, tarixiy davr, ko'cha/maydon oldingi nomlari, me'morchilik)
    eng ko'p mos keladigan 1–2 ta ichki bo'lim/abzasni ajratib oladi (`<= max_chars`).
    """
    if not title or host not in _WIKIMEDIA_HOSTS:
        return ""
    encoded_title = urllib.parse.quote(title)
    url = (
        f"https://{host}/w/api.php"
        f"?action=query&titles={encoded_title}&prop=extracts&explaintext=1&utf8=&format=json"
    )
    raw = _http_get_text(url, timeout=timeout, max_bytes=160_000, user_agent=_APP_USER_AGENT)
    if not raw:
        return ""
    full_text = ""
    try:
        data = json.loads(raw)
        pages = ((data.get("query") or {}).get("pages") or {})
        if isinstance(pages, dict):
            for p in pages.values():
                if isinstance(p, dict) and p.get("extract"):
                    full_text = str(p["extract"])
                    break
    except Exception:
        full_text = _salvage_truncated_wiki_extract(raw)
    if not full_text:
        return ""

    # MediaWiki explaintext=1 sarlavhalarni `== Section ==\nMatn...` (bitta \n) bilan beradi.
    # Har bir bo'lim sarlavhasini kuzatib, abzaslarni (heading, body) juftliklariga ajratamiz.
    sections: List[Tuple[str, str]] = []
    current_heading = ""
    buf_lines: List[str] = []

    def _flush_buf() -> None:
        if not buf_lines:
            return
        body = re.sub(r"\s+", " ", " ".join(buf_lines)).strip()
        buf_lines.clear()
        if len(body) >= 40:
            sections.append((current_heading, body))

    for raw_line in full_text.splitlines():
        line = raw_line.strip()
        if not line:
            _flush_buf()
            continue
        if line.startswith("==") and line.endswith("=="):
            _flush_buf()
            current_heading = line.strip("= ").strip()
            continue
        buf_lines.append(line)
    _flush_buf()

    if len(sections) <= 1:
        return ""

    q_norm = re.sub(r"[ʻ’‘`´ʼ]", "'", _cyrillic_to_latin(query or "").lower())
    q_tokens = list(_extract_relevance_tokens(query))
    # O'zbekcha savoldagi tarkib/erkaklar/O'zbekiston/g'olib hamda tarixiy davr/ko'cha nomi tushunchalarini bog'laymiz
    extra_cues: List[str] = []
    wants_people_roster = bool(
        re.search(r"\b(?:ism\w*|familiya\w*|sharif\w*|tarkib\w*|o'?yinchi\w*|shaxmatchi\w*|jamoa\w*|kapitan\w*|roster|squad|player\w*)\b", q_norm)
    )
    wants_history_or_place = bool(
        re.search(
            r"\b(?:tarix\w*|davr\w*|asr\w*|sulola\w*|quril\w*|barpo|nom\w*|oldingi|avvalgi|"
            r"ko'?cha\w*|kocha\w*|shoh\s+ko'?cha\w*|prospekt\w*|maydon\w*|xiyobon\w*|madrasa\w*|maqbara\w*)\b",
            q_norm,
        )
    )
    asks_men_only = any(k in q_norm for k in ("erkak", "men's", "open event")) and not any(k in q_norm for k in ("ayol", "women"))
    asks_women_only = any(k in q_norm for k in ("ayol", "women")) and not any(k in q_norm for k in ("erkak", "open"))
    if any(k in q_norm for k in ("o'zbekiston", "ozbekiston", "uzbek")):
        extra_cues.extend(["uzbek", "uzbekistan"])
    if asks_men_only or any(k in q_norm for k in ("erkak", "open")):
        extra_cues.extend(["open", "men"])
    if asks_women_only or any(k in q_norm for k in ("ayol", "women")):
        extra_cues.extend(["women"])
    if wants_people_roster:
        extra_cues.extend(["squad", "captained", "led by", "board", "team", "players"])
    if wants_history_or_place:
        extra_cues.extend([
            "history", "tarix", "istoriya", "etymology", "nomlanish", "renam", "pereimen",
            "nazvan", "oldingi", "former", "ranee", "osnovan", "founded", "built", "quril", "davr",
        ])

    detail_bonus = (
        "gold", "silver", "bronze", "winner", "winners", "won", "medal", "medals",
        "standings", "results", "result", "first", "second", "third", "score", "points",
        "champion", "award", "summary", "oltin", "kumush", "bronza", "g'olib", "natija", "o'rin",
        "history", "tarix", "istoriya", "renamed", "formerly", "pereimenov", "nazvaniye",
        "founded", "built", "century", "asr", "davr", "period", "dynasty", "architecture",
        "победител", "результат", "медал", "золот",
    )

    scored_sections: List[Tuple[int, int, str, str]] = []
    for idx_sec, (heading, para) in enumerate(sections[1:], 1):
        h_lat = re.sub(r"[ʻ’‘`´ʼ]", "'", _cyrillic_to_latin(heading).lower())
        if any(skip_h in h_lat for skip_h in ("see also", "references", "external links", "notes", "bidding", "sm. takje", "primechaniya", "ssylki", "manbalar", "adabiyotlar")):
            continue
        p_lat = re.sub(r"[ʻ’‘`´ʼ]", "'", _cyrillic_to_latin(para).lower())
        combined = f"{h_lat} {p_lat}"
        score = sum(2 for tok in q_tokens if tok in combined)
        score += sum(3 for ec in extra_cues if ec in combined)
        score += sum(1 for db in detail_bonus if db in p_lat)
        score += sum(2 for db in detail_bonus if db in h_lat)
        if asks_men_only and "women" in h_lat:
            score -= 8
        elif asks_women_only and "open" in h_lat and "women" not in h_lat:
            score -= 8
        if wants_people_roster:
            person_pairs = len(_PERSON_NAME_PAIR_RE.findall(para))
            if person_pairs >= 3 and any(k in p_lat for k in ("uzbek", "squad", "board", "captained", "led by", "team")):
                score += 6
        if wants_history_or_place and re.search(r"\b1[0-9]{3}\b", p_lat):
            score += 3
        if score >= 2:
            scored_sections.append((score, idx_sec, heading, para))

    if not scored_sections:
        return ""

    scored_sections.sort(key=lambda row: (-row[0], row[1]))
    chosen_parts: List[str] = []
    used_len = 0
    for _sc, _idx, heading, para in scored_sections[:2]:
        # Tarkib/ismlar so'ralganda 1-abzasga 78% joy ajratamiz, shunda barcha ismlar kesilmasdan chiqadi
        lead_ratio = 0.78 if wants_people_roster else 0.68
        target_cap = max(220, (max_chars - used_len) if chosen_parts else int(max_chars * lead_ratio))
        excerpt = para
        if len(excerpt) > target_cap:
            focus_pos = -1
            for anchor_kw in (
                "the uzbek squad",
                "uzbekistan won",
                "uzbekistan",
                "was led by",
                "is led by",
                "won the gold",
                "winner",
                "gold medal",
                "formerly",
                "renamed",
                "oldingi nomi",
                "nomlangan",
                "pereimen",
            ):
                pos = excerpt.lower().find(anchor_kw)
                if pos >= 0:
                    focus_pos = pos
                    break
            if focus_pos > 20:
                start = max(0, focus_pos - 40)
                excerpt = ("..." if start > 0 else "") + excerpt[start : start + target_cap - 6].rstrip() + "..."
            else:
                excerpt = excerpt[: target_cap - 3].rstrip() + "..."
        formatted = f"[{heading}] {excerpt}" if heading else excerpt
        if used_len + len(formatted) + (3 if chosen_parts else 0) > max_chars:
            remain = max_chars - used_len - (3 if chosen_parts else 0)
            if remain < 90:
                break
            formatted = formatted[: remain - 3].rstrip() + "..."
        chosen_parts.append(formatted)
        used_len += len(formatted) + (3 if len(chosen_parts) > 1 else 0)
        if used_len >= max_chars - 60:
            break

    return " | ".join(chosen_parts).strip()


def _salvage_truncated_parse_html(raw_json: str) -> str:
    """Katta action=parse JSON javobi kesilib qolganda HTML tanasini ajratib oladi."""
    for marker in ('"*":"', '"*": "'):
        idx = raw_json.find(marker)
        if idx >= 0:
            body = raw_json[idx + len(marker):]
            return _salvage_truncated_wiki_extract('{"extract":"' + body)
    return ""


def _parse_wiki_tables_from_html(
    html_text: str,
    query: str,
    *,
    max_chars: int = 1200,
) -> str:
    """
    Wikipedia HTML matnidan `<table>` / `wikitable` jadvallarini toza matn qatorlariga
    aylantiradi va savolga eng mos 1-2 jadvalni <= `max_chars` (1200) hajmda qaytaradi.
    """
    if not html_text or "<table" not in html_text.lower():
        return ""

    # CSS/script/reference izohlarini tozalaymiz (jadvallar orasida .mw-parser-output chiqmasligi uchun)
    cleaned_html = re.sub(r"<script\b[^>]*>[\s\S]*?</script>", " ", html_text, flags=re.IGNORECASE)
    cleaned_html = re.sub(r"<style\b[^>]*>[\s\S]*?</style>", " ", cleaned_html, flags=re.IGNORECASE)
    cleaned_html = re.sub(
        r"<sup\b[^>]*class=[\"'][^\"']*reference[^\"']*[\"'][^>]*>[\s\S]*?</sup>",
        " ",
        cleaned_html,
        flags=re.IGNORECASE,
    )

    headings: List[Tuple[int, str]] = []
    for hm in re.finditer(r"<h[2-4]\b[^>]*>([\s\S]*?)</h[2-4]>", cleaned_html, flags=re.IGNORECASE):
        h_txt = re.sub(r"\[edit\]", "", _clean_html_text(hm.group(1)), flags=re.IGNORECASE).strip()
        if h_txt:
            headings.append((hm.start(), h_txt[:80]))

    def _nearest_heading(pos: int) -> str:
        found = ""
        for h_pos, h_txt in headings:
            if h_pos > pos:
                break
            found = h_txt
        return found

    raw_tables = list(re.finditer(r"<table\b([^>]*)>([\s\S]*?)</table>", cleaned_html, flags=re.IGNORECASE))
    if not raw_tables:
        return ""

    q_norm = re.sub(r"[ʻ’‘`´ʼ]", "'", _cyrillic_to_latin(query or "").lower())
    q_tokens = list(_extract_relevance_tokens(query))
    asks_men_only = any(k in q_norm for k in ("erkak", "men's", "open event")) and not any(k in q_norm for k in ("ayol", "women"))
    asks_women_only = any(k in q_norm for k in ("ayol", "women")) and not any(k in q_norm for k in ("erkak", "open"))
    asks_board = any(k in q_norm for k in ("board", "taxta", "shaxsiy medal", "individual"))
    asks_team_squad = any(
        k in q_norm
        for k in ("jamoa", "tarkib", "team", "squad", "roster", "shaxmatchi", "o'yinchi", "players")
    )

    def _preserve_medal_img_alt(cell_html: str) -> str:
        if "<img" not in cell_html.lower():
            return cell_html

        def _repl(m: re.Match) -> str:
            tag = m.group(0)
            m_alt = re.search(r'\balt\s*=\s*["\']([^"\']*)["\']', tag, flags=re.IGNORECASE)
            alt = (m_alt.group(1) if m_alt else "").strip().lower()
            if "gold" in alt or "1st" in alt:
                return " 1 (Gold) "
            if "silver" in alt or "2nd" in alt:
                return " 2 (Silver) "
            if "bronze" in alt or "3rd" in alt:
                return " 3 (Bronze) "
            return " "

        return re.sub(r"<img\b[^>]*>", _repl, cell_html, flags=re.IGNORECASE)

    extra_cues: List[str] = []
    if any(k in q_norm for k in ("o'zbekiston", "ozbekiston", "uzbek")):
        extra_cues.extend(["uzbek", "uzbekistan"])
    if asks_men_only or any(k in q_norm for k in ("erkak", "open")):
        extra_cues.extend(["open", "men"])
    if asks_women_only or any(k in q_norm for k in ("ayol", "women")):
        extra_cues.extend(["women"])
    if _needs_wiki_tables(query):
        extra_cues.extend(["players", "squad", "gold", "winner", "board", "country", "medal"])

    wiki_tables = [m for m in raw_tables if "wikitable" in (m.group(1) or "").lower()]
    candidates = wiki_tables if wiki_tables else raw_tables

    scored_tables: List[Tuple[int, int, str, List[str], List[Tuple[int, str]]]] = []
    for t_idx, tm in enumerate(candidates):
        attrs = (tm.group(1) or "").lower()
        if any(skip_cls in attrs for skip_cls in ("navbox", "sidebar", "metadata", "ambox", "infobox")) and "wikitable" not in attrs:
            continue
        tbody = tm.group(2) or ""
        parsed_rows: List[List[str]] = []
        too_wide_cell = False
        for rm in re.finditer(r"<tr\b[^>]*>([\s\S]*?)</tr>", tbody, flags=re.IGNORECASE):
            cells = re.findall(r"<t[hd]\b[^>]*>([\s\S]*?)</t[hd]>", rm.group(1), flags=re.IGNORECASE)
            clean_cells: List[str] = []
            for cell in cells:
                c_txt = _clean_html_text(_preserve_medal_img_alt(cell))
                c_txt = re.sub(r"\[\s*\d+\s*\]", "", c_txt)
                c_txt = c_txt.replace("†", "").strip()
                c_txt = re.sub(r"\s*,\s*", ", ", c_txt)
                c_txt = re.sub(r"\s+", " ", c_txt).strip(" |")
                if len(c_txt) > 900:
                    too_wide_cell = True
                    break
                if c_txt:
                    clean_cells.append(c_txt)
            if too_wide_cell:
                break
            if len(clean_cells) >= 2:
                parsed_rows.append(clean_cells)
        if too_wide_cell or len(parsed_rows) < 2:
            continue

        sec_head = _nearest_heading(tm.start())
        sec_low = re.sub(r"[ʻ’‘`´ʼ]", "'", _cyrillic_to_latin(sec_head).lower())
        header_row = parsed_rows[0]
        row_texts = [" | ".join(r) for r in parsed_rows]
        full_tbl_low = re.sub(r"[ʻ’‘`´ʼ]", "'", _cyrillic_to_latin(f"{sec_head} " + " ; ".join(row_texts[:20])).lower())
        if any(nav_tok in full_tbl_low for nav_tok in ("preceded by", "succeeded by", "opening ceremony", "arbiters meeting")):
            continue

        tbl_score = sum(2 for tok in q_tokens if tok in full_tbl_low)
        tbl_score += sum(3 for ec in extra_cues if ec in full_tbl_low)
        top_sample_low = re.sub(r"[ʻ’‘`´ʼ]", "'", _cyrillic_to_latin(" ".join(row_texts[:5])).lower())
        if asks_men_only and ("women" in sec_low or "zhu jiner" in top_sample_low or "women's" in top_sample_low):
            continue
        elif asks_women_only and ("open" in sec_low and "women" not in sec_low):
            continue

        person_hits = len(_PERSON_NAME_PAIR_RE.findall(" ; ".join(row_texts[:12])))
        if person_hits >= 2:
            tbl_score += 5
        hdr_low = " ".join(header_row).lower()
        if any(k in hdr_low for k in ("players", "board", "gold", "country", "team", "winner", "name")):
            tbl_score += 4
        if asks_team_squad and not asks_board:
            if any(k in hdr_low for k in ("players", "squad", "team", "roster")):
                tbl_score += 8
            elif hdr_low.startswith("board") or "board" in hdr_low.split()[:2]:
                tbl_score -= 6

        if tbl_score < 3:
            continue

        scored_data_rows: List[Tuple[int, str]] = []
        for r_idx, r_txt in enumerate(row_texts[1:], 1):
            r_low = re.sub(r"[ʻ’‘`´ʼ]", "'", _cyrillic_to_latin(r_txt).lower())
            r_sc = sum(3 for ec in extra_cues if ec in r_low) + sum(2 for tok in q_tokens if tok in r_low)
            if r_idx <= 3:
                r_sc += 2
            scored_data_rows.append((r_sc, r_txt))

        scored_tables.append((tbl_score, t_idx, sec_head, header_row, scored_data_rows))

    if not scored_tables:
        return ""

    scored_tables.sort(key=lambda item: (-item[0], item[1]))
    top_hdr_low = " ".join(scored_tables[0][3]).lower()
    table_limit = 1 if (asks_team_squad and not asks_board and any(k in top_hdr_low for k in ("players", "squad", "team", "roster"))) else 2
    parts: List[str] = []
    used = 0
    for _sc, _idx, sec_head, header_row, data_rows in scored_tables[:table_limit]:
        hdr_label = " | ".join(header_row[:6])
        prefix = f"[Jadval ({sec_head}): {hdr_label}] " if sec_head else f"[Jadval: {hdr_label}] "
        # Mos qatorlarni (masalan Uzbekistan, Gold, top 3, Board qatorlari) birinchi olamiz
        prioritized = sorted(enumerate(data_rows), key=lambda pair: (-pair[1][0], pair[0]))
        picked_rows: List[Tuple[int, str]] = []
        avail = max_chars - used - len(prefix) - (3 if parts else 0)
        if avail < 80:
            break
        cur_rows_len = 0
        for orig_i, (_rsc, r_str) in prioritized:
            add_len = len(r_str) + (2 if picked_rows else 0)
            if cur_rows_len + add_len > avail:
                if not picked_rows and avail >= 60:
                    picked_rows.append((orig_i, r_str[: max(40, avail - 3)].rstrip() + "..."))
                    cur_rows_len = len(picked_rows[0][1])
                continue
            picked_rows.append((orig_i, r_str))
            cur_rows_len += add_len
            if len(picked_rows) >= 6:
                break
        if not picked_rows:
            continue
        picked_rows.sort(key=lambda p: p[0])
        block = prefix + "; ".join(r for _, r in picked_rows)
        parts.append(block)
        used += len(block) + (3 if len(parts) > 1 else 0)
        if used >= max_chars - 80:
            break

    return " | ".join(parts).strip()[:max_chars]


def _parse_html_from_parse_response(raw: str) -> str:
    if not raw:
        return ""
    try:
        data = json.loads(raw)
        text_obj = (data.get("parse") or {}).get("text")
        if isinstance(text_obj, dict):
            return str(text_obj.get("*") or "")
        if isinstance(text_obj, str):
            return text_obj
    except Exception:
        return _salvage_truncated_parse_html(raw)
    return ""


def _fetch_wiki_table_snippet(
    host: str,
    title: str,
    query: str,
    *,
    timeout: float = 1.85,
    max_chars: int = 1200,
) -> str:
    """
    Top-1 Wikipedia maqolasidan `action=parse&prop=text` orqali HTML `<table>` / `wikitable`
    qatorlarini toza matn ko'rinishida ajratib oladi (`<= max_chars`, sukut bo'yicha 1200 belgi).
    Tezlik uchun avval yengil `prop=sections` orqali mos bo'lim indeksini topib faqat o'sha bo'limni oladi;
    bo'lim topilmasa to'liq `action=parse&prop=text` ga tushadi.
    """
    if not title or host not in _WIKIMEDIA_HOSTS:
        return ""
    encoded_title = urllib.parse.quote(title)
    t_deadline = time.monotonic() + max(0.35, float(timeout or 1.85))
    cap_chars = min(1200, max(200, int(max_chars or 1200)))

    # 1. Tezkor bo'lim-maqsadli yo'l (`prop=sections` ~2KB -> `section=N` ~20KB)
    sec_url = (
        f"https://{host}/w/api.php"
        f"?action=parse&page={encoded_title}&prop=sections&redirects=1&utf8=&format=json"
    )
    sec_raw = _http_get_text(sec_url, timeout=min(0.85, max(0.25, t_deadline - time.monotonic())), max_bytes=48_000, user_agent=_APP_USER_AGENT)
    if sec_raw:
        try:
            sec_data = json.loads(sec_raw)
            secs = ((sec_data.get("parse") or {}).get("sections") or [])
            if isinstance(secs, list) and secs:
                q_norm = re.sub(r"[ʻ’‘`´ʼ]", "'", _cyrillic_to_latin(query or "").lower())
                q_tokens = list(_extract_relevance_tokens(query))
                asks_men_only = any(k in q_norm for k in ("erkak", "men's", "open event")) and not any(k in q_norm for k in ("ayol", "women"))
                asks_women_only = any(k in q_norm for k in ("ayol", "women")) and not any(k in q_norm for k in ("erkak", "open"))
                sec_cues = ["summary", "result", "standing", "winner", "medal", "squad", "team", "board", "roster"]
                if asks_men_only or any(k in q_norm for k in ("erkak", "open")):
                    sec_cues.extend(["open", "men"])
                if asks_women_only or any(k in q_norm for k in ("ayol", "women")):
                    sec_cues.append("women")

                cand_secs: List[Tuple[int, int, str, str]] = []
                for s_item in secs:
                    if not isinstance(s_item, dict):
                        continue
                    s_idx = str(s_item.get("index") or "").strip()
                    s_line = str(s_item.get("line") or "").strip()
                    if not s_idx or not s_line:
                        continue
                    s_low = s_line.lower()
                    if asks_men_only and "women" in s_low:
                        continue
                    if asks_women_only and "open" in s_low and "women" not in s_low:
                        continue
                    sc = sum(2 for tok in q_tokens if tok in s_low) + sum(3 for ec in sec_cues if ec in s_low)
                    if sc > 0:
                        lvl = int(s_item.get("toclevel") or 2)
                        cand_secs.append((sc, -lvl, s_idx, s_line))
                cand_secs.sort(key=lambda r: (-r[0], r[1]))
                for _sc, _nl, target_idx, _sline in cand_secs[:2]:
                    rem_s = t_deadline - time.monotonic()
                    if rem_s <= 0.25:
                        break
                    part_url = (
                        f"https://{host}/w/api.php"
                        f"?action=parse&page={encoded_title}&prop=text&section={urllib.parse.quote(target_idx)}&redirects=1&utf8=&format=json"
                    )
                    part_raw = _http_get_text(part_url, timeout=rem_s, max_bytes=240_000, user_agent=_APP_USER_AGENT)
                    part_html = _parse_html_from_parse_response(part_raw)
                    if part_html:
                        parsed_tbl = _parse_wiki_tables_from_html(part_html, query, max_chars=cap_chars)
                        if parsed_tbl:
                            return parsed_tbl
        except Exception:
            pass

    rem_full = t_deadline - time.monotonic()
    if rem_full <= 0.2:
        return ""
    url = (
        f"https://{host}/w/api.php"
        f"?action=parse&page={encoded_title}&prop=text&redirects=1&utf8=&format=json"
    )
    raw = _http_get_text(url, timeout=rem_full, max_bytes=800_000, user_agent=_APP_USER_AGENT)
    html_text = _parse_html_from_parse_response(raw)
    if not html_text:
        return ""
    return _parse_wiki_tables_from_html(html_text, query, max_chars=cap_chars)


def _fetch_targeted_wiki_passage(
    host: str,
    title: str,
    query: str,
    *,
    timeout: float = 2.0,
    max_chars: int = 1050,
) -> Tuple[str, str]:
    """
    Wikipedia maqolasining ichki bo'limlarini (`explaintext=1&exchars=14000`) o'qib,
    savol tayanchlariga eng aniq mos keluvchi 1–3 ta parchani (+ qisqa kirish gapini) ajratadi.
    """
    if not host or not title:
        return "", ""
    encoded_t = urllib.parse.quote(title)
    url = (
        f"https://{host}/w/api.php"
        f"?action=query&titles={encoded_t}&prop=extracts&explaintext=1"
        f"&redirects=1&utf8=&format=json"
    )
    raw = _http_get_text(url, timeout=timeout, max_bytes=180_000, user_agent=_APP_USER_AGENT)
    if not raw:
        return "", ""
    try:
        parsed = json.loads(raw)
        pages = (parsed.get("query") or {}).get("pages") or {}
        if not isinstance(pages, dict):
            return "", ""
        full_extract = ""
        for p in pages.values():
            if isinstance(p, dict) and p.get("extract"):
                full_extract = str(p.get("extract") or "")
                break
        if len(full_extract) < 1200 or "==" not in full_extract:
            return "", ""
        from session_web_cache import extract_relevant_passages_from_article
        return extract_relevant_passages_from_article(
            full_extract,
            query,
            article_title=title,
            max_chars=max_chars,
        )
    except Exception:
        return "", ""


def _search_wikipedia_api(
    query: str,
    *,
    lang: str = "uz",
    max_results: int = 2,
    timeout: float = DEFAULT_WEB_TIMEOUT_SEC,
) -> List[Dict[str, str]]:
    if lang == "en":
        host = "en.wikipedia.org"
        clean_terms = _build_english_fallback_query(query)
    elif lang == "ru":
        host = "ru.wikipedia.org"
        clean_terms = _build_russian_fallback_query(query)
    else:
        host = "uz.wikipedia.org"
        clean_terms = _build_uz_wiki_search_query(query)
    if not clean_terms:
        return []
    limit_n = max(1, min(max_results, 3))
    is_epithet_q = _is_epithet_or_nickname_query(query)
    use_quoted_phrase = (
        is_epithet_q
        and '"' not in clean_terms
        and 2 <= len(clean_terms.split()) <= 3
    )
    search_candidates = [f'"{clean_terms}"', clean_terms] if use_quoted_phrase else [clean_terms]
    data: Dict[str, Any] = {}
    for idx_cand, sr_expr in enumerate(search_candidates):
        encoded = urllib.parse.quote(sr_expr)
        # Bitta so'rovda ham qidiruv match-snippeti (`list=search`), ham birinchi 2-3 abzas (`exintro=1`) olinadi:
        # agar fakt/laqab maqolaning keyingi bo'limida uchrasa, `srsnippet` yo'qolmaydi!
        url = (
            f"https://{host}/w/api.php"
            f"?action=query&list=search&srsearch={encoded}&srlimit={limit_n}"
            f"&generator=search&gsrsearch={encoded}&gsrlimit={limit_n}"
            f"&prop=extracts&exintro=1&explaintext=1&exchars=950&utf8=&format=json"
        )
        raw = _http_get_text(url, timeout=timeout, max_bytes=180_000, user_agent=_APP_USER_AGENT)
        if not raw:
            continue
        try:
            parsed_d = json.loads(raw)
        except Exception:
            continue
        q_check = parsed_d.get("query") or {}
        if (isinstance(q_check.get("pages"), dict) and q_check.get("pages")) or q_check.get("search"):
            data = parsed_d
            break
        if idx_cand == 0 and len(search_candidates) > 1:
            continue
    if not data:
        return []

    query_obj = data.get("query") or {}
    out: List[Dict[str, str]] = []

    sr_by_pageid: Dict[int, str] = {}
    sr_by_title: Dict[str, str] = {}
    for sr_item in (query_obj.get("search") or []):
        if not isinstance(sr_item, dict):
            continue
        sr_snip = _clean_html_text(str(sr_item.get("snippet") or ""))[:260]
        if not sr_snip:
            continue
        pid_val = sr_item.get("pageid")
        if isinstance(pid_val, int):
            sr_by_pageid[pid_val] = sr_snip
        t_val = str(sr_item.get("title") or "").strip().lower()
        if t_val:
            sr_by_title[t_val] = sr_snip

    pages_obj = query_obj.get("pages")
    if isinstance(pages_obj, dict) and pages_obj:
        ordered_pages = sorted(
            (p for p in pages_obj.values() if isinstance(p, dict)),
            key=lambda p: int(p.get("index") or 999),
        )[:max_results]
        term_checks = [
            re.sub(r"[^a-z0-9\u0400-\u04ff']+", "", t.lower())
            for t in clean_terms.split()
            if len(t) >= 3
        ]
        targeted_fetches = 0
        for page in ordered_pages:
            title = str(page.get("title") or "").strip()
            if not title:
                continue
            extract_txt = _extract_wiki_intro_paragraphs(str(page.get("extract") or ""), max_paragraphs=3, max_chars=880)
            matched_section = ""
            pid_val = page.get("pageid")
            sr_snip = (
                sr_by_pageid.get(pid_val) if isinstance(pid_val, int) else None
            ) or sr_by_title.get(title.lower(), "")
            ext_low = extract_txt.lower()
            missing_core_term = any(tc and tc not in ext_low for tc in term_checks)

            # Maqola ichidan maqsadli parcha qidiruvi (Targeted In-Article Passage Retrieval):
            # Agar kirish abzasida (`exintro`) savol tayanchlaridan biri yetishmasa, maqolaning
            # ichki bo'limlaridan (`== Section ==`) aynan kerakli parchani tortib olamiz.
            if missing_core_term and targeted_fetches < 1 and len(term_checks) >= 2:
                targeted_fetches += 1
                try:
                    t_passage, t_sec = _fetch_targeted_wiki_passage(
                        host,
                        title,
                        query,
                        timeout=min(2.0, timeout),
                    )
                    if t_passage and len(t_passage) >= 80:
                        extract_txt = t_passage
                        sec_clean = str(t_sec or "").strip()
                        if sec_clean and re.fullmatch(r"\d{4}(?:[–-]\d{2,4})?", sec_clean) and sec_clean not in str(query or ""):
                            matched_section = ""
                        else:
                            matched_section = sec_clean
                        ext_low = extract_txt.lower()
                        missing_core_term = any(tc and tc not in ext_low for tc in term_checks)
                except Exception:
                    pass

            if sr_snip:
                if (not extract_txt) or (missing_core_term and sr_snip[:36].lower() not in ext_low):
                    concise_intro = (
                        extract_txt[:480].rstrip() + "..."
                        if len(extract_txt) > 485
                        else extract_txt
                    )
                    extract_txt = (
                        f"{concise_intro} [Mos parcha: {sr_snip}]" if concise_intro else sr_snip
                    ).strip()[:950]

            # Umumiy ko'p ma'noli (disambiguation) sahifalarni chiqarib tashlaymiz —
            # masalan, "Hayot Shamsiddinov" so'rovida "Hayot Gʻafforov" haqidagi chalg'ituvchi sahifa.
            ext_disambig_low = re.sub(r"[ʻ’‘`´ʼ]", "'", f"{title} {extract_txt}".lower())
            if any(marker in ext_disambig_low for marker in _DISAMBIGUATION_MARKERS):
                continue

            page_url = f"https://{host}/wiki/{urllib.parse.quote(title.replace(' ', '_'))}"
            hit_item: Dict[str, str] = {
                "title": title[:150],
                "url": page_url,
                "snippet": extract_txt,
                "source": host,
                "domain": host,
            }
            if matched_section:
                hit_item["section"] = matched_section[:100]
            out.append(hit_item)
        if out:
            return out

    # Eski `list=search` formati bilan to'liq moslik (test mocklari va zaxira uchun)
    hits = (query_obj.get("search") or [])[:max_results]
    for item in hits:
        title = str(item.get("title") or "").strip()
        snippet = _clean_html_text(str(item.get("snippet") or ""))[:260]
        if not title:
            continue
        item_disambig_low = re.sub(r"[ʻ’‘`´ʼ]", "'", f"{title} {snippet}".lower())
        if any(marker in item_disambig_low for marker in _DISAMBIGUATION_MARKERS):
            continue
        page_url = f"https://{host}/wiki/{urllib.parse.quote(title.replace(' ', '_'))}"
        out.append(
            {
                "title": title[:150],
                "url": page_url,
                "snippet": snippet,
                "source": host,
                "domain": host,
            }
        )
    return out


def _search_uz_wikipedia_api(query: str, max_results: int = 2, timeout: float = DEFAULT_WEB_TIMEOUT_SEC) -> List[Dict[str, str]]:
    return _search_wikipedia_api(query, lang="uz", max_results=max_results, timeout=timeout)


def _search_en_wikipedia_api(query: str, max_results: int = 2, timeout: float = DEFAULT_WEB_TIMEOUT_SEC) -> List[Dict[str, str]]:
    return _search_wikipedia_api(query, lang="en", max_results=max_results, timeout=timeout)


def _search_ru_wikipedia_api(query: str, max_results: int = 2, timeout: float = DEFAULT_WEB_TIMEOUT_SEC) -> List[Dict[str, str]]:
    return _search_wikipedia_api(query, lang="ru", max_results=max_results, timeout=timeout)


def format_web_context_block(
    results: List[Dict[str, Any]],
    *,
    max_chars: int = MAX_WEB_CONTEXT_CHARS,
) -> str:
    """
    Top 3-4 eng yangi va aniq jonli manbalarni `<web_context>...</web_context>`
    ko'rinishida <= 2000 belgi ichida ixcham formatlaydi (sarlavha, faktik mazmun va URL/manba).
    """
    if not results:
        return ""
    has_table_snip = any(bool(item.get("table_snippet")) for item in results if isinstance(item, dict))
    hard_limit = MAX_WEB_TABLE_CONTEXT_CHARS if has_table_snip else MAX_WEB_CONTEXT_CHARS
    safe_cap = max(200, min(int(max_chars or hard_limit), hard_limit))
    cue_line = (
        "[Tasdiqlangan jonli manbalar — aniq raqam, sana, ism va faktlarni faqat quyidagilardan ol; yo'q detalni to'qima]\n"
        if safe_cap >= 550
        else ""
    )
    header = "<web_context>\n" + cue_line
    footer = "\n</web_context>"
    inner_budget = safe_cap - len(header) - len(footer)

    picked = results[:4]
    # Har bir natijaning ixcham taxminiy hajmini oldindan hisoblaymiz, shunda
    # 100-belgili qisqa yangiliklar oldingi muhim Wikipedia manbasining byudjetini behuda kesmaydi.
    def _est_item_len(it: Dict[str, Any]) -> int:
        t_s = _sanitize_external_snippet(str(it.get("title") or ""))[:120]
        u_s = _sanitize_external_snippet(str(it.get("url") or ""))
        d_s = _sanitize_external_snippet(str(it.get("source") or _extract_domain(u_s) or "web"))[:50]
        sn_s = _sanitize_external_snippet(str(it.get("snippet") or ""))
        if len(t_s) >= 20 and sn_s.endswith(t_s) and len(sn_s) > len(t_s) + 4:
            sn_s = sn_s[: -len(t_s)].rstrip(" :—–-")
        u_tag = f" ({u_s[:95]})" if u_s and len(u_s) <= 95 else ""
        return len(f"- [{d_s}] {t_s}{u_tag}: ") + len(sn_s) + 1

    est_lengths = [_est_item_len(it) for it in picked]
    lines: List[str] = []
    used = 0
    for idx_item, item in enumerate(picked):
        title = _sanitize_external_snippet(str(item.get("title") or ""))[:120]
        raw_url = _sanitize_external_snippet(str(item.get("url") or ""))
        src = _sanitize_external_snippet(str(item.get("source") or _extract_domain(raw_url) or "web"))[:50]
        snippet = _sanitize_external_snippet(str(item.get("snippet") or ""))
        if len(title) >= 20 and snippet.endswith(title) and len(snippet) > len(title) + 4:
            snippet = snippet[: -len(title)].rstrip(" :—–-")
        url_tag = f" ({raw_url[:95]})" if raw_url and len(raw_url) <= 95 else ""
        prefix = f"- [{src}] {title}{url_tag}: "
        remain = inner_budget - used - (1 if lines else 0)
        if remain <= len(prefix) + 18:
            # Agar URL bilan sig'masa, ixcham domensiz prefixga o'tamiz
            prefix = f"- [{src}] {title}: "
            if remain <= len(prefix) + 18:
                break
        slots_left = max(1, len(picked) - idx_item)
        trailing_reserve = sum(min(est_lengths[j], 260) for j in range(idx_item + 1, len(picked)))
        available_after_reserve = max(220, remain - trailing_reserve)
        fair_slot_cap = max(220, (remain - max(0, slots_left - 1)) // slots_left)
        is_deep_wiki = " ... [" in snippet
        has_other_wiki = any(
            j != idx_item and "wikipedia.org" in str(picked[j].get("source") or picked[j].get("url") or "").lower()
            for j in range(len(picked))
        )
        if idx_item == 0 and safe_cap >= 1200:
            top_slot_max = 620 if (is_deep_wiki and has_other_wiki) else 980
        elif is_deep_wiki and idx_item <= 2 and safe_cap >= 1200:
            top_slot_max = 640 if has_other_wiki else 920
        elif safe_cap >= 1200 and len(snippet) >= 420:
            top_slot_max = min(980, available_after_reserve)
        else:
            top_slot_max = 580 if len(picked) <= 3 else 420
        item_budget = min(remain, max(fair_slot_cap, top_slot_max))
        max_snip_cap = top_slot_max if (idx_item == 0 and is_deep_wiki and has_other_wiki) else (900 if (idx_item == 0 or (is_deep_wiki and idx_item <= 2 and safe_cap >= 1200) or (safe_cap >= 1200 and len(snippet) >= 420)) else 560)
        snip_cap = max(16, min(max_snip_cap, item_budget - len(prefix)))
        if len(snippet) > snip_cap:
            snippet = _trim_to_clean_boundary(snippet, snip_cap)
        entry = (prefix + snippet).strip()
        lines.append(entry)
        used += len(entry) + (1 if len(lines) > 1 else 0)

        table_snip = _sanitize_external_snippet(str(item.get("table_snippet") or ""))[:1200]
        if table_snip and (inner_budget - used) >= 90:
            table_avail = min(1200, inner_budget - used - 3)
            if len(table_snip) > table_avail:
                table_snip = table_snip[: max(30, table_avail - 3)].rstrip() + "..."
            table_line = f"  {table_snip}"
            lines.append(table_line)
            used += len(table_line) + 1

    if not lines:
        return ""
    block = header + "\n".join(lines) + footer
    if len(block) > safe_cap:
        cut = safe_cap - len(footer) - 3
        block = block[: max(40, cut)].rstrip() + "..." + footer
    return block


def clear_web_search_ram_cache() -> None:
    """Vaqtinchalik RAM keshini (qidiruv + RSS + DNS) va circuit breaker holatini tozalaydi."""
    with _CACHE_LOCK:
        _RAM_CACHE.clear()
    with _RSS_CACHE_LOCK:
        _RSS_FEED_CACHE.clear()
    with _DNS_CACHE_LOCK:
        _DNS_SAFE_HOST_CACHE.clear()
    reset_web_search_circuit_breaker()


def _domain_matches(dom: str, candidate: str) -> bool:
    return bool(dom and (dom == candidate or dom.endswith("." + candidate)))


_DISAMBIGUATION_MARKERS: Tuple[str, ...] = (
    "boshqa kishilar haqida ham maqolalar mavjud",
    "boshqa ma'nolari uchun",
    "bir necha ma'noni anglatishi mumkin",
    "ko'p ma'noli",
    "may refer to:",
    "disambiguation",
    "значения",
    "многозначный",
    "несколько значений",
)
_YEAR_IN_TEXT_RE = re.compile(r"\b((?:1[0-9]{3}|20[0-3]\d))\b")


def _extract_relevance_tokens(query: str) -> List[str]:
    if not query:
        return []
    lat_q = _normalize_uz_search_typos(_cyrillic_to_latin(query))
    combined = f"{_clean_search_query_terms(lat_q)} {_build_english_fallback_query(lat_q)}"
    norm = re.sub(r"[ʻ’‘`´ʼ]", "'", combined.lower())
    raw = re.findall(r"[a-z0-9']{2,}", norm)
    tokens: List[str] = []
    seen: set[str] = set()
    for t in raw:
        root = _strip_uz_case_suffix_preserve_root(t).lower()
        if root in _GENERIC_NEWS_STOPWORDS or len(root) < 2:
            continue
        stem = root[:6] if len(root) > 6 and not root.isdigit() else root
        if stem not in seen:
            seen.add(stem)
            tokens.append(stem)
    return tokens[:14]


def _score_result_relevance(
    item: Dict[str, Any],
    query_tokens: List[str],
    *,
    requested_years: Tuple[str, ...] = (),
    query_raw: str = "",
) -> Tuple[int, int]:
    """
    Natijaning savol kalit so'zlariga va so'ralgan yilga mosligini baholaydi (lotin + kirill).
    Qaytish: `(penalty_bucket, negative_overlap_score)` — kichikroq qiymat yuqoriroq turadi.
    """
    title_low = re.sub(r"[ʻ’‘`´ʼ]", "'", _cyrillic_to_latin(str(item.get("title") or "")).lower())
    snip_low = re.sub(r"[ʻ’‘`´ʼ]", "'", _cyrillic_to_latin(str(item.get("snippet") or "")).lower())
    combined_txt = f"{title_low} {snip_low} {item.get('pub_date') or ''}"
    is_disambig = 1 if any(m in snip_low for m in _DISAMBIGUATION_MARKERS) else 0

    year_penalty = 0
    year_bonus = 0
    if requested_years:
        mentioned_years = set(_YEAR_IN_TEXT_RE.findall(combined_txt))
        if any(ry in mentioned_years for ry in requested_years):
            year_bonus = 3
        elif mentioned_years:
            # Zamonaviy yil (>=2015) yoki tarixiy davr (>120 yil farq) mos kelmasa pastga tushiramiz
            has_recent_req = any(int(ry) >= 2015 for ry in requested_years if ry.isdigit())
            if has_recent_req:
                year_penalty = 1
            else:
                req_nums = [int(ry) for ry in requested_years if ry.isdigit()]
                men_nums = [int(my) for my in mentioned_years if my.isdigit()]
                if req_nums and men_nums and min(abs(rn - mn) for rn in req_nums for mn in men_nums) > 120:
                    year_penalty = 1

    # Ko'cha/prospekt so'rovlarida shaxs biografiyasi ("Amir Temur") yoki bog'/maydon ("Сквер") ni chetlatish
    place_penalty = 0
    place_bonus = 0
    q_norm_raw = re.sub(r"[ʻ’‘`´ʼ]", "'", _cyrillic_to_latin(query_raw or "").lower())
    if q_norm_raw and re.search(r"\b(?:shoh\s+ko'?cha\w*|ko'?cha\w*|kocha\w*|prospekt\w*|avenue|street)\b", q_norm_raw):
        orig_blob = f"{str(item.get('title') or '').lower()} {str(item.get('snippet') or '').lower()}"
        has_street_cue = bool(
            re.search(
                r"(?:ko'cha|koʻcha|prospekt|avenue|street|улиц|проспект)",
                orig_blob,
            )
            or re.search(r"(?:ko'cha|kocha|prospekt|avenue|street)", combined_txt)
        )
        if has_street_cue:
            place_bonus = 6
        else:
            place_penalty = 1

    if not query_tokens:
        return (is_disambig + year_penalty + place_penalty, -(year_bonus + place_bonus))
    title_hits = sum(2 for tok in query_tokens if tok in title_low)
    snip_hits = sum(1 for tok in query_tokens if tok in snip_low)
    phrase_bonus = 0
    epithet_bonus = 0
    if query_raw and _is_epithet_or_nickname_query(query_raw):
        en_phrase = _build_english_fallback_query(query_raw).lower().strip()
        uz_phrase = _build_uz_wiki_search_query(query_raw).lower().strip()
        cand_phrases = [p for p in (en_phrase, uz_phrase) if p and len(p.split()) >= 2]
        if any(p in title_low or p in snip_low for p in cand_phrases):
            phrase_bonus = 6
        raw_snip_and_title = f"{str(item.get('title') or '')} {str(item.get('snippet') or '')}"
        if _NICKNAME_CONTEXT_SNIPPET_RE.search(raw_snip_and_title):
            epithet_bonus = 6
    deep_bonus = (4 if " ... [" in str(item.get("snippet") or "") else 0) + (3 if item.get("table_snippet") else 0)
    controversy_penalty = 2 if ("concerns and controversies" in title_low) else 0
    total = title_hits + snip_hits + year_bonus + deep_bonus + place_bonus + phrase_bonus + epithet_bonus - controversy_penalty
    offtopic = 0 if (title_hits + snip_hits + phrase_bonus + epithet_bonus) > 0 else 1
    return (is_disambig + offtopic + year_penalty + place_penalty, -total)


def _rank_and_dedupe_results(
    items: List[Dict[str, Any]],
    max_results: int = 4,
    *,
    prefer_encyclopedia: bool = False,
    query: str = "",
) -> List[Dict[str, Any]]:
    seen_urls: set[str] = set()
    seen_title_sigs: set[str] = set()
    query_tokens = _extract_relevance_tokens(query)
    requested_years = tuple(dict.fromkeys(_YEAR_IN_TEXT_RE.findall(query or "")))
    requested_sites = extract_requested_news_sites(query)
    q_lat_low = re.sub(r"[ʻ’‘`´ʼ]", "'", _cyrillic_to_latin(query or "").lower())
    wants_fresh = bool(
        is_explicit_news_search_query(query)
        or any(
            w in q_lat_low
            for w in ("bugun", "kecha", "so'nggi", "songgi", "oxirgi", "yangilik", "xabar", "ob-havo", "kurs", "narxi")
        )
    )
    now_ts = time.time()

    scored: List[Tuple[int, int, int, int, float, int, Dict[str, Any]]] = []
    wiki_domains = ("uz.wikipedia.org", "en.wikipedia.org", "ru.wikipedia.org")
    social_noise_domains = ("facebook.com", "instagram.com", "tiktok.com", "x.com", "twitter.com", "threads.net")
    for idx, item in enumerate(items):
        u = str(item.get("url") or "").strip()
        if not u or u in seen_urls:
            continue
        title_sig = re.sub(r"[^a-z0-9]+", "", _cyrillic_to_latin(str(item.get("title") or "")).lower())[:52]
        if title_sig and len(title_sig) >= 14 and title_sig in seen_title_sigs:
            continue
        seen_urls.add(u)
        if title_sig and len(title_sig) >= 14:
            seen_title_sigs.add(title_sig)

        dom = str(item.get("domain") or item.get("source") or _extract_domain(u) or "").lower()
        is_wiki_item = any(_domain_matches(dom, wd) for wd in wiki_domains)
        if any(_domain_matches(dom, od) for od in _OFFICIAL_STRUCTURED_DOMAINS):
            tier = -1
        elif requested_sites and any(_domain_matches(dom, rs) for rs in requested_sites):
            tier = -1
        elif prefer_encyclopedia and is_wiki_item:
            tier = 0
        elif any(_domain_matches(dom, td) for td in TRUSTED_NEWS_DOMAINS):
            tier = 1 if prefer_encyclopedia else 0
        elif any(_domain_matches(dom, td) for td in _TRUSTED_SECONDARY_DOMAINS):
            tier = 2 if (wants_fresh and not prefer_encyclopedia and is_wiki_item) else 1
        elif any(_domain_matches(dom, sd) for sd in social_noise_domains):
            tier = 3
        else:
            tier = 2

        is_zero_overlap_offtopic = False
        if tier == -1:
            rel_penalty, neg_overlap = (0, -25)
        elif wants_fresh and not prefer_encyclopedia and not _extract_news_topic_tokens(query):
            # Umumiy kunlik yangiliklarda mavzu kalit so'zi yo'q -> barcha ishonchli yangiliklar teng qatnashadi
            rel_penalty, neg_overlap = (1 if is_wiki_item else 0, 0)
        else:
            rel_penalty, neg_overlap = _score_result_relevance(
                item,
                query_tokens,
                requested_years=requested_years,
                query_raw=query,
            )
            if query_tokens and neg_overlap >= 0 and rel_penalty > 0:
                is_zero_overlap_offtopic = True
            if tier == 3 and rel_penalty == 0:
                neg_overlap += 3

        if is_zero_overlap_offtopic:
            continue

        pub_ts = float(item.get("pub_ts") or 0.0)
        fresh_rank = 0
        if wants_fresh:
            if pub_ts > 0:
                age_days = max(0.0, (now_ts - pub_ts) / 86400.0)
                if age_days <= 3.0:
                    fresh_rank = 0
                elif age_days <= 14.0:
                    fresh_rank = 1
                elif age_days <= 60.0:
                    fresh_rank = 2
                elif age_days <= 365.0:
                    fresh_rank = 3
                else:
                    fresh_rank = 4
            elif is_wiki_item:
                fresh_rank = 4 if not prefer_encyclopedia else (0 if ("wikipedia" in q_lat_low or "vikipediya" in q_lat_low) else 2)

        scored.append((rel_penalty, fresh_rank, neg_overlap if query_tokens or tier == -1 else 0, tier, -pub_ts, idx, item))

    scored.sort(key=lambda t: (t[0], t[1], t[2], t[3], t[4], t[5]))
    safe_limit = max(1, min(int(max_results or 4), 4))
    has_strong = any(t[0] == 0 for t in scored)
    candidates = [t[6] for t in scored if t[0] == 0] if has_strong else [t[6] for t in scored]

    # Ko'p manbali kunlik yangiliklarda bitta saytdan 4 ta emas, xilma-xil ishonchli manbalardan yig'ish
    if wants_fresh and not prefer_encyclopedia and not requested_sites and len(candidates) > safe_limit:
        diverse: List[Dict[str, Any]] = []
        overflow: List[Dict[str, Any]] = []
        seen_doms: Dict[str, int] = {}
        for c_item in candidates:
            c_dom = str(c_item.get("domain") or c_item.get("source") or "").lower()
            cnt = seen_doms.get(c_dom, 0)
            if cnt < 1 and len(diverse) < safe_limit:
                seen_doms[c_dom] = cnt + 1
                diverse.append(c_item)
            else:
                overflow.append(c_item)
        for c_item in overflow:
            if len(diverse) >= safe_limit:
                break
            diverse.append(c_item)
        return diverse[:safe_limit]

    # Anti-Wikipedia monopoliyasi: agar foydalanuvchi ataylab `wikipedia.org` so'ramagan bo'lsa va
    # tegishli non-Wikipedia veb manbalar ham mavjud bo'lsa, Wikipedia ulushini cheklab (<= safe_limit // 2),
    # boshqa mustaqil manbalarga ham albatta o'rin ajratamiz.
    explicit_wiki_req = "wikipedia.org" in q_lat_low or "vikipediya" in q_lat_low or "wikipedia" in q_lat_low
    if safe_limit >= 3 and not explicit_wiki_req and not requested_sites and len(candidates) > safe_limit:
        def _is_wiki_cand(it: Dict[str, Any]) -> bool:
            cd = str(it.get("domain") or it.get("source") or _extract_domain(str(it.get("url") or "")) or "").lower()
            return any(_domain_matches(cd, wd) for wd in wiki_domains)

        has_wiki_c = any(_is_wiki_cand(c) for c in candidates)
        has_non_wiki_c = any(not _is_wiki_cand(c) for c in candidates)
        if has_wiki_c and has_non_wiki_c:
            max_wiki_slots = max(1, safe_limit // 2)
            balanced: List[Dict[str, Any]] = []
            wiki_overflow: List[Dict[str, Any]] = []
            wiki_used = 0
            non_wiki_doms: Dict[str, int] = {}
            for c_item in candidates:
                if len(balanced) >= safe_limit:
                    break
                if _is_wiki_cand(c_item):
                    if wiki_used < max_wiki_slots:
                        balanced.append(c_item)
                        wiki_used += 1
                    else:
                        wiki_overflow.append(c_item)
                else:
                    c_dom = str(c_item.get("domain") or c_item.get("source") or "").lower()
                    if non_wiki_doms.get(c_dom, 0) < 2:
                        non_wiki_doms[c_dom] = non_wiki_doms.get(c_dom, 0) + 1
                        balanced.append(c_item)
                    else:
                        wiki_overflow.append(c_item)
            for c_item in wiki_overflow:
                if len(balanced) >= safe_limit:
                    break
                balanced.append(c_item)
            return balanced[:safe_limit]

    return candidates[:safe_limit]


_FRESH_INTENT_RE = re.compile(
    r"\b(?:bugun|kecha|ertaga|hozir|so'?nggi|songgi|oxirgi|yangilik|2026|2027|today|latest|now)\b"
)
_QUOTE_NORM_RE = re.compile(r"[ʻ’‘`´ʼ]")
_GNEWS_LOCALES: Dict[str, Dict[str, str]] = {
    "uz": {"hl": "uz", "gl": "UZ", "ceid": "UZ:uz"},
    "en": {"hl": "en", "gl": "US", "ceid": "US:en"},
    "ru": {"hl": "ru", "gl": "RU", "ceid": "RU:ru"},
}


def _is_fresh_intent(query: str) -> bool:
    q_low = _QUOTE_NORM_RE.sub("'", _cyrillic_to_latin(query).lower())
    return bool(_FRESH_INTENT_RE.search(q_low))


def _has_non_wiki_hit(hits: Sequence[Dict[str, Any]]) -> bool:
    return any(str(h.get("source") or "") not in _WIKIMEDIA_HOSTS for h in hits)


def _gnews_task(
    query: str,
    *,
    locale: str = "uz",
    max_results: int = 4,
    timeout: float = 2.0,
    recent_days: Optional[int] = None,
    use_top_headlines: bool = False,
    topic: Optional[str] = None,
    site_filter: Optional[str] = None,
) -> SearchTask:
    kw: Dict[str, Any] = {
        "max_results": max_results,
        "timeout": timeout,
        **_GNEWS_LOCALES[locale],
    }
    if use_top_headlines:
        kw["use_top_headlines"] = True
    else:
        kw["recent_days"] = recent_days
    if topic:
        kw["topic"] = topic
    if site_filter:
        kw["site_filter"] = site_filter
    return SearchTask(f"google_news_{locale}", _search_google_news_rss, (query,), kw)


def _structured_wave1(ctx: SearchStrategyContext) -> Tuple[List[SearchTask], float]:
    tasks: List[SearchTask] = []
    if ctx.is_currency_q:
        tasks.append(SearchTask("cbu_currency", _fetch_cbu_currency_rates, (ctx.clean_q,), {"timeout": min(2.2, ctx.rem)}))
    if ctx.is_weather_q:
        tasks.append(SearchTask("open_meteo", _fetch_open_meteo_weather, (ctx.clean_q,), {"timeout": min(1.8, ctx.rem)}))
    if ctx.is_crypto_q:
        tasks.append(SearchTask("coingecko", _fetch_coingecko_crypto_prices, (ctx.clean_q,), {"timeout": min(2.2, ctx.rem)}))
    tasks.append(
        _gnews_task(
            ctx.clean_q,
            locale="en" if ctx.is_crypto_q else "uz",
            max_results=2,
            timeout=min(1.8, ctx.rem),
            recent_days=7 if ctx.is_crypto_q else None,
        )
    )
    return tasks, ctx.rem


def _requested_site_wave1(ctx: SearchStrategyContext) -> Tuple[List[SearchTask], float]:
    site_topic_tokens = _extract_news_topic_tokens(ctx.clean_q)
    tasks: List[SearchTask] = []
    if any(s in _SITE_DIRECT_RSS_MAP for s in ctx.requested_sites):
        tasks.append(
            SearchTask(
                "requested_site_rss",
                _search_requested_site_news,
                (list(ctx.requested_sites), ctx.clean_q),
                {"max_results": ctx.max_results + 2, "timeout": min(2.2, ctx.rem)},
            )
        )
    site_q = strip_requested_news_site_mentions(ctx.clean_q) if site_topic_tokens else ""
    for req_dom in ctx.requested_sites[:2]:
        is_intl_site = req_dom not in TRUSTED_UZ_DOMAINS
        tasks.append(
            _gnews_task(
                site_q,
                locale="en" if is_intl_site else "uz",
                max_results=ctx.max_results + 1,
                timeout=min(2.0, ctx.rem),
                recent_days=14 if is_intl_site else None,
                site_filter=req_dom,
            )
        )
    return tasks, ctx.rem


def _explicit_news_wave1(ctx: SearchStrategyContext) -> Tuple[List[SearchTask], float]:
    news_topics = _extract_news_topic_tokens(ctx.clean_q)
    gnews_topic = _detect_google_news_topic(ctx.clean_q)
    wants_world = bool(ctx.is_global_topic or gnews_topic == "WORLD")
    is_category_only = bool(
        gnews_topic in ("TECHNOLOGY", "SPORTS", "BUSINESS", "SCIENCE") and len(news_topics) <= 2
    )
    t_rss = min(2.2, ctx.rem)
    t_gn = min(2.0, ctx.rem)
    if not news_topics:
        if wants_world:
            return [
                SearchTask("world_news_rss", _search_world_news_rss, (ctx.clean_q,), {"max_results": ctx.max_results + 3, "timeout": t_rss}),
                _gnews_task(ctx.clean_q, locale="en", max_results=ctx.max_results + 2, timeout=t_gn, use_top_headlines=True, topic="WORLD"),
                _gnews_task(ctx.clean_q, locale="uz", max_results=ctx.max_results + 1, timeout=t_gn, use_top_headlines=True),
                _gnews_task(ctx.clean_q, locale="ru", max_results=ctx.max_results, timeout=t_gn, use_top_headlines=True, topic="WORLD"),
            ], ctx.rem
        return [
            SearchTask("uz_oav_rss", _search_uz_oav_rss, (ctx.clean_q,), {"max_results": ctx.max_results + 3, "timeout": t_rss}),
            _gnews_task(ctx.clean_q, locale="uz", max_results=ctx.max_results + 2, timeout=t_gn, use_top_headlines=True),
            SearchTask(
                "bbc_uzbek_rss",
                _search_rss_feeds_pool,
                (ctx.clean_q, (("bbc.com", "https://feeds.bbci.co.uk/uzbek/rss.xml"),)),
                {"max_results": 2, "timeout": min(1.8, ctx.rem)},
            ),
            SearchTask("world_news_rss", _search_world_news_rss, (ctx.clean_q,), {"max_results": 2, "timeout": min(1.9, ctx.rem)}),
        ], ctx.rem
    if is_category_only and gnews_topic:
        return [
            _gnews_task(ctx.clean_q, locale="en", max_results=ctx.max_results + 2, timeout=t_gn, use_top_headlines=True, topic=gnews_topic),
            _gnews_task(ctx.clean_q, locale="ru", max_results=ctx.max_results, timeout=t_gn, use_top_headlines=True, topic=gnews_topic),
            _gnews_task(ctx.clean_q, locale="uz", max_results=ctx.max_results, timeout=t_gn, recent_days=None),
            SearchTask("uz_oav_rss", _search_uz_oav_rss, (ctx.clean_q,), {"max_results": ctx.max_results, "timeout": t_gn}),
            SearchTask("world_news_rss", _search_world_news_rss, (ctx.clean_q,), {"max_results": ctx.max_results, "timeout": t_gn}),
        ], ctx.rem
    tasks: List[SearchTask] = [
        _gnews_task(ctx.clean_q, locale="en", max_results=ctx.max_results + 2, timeout=t_gn, recent_days=14),
        _gnews_task(ctx.clean_q, locale="uz", max_results=ctx.max_results + 2, timeout=t_gn, recent_days=None),
        _gnews_task(ctx.clean_q, locale="ru", max_results=ctx.max_results, timeout=t_gn, recent_days=14),
        SearchTask("bing_news_rss", _search_bing_news_rss, (ctx.clean_q,), {"max_results": ctx.max_results + 1, "timeout": t_gn}),
        SearchTask("uz_oav_rss", _search_uz_oav_rss, (ctx.clean_q,), {"max_results": ctx.max_results, "timeout": t_gn}),
        SearchTask("world_news_rss", _search_world_news_rss, (ctx.clean_q,), {"max_results": ctx.max_results, "timeout": t_gn}),
    ]
    if ctx.has_configured_apis:
        tasks.append(SearchTask("configured_api", _search_configured_web_apis, (ctx.clean_q,), {"max_results": ctx.max_results, "timeout": t_gn}))
    return tasks, ctx.rem


def _explicit_news_wave2(ctx: SearchStrategyContext, hits: Sequence[Dict[str, Any]], rem: float) -> List[SearchTask]:
    if hits or rem <= 0.35:
        return []
    relaxed_q = _extract_relaxed_entity_query(ctx.clean_q)
    fb_q = relaxed_q or ctx.clean_q
    ddg_q = _build_english_fallback_query(fb_q) or _clean_search_query_terms(fb_q)
    tasks: List[SearchTask] = [
        _gnews_task(fb_q, locale="en", max_results=ctx.max_results + 1, timeout=min(1.3, rem)),
        _gnews_task(fb_q, locale="uz", max_results=ctx.max_results + 1, timeout=min(1.3, rem)),
        SearchTask("bing_news_rss", _search_bing_news_rss, (fb_q,), {"max_results": ctx.max_results + 1, "timeout": min(1.3, rem)}),
        SearchTask("duckduckgo_lite", _search_duckduckgo_lite, (ddg_q,), {"max_results": 3, "timeout": min(1.2, rem)}),
    ]
    if relaxed_q:
        tasks.append(SearchTask("en_wikipedia", _search_en_wikipedia_api, (relaxed_q,), {"max_results": 2, "timeout": min(1.2, rem)}))
        tasks.append(SearchTask("uz_wikipedia", _search_uz_wikipedia_api, (relaxed_q,), {"max_results": 2, "timeout": min(1.2, rem)}))
    return tasks


def _uz_news_wave1(ctx: SearchStrategyContext) -> Tuple[List[SearchTask], float]:
    if not _extract_news_topic_tokens(ctx.clean_q):
        return [
            SearchTask("uz_oav_rss", _search_uz_oav_rss, (ctx.clean_q,), {"max_results": ctx.max_results, "timeout": min(2.0, ctx.rem)}),
            _gnews_task(ctx.clean_q, locale="uz", max_results=ctx.max_results + 2, timeout=min(1.8, ctx.rem), use_top_headlines=True),
        ], ctx.rem
    t_uz = min(1.8, ctx.rem)
    tasks: List[SearchTask] = [
        _gnews_task(ctx.clean_q, locale="uz", max_results=ctx.max_results + 2, timeout=t_uz),
        SearchTask("bing_news_rss", _search_bing_news_rss, (ctx.clean_q,), {"max_results": ctx.max_results, "timeout": t_uz}),
        SearchTask("uz_oav_rss", _search_uz_oav_rss, (ctx.clean_q,), {"max_results": ctx.max_results, "timeout": t_uz}),
        SearchTask("uz_wikipedia", _search_uz_wikipedia_api, (ctx.clean_q,), {"max_results": 2, "timeout": min(1.4, ctx.rem)}),
    ]
    if ctx.has_configured_apis:
        tasks.append(SearchTask("configured_api", _search_configured_web_apis, (ctx.clean_q,), {"max_results": ctx.max_results, "timeout": t_uz}))
    if ctx.is_cyrillic_q:
        tasks.append(SearchTask("ru_wikipedia", _search_ru_wikipedia_api, (ctx.clean_q,), {"max_results": 2, "timeout": min(1.4, ctx.rem)}))
    return tasks, ctx.rem


def _uz_news_wave2(ctx: SearchStrategyContext, hits: Sequence[Dict[str, Any]], rem: float) -> List[SearchTask]:
    if hits or rem <= 0.35:
        return []
    relaxed_q = _extract_relaxed_entity_query(ctx.clean_q)
    fb_q = relaxed_q or ctx.clean_q
    t_fb = min(1.2, rem)
    tasks: List[SearchTask] = [
        SearchTask("en_wikipedia", _search_en_wikipedia_api, (fb_q,), {"max_results": 2, "timeout": t_fb}),
        SearchTask("ru_wikipedia", _search_ru_wikipedia_api, (fb_q,), {"max_results": 2, "timeout": t_fb}),
        _gnews_task(fb_q, locale="en", max_results=3, timeout=t_fb),
        SearchTask("bing_news_rss", _search_bing_news_rss, (fb_q,), {"max_results": 3, "timeout": t_fb}),
        SearchTask("duckduckgo_lite", _search_duckduckgo_lite, (_clean_search_query_terms(fb_q),), {"max_results": 2, "timeout": t_fb}),
    ]
    if relaxed_q:
        tasks.append(_gnews_task(relaxed_q, locale="uz", max_results=3, timeout=t_fb))
    return tasks


def _global_topic_wave1(ctx: SearchStrategyContext) -> Tuple[List[SearchTask], float]:
    wave_cap = (
        min(2.3, ctx.rem * 0.72)
        if (_needs_deep_wiki_sections(ctx.clean_q) or _needs_wiki_tables(ctx.clean_q)) and ctx.rem >= 1.5
        else min(2.2, ctx.rem * 0.68)
    )
    en_q = _build_english_fallback_query(ctx.clean_q)
    ddg_q = en_q or _clean_search_query_terms(ctx.clean_q)
    en_wiki_q = en_q or ctx.clean_q
    wants_fresh = _is_fresh_intent(ctx.clean_q)
    relaxed_q = _extract_relaxed_entity_query(ctx.clean_q)
    bing_q = relaxed_q if (wants_fresh and relaxed_q) else (en_q or ctx.clean_q)
    tasks: List[SearchTask] = [
        SearchTask("uz_wikipedia", _search_uz_wikipedia_api, (ctx.clean_q,), {"max_results": 2, "timeout": min(2.2, wave_cap)}),
        _gnews_task(ctx.clean_q, locale="uz", max_results=3, timeout=min(1.8, wave_cap)),
        SearchTask("en_wikipedia", _search_en_wikipedia_api, (en_wiki_q,), {"max_results": 2, "timeout": min(2.2, wave_cap)}),
        _gnews_task(en_wiki_q, locale="en", max_results=3, timeout=min(1.8, wave_cap)),
        SearchTask("bing_news_rss", _search_bing_news_rss, (bing_q,), {"max_results": 3, "timeout": min(1.8, wave_cap)}),
        SearchTask("duckduckgo_lite", _search_duckduckgo_lite, (ddg_q,), {"max_results": 3, "timeout": min(1.8, wave_cap)}),
    ]
    if ctx.has_configured_apis:
        tasks.append(SearchTask("configured_api", _search_configured_web_apis, (ctx.clean_q,), {"max_results": 3, "timeout": min(1.6, wave_cap)}))
    if ctx.is_cyrillic_q:
        tasks.append(SearchTask("ru_wikipedia", _search_ru_wikipedia_api, (ctx.clean_q,), {"max_results": 2, "timeout": min(1.5, wave_cap)}))
    return tasks, wave_cap


def _global_topic_wave2(ctx: SearchStrategyContext, hits: Sequence[Dict[str, Any]], rem: float) -> List[SearchTask]:
    wants_fresh = _is_fresh_intent(ctx.clean_q)
    if (hits and not (wants_fresh and not _has_non_wiki_hit(hits))) or rem <= 0.35:
        return []
    relaxed_q = _extract_relaxed_entity_query(ctx.clean_q)
    if not relaxed_q:
        return []
    t_fb = min(1.5, rem)
    tasks: List[SearchTask] = [
        _gnews_task(relaxed_q, locale="uz", max_results=4, timeout=t_fb),
        _gnews_task(relaxed_q, locale="en", max_results=4, timeout=t_fb),
        SearchTask("bing_news_rss", _search_bing_news_rss, (relaxed_q,), {"max_results": 4, "timeout": t_fb}),
    ]
    if not hits:
        tasks.append(SearchTask("uz_wikipedia", _search_uz_wikipedia_api, (relaxed_q,), {"max_results": 2, "timeout": min(1.4, rem)}))
        tasks.append(SearchTask("en_wikipedia", _search_en_wikipedia_api, (relaxed_q,), {"max_results": 2, "timeout": min(1.4, rem)}))
    if ctx.has_configured_apis:
        tasks.append(SearchTask("configured_api", _search_configured_web_apis, (relaxed_q,), {"max_results": 3, "timeout": t_fb}))
    return tasks


def _general_wave1(ctx: SearchStrategyContext) -> Tuple[List[SearchTask], float]:
    wave1_cap = (
        min(2.4, ctx.rem * 0.72)
        if (_needs_deep_wiki_sections(ctx.clean_q) or _needs_wiki_tables(ctx.clean_q)) and ctx.rem >= 1.5
        else min(2.2, ctx.rem)
    )
    en_q = _build_english_fallback_query(ctx.clean_q)
    ddg_q = en_q or _clean_search_query_terms(ctx.clean_q)
    en_wiki_q = en_q or ctx.clean_q
    tasks: List[SearchTask] = [
        SearchTask("uz_wikipedia", _search_uz_wikipedia_api, (ctx.clean_q,), {"max_results": 2, "timeout": wave1_cap}),
        SearchTask("en_wikipedia", _search_en_wikipedia_api, (en_wiki_q,), {"max_results": 2, "timeout": wave1_cap}),
        SearchTask("ru_wikipedia", _search_ru_wikipedia_api, (ctx.clean_q,), {"max_results": 2, "timeout": wave1_cap}),
        SearchTask("duckduckgo_lite", _search_duckduckgo_lite, (ddg_q,), {"max_results": 3, "timeout": wave1_cap}),
        _gnews_task(ctx.clean_q, locale="uz", max_results=2, timeout=wave1_cap),
    ]
    if ctx.has_configured_apis:
        tasks.append(SearchTask("configured_api", _search_configured_web_apis, (ctx.clean_q,), {"max_results": 3, "timeout": wave1_cap}))
    for sub_q in _extract_comparison_subqueries(ctx.clean_q, max_items=2):
        tasks.append(SearchTask("uz_wikipedia", _search_uz_wikipedia_api, (sub_q,), {"max_results": 1, "timeout": wave1_cap}))
        tasks.append(SearchTask("en_wikipedia", _search_en_wikipedia_api, (sub_q,), {"max_results": 1, "timeout": wave1_cap}))
        tasks.append(SearchTask("ru_wikipedia", _search_ru_wikipedia_api, (sub_q,), {"max_results": 1, "timeout": wave1_cap}))
    return tasks, wave1_cap


def _general_wave2(ctx: SearchStrategyContext, hits: Sequence[Dict[str, Any]], rem: float) -> List[SearchTask]:
    wants_fresh = _is_fresh_intent(ctx.clean_q)
    if (hits and not (wants_fresh and not _has_non_wiki_hit(hits))) or rem <= 0.3:
        return []
    relaxed_q = _extract_relaxed_entity_query(ctx.clean_q)
    fb_q = relaxed_q or ctx.clean_q
    tasks: List[SearchTask] = [
        _gnews_task(fb_q, locale="en", max_results=3, timeout=min(1.3, rem)),
        SearchTask("bing_news_rss", _search_bing_news_rss, (fb_q,), {"max_results": 3, "timeout": min(1.3, rem)}),
        SearchTask("duckduckgo_lite", _search_duckduckgo_lite, (_clean_search_query_terms(fb_q),), {"max_results": 3, "timeout": min(1.2, rem)}),
    ]
    if relaxed_q:
        tasks.append(_gnews_task(relaxed_q, locale="uz", max_results=3, timeout=min(1.3, rem)))
        if not hits:
            tasks.append(SearchTask("uz_wikipedia", _search_uz_wikipedia_api, (relaxed_q,), {"max_results": 2, "timeout": min(1.2, rem)}))
            tasks.append(SearchTask("en_wikipedia", _search_en_wikipedia_api, (relaxed_q,), {"max_results": 2, "timeout": min(1.2, rem)}))
    return tasks


def _build_search_strategies() -> Tuple[SearchStrategy, ...]:
    return (
        SearchStrategy(
            name="structured_realtime",
            matches=lambda c: c.is_currency_q or c.is_weather_q or c.is_crypto_q,
            build_wave1=_structured_wave1,
        ),
        SearchStrategy(
            name="requested_site_news",
            matches=lambda c: bool(c.requested_sites),
            build_wave1=_requested_site_wave1,
        ),
        SearchStrategy(
            name="explicit_news",
            matches=lambda c: c.is_explicit_news_q,
            build_wave1=_explicit_news_wave1,
            build_wave2=_explicit_news_wave2,
        ),
        SearchStrategy(
            name="uz_news_or_law",
            matches=lambda c: c.use_uz_news_filter,
            build_wave1=_uz_news_wave1,
            build_wave2=_uz_news_wave2,
        ),
        SearchStrategy(
            name="global_topic",
            matches=lambda c: c.is_global_topic,
            build_wave1=_global_topic_wave1,
            build_wave2=_global_topic_wave2,
        ),
        SearchStrategy(
            name="general_encyclopedia",
            matches=lambda _c: True,
            build_wave1=_general_wave1,
            build_wave2=_general_wave2,
        ),
    )


SEARCH_STRATEGIES: Tuple[SearchStrategy, ...] = _build_search_strategies()


def live_web_search(
    query: str,
    *,
    max_results: int = 4,
    timeout: float = DEFAULT_WEB_TIMEOUT_SEC,
    prefer_uz_sites: bool = True,
    fetch_fn: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Jonli internet qidiruvini parallel va ko'p manbali aniqlik bilan bajaradi:
    - Valyuta kursida rasmiy `cbu.uz` JSON API, ob-havoda rasmiy `api.open-meteo.com` ishlaydi.
    - Aniq OAV sayti (`kun.uzdan`, `gazeta.uz dan`, `bbc dan`) yoki jonli yangiliklarda (jahon/mahalliy/mavzu)
      to'g'ridan-to'g'ri xalqaro va mahalliy OAV RSS + Google News Top/Topic/Search ishlaydi (Wikipedia aralashmaydi).
    - Ensiklopedik va tarixiy savollarda `uz/en/ru.wikipedia.org` (+ chuqur bo'limlar va `wikitable`) ishlaydi.
    - HECH QACHON `offline_rag.db` ga yozmaydi (`persisted=False`).
    """
    clean_q = re.sub(r"\s+", " ", (query or "").strip())
    if len(clean_q) < 4:
        return {
            "ok": False,
            "query": clean_q,
            "cached": False,
            "persisted": False,
            "circuit_open": False,
            "timed_out": False,
            "network_failed": False,
            "warning": "",
            "results": [],
            "web_context": "",
        }

    is_currency_q = is_currency_rate_query(clean_q)
    is_weather_q = is_weather_query(clean_q)
    is_crypto_q = is_crypto_price_query(clean_q)
    is_cyrillic_q = _has_cyrillic(clean_q)
    requested_sites = tuple(extract_requested_news_sites(clean_q))
    is_explicit_news_q = is_explicit_news_search_query(clean_q)
    is_global_topic = is_global_or_international_topic(clean_q)
    use_uz_news_filter = bool(prefer_uz_sites and is_uzbekistan_news_or_law_query(clean_q) and not is_global_topic)
    prefer_encyclopedia = not (is_explicit_news_q or bool(requested_sites) or use_uz_news_filter or is_currency_q or is_weather_q or is_crypto_q)
    cache_key = f"{clean_q.lower()}|{int(max_results)}|{int(use_uz_news_filter)}|{int(is_global_topic)}|{int(is_explicit_news_q)}|{int(bool(requested_sites))}|{int(is_currency_q)}|{int(is_weather_q)}|{int(is_crypto_q)}"
    now_m = time.monotonic()

    with _CACHE_LOCK:
        cached_entry = _RAM_CACHE.get(cache_key)
        if cached_entry is not None:
            expires_at, payload = cached_entry
            if expires_at > now_m:
                out_copy = dict(payload)
                out_copy["cached"] = True
                return out_copy
            _RAM_CACHE.pop(cache_key, None)

    # Circuit Breaker: haqiqiy oflayn muhitda 180 soniya davomida 0 ms da oflayn qaytish
    if fetch_fn is None and is_web_search_circuit_open():
        return {
            "ok": False,
            "query": clean_q,
            "cached": False,
            "persisted": False,
            "circuit_open": True,
            "timed_out": False,
            "network_failed": True,
            "warning": "Internet qidiruvi vaqtincha mavjud emas; oflayn RAG bilan davom etilmoqda.",
            "results": [],
            "web_context": "",
        }

    total_budget_sec = min(max(0.25, float(timeout or DEFAULT_WEB_TIMEOUT_SEC)), MAX_WEB_SEARCH_TIMEOUT_SEC)
    deadline = time.monotonic() + total_budget_sec

    state_lock = threading.Lock()
    raw_hits: List[Dict[str, str]] = []
    network_failed = False
    attempted_stages = 0
    failed_stages = 0

    def _append_hits(items: List[Dict[str, str]]) -> int:
        with state_lock:
            if items:
                raw_hits.extend(items)
            return len(raw_hits)

    def _hit_count() -> int:
        with state_lock:
            return len(raw_hits)

    def _run_stage(fn, *args, **kwargs) -> bool:
        nonlocal network_failed, attempted_stages, failed_stages
        with state_lock:
            attempted_stages += 1
        try:
            res = fn(*args, **kwargs)
            if isinstance(res, list) and res:
                _append_hits(res)
            return True
        except urllib.error.HTTPError:
            # HTTP 403/429/404 — alohida sayt cheklovi, internet uzilishi emas!
            return True
        except (OSError, socket.timeout, TimeoutError, urllib.error.URLError):
            with state_lock:
                network_failed = True
                failed_stages += 1
            return False
        except Exception:
            return True

    def _run_parallel_wave(tasks: Sequence[SearchTask], wave_timeout: float) -> None:
        if not tasks or wave_timeout <= 0.1:
            return
        wave_threads: List[threading.Thread] = []
        for task in tasks:
            th = threading.Thread(
                target=_run_stage,
                args=(task.fn, *task.args),
                kwargs=task.kwargs,
                daemon=True,
            )
            wave_threads.append(th)
            th.start()
        wave_deadline = time.monotonic() + wave_timeout
        for th in wave_threads:
            rem_join = wave_deadline - time.monotonic()
            if rem_join <= 0:
                break
            th.join(timeout=rem_join)

    def _run_search_worker() -> None:
        nonlocal network_failed
        try:
            if fetch_fn is not None:
                _run_stage(fetch_fn, clean_q, max_results=max_results, timeout=total_budget_sec)
                return

            rem = max(0.3, deadline - time.monotonic())
            strategy_ctx = SearchStrategyContext(
                clean_q=clean_q,
                max_results=max_results,
                rem=rem,
                is_currency_q=is_currency_q,
                is_weather_q=is_weather_q,
                is_crypto_q=is_crypto_q,
                is_cyrillic_q=is_cyrillic_q,
                requested_sites=requested_sites,
                is_explicit_news_q=is_explicit_news_q,
                is_global_topic=is_global_topic,
                use_uz_news_filter=use_uz_news_filter,
                has_configured_apis=bool(get_configured_general_search_providers()),
            )
            strategy = select_search_strategy(strategy_ctx, SEARCH_STRATEGIES)
            if strategy is not None:
                wave1_tasks, wave1_cap = strategy.build_wave1(strategy_ctx)
                _run_parallel_wave(wave1_tasks, wave_timeout=wave1_cap)
                rem2 = deadline - time.monotonic()
                with state_lock:
                    hits_now = list(raw_hits)
                wave2_tasks = strategy.build_wave2(strategy_ctx, hits_now, rem2)
                if wave2_tasks:
                    _run_parallel_wave(wave2_tasks, wave_timeout=rem2)

            # CHUQUR BO'LIM VA JADVAL BOYITISH: g'olib/natija/medal/tarkib/ro'yxat/tarix/ko'cha nomi so'ralganda
            # top Wikipedia maqolasidan ham matn bo'limini (`extracts`), ham `<table>`/`wikitable` qatorlarini olamiz!
            rem_deep = deadline - time.monotonic()
            want_deep_sec = _needs_deep_wiki_sections(clean_q)
            want_wiki_tbl = _needs_wiki_tables(clean_q)
            if (want_deep_sec or want_wiki_tbl) and _hit_count() > 0 and rem_deep > 0.45:
                with state_lock:
                    wiki_candidates = [
                        h for h in raw_hits
                        if str(h.get("source") or "") in _WIKIMEDIA_HOSTS and h.get("title")
                    ]
                if wiki_candidates:
                    ranked_wiki = _rank_and_dedupe_results(
                        wiki_candidates,
                        max_results=3,
                        prefer_encyclopedia=True,
                        query=clean_q,
                    )
                    req_low = clean_q.lower()
                    if "uz.wikipedia.org" in req_low and "en.wikipedia.org" not in req_low:
                        ranked_wiki.sort(key=lambda h: (0 if str(h.get("source") or "") == "uz.wikipedia.org" else 1))
                    elif "en.wikipedia.org" in req_low or want_wiki_tbl:
                        ranked_wiki.sort(key=lambda h: (0 if str(h.get("source") or "") == "en.wikipedia.org" else 1))
                    for cand_w in ranked_wiki[:2]:
                        rem_now = deadline - time.monotonic()
                        if rem_now <= 0.35:
                            break
                        c_host = str(cand_w.get("source") or "")
                        c_title = str(cand_w.get("title") or "")
                        sec_holder: Dict[str, str] = {"sec": "", "tbl": ""}

                        def _run_sec() -> None:
                            if want_deep_sec:
                                sec_holder["sec"] = _fetch_wiki_best_section_snippet(
                                    c_host,
                                    c_title,
                                    clean_q,
                                    timeout=min(1.85, rem_now),
                                    max_chars=840,
                                )

                        def _run_tbl() -> None:
                            if want_wiki_tbl:
                                try:
                                    sec_holder["tbl"] = _fetch_wiki_table_snippet(
                                        c_host,
                                        c_title,
                                        clean_q,
                                        timeout=min(2.1, rem_now),
                                        max_chars=1200,
                                    )
                                except Exception:
                                    pass

                        sub_threads: List[threading.Thread] = []
                        if want_deep_sec:
                            sub_threads.append(threading.Thread(target=_run_sec, daemon=True))
                        if want_wiki_tbl:
                            sub_threads.append(threading.Thread(target=_run_tbl, daemon=True))
                        for st in sub_threads:
                            st.start()
                        sub_deadline = time.monotonic() + min(2.15, rem_now)
                        for st in sub_threads:
                            st.join(timeout=max(0.05, sub_deadline - time.monotonic()))

                        extra_sec = sec_holder["sec"]
                        table_sec = sec_holder["tbl"]
                        if (extra_sec and extra_sec[:40] not in str(cand_w.get("snippet") or "")) or table_sec:
                            target_url = str(cand_w.get("url") or "")
                            with state_lock:
                                for orig_hit in raw_hits:
                                    if str(orig_hit.get("url") or "") == target_url:
                                        if extra_sec and extra_sec[:40] not in str(orig_hit.get("snippet") or ""):
                                            base_s = str(cand_w.get("snippet") or "").strip()
                                            intro_keep = 520
                                            for y_req in _YEAR_IN_TEXT_RE.findall(clean_q):
                                                y_pos = base_s.find(y_req)
                                                if y_pos >= 0:
                                                    intro_keep = max(intro_keep, min(len(base_s), y_pos + 80))
                                            short_intro = base_s[:intro_keep].rstrip() if base_s else ""
                                            orig_hit["snippet"] = (
                                                f"{short_intro} ... {extra_sec}" if short_intro else extra_sec
                                            ).strip()[:1350]
                                        if table_sec:
                                            orig_hit["table_snippet"] = table_sec[:1200]
                                        break
                            break
        except (OSError, socket.timeout, TimeoutError, urllib.error.URLError):
            with state_lock:
                network_failed = True
        except Exception:
            pass

    worker = threading.Thread(target=_run_search_worker, name="web-search-worker", daemon=True)
    worker.start()
    worker.join(timeout=total_budget_sec)

    timed_out = worker.is_alive()
    with state_lock:
        hits_snapshot = list(raw_hits)
        had_network_error = network_failed
        all_stages_failed = attempted_stages > 0 and failed_stages >= attempted_stages

    # Circuit Breaker FAQAT barcha bosqichlar haqiqiy tarmoq/socket xatosi bilan yiqilganda ochiladi.
    # Bitta sekin timeout internetni 3 daqiqaga bloklab qo'ymaydi!
    should_trip_circuit = bool(
        not hits_snapshot
        and had_network_error
        and (all_stages_failed or attempted_stages == 0)
    )
    if fetch_fn is None and should_trip_circuit:
        _trip_web_search_circuit_breaker(WEB_CIRCUIT_BREAKER_TTL_SEC)

    ranked = _rank_and_dedupe_results(
        hits_snapshot,
        max_results=max_results,
        prefer_encyclopedia=prefer_encyclopedia,
        query=clean_q,
    )
    has_table_res = any(bool(r.get("table_snippet")) for r in ranked)
    ctx_limit = MAX_WEB_TABLE_CONTEXT_CHARS if has_table_res else MAX_WEB_CONTEXT_CHARS
    web_ctx = format_web_context_block(ranked, max_chars=ctx_limit)
    warning_msg = ""
    if not ranked and (timed_out or (had_network_error and all_stages_failed)):
        warning_msg = (
            "Internet qidiruvi vaqtida javob bermadi; oflayn RAG bilan davom etilmoqda."
            if timed_out
            else "Internet aloqasi mavjud emas; oflayn RAG bilan davom etilmoqda."
        )
    payload = {
        "ok": bool(ranked),
        "query": clean_q,
        "cached": False,
        "persisted": False,
        "circuit_open": bool(should_trip_circuit and not ranked),
        "timed_out": bool(timed_out and not ranked),
        "network_failed": bool(had_network_error and not ranked),
        "warning": warning_msg,
        "results": ranked,
        "web_context": web_ctx,
    }

    if ranked:
        if is_currency_q or is_weather_q or is_explicit_news_q or requested_sites or use_uz_news_filter:
            ttl_sec = WEB_CACHE_TTL_REALTIME_SEC
        elif not is_global_topic and all(str(r.get("source") or "") in _WIKIMEDIA_HOSTS for r in ranked):
            ttl_sec = WEB_CACHE_TTL_ENCYCLOPEDIA_SEC
        else:
            ttl_sec = WEB_CACHE_TTL_SEC
        with _CACHE_LOCK:
            expired = [k for k, (exp, _) in _RAM_CACHE.items() if exp <= now_m]
            for k in expired:
                _RAM_CACHE.pop(k, None)
            if len(_RAM_CACHE) >= WEB_CACHE_MAX_ENTRIES:
                oldest_key = min(_RAM_CACHE.items(), key=lambda kv: kv[1][0])[0]
                _RAM_CACHE.pop(oldest_key, None)
            _RAM_CACHE[cache_key] = (now_m + ttl_sec, payload)

    return payload


def test_web_search_connectivity(timeout_sec: float = DEFAULT_WEB_TIMEOUT_SEC) -> Dict[str, Any]:
    """
    Internet va ruxsat etilgan haqiqiy OAV/ensiklopediya hostlariga ulanishni tekshiradi.
    CAPTCHA/anomaly sahifalarini yolg'on 'ok' deb qabul qilmaydi; faqat real JSON/RSS javobini tasdiqlaydi.
    """
    budget = normalize_web_timeout_sec(timeout_sec)
    t0 = time.perf_counter()
    probes = (
        (
            "uz.wikipedia.org",
            "https://uz.wikipedia.org/w/api.php?action=query&meta=siteinfo&format=json",
            lambda b: ('"query"' in b or '"batchcomplete"' in b) and "<html" not in b.lower(),
        ),
        (
            "news.google.com",
            "https://news.google.com/rss/search?q=toshkent&hl=uz&gl=UZ&ceid=UZ:uz",
            lambda b: "<rss" in b.lower() and "<item>" in b.lower(),
        ),
        (
            "kun.uz",
            "https://kun.uz/news/rss",
            lambda b: "<rss" in b.lower() and "<item>" in b.lower(),
        ),
    )
    last_err = ""
    for host, url, validator in probes:
        try:
            body = _http_get_text(url, timeout=budget, max_bytes=32_000)
            if body and validator(body):
                latency_ms = max(1, int(round((time.perf_counter() - t0) * 1000)))
                reset_web_search_circuit_breaker()
                return {
                    "ok": True,
                    "latency_ms": latency_ms,
                    "host": host,
                    "status_text": "Aloqa barqaror",
                    "message": f"{host} bilan aloqa tasdiqlandi ({latency_ms} ms).",
                }
        except Exception as exc:
            last_err = str(exc) or exc.__class__.__name__
            continue

    latency_ms = max(1, int(round((time.perf_counter() - t0) * 1000)))
    return {
        "ok": False,
        "latency_ms": latency_ms,
        "host": "offline",
        "status_text": "Aloqa yo'q",
        "message": (
            f"Internet qidiruv manbalariga ulanib bo'lmadi ({last_err[:90]})."
            if last_err
            else "Internet qidiruv manbalari javob bermadi; oflayn bilim bazasi faol."
        ),
    }
