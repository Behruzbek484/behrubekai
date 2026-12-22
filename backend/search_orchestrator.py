"""
Yagona Qidiruv Orkestratori (SearchOrchestrator) va Dalil Yetarliligi Filtri (Evidence Sufficiency Gate).

Maqsad:
  1. `web_search.py` (jonli Wikipedia/RSS/CBU/Ob-havo/DDG), `ephemeral_search.py` (chuqur boyitish),
     oflayn RAG (`offline_rag_db.py`) va kelajakdagi tashqi provayderlarni (SearXNG/Brave/Tavily/Wikidata)
     bitta standart `SearchHit` + `SearchResult` oqimiga birlashtirish.
  2. Evidence Sufficiency Gate: savol obyektiga aloqasiz shovqin natijalarni (masalan, "Texas" yoki
     "Encyclopædia Britannica" kabi umumiy sahifalarni) modelga uzatmasdan kesib tashlash,
     shunda 4B/8B model chalg'imaydi va kerak bo'lsa `web_search` vositasi bilan qayta qidiradi.
  3. URL kanonizatsiyasi, dublikatlarni birlashtirish (uzunroq snippet va `table_snippet` ni saqlab)
     va ishonchlilik darajasi (`official_api` > `trusted` > `web`) bo'yicha yagona saralash.
"""

from __future__ import annotations

import concurrent.futures
import inspect
import re
import time
import urllib.parse
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import pipeline_router as _pr
import web_search as _ws
from ir_reranker import (
    fuzzy_token_match as _ir_fuzzy_token_match,
    mmr_select as _ir_mmr_select,
    score_snippet_information_quality as _ir_score_snippet_quality,
    text_hybrid_similarity as _ir_text_hybrid_similarity,
)

_TRACKING_QUERY_PARAMS = frozenset({
    "utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content",
    "fbclid", "gclid", "yclid", "ref", "source", "oc",
})

_OFFICIAL_API_HOSTS = (
    "cbu.uz",
    "open-meteo.com",
    "api.open-meteo.com",
    "coingecko.com",
    "api.coingecko.com",
    "gov.uz",
    "lex.uz",
    "stat.uz",
)

_TRUSTED_HOSTS = (
    "wikipedia.org",
    "wikidata.org",
    "britannica.com",
    "kun.uz",
    "gazeta.uz",
    "uza.uz",
    "daryo.uz",
    "spot.uz",
    "xabar.uz",
    "qalampir.uz",
    "reuters.com",
    "apnews.com",
    "bbc.com",
    "bbc.co.uk",
    "aljazeera.com",
    "theguardian.com",
    "nytimes.com",
    "cnn.com",
    "dw.com",
    "euronews.com",
    "ozodlik.org",
    "cnbc.com",
    "bloomberg.com",
    "techcrunch.com",
    "theverge.com",
    "fide.com",
    "olympics.com",
    "fifa.com",
    "uefa.com",
    "oscars.org",
    "nobelprize.org",
    "nasa.gov",
    "arxiv.org",
    "openalex.org",
    "developer.mozilla.org",
    "docs.python.org",
)

_SOCIAL_NOISE_HOSTS = (
    "facebook.com",
    "m.facebook.com",
    "instagram.com",
    "tiktok.com",
    "pinterest.com",
    "threads.net",
    "twitter.com",
    "x.com",
)

_GENERIC_META_TITLES = frozenset({
    "encyclopædia britannica",
    "encyclopaedia britannica",
    "britannica",
    "wikipedia",
    "vikipediya",
    "bosh sahifa",
    "main page",
    "google",
    "google search",
    "duckduckgo",
    "youtube",
})

_GATE_STOPWORDS = frozenset({
    "va", "ham", "hamda", "yoki", "uchun", "bilan", "haqida", "haqidagi", "boyicha", "bo'yicha",
    "togrisida", "to'g'risida", "nima", "nimalar", "kim", "kimlar", "kimga", "kimni", "kimning",
    "qaysi", "qanday", "qachon", "qayerda", "qancha", "necha", "nechanchi", "nega", "nimaga",
    "edi", "ekan", "boldi", "bo'ldi", "bolgan", "bo'lgan", "qilgan", "qildi", "olgan", "oldi",
    "berilgan", "ber", "bering", "ayt", "aytib", "ayting", "yoz", "yozib", "tushuntir", "tahlil",
    "qilib", "qiling", "batafsil", "qisqa", "qisqacha", "aniq", "manba", "manbalar", "internetdan",
    "internetda", "qidir", "qidirib", "tekshir", "top", "topib", "kor", "ko'r", "menga", "bizga",
    "iltimos", "bugun", "bugungi", "kechagi", "eng", "muhim", "asosiy", "yangi", "oxirgi", "songgi",
    "so'nggi", "yana", "bir", "biri", "bor", "yoq", "yo'q", "emas", "emasmi", "togrimi", "to'g'rimi",
    "rostmi", "shundaymi", "boshqa", "boshqasi", "unda", "osha", "o'sha", "shu", "bu", "ular",
    "the", "and", "for", "with", "about", "from", "that", "this", "what", "who", "when", "where",
    "which", "how", "was", "were", "are", "did", "does", "into", "over", "under", "between",
    "tarix", "tarixda", "tarixiy", "tarixiga", "tasirini", "ta'sirini", "natijasini", "natijasi",
    "laqabi", "laqab", "unvon", "unvoni", "mashhur", "atalgan", "tanilgan", "deyiladi",
    "yil", "yili", "yilgi", "yilda", "yildagi", "asr", "asrda", "davr", "davri", "davrida",
    "kun", "kuni", "kunlar", "kunlari", "kunlardagi", "hafta", "haftalik", "oy", "oylik",
    "manbalari", "manbasi", "voqea", "voqealar", "hodisa", "hodisalar", "malumot", "ma'lumot",
    "malumotlar", "ma'lumotlar", "aytingchi", "aytib", "beringchi", "hozir", "hozirgi", "ayni",
    "paytda", "vaqtda", "kecha", "ertaga", "yirik", "katta", "dolzarb", "tezkor", "shoshilinch",
    "dan", "uzdan", "comdan", "sayt", "sayti", "saytida", "saytidan", "saytdan", "saytidagi",
    "dunyodagi", "dunyoda", "dunyoning", "jahondagi", "jahonda", "jahonning",
    "o'zbekistondagi", "ozbekistondagi", "o'zbekistonda", "ozbekistonda",
    "munosabat", "munosabatlar", "munosabatlari", "relations",
    "bundan", "keyin", "endi", "o'ta", "ota", "juda", "ancha", "nihoyatda",
    "murakkab", "qiyin", "oson", "og'ir", "ogir", "yaxshi", "yomon",
    "aytma", "dema", "yozma", "ishlatma", "o'rniga", "orniga", "deb",
    "tushunarli", "oddiy", "tilda", "qisqaroq", "batafsilroq",
    "javob", "javobi", "javobni", "javoblar", "nechta", "belgi", "belgili",
    "maxsimal", "maksimal", "minimal", "harf", "so'z", "soz", "jumla", "qator", "satr", "raqam", "faqat",
    "sana", "sanada", "sanasi", "nechan", "qolga", "qo'lga", "kiritdi", "kiritgan",
    "toj", "toji", "tojini", "golib", "g'olib", "golibi", "g'olibi", "yutdi", "yutgan", "yutib",
    "men", "senga", "sen", "siz", "sizga", "dedim", "desam", "aytdim", "yozdim", "axir",
})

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

_SURNAME_SUFFIX_RE = re.compile(
    r"(?:ov|ev|yev|ova|eva|yeva|zoda|jonov|qulov|xonov|boyev|mirzayev|bekov|dinov|murov|darov|torov|mov|nov|rov|lov|sov|tov|dov)$",
    re.IGNORECASE,
)

_CORRECTION_PAIR_RE = re.compile(
    r"(?:men\s+)?(?:senga|sizga)?\s*([^,.;!?]{3,60}?)\s+(?:dedim|aytdim|yozdim|so'?radim)\s+([a-zа-яё'ʻ’-]{3,40})\s+emas\b",
    re.IGNORECASE,
)
_NEGATED_ENTITY_RE = re.compile(
    r"\b([a-zа-яё'ʻ’-]{3,40})\s+emas\b",
    re.IGNORECASE,
)

_DISTINCTIVE_EVENT_ANCHORS: Tuple[Tuple[Tuple[str, ...], Tuple[str, ...]], ...] = (
    (("oskar", "oscar", "oscars", "academy awards"), ("oskar", "oscar", "oscars", "academy award", "academy awards")),
    (("nobel", "nobel prize"), ("nobel",)),
    (("olimpiada", "olympics", "olympiad"), ("olimpiada", "olimpiad", "olympic", "olympics", "olympiad")),
    (("fifa",), ("fifa",)),
    (("uefa",), ("uefa",)),
    (("fide",), ("fide",)),
)

_NON_PERSON_CONTEXT_WORDS = frozenset({
    "shaxmat", "chess", "futbol", "football", "boks", "boxing", "tennis",
    "oskar", "oscar", "nobel", "film", "kino", "movie", "kitob", "book",
    "dollar", "yevro", "valyuta", "bitcoin", "bitkoin", "ob", "havo",
    "python", "javascript", "typescript", "react", "fastapi", "docker", "sqlite",
    "olimpiada", "olympics", "olympiad", "chempion", "chempionat", "chempionati",
    "jahon", "world", "dunyo", "picture", "best", "champion", "championship",
    "toshkent", "tashkent", "samarqand", "samarkand", "buxoro", "bukhara",
    "xiva", "khiva", "farg'ona", "andijon", "namangan", "ozbekiston", "o'zbekiston",
    "uzbekistan", "rossiya", "russia", "aqsh", "xitoy", "china", "turkiya",
    "quddus", "jerusalem", "makka", "madina", "bag'dod", "damashq",
    "masjid", "madrasa", "maqbara", "ko'cha", "prospekt", "metro", "maydon",
    "sultan", "sulton", "emir", "amir", "imperiya", "empire", "sulola", "dynasty",
    "jang", "battle", "urush", "war", "inqilob", "revolution", "qonun", "farmon",
    "qaror", "saylov", "election", "iqlim", "climate", "neft", "oil", "narx", "price",
    "title", "crown", "toj", "toji", "tojini", "cup", "liga", "league",
    "yaxshi", "yomon", "katta", "kichik", "yangi", "eski", "birinchi", "ikkinchi",
    "uchinchi", "oxirgi", "so'nggi", "eng", "bilan", "uchun", "haqida",
    "senga", "men", "dedim", "aytdim", "emas", "ham", "edi", "ekan", "kim",
})


def _to_latin_norm(text: str) -> str:
    raw = _ws._cyrillic_to_latin(text or "") if hasattr(_ws, "_cyrillic_to_latin") else (text or "")
    return _norm_text(raw)


def _token_matches_person_part(token: str, blob_lat: str, blob_words_lat: set[str]) -> bool:
    if not token or not blob_lat:
        return False
    t_lat = _to_latin_norm(token)
    if not t_lat:
        return False
    if t_lat in blob_words_lat:
        return True
    # Fonetik transliteratsiya farqlari: Javohir~Javokhir, Hayot~Khayot~Xayot, Fahriddin~Fayriddin
    t_skel = t_lat.replace("kh", "h").replace("x", "h").replace("q", "k")
    for bw in blob_words_lat:
        if len(bw) < 3:
            continue
        if bw == t_lat:
            return True
        bw_skel = bw.replace("kh", "h").replace("x", "h").replace("q", "k")
        if bw_skel == t_skel:
            return True
        if len(t_lat) >= 5 and len(bw) >= 5 and (bw.startswith(t_lat[:5]) or t_lat.startswith(bw[:5])):
            return True
        if len(t_lat) >= 4 and len(bw) >= 4 and _ir_fuzzy_token_match(t_lat, {bw}, bw, min_dice=0.76):
            return True
    return False


def _extract_correction_target_and_excluded(query: str) -> Tuple[str, set[str]]:
    """
    Foydalanuvchining shaxs/atama tuzatishini ajratadi:
    masalan "men senga Hayot Shamsiddinov dedim faxriddin emas" ->
    target="Hayot Shamsiddinov", excluded={"faxriddin"}.
    """
    raw = (query or "").strip()
    if not raw:
        return raw, set()
    excluded: set[str] = set()
    target = raw
    m_pair = _CORRECTION_PAIR_RE.search(raw)
    if m_pair:
        cand_target = m_pair.group(1).strip()
        cand_excl = _to_latin_norm(m_pair.group(2).strip())
        if cand_excl and cand_excl not in _GATE_STOPWORDS and len(cand_excl) >= 3:
            excluded.add(cand_excl)
        if cand_target and len(cand_target) >= 3:
            target = cand_target
    else:
        for m_neg in _NEGATED_ENTITY_RE.finditer(raw):
            neg_tok = _to_latin_norm(m_neg.group(1).strip())
            if neg_tok and neg_tok not in _GATE_STOPWORDS and neg_tok not in {"bu", "shu", "unda", "rost", "xato", "togri", "to'g'ri"} and len(neg_tok) >= 4:
                excluded.add(neg_tok)
    return target, excluded


def _extract_person_name_pair(query: str) -> Optional[Tuple[str, str]]:
    """
    Domen/ro'yxatga bog'liq bo'lmagan umumiy 2 qismli shaxs ismi (`Ism Familiya`) aniqlagichi:
    1) Tuzatilgan foydalanuvchi so'rovini tozalaydi (`men senga X Y dedim Z emas` -> `X Y`).
    2) Familiya qo'shimchasi (`-ov/-ev/-ova/-zoda/-dinov/...`) bilan tugaydigan yoki
       `"X Y kim"` / `"X Y haqida"` shaklidagi 2 ta sof ot juftligini topadi.
    """
    target_text, excluded = _extract_correction_target_and_excluded(query)
    raw = (target_text or "").strip()
    if not raw:
        return None
    norm_lat = _to_latin_norm(raw)
    raw_tokens = [t.strip("'-") for t in re.findall(r"[a-zа-яё][a-zа-яё'’-]{2,}", norm_lat)]
    orig_cased_tokens = re.findall(r"[A-ZА-ЯЁ][a-zа-яё'’-]{2,}", raw)
    orig_cased_lat = {_to_latin_norm(t) for t in orig_cased_tokens}

    meaningful: List[str] = []
    for t in raw_tokens:
        if (
            len(t) < 3
            or t in _GATE_STOPWORDS
            or t in _GENERIC_BROAD_TOKENS
            or t in _NON_PERSON_CONTEXT_WORDS
            or t in excluded
            or t.isdigit()
        ):
            continue
        meaningful.append(t)

    if len(meaningful) < 2:
        return None

    # 1) Biror token klassik familiya qo'shimchasiga ega bo'lsa (masalan "hayot shamsiddinov", "javohir sindarov", "nodir alimov")
    for idx in range(len(meaningful) - 1):
        a, b = meaningful[idx], meaningful[idx + 1]
        if _SURNAME_SUFFIX_RE.search(b) and not _SURNAME_SUFFIX_RE.search(a):
            return (a, b)

    # 2) So'rovda aynan 2 ta nom-token bo'lib, shaxs haqida so'ralayotgan bo'lsa ("X Y kim", "X Y")
    has_person_signal = bool(
        re.search(r"\b(?:kim|shaxs\w*|tavallud\w*|tug'?ilgan\w*|vafot\w*|yashagan\w*|dedim|so'?radim)\b", _to_latin_norm(query))
        or (meaningful[0] in orig_cased_lat and meaningful[1] in orig_cased_lat)
    )
    if has_person_signal and len(meaningful) == 2:
        return (meaningful[0], meaningful[1])

    # 3) Gap ichida ketma-ket bosh harfli 2 ta so'z ("... Rustam Xolmurodov ...")
    for idx in range(len(meaningful) - 1):
        a, b = meaningful[idx], meaningful[idx + 1]
        if a in orig_cased_lat and b in orig_cased_lat:
            return (a, b)

    return None


def _is_disambiguation_hit(hit: SearchHit) -> bool:
    low = re.sub(r"[ʻ’‘`´ʼ]", "'", f"{hit.title} {hit.snippet}".lower())
    return any(marker in low for marker in _DISAMBIGUATION_MARKERS)


def _has_missing_primary_event_anchor(q_norm_lat: str, body_norm_lat: str) -> bool:
    for q_aliases, doc_aliases in _DISTINCTIVE_EVENT_ANCHORS:
        if any(re.search(rf"\b{re.escape(qa)}\b", q_norm_lat) for qa in q_aliases):
            if not any(re.search(rf"\b{re.escape(da)}\b", body_norm_lat) for da in doc_aliases):
                return True
    return False

_GENERIC_BROAD_TOKENS = frozenset({
    "news", "yangilik", "yangiliklar", "xabar", "xabarlar", "history", "war", "battle", "urush",
    "jang", "jangi", "jangida", "sultan", "sulton", "sultoni", "king", "queen", "emir", "amir",
    "conquest", "empire", "imperiya", "state", "davlat", "country", "mamlakat", "city", "shahar",
    "world", "jahon", "dunyo", "film", "movie", "kino", "best", "winner", "golib", "g'olib",
    "president", "prezident", "muslim", "musulmon", "islom", "islam", "uzbekistan", "ozbekiston",
    "o'zbekiston", "tashkent", "toshkent", "caliph", "xalifa", "sport", "iqtisod", "iqtisodiyot",
    "siyosat", "texnologiya", "technology", "recent", "latest", "today", "current", "breaking", "headlines",
    "events", "important", "sources", "brief", "summary", "international", "global", "xalqaro",
    "price", "narx", "narxi", "major",
})

_UZ_INFLECTION_SUFFIXES = (
    "lardagi", "larning", "lardan", "larni", "larga", "larda",
    "dagi", "lari", "ning", "dan", "lar", "da", "ga", "ni",
)


def _uz_stem_for_lookup(token: str) -> str:
    """O'zbekcha turlangan so'zning asosini stopword/keng-so'z tekshiruvi uchun ajratadi."""
    t = (token or "").strip()
    for suf in _UZ_INFLECTION_SUFFIXES:
        if t.endswith(suf) and len(t) - len(suf) >= 3:
            return t[: -len(suf)]
    return t

_GENERAL_NEWS_ONLY_RE = re.compile(
    r"\b(?:yangilik\w*|xabar\w*|voqea\w*|latest\s+news|headlines|ob-havo|ob\s+havo|weather|valyuta|kurs\w*)\b",
    re.IGNORECASE,
)


_LOCAL_FACILITY_TITLE_RE = re.compile(
    r"\b(?:masjid\w*|mosque|ko'?cha\w*|street|prospekt\w*|metro|stansiya\w*|bekat\w*|"
    r"maktab\w*|litsey\w*|kollej\w*|bog'?cha\w*|shifoxona\w*|bozor\w*|tuman\w*|qishloq\w*|mahalla\w*)\b",
    re.IGNORECASE,
)


@dataclass
class SearchHit:
    title: str
    snippet: str
    url: str = ""
    source: str = ""
    provider: str = "live_web"
    trust_tier: str = "web"
    relevance_score: float = 0.0
    table_snippet: str = ""
    published_at: str = ""
    pub_ts: float = 0.0
    section: str = ""
    passport: str = ""

    def to_legacy_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "title": self.title,
            "snippet": self.snippet,
            "url": self.url,
            "source": self.source,
        }
        if self.table_snippet:
            out["table_snippet"] = self.table_snippet
        if self.published_at:
            out["published_at"] = self.published_at
            out["pub_date"] = self.published_at
        if self.pub_ts > 0:
            out["pub_ts"] = self.pub_ts
        if self.section:
            out["section"] = self.section
        if self.passport:
            out["passport"] = self.passport
        return out


@dataclass
class SearchResult:
    ok: bool
    query: str
    hits: List[SearchHit] = field(default_factory=list)
    rejected_hits: List[Dict[str, Any]] = field(default_factory=list)
    web_context: str = ""
    warning: str = ""
    sufficiency_ok: bool = False
    sufficiency_reason: str = ""
    verification: Dict[str, Any] = field(default_factory=dict)
    providers_used: List[str] = field(default_factory=list)

    def to_legacy_hits(self) -> List[Dict[str, Any]]:
        return [h.to_legacy_dict() for h in self.hits]


def canonicalize_url(raw_url: str) -> str:
    """URL dan kuzatuv parametrlarini (`utm_*`, `fbclid`) olib tashlab kanonik kalit hosil qiladi."""
    url = (raw_url or "").strip()
    if not url:
        return ""
    try:
        parsed = urllib.parse.urlsplit(url)
        scheme = (parsed.scheme or "https").lower()
        netloc = (parsed.netloc or "").lower()
        if netloc.startswith("www."):
            netloc = netloc[4:]
        path = parsed.path.rstrip("/") or ""
        q_pairs = [
            (k, v)
            for k, v in urllib.parse.parse_qsl(parsed.query, keep_blank_values=False)
            if k.lower() not in _TRACKING_QUERY_PARAMS
        ]
        query_str = urllib.parse.urlencode(sorted(q_pairs))
        return urllib.parse.urlunsplit((scheme, netloc, path, query_str, ""))
    except Exception:
        return url.lower().rstrip("/")


def normalize_source_domain(url: str, raw_source: str = "") -> str:
    """Manba domenini toza, standart formatga (`en.wikipedia.org`, `cbu.uz`, `kun.uz`, `bbc.com`) keltiradi."""
    src = (raw_source or "").strip().lower()
    if src == "wikipedia-uz":
        return "uz.wikipedia.org"
    if src == "wikipedia-en":
        return "en.wikipedia.org"
    if src == "wikipedia-ru":
        return "ru.wikipedia.org"
    if src.startswith("www."):
        src = src[4:]
    url_host = ""
    if url:
        try:
            url_host = (urllib.parse.urlsplit(url).netloc or "").lower()
            if url_host.startswith("www."):
                url_host = url_host[4:]
        except Exception:
            url_host = ""
    # Google News redirect URL'larida asl nashriyot domeningizni (`bbc.com`, `reuters.com`, `kun.uz`) saqlab qolamiz!
    if url_host == "news.google.com" and src and "." in src and src != "news.google.com":
        return src
    if url_host:
        return url_host
    return src


def classify_trust_tier(source_domain: str, provider: str = "live_web") -> str:
    if provider == "offline_rag":
        return "offline_rag"
    dom = (source_domain or "").strip().lower()
    if not dom:
        return "web"
    if any(dom == h or dom.endswith("." + h) for h in _OFFICIAL_API_HOSTS):
        return "official_api"
    if any(dom == h or dom.endswith("." + h) for h in _TRUSTED_HOSTS):
        return "trusted"
    return "web"


def _norm_text(text: str) -> str:
    s = (text or "").lower().replace("æ", "ae").replace("œ", "oe")
    s = re.sub(r"[ʻ’‘`´ʼ]", "'", s)
    s = re.sub(r"[^a-z0-9а-яё'\s-]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _tokenize_anchors(text: str) -> Tuple[List[str], List[str]]:
    all_tokens: List[str] = []
    specific_tokens: List[str] = []
    seen_all: set[str] = set()
    seen_spec: set[str] = set()
    for tok in re.findall(r"[a-zа-яё][a-z0-9а-яё']{2,}", text or ""):
        clean = tok.strip("'-")
        stem = _uz_stem_for_lookup(clean)
        lat_clean = _ws._cyrillic_to_latin(clean).lower() if _ws._has_cyrillic(clean) else clean
        lat_stem = _uz_stem_for_lookup(lat_clean)
        if (
            len(clean) < 3
            or clean in _GATE_STOPWORDS
            or stem in _GATE_STOPWORDS
            or lat_clean in _GATE_STOPWORDS
            or lat_stem in _GATE_STOPWORDS
        ):
            continue
        if clean not in seen_all:
            seen_all.add(clean)
            all_tokens.append(clean)
        if (
            clean not in _GENERIC_BROAD_TOKENS
            and stem not in _GENERIC_BROAD_TOKENS
            and lat_clean not in _GENERIC_BROAD_TOKENS
            and lat_stem not in _GENERIC_BROAD_TOKENS
            and clean not in seen_spec
        ):
            seen_spec.add(clean)
            specific_tokens.append(clean)
    return specific_tokens, all_tokens


def _extract_query_anchors(query: str) -> Tuple[List[str], List[str], List[str], List[str]]:
    """
    Savoldan 4 xil tayanch ro'yxatini ajratadi:
      - `specific_tokens`: barcha (asl + EN/RU tarjima) aniq shaxs/joy/hodisa tokenlari
      - `all_tokens`: barcha mazmunli tokenlar (keng so'zlar bilan birga)
      - `years`: savoldagi 4 xonali yillar
      - `orig_specific_tokens`: faqat asl savoldagi aniq tokenlar (umumiy yangilik so'rovini farqlash uchun)
    """
    raw = (query or "").strip()
    if not raw:
        return [], [], [], []
    # OAV sayt nomlari ('kun.uzdan') va uslub/atama yon buyruqlari ('bundan keyin ... deb ayt')
    # mavzu obyekti sifatida noto'g'ri tayanch bo'lmasligi uchun tozalaymiz
    cleaned_raw = _ws.strip_requested_news_site_mentions(raw) if hasattr(_ws, "strip_requested_news_site_mentions") else raw
    if hasattr(_ws, "strip_user_meta_instructions_for_search"):
        cleaned_raw = _ws.strip_user_meta_instructions_for_search(cleaned_raw)
    norm_orig = _norm_text(cleaned_raw)
    en_q = ""
    ru_q = ""
    try:
        en_q = _ws._build_english_fallback_query(cleaned_raw)
    except Exception:
        en_q = ""
    try:
        ru_q = _ws._build_russian_fallback_query(cleaned_raw)
    except Exception:
        ru_q = ""

    orig_specific_tokens, _ = _tokenize_anchors(norm_orig)
    combined = f"{norm_orig} {_norm_text(en_q)} {_norm_text(ru_q)}"
    years = list(dict.fromkeys(re.findall(r"\b(?:1[0-9]{3}|20[0-3]\d)\b", combined)))
    specific_tokens, all_tokens = _tokenize_anchors(combined)
    return specific_tokens, all_tokens, years, orig_specific_tokens


def _token_matches_blob(token: str, blob: str, blob_words: set[str]) -> bool:
    if not token or not blob:
        return False
    if token in blob_words:
        return True
    if len(token) >= 4 and token in blob:
        return True
    # O'zbek/ingliz qo'shimchalari uchun mos o'zak tekshiruvi (kamida 5 belgi -> birinchi 5 belgi)
    if len(token) >= 5:
        stem = token[:5]
        for bw in blob_words:
            if len(bw) >= 5 and bw.startswith(stem):
                return True
        # Ko'p tilli transliteratsiya/imlo farqlari (Timur~Temur, Bukhara~Buxoro, Khwarizmi~Xorazmiy, Kirill~Lotin)
        if _ir_fuzzy_token_match(token, blob_words, blob, min_dice=0.72):
            return True
    return False


def _hit_from_raw(raw_hit: Dict[str, Any], *, provider: str = "live_web") -> Optional[SearchHit]:
    if not isinstance(raw_hit, dict):
        return None
    title = str(raw_hit.get("title") or "").strip()
    snippet = str(raw_hit.get("snippet") or raw_hit.get("content") or "").strip()
    table_snippet = str(raw_hit.get("table_snippet") or "").strip()
    url = str(raw_hit.get("url") or "").strip()
    if not title and not snippet and not table_snippet:
        return None
    source = normalize_source_domain(url, str(raw_hit.get("source") or ""))
    trust = classify_trust_tier(source, provider=provider)
    try:
        pub_ts_val = float(raw_hit.get("pub_ts") or 0.0)
    except (TypeError, ValueError):
        pub_ts_val = 0.0
    pub_at_str = str(raw_hit.get("published_at") or raw_hit.get("pub_date") or "").strip()
    return SearchHit(
        title=title,
        snippet=snippet,
        url=url,
        source=source,
        provider=provider,
        trust_tier=trust,
        table_snippet=table_snippet,
        published_at=pub_at_str,
        pub_ts=pub_ts_val,
        section=str(raw_hit.get("section") or "").strip(),
        passport=str(raw_hit.get("passport") or "").strip(),
    )


def evaluate_evidence_sufficiency(
    query: str,
    hits: Sequence[SearchHit],
    *,
    knowledge_lane: str = "general_rag",
) -> Tuple[List[SearchHit], List[Dict[str, Any]], bool, str]:
    """
    Evidence Sufficiency Gate:
    Har bir `SearchHit` ni savol tayanchlariga (`specific_tokens`, `all_tokens`, `years`) nisbatan
    baholaydi va aloqasiz/shovqin maqolalarni (`Texas`, `Encyclopædia Britannica`, 0-moslikdagi
    sahifalar) model kontekstiga kiritmasdan chiqarib tashlaydi.
    """
    if not hits:
        return [], [], False, "empty_hits"

    q_norm = _norm_text(query)
    q_norm_lat = _to_latin_norm(query)
    target_query_text, excluded_entities = _extract_correction_target_and_excluded(query)
    person_pair = _extract_person_name_pair(query)
    specific_tokens, all_tokens, req_years, orig_specific_tokens = _extract_query_anchors(target_query_text)
    is_explicit_news = _ws.is_explicit_news_search_query(query) if hasattr(_ws, "is_explicit_news_search_query") else False
    requested_sites = _ws.extract_requested_news_sites(query) if hasattr(_ws, "extract_requested_news_sites") else []
    is_broad_news_query = bool(
        knowledge_lane == "live_news"
        and (_GENERAL_NEWS_ONLY_RE.search(q_norm) or is_explicit_news or bool(requested_sites))
        and len(orig_specific_tokens) <= 1
    )
    has_any_dated_news = any(
        (bool(h.published_at) or h.pub_ts > 0)
        and "wikipedia.org" not in (h.source or "").lower()
        and "wikidata.org" not in (h.source or "").lower()
        for h in hits
    )

    kept: List[SearchHit] = []
    rejected: List[Dict[str, Any]] = []

    for h in hits:
        dom = (h.source or "").lower()
        is_wiki_or_wd = ("wikipedia.org" in dom) or ("wikidata.org" in dom)
        is_dated_news_item = bool((h.published_at or h.pub_ts > 0) and not is_wiki_or_wd)
        title_norm = _norm_text(h.title)
        body_norm = _norm_text(f"{h.title} {h.snippet} {h.table_snippet}")
        title_words = set(re.findall(r"[a-zа-яё0-9']{2,}", title_norm))
        body_words = set(re.findall(r"[a-zа-яё0-9']{2,}", body_norm))
        title_norm_lat = _to_latin_norm(h.title)
        body_norm_lat = _to_latin_norm(f"{h.title} {h.snippet} {h.table_snippet}")
        title_words_lat = set(re.findall(r"[a-z0-9']{2,}", title_norm_lat))
        body_words_lat = set(re.findall(r"[a-z0-9']{2,}", body_norm_lat))

        # 1. Rasmiy deterministik APIlar (CBU valyuta, Open-Meteo ob-havo) doim o'tadi
        if h.trust_tier == "official_api":
            h.relevance_score = 1.0
            kept.append(h)
            continue

        # 1.2. Ko'p ma'noli (disambiguation) sahifalarni rad etish ("Hayot Gʻafforov" kabi chalg'ituvchi sahifa)
        if is_wiki_or_wd and _is_disambiguation_hit(h):
            rejected.append({"title": h.title, "url": h.url, "reason": "disambiguation_page"})
            continue

        # 1.3. Foydalanuvchi rad etgan ism/atama ("faxriddin emas") sarlavhada bo'lsa va tuzatilgan ism bo'lmasa rad etish
        if excluded_entities and not is_broad_news_query:
            has_excluded_in_title = any(
                _token_matches_person_part(ex_tok, title_norm_lat, title_words_lat)
                for ex_tok in excluded_entities
            )
            has_corrected_pair = bool(
                person_pair
                and _token_matches_person_part(person_pair[0], body_norm_lat, body_words_lat)
                and _token_matches_person_part(person_pair[1], body_norm_lat, body_words_lat)
            )
            if has_excluded_in_title and not has_corrected_pair:
                rejected.append({"title": h.title, "url": h.url, "reason": "user_excluded_entity"})
                continue

        # 1.5. Jonli yangilik/OAV sayti so'rovida sanasiz Wikipedia/Wikidata maqolasi
        # "bugungi yangilik" ni almashtirib qo'ymasligi uchun kesib tashlanadi
        if (
            knowledge_lane == "live_news"
            and is_wiki_or_wd
            and (is_explicit_news or bool(requested_sites))
            and (is_broad_news_query or has_any_dated_news)
        ):
            rejected.append({"title": h.title, "url": h.url, "reason": "undated_encyclopedia_for_live_news"})
            continue

        # 2. Umumiy meta-sahifa sarlavhalari ("Encyclopædia Britannica", "Main Page", "Wikipedia")
        # faqat foydalanuvchi aynan shuni so'ramagan bo'lsa kesib tashlanadi
        if title_norm in _GENERIC_META_TITLES and title_norm not in q_norm:
            rejected.append({"title": h.title, "url": h.url, "reason": "generic_meta_page"})
            continue

        # 3. Agar savolda aniq tokenlar bo'lmasa yoki umumiy kunlik yangiliklar bo'lsa o'tkazamiz
        if not all_tokens and not req_years:
            h.relevance_score = 0.62 if (requested_sites and any(dom == rs or dom.endswith("." + rs) for rs in requested_sites)) else 0.5
            kept.append(h)
            continue

        spec_title_hits = sum(1 for t in specific_tokens if _token_matches_blob(t, title_norm, title_words))
        spec_body_hits = sum(1 for t in specific_tokens if _token_matches_blob(t, body_norm, body_words))
        all_body_hits = sum(1 for t in all_tokens if _token_matches_blob(t, body_norm, body_words))
        year_hits = sum(1 for y in req_years if y in body_norm)

        denom_spec = max(1, min(len(specific_tokens), 4))
        denom_all = max(1, min(len(all_tokens), 5))
        spec_ratio = min(1.0, spec_body_hits / denom_spec) if specific_tokens else 0.0
        all_ratio = min(1.0, all_body_hits / denom_all) if all_tokens else 0.0
        title_bonus = 0.25 if spec_title_hits > 0 else 0.0
        year_bonus = 0.20 if year_hits > 0 else 0.0
        trust_bonus = 0.12 if h.trust_tier == "trusted" else 0.0
        score = min(1.0, 0.55 * spec_ratio + 0.25 * all_ratio + title_bonus + year_bonus + trust_bonus)

        # 3.5. Axborot entropiyasi va boilerplate/SEO spam filtri
        is_facility_title = bool(_LOCAL_FACILITY_TITLE_RE.search(title_norm))
        query_asks_facility = bool(_LOCAL_FACILITY_TITLE_RE.search(q_norm))
        info_q = _ir_score_snippet_quality(f"{h.title} {h.snippet}")
        if (
            info_q.get("is_boilerplate")
            and h.trust_tier == "web"
            and spec_title_hits == 0
            and not h.table_snippet
            and not h.passport
            and not is_dated_news_item
        ):
            rejected.append({"title": h.title, "url": h.url, "reason": "low_quality_boilerplate"})
            continue
        if info_q.get("is_boilerplate") and not h.table_snippet and not is_dated_news_item:
            score = max(0.05, score - 0.18)
        elif (
            not (is_facility_title and not query_asks_facility)
            and float(info_q.get("quality_score") or 0.0) >= 0.78
            and int(info_q.get("fact_hits") or 0) >= 1
        ):
            score = min(1.0, score + 0.05)

        h.relevance_score = round(score, 3)

        # 4. Ijtimoiy tarmoq shovqini (facebook/tiktok/instagram) zaif moslikda kesiladi
        if any(dom == sd or dom.endswith("." + sd) for sd in _SOCIAL_NOISE_HOSTS) and spec_body_hits == 0:
            rejected.append({"title": h.title, "url": h.url, "reason": "social_noise"})
            continue

        # 4.5. Masjid/ko'cha/bekat/maktab nomli chalg'ituvchi sahifalar (masalan "Hazrat Umar masjidi (Toshkent)")
        # Agar foydalanuvchi masjid/ko'cha/bino so'ramagan bo'lsa va savoldagi asosiy boshqa obyektni (masalan "Quddus/Jerusalem")
        # umuman o'z ichiga olmasa, bunday offtopik obyekt sahifasi kesib tashlanadi; aks holda reytingi pasaytiriladi.
        if is_facility_title and not query_asks_facility and not is_broad_news_query:
            # Asl savoldagi noyob aniq tayanchlarning nechtasi (yoki ularning tarjimasi) mos kelganini tekshiramiz
            orig_matched = sum(
                1 for t in orig_specific_tokens
                if _token_matches_blob(t, body_norm, body_words)
            )
            if len(orig_specific_tokens) >= 2 and orig_matched < 2:
                rejected.append({"title": h.title, "url": h.url, "reason": "unrelated_named_facility"})
                continue
            h.relevance_score = round(max(0.05, h.relevance_score - 0.35), 3)

        # 5. Umumiy kunlik / jahon / aniq OAV sayti yangiliklarida barcha sanali yangiliklar o'tadi
        if is_broad_news_query and (h.trust_tier == "trusted" or is_dated_news_item) and not is_wiki_or_wd:
            site_boost = 0.72 if (requested_sites and any(dom == rs or dom.endswith("." + rs) for rs in requested_sites)) else 0.58
            h.relevance_score = max(h.relevance_score, site_boost)
            kept.append(h)
            continue

        # 6. Asosiy Sufficiency tekshiruvi: savolda aniq tayanchlar bor, lekin maqolada 0 moslik
        if specific_tokens:
            if spec_body_hits == 0 and year_hits == 0:
                # Agar hech bir aniq tayanch ham, so'ralgan yil ham mos kelmasa -> aniq offtopik (masalan, "Texas")
                rejected.append({"title": h.title, "url": h.url, "reason": "off_topic_zero_entity_match"})
                continue
            if spec_body_hits == 0 and year_hits > 0 and all_body_hits == 0:
                # Faqat yil tasodifan uchragan, birorta mavzu so'zi yo'q -> offtopik
                rejected.append({"title": h.title, "url": h.url, "reason": "year_only_no_topic_match"})
                continue
            if (
                not is_broad_news_query
                and not h.passport
                and len(orig_specific_tokens) >= 2
                and spec_title_hits == 0
                and spec_body_hits <= 1
                and year_hits == 0
                and h.relevance_score < 0.38
            ):
                # Savolda 2+ aniq tayanch bor, lekin maqola sarlavhasida umuman yo'q va matnda atigi 1 zaif moslik bor -> chalg'ituvchi
                rejected.append({"title": h.title, "url": h.url, "reason": "weak_partial_entity_match"})
                continue
        elif all_body_hits == 0 and year_hits == 0:
            rejected.append({"title": h.title, "url": h.url, "reason": "zero_keyword_match"})
            continue

        # 6.5. Umumiy shaxs ismi (Ism Familiya) mosligi tekshiruvi:
        #      - Wikipedia/Wikidata sahifasida familiya ham, ism ham mos kelishi shart
        #        ("Hayot Shamsiddinov" -> "Hayot Gʻafforov", "Fahriddin Shamsiddinov", "1972-yilgi chempionat" rad etiladi!)
        #      - Yangilik/veb sahifasida familiya bo'lishi shart; agar sarlavhada familiya oldida
        #        vergul/tinish belgisiz bevosita boshqa begona ism tursa ("Fahriddin Shamsiddinov"), rad etiladi
        #        ("losing to Carlsen, Sindarov advances" kabi vergul bilan ajralgan sarlavhalar rad etilmaydi!).
        if person_pair and not is_broad_news_query:
            p_first, p_last = person_pair
            has_first = _token_matches_person_part(p_first, body_norm_lat, body_words_lat)
            has_last = _token_matches_person_part(p_last, body_norm_lat, body_words_lat)
            if is_wiki_or_wd:
                if not (has_first and has_last):
                    rejected.append({"title": h.title, "url": h.url, "reason": "entity_name_mismatch"})
                    continue
            else:
                if not has_last:
                    rejected.append({"title": h.title, "url": h.url, "reason": "entity_name_mismatch"})
                    continue
                if not has_first:
                    title_lat_punct = _ws._cyrillic_to_latin(h.title or "") if hasattr(_ws, "_cyrillic_to_latin") else (h.title or "")
                    title_lat_punct = re.sub(r"[ʻ’‘`´ʼ]", "'", title_lat_punct.lower())
                    m_prev = re.search(rf"(?<![a-z'])([a-z']{{3,28}})[ \t]+{re.escape(p_last[:5])}[a-z']*", title_lat_punct)
                    if m_prev:
                        prev_word = m_prev.group(1)
                        if (
                            prev_word not in _NON_PERSON_CONTEXT_WORDS
                            and prev_word not in _GATE_STOPWORDS
                            and prev_word not in {"is", "the", "of", "by", "vs", "to", "in", "for", "and", "with", "at", "on", "mr", "gm"}
                            and not _token_matches_person_part(p_first, prev_word, {prev_word})
                        ):
                            rejected.append({"title": h.title, "url": h.url, "reason": "conflicting_given_name"})
                            continue

        # 6.6. Muhim mukofot/tadbir tayanch tekshiruvi (masalan "2025 Oskar" so'rovida "Oskar/Oscar"siz tasodifiy 2025 film rad etiladi)
        if not is_broad_news_query and _has_missing_primary_event_anchor(q_norm_lat, body_norm_lat):
            rejected.append({"title": h.title, "url": h.url, "reason": "missing_primary_event_anchor"})
            continue

        kept.append(h)

    # Agar kuchli asosiy maqolalar (`>= 0.75`) topilgan bo'lsa, so'ralmagan masjid/ko'cha/bino sahifalari
    # hamda sarlavhasi aloqasiz zaif chalg'ituvchi sahifalar (`< 0.42`) token byudjetini o'g'irlamasligi
    # va modelni boshqa shaxs/mavzuga og'dirmasligi uchun chiqarib tashlanadi
    query_asks_facility_any = bool(_LOCAL_FACILITY_TITLE_RE.search(q_norm))
    if not query_asks_facility_any and len(kept) >= 2:
        has_strong_primary = any(
            h.relevance_score >= 0.75 and not _LOCAL_FACILITY_TITLE_RE.search(_norm_text(h.title))
            for h in kept
        )
        if has_strong_primary:
            pruned_kept: List[SearchHit] = []
            for h in kept:
                if _LOCAL_FACILITY_TITLE_RE.search(_norm_text(h.title)) and h.relevance_score <= 0.65:
                    rejected.append({"title": h.title, "url": h.url, "reason": "demoted_unrelated_facility"})
                    continue
                pruned_kept.append(h)
            if pruned_kept:
                kept = pruned_kept

    if not is_broad_news_query and specific_tokens and len(kept) >= 2:
        has_high_conf_anchor = any(
            (h.relevance_score >= 0.72 or h.trust_tier == "official_api")
            and (
                bool(h.passport)
                or any(
                    _token_matches_blob(
                        t,
                        _norm_text(h.title),
                        set(re.findall(r"[a-zа-яё0-9']{2,}", _norm_text(h.title))),
                    )
                    for t in specific_tokens
                )
            )
            for h in kept
        )
        if has_high_conf_anchor:
            focused_kept: List[SearchHit] = []
            for h in kept:
                if h.trust_tier == "official_api" or h.passport:
                    focused_kept.append(h)
                    continue
                t_norm_h = _norm_text(h.title)
                t_words_h = set(re.findall(r"[a-zа-яё0-9']{2,}", t_norm_h))
                has_title_anchor = any(_token_matches_blob(t, t_norm_h, t_words_h) for t in specific_tokens)
                if not has_title_anchor and h.relevance_score < 0.42:
                    rejected.append({"title": h.title, "url": h.url, "reason": "pruned_low_relevance_distractor"})
                    continue
                focused_kept.append(h)
            if focused_kept:
                kept = focused_kept

    if not kept:
        return [], rejected, False, "all_hits_rejected_as_off_topic"
    return kept, rejected, True, "sufficient"


def dedupe_and_rank_hits(
    hits: Sequence[SearchHit],
    *,
    max_results: int = 4,
) -> List[SearchHit]:
    """
    Kanonik URL, `(norm_title, source)` va yaqin-dublikat matn (shingle similarity >= 0.74)
    bo'yicha dublikatlarni birlashtiradi, ko'p provayder konsensus bonusini (+0.08/provayder)
    hisoblaydi va MMR bilan xilma-xil Top-K manbalarni saralaydi.
    """
    trust_weight = {
        "official_api": 0.45,
        "trusted": 0.22,
        "web": 0.05,
        "offline_rag": 0.10,
    }
    by_key: Dict[str, SearchHit] = {}
    providers_by_key: Dict[str, set[str]] = {}
    order: List[str] = []

    def _merge_into(target: SearchHit, incoming: SearchHit, target_key: str) -> None:
        if len(incoming.snippet) > len(target.snippet):
            target.snippet = incoming.snippet
        if incoming.table_snippet and not target.table_snippet:
            target.table_snippet = incoming.table_snippet
        if incoming.section and not target.section:
            target.section = incoming.section
        if incoming.passport and not target.passport:
            target.passport = incoming.passport
        if incoming.relevance_score > target.relevance_score:
            target.relevance_score = incoming.relevance_score
        if trust_weight.get(incoming.trust_tier, 0) > trust_weight.get(target.trust_tier, 0):
            target.trust_tier = incoming.trust_tier
        providers_by_key.setdefault(target_key, set()).add(incoming.provider or "live_web")

    for h in hits:
        url_key = canonicalize_url(h.url)
        title_key = f"t:{_norm_text(h.title)}|{h.source}"
        key = url_key or title_key
        if key in by_key:
            _merge_into(by_key[key], h, key)
            continue

        # Turli URL larda deyarli bir xil sindikatlangan/ko'chirilgan matnni birlashtirish
        merged_near_dup = False
        h_text = f"{h.title} {h.snippet[:360]}".strip()
        is_special_h = bool(h.passport or h.trust_tier == "official_api" or "wikidata.org" in (h.source or "").lower())
        if len(h_text) >= 45 and not is_special_h:
            for prev_key in order:
                prev = by_key[prev_key]
                is_special_prev = bool(prev.passport or prev.trust_tier == "official_api" or "wikidata.org" in (prev.source or "").lower())
                if is_special_prev:
                    continue
                prev_text = f"{prev.title} {prev.snippet[:360]}".strip()
                if len(prev_text) >= 45 and _ir_text_hybrid_similarity(h_text, prev_text) >= 0.74:
                    _merge_into(prev, h, prev_key)
                    merged_near_dup = True
                    break

        if not merged_near_dup:
            by_key[key] = h
            providers_by_key[key] = {h.provider or "live_web"}
            order.append(key)

    now_ts = time.time()
    scored_pairs: List[Tuple[float, SearchHit]] = []
    for k in order:
        item = by_key[k]
        prov_cnt = len(providers_by_key.get(k, set()))
        consensus_boost = 0.08 * min(2, max(0, prov_cnt - 1))
        fresh_bonus = 0.0
        if item.pub_ts > 0:
            age_days = max(0.0, (now_ts - item.pub_ts) / 86400.0)
            if age_days <= 3.0:
                fresh_bonus = 0.14
            elif age_days <= 14.0:
                fresh_bonus = 0.07
            elif age_days > 180.0:
                fresh_bonus = -0.10
        total_score = (
            item.relevance_score
            + trust_weight.get(item.trust_tier, 0.0)
            + consensus_boost
            + fresh_bonus
            + (0.04 if item.table_snippet else 0.0)
        )
        scored_pairs.append((total_score, item))

    scored_pairs.sort(
        key=lambda pair: (
            pair[0],
            pair[1].pub_ts,
            1 if pair[1].table_snippet else 0,
            len(pair[1].snippet),
        ),
        reverse=True,
    )

    safe_max = max(1, int(max_results or 4))
    if len(scored_pairs) <= safe_max:
        return [item for _, item in scored_pairs]

    def _is_wikipedia_hit(hit_obj: SearchHit) -> bool:
        src_l = (hit_obj.source or "").lower()
        url_l = (hit_obj.url or "").lower()
        return "wikipedia.org" in src_l or "wikipedia.org" in url_l

    # Rasmiy API va Wikidata pasport slotlarini saqlab, qolgan nomzodlarni MMR + Anti-Wikipedia
    # monopoliyasi bilan xilma-xil tanlaymiz (relevant non-Wikipedia manbalar bor bo'lsa,
    # barcha o'rinlarni faqat Wikipedia egallab olmaydi).
    pinned: List[SearchHit] = []
    regular: List[Tuple[float, SearchHit]] = []
    for sc, item in scored_pairs:
        is_pinned = item.trust_tier == "official_api" or bool(item.passport) or "wikidata.org" in (item.source or "").lower()
        if is_pinned and len(pinned) < max(1, safe_max // 2):
            pinned.append(item)
        else:
            regular.append((sc, item))

    rem_slots = max(0, safe_max - len(pinned))
    if rem_slots == 0 or not regular:
        return pinned[:safe_max]

    wiki_regular = [(sc, it) for sc, it in regular if _is_wikipedia_hit(it)]
    non_wiki_regular = [(sc, it) for sc, it in regular if not _is_wikipedia_hit(it)]

    if rem_slots >= 2 and wiki_regular and non_wiki_regular:
        # Wikipedia uchun maksimal slot: jami safe_max ning yarmigacha (masalan 4 tadan <=2 ta),
        # qolgan o'rinlarga esa eng yuqori balli mustaqil non-Wikipedia manbalarni MMR bilan tanlaymiz.
        wiki_quota = min(len(wiki_regular), max(1, safe_max // 2))
        non_wiki_quota = min(len(non_wiki_regular), max(1, rem_slots - wiki_quota))
        # Agar non-Wikipedia kam bo'lib slot ortib qolsa, qolgan joyni Wikipedia bilan to'ldiramiz
        if wiki_quota + non_wiki_quota < rem_slots:
            wiki_quota = min(len(wiki_regular), rem_slots - non_wiki_quota)

        sel_wiki = _ir_mmr_select(
            wiki_regular,
            top_k=wiki_quota,
            score_fn=lambda pair: pair[0],
            text_fn=lambda pair: f"{pair[1].title} {pair[1].snippet[:400]}",
            lambda_param=0.82,
            hard_dedup_sim=0.86,
        )
        sel_non_wiki = _ir_mmr_select(
            non_wiki_regular,
            top_k=non_wiki_quota,
            score_fn=lambda pair: pair[0],
            text_fn=lambda pair: f"{pair[1].title} {pair[1].snippet[:400]}",
            lambda_param=0.78,
            hard_dedup_sim=0.84,
        )
        diverse_regular = list(sel_wiki) + list(sel_non_wiki)
        if len(diverse_regular) < rem_slots:
            picked_ids = {id(it) for _, it in diverse_regular}
            for pair in regular:
                if len(diverse_regular) >= rem_slots:
                    break
                if id(pair[1]) not in picked_ids:
                    diverse_regular.append(pair)
                    picked_ids.add(id(pair[1]))
    else:
        diverse_regular = _ir_mmr_select(
            regular,
            top_k=rem_slots,
            score_fn=lambda pair: pair[0],
            text_fn=lambda pair: f"{pair[1].title} {pair[1].snippet[:400]}",
            lambda_param=0.82,
            hard_dedup_sim=0.86,
        )

    final_list = pinned + [item for _, item in diverse_regular]
    # Yakuniy tartibni umumiy reyting bo'yicha silliq saqlaymiz
    score_lookup = {id(item): sc for sc, item in scored_pairs}
    final_list.sort(
        key=lambda item: (score_lookup.get(id(item), item.relevance_score), 1 if item.table_snippet else 0, len(item.snippet)),
        reverse=True,
    )
    return final_list[:safe_max]


class SearchOrchestrator:
    """
    Barcha qidiruv qatlamlarini (`live_web_search`, `ephemeral_web_search`, ixtiyoriy
    tashqi provayderlar va `verify_and_reconcile_grounding_sources`) bitta toza interfeysda
    boshqaruvchi yagona orkestrator.
    """

    def __init__(
        self,
        *,
        live_web_fn: Optional[Callable[..., Dict[str, Any]]] = None,
        ephemeral_enrich_fn: Optional[Callable[..., Dict[str, Any]]] = None,
        verify_fn: Optional[Callable[..., Dict[str, Any]]] = None,
        format_block_fn: Optional[Callable[[Sequence[Dict[str, Any]]], str]] = None,
        extra_providers: Optional[Sequence[Tuple[str, Callable[..., Sequence[Dict[str, Any]]]]]] = None,
    ) -> None:
        self._live_web_fn = live_web_fn or _ws.live_web_search
        self._ephemeral_enrich_fn = ephemeral_enrich_fn
        self._verify_fn = verify_fn or _pr.verify_and_reconcile_grounding_sources
        self._format_block_fn = format_block_fn or _ws.format_web_context_block
        self._extra_providers: List[Tuple[str, Callable[..., Sequence[Dict[str, Any]]]]] = list(
            extra_providers or ()
        )

    def _invoke_live_web(self, query: str, *, max_results: int, timeout: float) -> Dict[str, Any]:
        try:
            sig = inspect.signature(self._live_web_fn).parameters
        except Exception:
            sig = {}
        if "timeout" in sig:
            res = self._live_web_fn(query, max_results=max_results, timeout=timeout)
        else:
            res = self._live_web_fn(query, max_results=max_results)
        return res if isinstance(res, dict) else {}

    def search(
        self,
        query: str,
        *,
        knowledge_lane: str = "general_rag",
        max_results: int = 4,
        timeout: float = _ws.DEFAULT_WEB_TIMEOUT_SEC,
        allow_ephemeral_enrich: bool = False,
        rag_sources: Sequence[Dict[str, Any]] = (),
        cancel_check: Optional[Callable[[], bool]] = None,
        apply_sufficiency_gate: bool = True,
        session_id: str = "",
        use_token_budget_packer: bool = False,
        max_context_tokens: int = 500,
        count_tokens_fn: Optional[Callable[[str], int]] = None,
        session_cache_db_path: Optional[str] = None,
    ) -> SearchResult:
        """
        Yagona qidiruv oqimi (1 + 2-bosqich):
          1) Asosiy `live_web_fn` (+ ro'yxatdan o'tgan `extra_providers`, jumladan Wikidata API) chaqiriladi.
          2) `allow_ephemeral_enrich=True` bo'lsa va manba bo'sh/zaif/ism-familiyasiz bo'lsa,
             `ephemeral_enrich_fn` bilan zero-persist boyitish qilinadi.
          3) Evidence Sufficiency Gate barcha offtopik shovqinni (Texas, Britannica, aloqasiz masjid/ko'cha) kesib tashlaydi.
          4) `session_id` berilgan bo'lsa: top-4 manba alohida `session_web_cache.db` (FTS5) disk buferiga
             1,500 belgigacha yoziladi; jonli qidiruv bo'sh qolsa eski sessiya buferidan `<5ms` da tiklanadi.
          5) Yagona URL dedup + reyting + `verify_and_reconcile_grounding_sources` + aniq `≤ 500 token` packer bajariladi.
        """
        clean_q = (query or "").strip()
        if not clean_q:
            return SearchResult(ok=False, query="", sufficiency_ok=False, sufficiency_reason="empty_query")

        raw_hits: List[SearchHit] = []
        providers_used: List[str] = []
        warning = ""
        preformatted_ctx = ""

        if cancel_check and cancel_check():
            return SearchResult(ok=False, query=clean_q, sufficiency_ok=False, sufficiency_reason="cancelled")

        # Jonli kunlik yangilik / OAV sayti so'rovlarida ensiklopedik extra provayderlar
        # (wikidata / openalex / mdn_docs) ortiqcha vaqt sarflamasligi va sanasiz stub qo'shmasligi uchun o'tkazib yuboriladi
        is_pure_news_req = bool(
            knowledge_lane == "live_news"
            and (
                (hasattr(_ws, "is_explicit_news_search_query") and _ws.is_explicit_news_search_query(clean_q))
                or (hasattr(_ws, "extract_requested_news_sites") and bool(_ws.extract_requested_news_sites(clean_q)))
            )
        )
        active_extras = (
            [
                (pn, pf)
                for pn, pf in self._extra_providers
                if pn not in ("wikidata", "openalex", "mdn_docs")
            ]
            if is_pure_news_req
            else list(self._extra_providers)
        )

        if not active_extras:
            # Tezkor 1-oqimli yo'l (qo'shimcha provayder yo'q bo'lganda thread ochmaymiz)
            try:
                web_res = self._invoke_live_web(clean_q, max_results=max_results, timeout=timeout)
                providers_used.append("live_web")
                warning = str(web_res.get("warning") or "").strip()
                if web_res.get("ok") and web_res.get("results"):
                    preformatted_ctx = str(web_res.get("web_context") or "").strip()
                    for item in web_res["results"]:
                        hit = _hit_from_raw(item, provider="live_web")
                        if hit:
                            raw_hits.append(hit)
            except Exception as exc:
                warning = "Qidiruv xizmati vaqtincha mavjud emas; oflayn rejimda davom etilmoqda."
                print(f"[SearchOrchestrator][LiveWeb][NonFatal] {exc}", flush=True)
        else:
            # 3-bosqich Parallel Fan-Out: asosiy `live_web` + Wikidata + OpenAlex + MDN bir vaqtda ishlaydi
            # va Stop/timeout bo'lganda kutib qolmasdan (`wait=False`) darhol qaytadi.
            def _run_extra(p_name: str, p_fn: Callable[..., Sequence[Dict[str, Any]]]) -> Tuple[str, List[Dict[str, Any]]]:
                try:
                    p_sig = inspect.signature(p_fn).parameters
                except Exception:
                    p_sig = {}
                p_kwargs: Dict[str, Any] = {
                    "max_results": min(max_results, 2),
                    "timeout": min(float(timeout), 2.5),
                }
                if "knowledge_lane" in p_sig:
                    p_kwargs["knowledge_lane"] = knowledge_lane
                items = p_fn(clean_q, **p_kwargs) or []
                return p_name, list(items)

            pool = concurrent.futures.ThreadPoolExecutor(
                max_workers=min(6, 1 + len(active_extras)),
                thread_name_prefix="search_fanout",
            )
            try:
                live_fut = pool.submit(self._invoke_live_web, clean_q, max_results=max_results, timeout=timeout)
                extra_futs: Dict[concurrent.futures.Future[Any], str] = {}
                for prov_name, prov_fn in active_extras:
                    extra_futs[pool.submit(_run_extra, prov_name, prov_fn)] = prov_name

                pending: set[concurrent.futures.Future[Any]] = {live_fut, *extra_futs.keys()}
                deadline = time.monotonic() + max(1.5, float(timeout)) + 0.85
                cancelled_mid = False

                while pending:
                    if cancel_check and cancel_check():
                        cancelled_mid = True
                        break
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        break
                    done_now, pending = concurrent.futures.wait(
                        pending,
                        timeout=min(0.15, rem),
                        return_when=concurrent.futures.FIRST_COMPLETED,
                    )
                    for fut in done_now:
                        if fut is live_fut:
                            try:
                                web_res = fut.result()
                                providers_used.append("live_web")
                                warning = str(web_res.get("warning") or "").strip()
                                if web_res.get("ok") and web_res.get("results"):
                                    preformatted_ctx = str(web_res.get("web_context") or "").strip()
                                    for item in web_res["results"]:
                                        hit = _hit_from_raw(item, provider="live_web")
                                        if hit:
                                            raw_hits.append(hit)
                            except Exception as exc:
                                warning = "Qidiruv xizmati vaqtincha mavjud emas; oflayn rejimda davom etilmoqda."
                                print(f"[SearchOrchestrator][LiveWeb][NonFatal] {exc}", flush=True)
                        else:
                            p_name = extra_futs.get(fut, "extra")
                            try:
                                _pn, prov_items = fut.result()
                                if prov_items:
                                    providers_used.append(p_name)
                                    for item in prov_items:
                                        hit = _hit_from_raw(item, provider=p_name)
                                        if hit:
                                            raw_hits.append(hit)
                            except Exception as prov_exc:
                                print(f"[SearchOrchestrator][Provider:{p_name}][NonFatal] {prov_exc}", flush=True)

                if cancelled_mid:
                    return SearchResult(ok=False, query=clean_q, sufficiency_ok=False, sufficiency_reason="cancelled")
            finally:
                pool.shutdown(wait=False, cancel_futures=True)

        # Birlamchi filtr + zarurat bo'lsa chuqur ephemeral boyitish (1 marta)
        if apply_sufficiency_gate:
            filtered_hits, rejected_hits, suff_ok, suff_reason = evaluate_evidence_sufficiency(
                clean_q,
                raw_hits,
                knowledge_lane=knowledge_lane,
            )
        else:
            filtered_hits, rejected_hits, suff_ok, suff_reason = list(raw_hits), [], bool(raw_hits), "bypassed"

        if (
            allow_ephemeral_enrich
            and self._ephemeral_enrich_fn is not None
            and not (cancel_check and cancel_check())
        ):
            legacy_now = [h.to_legacy_dict() for h in filtered_hits]
            pre_verify = self._verify_fn(
                clean_q,
                rag_sources,
                legacy_now,
                knowledge_lane=knowledge_lane,
            )
            has_wiki = any("wikipedia.org" in (h.source or "").lower() for h in filtered_hits)
            has_non_wiki_web = any(
                "wikipedia.org" not in (h.source or "").lower()
                and "wikidata.org" not in (h.source or "").lower()
                for h in filtered_hits
            )
            total_snip_chars = sum(len((h.snippet or "").strip()) for h in filtered_hits)
            need_enrich = (
                not filtered_hits
                or bool(pre_verify.get("missing_requested_names"))
                or (knowledge_lane == "general_rag" and not has_wiki)
                or (knowledge_lane != "live_news" and has_wiki and not has_non_wiki_web)
                or (knowledge_lane != "live_news" and total_snip_chars < 650)
            )
            if need_enrich:
                try:
                    eph_res = self._ephemeral_enrich_fn(
                        clean_q,
                        max_results=max(4, max_results),
                        timeout_sec=min(2.4, timeout),
                    )
                    eph_items = list(eph_res.get("results") or []) if isinstance(eph_res, dict) else []
                    if eph_items:
                        providers_used.append("ephemeral_deep")
                        extra_hits: List[SearchHit] = []
                        for item in eph_items:
                            hit = _hit_from_raw(item, provider="ephemeral_deep")
                            if hit:
                                extra_hits.append(hit)
                        if extra_hits:
                            if apply_sufficiency_gate:
                                e_kept, e_rej, _, _ = evaluate_evidence_sufficiency(
                                    clean_q,
                                    extra_hits,
                                    knowledge_lane=knowledge_lane,
                                )
                                filtered_hits.extend(e_kept)
                                rejected_hits.extend(e_rej)
                            else:
                                filtered_hits.extend(extra_hits)
                except Exception as eph_exc:
                    print(f"[SearchOrchestrator][Ephemeral][NonFatal] {eph_exc}", flush=True)

        # Vaqtinchalik sessiya disk buferi (`session_web_cache.db` FTS5):
        # 1) Jonli qidiruv yetarli bo'lmasa, faqat Wikipedia bilan cheklangan bo'lsa yoki eski mavzuga
        #    qaytilgan bo'lsa disk buferidan `<5ms` da qo'shimcha, dublikatsiz faktlarni tiklaydi.
        # 2) Yangi topilgan ishonchli manbalarni (1,800 belgigacha) disk buferiga yozib boradi.
        clean_sid = (session_id or "").strip()
        if clean_sid and not (cancel_check and cancel_check()):
            try:
                import session_web_cache as _swc
                cache_kw: Dict[str, Any] = {}
                if session_cache_db_path:
                    cache_kw["db_path"] = session_cache_db_path
                has_non_wiki_now = any(
                    "wikipedia.org" not in (h.source or "").lower()
                    for h in filtered_hits
                )
                need_session_recall = knowledge_lane != "live_news" and (
                    len(filtered_hits) < max_results or not has_non_wiki_now
                )
                if need_session_recall:
                    existing_urls = [h.url for h in filtered_hits if h.url]
                    cached_items = _swc.query_session_web_chunks(
                        clean_sid,
                        clean_q,
                        knowledge_lane=knowledge_lane,
                        limit=max(1, max_results - min(len(filtered_hits), max_results - 1)),
                        exclude_urls=existing_urls,
                        **cache_kw,
                    )
                    if cached_items:
                        providers_used.append("session_cache")
                        for c_item in cached_items:
                            c_hit = _hit_from_raw(c_item, provider="session_cache")
                            if c_hit:
                                filtered_hits.append(c_hit)
            except Exception as sc_exc:
                print(f"[SearchOrchestrator][SessionCacheQuery][NonFatal] {sc_exc}", flush=True)

        ranked_hits = dedupe_and_rank_hits(filtered_hits, max_results=max_results)
        if allow_ephemeral_enrich and ranked_hits and not (cancel_check and cancel_check()):
            try:
                from ephemeral_search import enrich_truncated_news_hits
                if enrich_truncated_news_hits(
                    ranked_hits,
                    clean_q,
                    max_fetch=2,
                    timeout_sec=min(1.6, max(0.8, float(timeout) * 0.45)),
                ):
                    if "news_lead_enrich" not in providers_used:
                        providers_used.append("news_lead_enrich")
            except Exception:
                pass
        legacy_hits = [h.to_legacy_dict() for h in ranked_hits]

        if clean_sid and legacy_hits and not (cancel_check and cancel_check()):
            try:
                import session_web_cache as _swc
                cache_kw_s: Dict[str, Any] = {}
                if session_cache_db_path:
                    cache_kw_s["db_path"] = session_cache_db_path
                _swc.store_session_web_hits(
                    clean_sid,
                    [
                        {**h.to_legacy_dict(), "trust_tier": h.trust_tier}
                        for h in ranked_hits
                    ],
                    knowledge_lane=knowledge_lane,
                    query=clean_q,
                    count_tokens_fn=count_tokens_fn,
                    **cache_kw_s,
                )
            except Exception as sc_store_exc:
                print(f"[SearchOrchestrator][SessionCacheStore][NonFatal] {sc_store_exc}", flush=True)

        verification = self._verify_fn(
            clean_q,
            rag_sources,
            legacy_hits,
            knowledge_lane=knowledge_lane,
        )

        # Agar 2-bosqich aniq token-byudjetli qadoqlovchi (`≤ 500 token`, jadvallarda `≤ 700 token`) yoqilgan bo'lsa,
        # uni ishlatamiz; aks holda eski moslik uchun preformatted_ctx / format_block_fn ni saqlaymiz.
        if legacy_hits:
            if use_token_budget_packer:
                try:
                    import session_web_cache as _swc
                    packed_ctx = _swc.pack_hits_to_token_budget(
                        clean_q,
                        legacy_hits,
                        max_tokens=max_context_tokens,
                        table_max_tokens=max(700, int(max_context_tokens) + 250),
                        count_tokens_fn=count_tokens_fn,
                    )
                    web_context = packed_ctx or self._format_block_fn(legacy_hits)
                except Exception:
                    web_context = self._format_block_fn(legacy_hits)
            elif (
                preformatted_ctx
                and not rejected_hits
                and "ephemeral_deep" not in providers_used
                and len(providers_used) == 1
                and len(legacy_hits) == len(raw_hits)
            ):
                web_context = preformatted_ctx
            else:
                web_context = self._format_block_fn(legacy_hits)
            suff_ok = True
            suff_reason = "sufficient"
        else:
            web_context = ""
            suff_ok = False
            if not suff_reason or suff_reason == "sufficient":
                suff_reason = "no_hits"

        return SearchResult(
            ok=bool(legacy_hits),
            query=clean_q,
            hits=ranked_hits,
            rejected_hits=rejected_hits,
            web_context=web_context,
            warning=warning,
            sufficiency_ok=suff_ok,
            sufficiency_reason=suff_reason,
            verification=verification,
            providers_used=providers_used,
        )
