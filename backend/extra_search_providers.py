"""
Ixtisoslashgan Kalitsiz Qidiruv Provayderlari (Phase 3):
  1. `openalex_search_provider` — OpenAlex API (`api.openalex.org`) ilmiy, tibbiy, fizika/kimyo/biologiya/AI
     tadqiqot maqolalari va ularning `abstract_inverted_index` dan tiklangan aniq xulosalari.
  2. `mdn_docs_search_provider` — MDN Web Docs API (`developer.mozilla.org/api/v1/search`) JavaScript,
     TypeScript, CSS, HTML, DOM, HTTP va Web API hujjatlari uchun.

Har ikkala provayder:
  - API kalit talab qilmaydi;
  - Faqat o'z yo'nalishiga mos savollarda ishga tushadi (shovqin va ortiqcha tarmoq so'rovisiz);
  - Tarmoq xatosi yoki timeout bo'lganda sokin `[]` qaytaradi.
"""

from __future__ import annotations

import json
import re
import urllib.parse
from typing import Any, Callable, Dict, List, Optional

import web_search as _ws

_OPENALEX_API = "https://api.openalex.org/works"
_MDN_SEARCH_API = "https://developer.mozilla.org/api/v1/search"

# Ilmiy / tibbiy / akademik savollar uchun OpenAlex darvozasi
_ACADEMIC_QUERY_RE = re.compile(
    r"\b(?:"
    r"tadqiqot\w*|ilmiy|maqola\w*|nazariya\w*|teorema\w*|gipoteza\w*|"
    r"kvant\w*|relativ\w*|nisbiylik|gravitatsiya|termodinamika|elektromagnit|"
    r"genetik\w*|dnk|rnk|crispr|hujayra\w*|mutatsiya\w*|evolyutsiya|"
    r"tibbiyot\w*|kasallik\w*|vaksina\w*|antibiotik\w*|virus\w*|bakteriya\w*|neyron\w*|"
    r"kimyo\w*|molekula\w*|atom\w*|katalizator\w*|fizika\w*|biologiya\w*|astronomi\w*|astrofizik\w*|"
    r"algoritm\w*|mashinali\s+o'?qitish|chuqur\s+o'?qitish|transformer\w*|llm|"
    r"research|study|studies|paper|journal|arxiv|scientific|theorem|hypothesis|"
    r"quantum|relativity|genetics|genome|dna|rna|vaccine|disease|clinical|neural|molecule|physics|biology|chemistry"
    r")\b",
    re.IGNORECASE,
)

# Web / Frontend / Browser API savollar uchun MDN darvozasi
_WEB_DEV_QUERY_RE = re.compile(
    r"\b(?:"
    r"javascript|js|typescript|ts|ecmascript|css|html|html5|dom|bom|"
    r"flexbox|grid|media\s+query|canvas|svg|aria|shadow\s+dom|web\s*api|"
    r"fetch|promise|async|await|eventloop|event\s+loop|closure|prototype|"
    r"cors|http|https|header\w*|cookie\w*|localstorage|sessionstorage|indexeddb|"
    r"websocket|sse|eventsource|service\s+worker|web\s+worker|intersectionobserver|"
    r"mutationobserver|resizeobserver|abortcontroller|urlsearchparams|formdata|"
    r"addEventListener|querySelector|requestAnimationFrame|intl"
    r")\b",
    re.IGNORECASE,
)


def _default_http_get(url: str, *, timeout: float) -> str:
    return _ws._http_get_text(
        url,
        timeout=timeout,
        max_bytes=160_000,
        user_agent=_ws._APP_USER_AGENT,
    )


def reconstruct_openalex_abstract(inverted_index: Any, *, max_words: int = 110) -> str:
    """OpenAlex `abstract_inverted_index` ({word: [pos1, pos2]}) ni o'qilishi toza matnga tiklaydi."""
    if not isinstance(inverted_index, dict) or not inverted_index:
        return ""
    positioned: List[tuple[int, str]] = []
    for word, positions in inverted_index.items():
        if not isinstance(word, str) or not isinstance(positions, list):
            continue
        clean_w = word.strip()
        if not clean_w:
            continue
        for pos in positions:
            if isinstance(pos, int) and pos >= 0:
                positioned.append((pos, clean_w))
    if not positioned:
        return ""
    positioned.sort(key=lambda pair: pair[0])
    words = [w for _p, w in positioned[:max_words]]
    text = re.sub(r"\s+", " ", " ".join(words)).strip()
    return text


def _build_academic_search_query(query: str) -> str:
    raw = (query or "").strip()
    if not raw:
        return ""
    try:
        en_q = _ws._build_english_fallback_query(raw)
    except Exception:
        en_q = ""
    cand = (en_q or raw).strip(" ?!.,;:\"'()")
    cand = re.sub(r"\s+", " ", cand).strip()
    if len(cand) < 3:
        return ""
    return cand[:100]


def openalex_search_provider(
    query: str,
    *,
    max_results: int = 2,
    timeout: float = 2.2,
    knowledge_lane: str = "general_rag",
    http_get_fn: Optional[Callable[..., str]] = None,
) -> List[Dict[str, str]]:
    """
    Ilmiy/akademik/tibbiy so'rovlarda OpenAlex API dan top-2 maqola + abstrakt qaytaradi.
    Faqat `general_rag` lane va ilmiy signal bo'lganda ishga tushadi.
    """
    if knowledge_lane != "general_rag":
        return []
    if not _ACADEMIC_QUERY_RE.search(query or ""):
        return []

    search_q = _build_academic_search_query(query)
    if not search_q:
        return []

    fetcher = http_get_fn or _default_http_get
    limit_n = max(1, min(int(max_results or 2), 3))
    per_req_timeout = max(0.8, min(float(timeout or 2.2), 2.5))

    qs = urllib.parse.urlencode({
        "search": search_q,
        "per-page": str(limit_n + 1),
        "select": "id,doi,title,publication_year,cited_by_count,is_retracted,primary_location,abstract_inverted_index",
    })
    try:
        raw = fetcher(f"{_OPENALEX_API}?{qs}", timeout=per_req_timeout)
        if not raw:
            return []
        payload = json.loads(raw)
    except Exception:
        return []

    works = payload.get("results") if isinstance(payload, dict) else None
    if not isinstance(works, list):
        return []

    out: List[Dict[str, str]] = []
    for w in works:
        if not isinstance(w, dict) or w.get("is_retracted"):
            continue
        title = re.sub(r"\s+", " ", str(w.get("title") or "").strip())
        if not title:
            continue
        abstract = reconstruct_openalex_abstract(w.get("abstract_inverted_index"), max_words=100)
        year = w.get("publication_year")
        cited = w.get("cited_by_count")
        venue = ""
        prim_loc = w.get("primary_location")
        if isinstance(prim_loc, dict):
            src_obj = prim_loc.get("source")
            if isinstance(src_obj, dict):
                venue = str(src_obj.get("display_name") or "").strip()
        url = ""
        if isinstance(prim_loc, dict):
            url = str(prim_loc.get("landing_page_url") or "").strip()
        if not url:
            url = str(w.get("doi") or w.get("id") or "").strip()

        meta_bits: List[str] = []
        if year:
            meta_bits.append(f"Yil: {year}")
        if venue:
            meta_bits.append(f"Nashr: {venue[:70]}")
        if isinstance(cited, int) and cited >= 20:
            meta_bits.append(f"Iqtiboslar: {cited}")

        parts: List[str] = []
        if meta_bits:
            parts.append("; ".join(meta_bits) + ".")
        if abstract:
            parts.append(abstract)
        snippet = " ".join(parts).strip()
        if len(snippet) < 35:
            continue

        out.append({
            "title": title[:150],
            "url": url,
            "snippet": snippet[:680],
            "source": "openalex.org",
            "domain": "openalex.org",
        })
        if len(out) >= limit_n:
            break
    return out


def mdn_docs_search_provider(
    query: str,
    *,
    max_results: int = 2,
    timeout: float = 2.2,
    knowledge_lane: str = "tech_rag",
    http_get_fn: Optional[Callable[..., str]] = None,
) -> List[Dict[str, str]]:
    """
    Frontend / Web API / JS / TS / CSS / HTML so'rovlarida MDN Web Docs API dan rasmiy hujjat qaytaradi.
    Faqat `tech_rag` lane va web/frontend signali bo'lganda ishga tushadi.
    """
    if knowledge_lane != "tech_rag":
        return []
    raw_q = (query or "").strip()
    if not raw_q or not _WEB_DEV_QUERY_RE.search(raw_q):
        return []

    # MDN qidiruvi uchun eng muhim texnik terminlarni qoldiramiz
    clean_q = re.sub(r"\s+", " ", raw_q.strip(" ?!.,;:\"'()"))[:100]
    fetcher = http_get_fn or _default_http_get
    limit_n = max(1, min(int(max_results or 2), 3))
    per_req_timeout = max(0.8, min(float(timeout or 2.2), 2.5))

    qs = urllib.parse.urlencode({
        "q": clean_q,
        "locale": "en-US",
        "size": str(limit_n),
    })
    try:
        raw = fetcher(f"{_MDN_SEARCH_API}?{qs}", timeout=per_req_timeout)
        if not raw:
            return []
        payload = json.loads(raw)
    except Exception:
        return []

    docs = payload.get("documents") if isinstance(payload, dict) else None
    if not isinstance(docs, list):
        return []

    out: List[Dict[str, str]] = []
    for doc in docs:
        if not isinstance(doc, dict):
            continue
        title = re.sub(r"\s+", " ", str(doc.get("title") or "").strip())
        summary = re.sub(r"\s+", " ", str(doc.get("summary") or "").strip())
        mdn_url = str(doc.get("mdn_url") or "").strip()
        if not title or not summary:
            continue
        full_url = f"https://developer.mozilla.org{mdn_url}" if mdn_url.startswith("/") else mdn_url
        out.append({
            "title": f"{title} — MDN Web Docs"[:150],
            "url": full_url,
            "snippet": summary[:560],
            "source": "developer.mozilla.org",
            "domain": "developer.mozilla.org",
        })
        if len(out) >= limit_n:
            break
    return out
