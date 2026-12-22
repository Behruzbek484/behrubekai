"""
Wikidata API Qidiruv Provayderi (kalitsiz, tezkor JSON, ko'p tilli UZ/EN/RU).

Maqsad:
  - Tarixiy shaxslar, sulolalar, janglar, laqablar/unvonlar ("Qizil Sulton" -> "Abdul Hamid II"),
    poytaxtlar, yillar (tug'ilish/vafot/voqea sanasi) bo'yicha yuqori ishonchli tuzilmali fakt berish.
  - `SearchOrchestrator(extra_providers=[("wikidata", wikidata_search_provider)])` interfeysiga
    to'liq mos, hech qanday API kalit talab qilmaydi va tarmoq xatosida sokin `[]` qaytaradi.
"""

from __future__ import annotations

import json
import re
import urllib.parse
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import web_search as _ws

_WIKIDATA_API = "https://www.wikidata.org/w/api.php"

# Asosiy vaqt va fakt xossalari (Qo'shimcha tarmoq so'rovisiz sanalar va qisqa qiymatlarni olish)
_TIME_PROPS: Tuple[Tuple[str, str], ...] = (
    ("P569", "Tug'ilgan"),
    ("P570", "Vafot etgan"),
    ("P585", "Sana"),
    ("P580", "Boshlanishi"),
    ("P582", "Tugashi"),
    ("P571", "Tashkil topgan"),
    ("P576", "Tugatilgan"),
)

# Bog'langan obyekt xossalari — bitta umumiy `wbgetentities&props=labels` so'rovida yechiladi
_ENTITY_PROPS: Tuple[Tuple[str, str], ...] = (
    ("P31", "Turi"),
    ("P17", "Davlat"),
    ("P27", "Fuqaroligi"),
    ("P53", "Sulola/Oila"),
    ("P39", "Lavozim"),
    ("P276", "Joylashuv"),
    ("P710", "Ishtirokchilar"),
)

_SKIP_WIKIDATA_LANES = frozenset({"live_news", "tech_rag"})
_NO_WIKIDATA_PATTERNS = re.compile(
    r"\b(?:ob-havo|ob\s+havo|weather|valyuta|kurs\w*|dollar|yevro|rubl|"
    r"bugungi\s+yangilik|so'?nggi\s+yangilik|latest\s+news|headlines|"
    r"python|javascript|typescript|react|fastapi|docker|sql|html|css|regex)\b",
    re.IGNORECASE,
)


def _format_wikidata_time(raw_time: str) -> str:
    """Wikidata '+1402-07-20T00:00:00Z' yoki '-0323-06-11T00:00:00Z' ni qisqa o'qilishi oson sanaga aylantiradi."""
    s = (raw_time or "").strip()
    m = re.match(r"^([+-]?)(\d{1,4})-(\d{2})-(\d{2})", s)
    if not m:
        return ""
    sign, year_s, month_s, day_s = m.groups()
    year = int(year_s)
    if year == 0:
        return ""
    era = "mil. avv. " if sign == "-" else ""
    if month_s == "00" or day_s == "00":
        return f"{era}{year}"
    return f"{era}{year}-{month_s}-{day_s}"


def _extract_time_claims(claims: Dict[str, Any]) -> List[str]:
    out: List[str] = []
    if not isinstance(claims, dict):
        return out
    for pid, label in _TIME_PROPS:
        stmts = claims.get(pid)
        if not isinstance(stmts, list) or not stmts:
            continue
        for stmt in stmts[:2]:
            try:
                val = stmt["mainsnak"]["datavalue"]["value"]
                t_str = _format_wikidata_time(str(val.get("time") or ""))
                if t_str:
                    out.append(f"{label}: {t_str}")
                    break
            except Exception:
                continue
    return out


def _extract_linked_qid_claims(claims: Dict[str, Any], *, max_per_prop: int = 2) -> List[Tuple[str, List[str]]]:
    """Bog'langan xossalardan (`P31`, `P17`, `P53`, `P39`, `P276`, `P710`) QID ro'yxatini ajratadi."""
    out: List[Tuple[str, List[str]]] = []
    if not isinstance(claims, dict):
        return out
    for pid, label in _ENTITY_PROPS:
        stmts = claims.get(pid)
        if not isinstance(stmts, list) or not stmts:
            continue
        qids: List[str] = []
        seen_q: set[str] = set()
        for stmt in stmts[:4]:
            try:
                val = stmt["mainsnak"]["datavalue"]["value"]
                qid = str(val.get("id") or "").strip() if isinstance(val, dict) else ""
                if re.match(r"^Q\d+$", qid) and qid not in seen_q:
                    seen_q.add(qid)
                    qids.append(qid)
                    if len(qids) >= max_per_prop:
                        break
            except Exception:
                continue
        if qids:
            out.append((label, qids))
    return out


def _resolve_linked_qid_labels(
    qids: Sequence[str],
    *,
    fetcher: Callable[..., str],
    timeout: float,
) -> Dict[str, str]:
    """Ko'pi bilan 18 ta bog'langan QID ning UZ/EN/RU nomlarini BITTA batched so'rovda oladi."""
    unique_qids: List[str] = []
    seen: set[str] = set()
    for q in qids:
        if re.match(r"^Q\d+$", q) and q not in seen:
            seen.add(q)
            unique_qids.append(q)
            if len(unique_qids) >= 18:
                break
    if not unique_qids:
        return {}

    qs = urllib.parse.urlencode({
        "action": "wbgetentities",
        "ids": "|".join(unique_qids),
        "props": "labels",
        "languages": "uz|en|ru",
        "format": "json",
    })
    try:
        raw = fetcher(f"{_WIKIDATA_API}?{qs}", timeout=timeout)
        if not raw:
            return {}
        parsed = json.loads(raw)
        ents = parsed.get("entities")
        if not isinstance(ents, dict):
            return {}
    except Exception:
        return {}

    labels_map: Dict[str, str] = {}
    for qid in unique_qids:
        ent = ents.get(qid)
        if isinstance(ent, dict):
            lbl = _pick_lang_value(ent.get("labels") or {}, ("uz", "en", "ru"))
            if lbl:
                labels_map[qid] = lbl
    return labels_map


def _pick_lang_value(lang_map: Dict[str, Any], order: Sequence[str] = ("uz", "en", "ru")) -> str:
    if not isinstance(lang_map, dict):
        return ""
    for lang in order:
        item = lang_map.get(lang)
        if isinstance(item, dict) and item.get("value"):
            return str(item["value"]).strip()
    return ""


def _pick_aliases(aliases_map: Dict[str, Any], limit: int = 5) -> List[str]:
    if not isinstance(aliases_map, dict):
        return []
    out: List[str] = []
    seen: set[str] = set()
    for lang in ("uz", "en", "ru"):
        arr = aliases_map.get(lang)
        if not isinstance(arr, list):
            continue
        for entry in arr:
            val = str(entry.get("value") or "").strip() if isinstance(entry, dict) else ""
            low = val.lower()
            if val and low not in seen and len(val) <= 60:
                seen.add(low)
                out.append(val)
                if len(out) >= limit:
                    return out
    return out


def _build_wikidata_candidates(query: str) -> List[Tuple[str, str]]:
    """
    Wikidata `wbsearchentities` uchun 1–2 ta ixcham (search_text, language) nomzod tuzadi.
    Ko'p obyektli savollarda ("Quddus Umar ibn Hattob") har bir asosiy nomni tozalab beradi.
    """
    raw = (query or "").strip()
    if not raw or _NO_WIKIDATA_PATTERNS.search(raw):
        return []

    candidates: List[Tuple[str, str]] = []
    seen: set[Tuple[str, str]] = set()

    def _add(term: str, lang: str) -> None:
        clean = re.sub(r"\s+", " ", (term or "").strip(" ?!.,:;\"'()[]"))
        if len(clean) < 3 or len(clean) > 80:
            return
        key = (clean.lower(), lang)
        if key not in seen:
            seen.add(key)
            candidates.append((clean, lang))

    en_q = ""
    try:
        en_q = _ws._build_english_fallback_query(raw)
    except Exception:
        en_q = ""

    # Inglizcha qidiruv Wikidata da eng keng qamrovga ega
    if en_q:
        _add(en_q, "en")
        # Agar 4+ so'z bo'lsa, dastlabki 3 so'zni ham sinab ko'ramiz (masalan "Battle of Ankara")
        en_parts = en_q.split()
        if len(en_parts) >= 4:
            _add(" ".join(en_parts[:3]), "en")

    # Asl o'zbekcha toza tayanch
    try:
        uz_clean = _ws._build_uz_wiki_search_query(raw)
    except Exception:
        uz_clean = ""
    if uz_clean and uz_clean.lower() != en_q.lower():
        _add(uz_clean, "uz")

    return candidates[:2]


def _default_http_get(url: str, *, timeout: float) -> str:
    return _ws._http_get_text(
        url,
        timeout=timeout,
        max_bytes=160_000,
        user_agent=_ws._APP_USER_AGENT,
    )


def wikidata_search_provider(
    query: str,
    *,
    max_results: int = 2,
    timeout: float = 2.2,
    knowledge_lane: str = "general_rag",
    http_get_fn: Optional[Callable[..., str]] = None,
) -> List[Dict[str, str]]:
    """
    Wikidata `wbsearchentities` + `wbgetentities` (+ 1 ta batched linked-QID labels) orqali
    tuzilmali obyekt pasportini qaytaradi.
    Faqat faktik/tarixiy/ilmiy (`general_rag`) so'rovlarda ishlaydi; `live_news`/`tech_rag` ni o'tkazib yuboradi.
    """
    if knowledge_lane in _SKIP_WIKIDATA_LANES:
        return []
    candidates = _build_wikidata_candidates(query)
    if not candidates:
        return []

    fetcher = http_get_fn or _default_http_get
    limit_n = max(1, min(int(max_results or 2), 3))
    per_req_timeout = max(0.8, min(float(timeout or 2.2), 2.5))

    found_qids: List[str] = []
    search_meta: Dict[str, Dict[str, str]] = {}

    for term, lang in candidates:
        if len(found_qids) >= limit_n:
            break
        qs = urllib.parse.urlencode({
            "action": "wbsearchentities",
            "search": term,
            "language": lang,
            "uselang": "en",
            "type": "item",
            "limit": str(limit_n),
            "format": "json",
        })
        try:
            raw = fetcher(f"{_WIKIDATA_API}?{qs}", timeout=per_req_timeout)
        except Exception:
            continue
        if not raw:
            continue
        try:
            payload = json.loads(raw)
        except Exception:
            continue
        for item in (payload.get("search") or []):
            if not isinstance(item, dict):
                continue
            qid = str(item.get("id") or "").strip()
            if not re.match(r"^Q\d+$", qid):
                continue
            desc_low = str(item.get("description") or "").lower()
            # Wikimedia disambiguation / template / category shovqinini chiqarib tashlaymiz
            if any(bad in desc_low for bad in ("wikimedia disambiguation", "wikimedia category", "wikimedia template", "wikimedia list")):
                continue
            if qid not in search_meta:
                found_qids.append(qid)
                search_meta[qid] = {
                    "label": str(item.get("label") or qid).strip(),
                    "description": str(item.get("description") or "").strip(),
                    "url": f"https://www.wikidata.org/wiki/{qid}",
                }
            if len(found_qids) >= limit_n:
                break

    if not found_qids:
        return []

    # 2-qadam: topilgan QID larning barchasini bitta `wbgetentities` so'rovida boyitamiz
    entities_map: Dict[str, Any] = {}
    qs_ent = urllib.parse.urlencode({
        "action": "wbgetentities",
        "ids": "|".join(found_qids[:limit_n]),
        "props": "labels|descriptions|aliases|claims",
        "languages": "uz|en|ru",
        "format": "json",
    })
    try:
        raw_ent = fetcher(f"{_WIKIDATA_API}?{qs_ent}", timeout=per_req_timeout)
        if raw_ent:
            parsed_ent = json.loads(raw_ent)
            if isinstance(parsed_ent.get("entities"), dict):
                entities_map = parsed_ent["entities"]
    except Exception:
        entities_map = {}

    # 3-qadam: barcha bog'langan xossalardagi QID larni yig'ib, BITTA batched so'rovda nomini olamiz
    linked_by_qid: Dict[str, List[Tuple[str, List[str]]]] = {}
    all_linked_qids: List[str] = []
    for qid in found_qids[:limit_n]:
        ent = entities_map.get(qid) if isinstance(entities_map, dict) else None
        if isinstance(ent, dict):
            prop_qids = _extract_linked_qid_claims(ent.get("claims") or {}, max_per_prop=2)
            linked_by_qid[qid] = prop_qids
            for _lbl, qlist in prop_qids:
                all_linked_qids.extend(qlist)

    linked_labels: Dict[str, str] = {}
    if all_linked_qids:
        linked_labels = _resolve_linked_qid_labels(
            all_linked_qids,
            fetcher=fetcher,
            timeout=min(per_req_timeout, 1.8),
        )

    results: List[Dict[str, str]] = []
    for qid in found_qids[:limit_n]:
        meta = search_meta[qid]
        ent = entities_map.get(qid) if isinstance(entities_map, dict) else None
        if isinstance(ent, dict):
            label_uz = _pick_lang_value(ent.get("labels") or {}, ("uz",))
            label_en = _pick_lang_value(ent.get("labels") or {}, ("en", "ru"))
            title = label_uz or label_en or meta["label"]
            if label_uz and label_en and label_uz.lower() != label_en.lower():
                title = f"{label_uz} ({label_en})"
            desc = _pick_lang_value(ent.get("descriptions") or {}, ("uz", "en", "ru")) or meta["description"]
            aliases = _pick_aliases(ent.get("aliases") or {}, limit=5)
            time_facts = _extract_time_claims(ent.get("claims") or {})
        else:
            title = meta["label"]
            desc = meta["description"]
            aliases = []
            time_facts = []

        # Bog'langan obyekt pasport maydonlari (Turi, Davlat, Sulola/Oila, Lavozim, Joylashuv, Ishtirokchilar)
        entity_facts: List[str] = []
        for prop_label, qlist in linked_by_qid.get(qid, ()):
            names = [linked_labels[q] for q in qlist if q in linked_labels]
            if names:
                entity_facts.append(f"{prop_label}: {', '.join(names)}")

        parts: List[str] = []
        if desc:
            parts.append(desc.rstrip(".") + ".")
        if entity_facts:
            parts.append("; ".join(entity_facts) + ".")
        if time_facts:
            parts.append("; ".join(time_facts) + ".")
        if aliases:
            parts.append(f"Boshqa nomlari/laqablari: {', '.join(aliases)}.")
        snippet = " ".join(parts).strip()
        if not snippet:
            continue

        passport_bits: List[str] = []
        if desc:
            passport_bits.append(desc.rstrip("."))
        passport_bits.extend(entity_facts[:4])
        passport_bits.extend(time_facts[:3])
        if aliases:
            passport_bits.append(f"Laqablari: {', '.join(aliases[:3])}")
        passport_str = f"{title}: " + "; ".join(passport_bits)

        results.append({
            "title": f"{title} [Wikidata {qid}]"[:150],
            "url": meta["url"],
            "snippet": snippet[:640],
            "passport": passport_str[:320],
            "source": "wikidata.org",
            "domain": "wikidata.org",
        })

    return results

