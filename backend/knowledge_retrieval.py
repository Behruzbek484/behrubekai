"""
knowledge_retrieval.py — Gibrid RAG qidiruvi va chat tarixi ixchamlashtirish yordamchilari.

`app.py` dan ajratilgan modul:
- `retrieve_hybrid_knowledge`: texnik (`tech_docs_fts`) va umumiy (`rag_fts` + TF-IDF) domen izolyatsiyasi + RRF
- `_detect_response_format_cue`: foydalanuvchi format talabi yo'riqnomasi
- `_build_smart_chat_history`, `_compact_older_project_turns_in_history`
"""

from __future__ import annotations

import hashlib
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from chat_memory import (
    build_smart_chat_history as _chat_memory_build_history,
    is_technical_or_coding_query,
)
from pipeline_router import (
    MAX_RAG_DOCS,
    MAX_TECH_RAG_CHARS,
    MAX_TECH_RAG_DOCS,
    apply_rag_entity_specificity_filter,
    classify_rag_domain,
    normalize_rag_query,
    should_skip_rag,
)
from sql_engine import search_fts5_knowledge
from uzbek_nlp import (
    is_trivial_greeting_or_noise,
    lookup_russian_tech_synonyms,
    normalize_uzbek_text,
)

_KR_DEFAULTS: Dict[str, Any] = {
    "search_fts5_fn": None,
    "hybrid_rag_fn": None,
    "is_uzbek_lang_query_fn": None,
    "max_rag_docs": lambda: MAX_RAG_DOCS,
    "max_tech_rag_docs": lambda: MAX_TECH_RAG_DOCS,
    "max_tech_rag_chars": lambda: MAX_TECH_RAG_CHARS,
}


def configure_knowledge_retrieval(
    *,
    search_fts5_fn: Optional[Callable[..., List[Dict[str, Any]]]] = None,
    hybrid_rag_fn: Optional[Callable[[], Any]] = None,
    is_uzbek_lang_query_fn: Optional[Callable[[str], bool]] = None,
    max_rag_docs: Optional[Callable[[], int]] = None,
    max_tech_rag_docs: Optional[Callable[[], int]] = None,
    max_tech_rag_chars: Optional[Callable[[], int]] = None,
) -> None:
    """`app.py` runtime obyektlari va test mocklari bilan dinamik bog'lash."""
    updates = {
        "search_fts5_fn": search_fts5_fn,
        "hybrid_rag_fn": hybrid_rag_fn,
        "is_uzbek_lang_query_fn": is_uzbek_lang_query_fn,
        "max_rag_docs": max_rag_docs,
        "max_tech_rag_docs": max_tech_rag_docs,
        "max_tech_rag_chars": max_tech_rag_chars,
    }
    for k, v in updates.items():
        if v is not None:
            _KR_DEFAULTS[k] = v


def retrieve_hybrid_knowledge(
    query: str,
    *,
    use_rag_flag: bool = False,
    nlp: Optional[Dict[str, Any]] = None,
    top_k: Optional[int] = None,
    workspace_files: Optional[Dict[str, str]] = None,
    project_plan: str = "",
    route_mode: Optional[str] = None,
    rag_target: Optional[str] = None,
    tech_categories: Optional[Sequence[str]] = None,
) -> List[Dict[str, Any]]:
    """
    Fact-First Precision Hybrid RAG (2-Bosqich Domen Izolyatsiyasi bilan):
    - `rag_target == "tech"` (backend/frontend/security/devops): faqat diskdagi `tech_docs_fts`
      jadvalidan Top-2 qisqa bo'lakni (<=1400 belgi, <5ms) oladi (`uzvikipediya` ga aralashmaydi).
    - `rag_target == "general"` (tarixiy/ensiklopedik/umumiy): faqat `uzvikipediya` (`rag_fts` + TF-IDF)
      dan oladi (`tech_docs_fts` ga hech qachon kirmaydi).
    """
    q_clean = (query or "").strip()
    skip_now, _ = should_skip_rag(q_clean, mode=route_mode)
    if skip_now:
        return []

    if not use_rag_flag:
        intent = (nlp or {}).get("intent", "general_chat")
        if intent == "greeting" or is_trivial_greeting_or_noise(q_clean):
            return []

    eff_target = rag_target
    eff_tech_cats: Tuple[str, ...] = tuple(tech_categories or ())
    if eff_target is None:
        eff_target, auto_cats = classify_rag_domain(q_clean)
        if not eff_tech_cats:
            eff_tech_cats = auto_cats

    # 2-BOSQICH: Texnik / Kiberxavfsizlik savollari -> faqat `tech_docs_fts` (<5ms, Top-2, <=1400 belgi)
    if eff_target == "tech":
        from sql_engine import search_tech_rag

        max_tech_docs = int(_KR_DEFAULTS['max_tech_rag_docs']()) if callable(_KR_DEFAULTS['max_tech_rag_docs']) else MAX_TECH_RAG_DOCS
        max_tech_chars = int(_KR_DEFAULTS['max_tech_rag_chars']()) if callable(_KR_DEFAULTS['max_tech_rag_chars']) else MAX_TECH_RAG_CHARS
        tech_top_k = max(1, min(int(top_k or max_tech_docs), max_tech_docs))
        tech_hits = search_tech_rag(
            q_clean,
            categories=eff_tech_cats or None,
            top_k=tech_top_k,
            max_chars=max_tech_chars,
        )
        if tech_hits:
            return [
                {
                    "title": h.get("title", "Texnik Hujjat"),
                    "category": h.get("category", "backend"),
                    "source_ref": h.get("source_ref") or h.get("source") or "Murod Studio Texnik Baza",
                    "domain": "tech_rag",
                    "content": (h.get("content") or "").strip(),
                    "rrf_score": float(h.get("rrf_score") or 0.025),
                    "confidence": int(h.get("confidence") or 88),
                    "source": "tech_docs_fts",
                    "elapsed_ms": h.get("elapsed_ms", 0.0),
                }
                for h in tech_hits[:tech_top_k]
            ]

    normalized_q = normalize_rag_query(q_clean)
    if not normalized_q or len(normalized_q) < 3:
        return []

    max_rag = int(_KR_DEFAULTS['max_rag_docs']()) if callable(_KR_DEFAULTS['max_rag_docs']) else MAX_RAG_DOCS
    safe_top_k = max(1, min(int(top_k or max_rag), max_rag))
    rag_threshold = 0.16 if use_rag_flag else 0.24
    # Kategoriya izolyatsiyasi: tarixiy/umumiy savolga kod tushmasligi uchun `tech_official` ni cheklaymiz.
    # Kirillcha/ruscha CS va algoritm so'rovlari (masalan "двоичный поиск", "алгоритм Дейкстры",
    # "связный список") xom `q_clean` da lotincha regexga tushmasligi uchun Uzbek NLP
    # transliteratsiyasi va noaniq bo'lmagan ruscha texnik sinonimlar bilan tekshiramiz.
    _translit_q = normalize_uzbek_text(q_clean)
    _ambiguous_ru_everyday = {
        "poisk", "poiska", "pamyat", "pamyati", "rezhim", "rezhime",
        "sostoyaniye", "sostoyanie", "sostoyaniya", "sobitiye", "sobitiya",
        "zashita", "zashchita", "zashiti", "zashchiti", "ataka", "ataki", "atak",
        "spisok", "oshibka", "oshibki", "oshibok", "obrabotka", "obrabotki",
        "ogranicheniye", "ogranichenie", "zaversheniye", "zavershenie",
        "slozhnost", "slozhnosti", "slojnost", "slojnosti",
    }
    _ru_cs_expansions: List[str] = []
    for _tok in re.findall(r"[a-zA-Z0-9']+", _translit_q.lower()):
        _tok_clean = _tok.strip("'")
        if len(_tok_clean) < 4 or _tok_clean in _ambiguous_ru_everyday:
            continue
        _syns = lookup_russian_tech_synonyms(_tok_clean)
        if _syns:
            _ru_cs_expansions.extend(_syns)
    _cs_probe_text = f"{q_clean} {_translit_q} {' '.join(_ru_cs_expansions)}"

    _has_legacy_cs_web_cue = bool(
        re.search(
            r"\b(?:html5?|css3?|aria|accessibility|semantik|algoritm\w*|algorithm\w*|dijkstra|deykstr\w*|"
            r"binary|ikkilik|closure\w*|hoisting|promise\w*|linked\s+list|graph|graf|"
            r"quicksort|mergesort|sorting|http|tcp|udp|dns|git|linux|qwen3\.?5|deltanet|rag|fts5)\b",
            _cs_probe_text,
            re.IGNORECASE,
        )
    )
    uz_lang_fn = _KR_DEFAULTS['is_uzbek_lang_query_fn']
    wants_uzbek_lang_rag = bool(uz_lang_fn(q_clean)) if uz_lang_fn is not None else False
    general_domains: Optional[List[str]] = None
    if (
        eff_target == "general"
        and not is_technical_or_coding_query(q_clean)
        and not is_technical_or_coding_query(_cs_probe_text)
        and not _has_legacy_cs_web_cue
    ):
        general_domains = (
            ["facts_uz", "uzbek_lang", "custom_user"]
            if wants_uzbek_lang_rag
            else ["facts_uz", "custom_user"]
        )
    elif eff_target == "tech":
        # `tech_docs_fts` da topilmagan kamyob texnik atama uchun faqat `tech_official`/`custom_user` zaxirasi
        general_domains = ["tech_official", "custom_user"]

    fts_fn = _KR_DEFAULTS['search_fts5_fn'] or search_fts5_knowledge
    rag_engine = _KR_DEFAULTS['hybrid_rag_fn']() if _KR_DEFAULTS['hybrid_rag_fn'] is not None else None
    if rag_engine is None:
        raise RuntimeError('hybrid_rag_fn sozlanmagan.')
    fts_hits = fts_fn(normalized_q, top_k=safe_top_k, domains=general_domains, mode=route_mode)
    rag_res = rag_engine.retrieve(normalized_q, top_k=safe_top_k, relevance_threshold=rag_threshold)
    rag_hits = rag_res.get("accepted_chunks", [])
    if eff_target == "general" and general_domains is not None:
        rag_hits = [
            rh for rh in rag_hits
            if str(rh.get("domain") or "").strip().lower() != "tech_official"
            and (
                wants_uzbek_lang_rag
                or (
                    str(rh.get("domain") or "").strip().lower() != "uzbek_lang"
                    and not any(
                        ukw in str(rh.get("category") or "").lower()
                        for ukw in ("o'zbek adabiy uslubi", "o'zbek imlosi", "o'zbek tili va imlo")
                    )
                )
            )
            and not any(
                kw in str(rh.get("category") or "").lower()
                for kw in ("javascript", "python", "fastapi", "sqlite", "algoritm", "backend", "frontend", "security")
            )
        ]

    def _build_rag_fusion_key(item: Dict[str, Any], *, seen_in_source: set[str]) -> str:
        from ir_reranker import transliterate_to_latin
        title_norm = re.sub(
            r"[^a-z0-9']+",
            " ",
            transliterate_to_latin(str(item.get("title") or "")).lower(),
        ).strip()
        if not title_norm:
            fallback_id = str(item.get("doc_key") or item.get("id") or "").strip().lower()
            return f"id::{fallback_id}" if fallback_id else ""
        sec_norm = re.sub(
            r"[^a-z0-9']+",
            " ",
            transliterate_to_latin(str(item.get("section") or "")).lower(),
        ).strip()
        base_key = f"{title_norm}::{sec_norm}" if sec_norm else title_norm
        if base_key in seen_in_source:
            disc = str(item.get("doc_key") or item.get("id") or "").strip().lower()
            if not disc:
                cat_norm = re.sub(
                    r"[^a-z0-9']+",
                    " ",
                    transliterate_to_latin(str(item.get("category") or "")).lower(),
                ).strip()
                c_fp = hashlib.blake2b(
                    str(item.get("content") or "")[:240].encode("utf-8", errors="ignore"),
                    digest_size=4,
                ).hexdigest()
                disc = f"{cat_norm}:{c_fp}"
            return f"{base_key}#{disc}"
        return base_key

    fused: Dict[str, Dict[str, Any]] = {}
    rrf_k = 60.0
    fts_seen_keys: set[str] = set()
    rag_seen_keys: set[str] = set()

    for rank, h in enumerate(fts_hits, 1):
        key = _build_rag_fusion_key(h, seen_in_source=fts_seen_keys)
        if not key:
            continue
        fts_seen_keys.add(key)
        score = 1.0 / (rrf_k + rank)
        conf_pct = min(98, 65 + int(h.get("_match_count", 1) * 10))
        if key not in fused:
            fused[key] = {
                "title": h.get("title", "Hujjat"),
                "category": h.get("category", "Bilimlar Bazasi"),
                "source_ref": h.get("source") or "Tasdiqlangan Oflayn Baza",
                "domain": h.get("domain") or "curated",
                "doc_key": h.get("doc_key") or "",
                "section": h.get("section") or "",
                "parent_key": h.get("parent_key") or "",
                "_parent_article_key": h.get("_parent_article_key") or "",
                "keywords": h.get("keywords") or "",
                "content": (h.get("content") or "").strip(),
                "rrf_score": score,
                "confidence": conf_pct,
                "source": "fts5",
            }
        else:
            fused[key]["rrf_score"] += score
            fused[key]["confidence"] = max(fused[key]["confidence"], conf_pct)
            if h.get("source"):
                fused[key]["source_ref"] = h.get("source")
            if h.get("domain"):
                fused[key]["domain"] = h.get("domain")

    for rank, rh in enumerate(rag_hits, 1):
        key = _build_rag_fusion_key(rh, seen_in_source=rag_seen_keys)
        if not key:
            continue
        rag_seen_keys.add(key)
        score = 1.0 / (rrf_k + rank)
        conf_pct = min(99, max(55, int(round(float(rh.get("hybrid_score", 0.3)) * 115))))
        if key not in fused:
            fused[key] = {
                "title": rh.get("title", "Hujjat"),
                "category": rh.get("category", "Bilimlar Bazasi"),
                "source_ref": rh.get("source_ref") or "Tasdiqlangan Oflayn Baza",
                "domain": rh.get("domain") or "curated",
                "doc_key": rh.get("doc_key") or rh.get("id") or "",
                "section": rh.get("section") or "",
                "parent_key": rh.get("parent_key") or "",
                "content": (rh.get("content") or "").strip(),
                "rrf_score": score,
                "confidence": conf_pct,
                "source": "tfidf",
            }
        else:
            fused[key]["rrf_score"] += score
            fused[key]["confidence"] = min(99, max(fused[key]["confidence"], conf_pct) + 8)
            fused[key]["source"] = "hybrid"

    ranked = sorted(fused.values(), key=lambda x: (x["rrf_score"], x["confidence"]), reverse=True)
    ranked = apply_rag_entity_specificity_filter(q_clean, ranked, min_confidence=55)[:safe_top_k]

    # Ochiq loyiha bo'lsa va KB faktlari to'liq topilmagan bo'lsa, loyiha fayllaridan aniq qator faktlarini qo'shamiz
    if workspace_files and len(ranked) < safe_top_k:
        ws_hits = rag_engine.search_workspace_facts(
            normalized_q,
            workspace_files=workspace_files,
            plan_markdown=project_plan,
            top_k=max(1, safe_top_k - len(ranked)),
        )
        for wh in ws_hits:
            ranked.append({
                "title": wh["title"],
                "category": wh["category"],
                "content": wh["content"],
                "rrf_score": 0.015,
                "confidence": 90,
                "source": wh["source"],
            })

    return ranked[:safe_top_k]


# `_scrub_sycophantic_opener` (`chat_memory`), `classify_chat_profile` va `is_query_relevant_to_workspace`
# (`pipeline_router`) yagona manbalardan import qilinadi (dublikatlar olib tashlangan).


def _detect_response_format_cue(q_low: str) -> str:
    """Foydalanuvchi aniq format so'raganda ixcham format yo'nalishini qaytaradi."""
    hints: List[str] = []
    if any(k in q_low for k in ("jadval", "table", "tablica", "taqqosla", "solishtir")):
        hints.append("Ma'lumotlarni aniq Markdown jadval (`| Ustun | ... |`) ko'rinishida taqdim et.")
    if any(k in q_low for k in ("qisqa", "lo'nda", "londa", "qisqacha", "brief", "concise", "1-2 gap")):
        hints.append("Javobni juda ixcham, ortiqcha kirishsiz va lo'nda yoz.")
    elif any(k in q_low for k in ("bosqichma-bosqich", "reja tuz", "checklist", "ro'yxat", "royxat", "step by step")):
        hints.append("Javobni aniq raqamlangan yoki bandlangan tizimli ro'yxat shaklida ber.")
    if not hints:
        return ""
    return "\n\n[Format talabi: " + " ".join(hints) + "]"


def _build_smart_chat_history(
    prior_turns: List[Dict[str, str]],
    current_user_query: str = "",
    max_history_chars: int = 3600,
    is_continue_mode: bool = False,
) -> List[Dict[str, str]]:
    """Yaxlit `chat_memory.build_smart_chat_history` dvigateliga yo'naltiradi."""
    return _chat_memory_build_history(
        prior_turns,
        current_user_query=current_user_query,
        max_history_chars=max_history_chars,
        is_continue_mode=is_continue_mode,
        max_window_turns=10,
    )


def _compact_older_project_turns_in_history(history_turns: List[Dict[str, str]]) -> List[Dict[str, str]]:
    """
    Loyiha fayllari kontekstda berilganda, eng oxirgi assistant javobidan ham oldingi (>=2 burilish oldingi)
    assistant xabarlaridagi uzun eskirgan kod bloklarini ixchamlashtiradi.
    Natijada ham prefill tezlashadi, ham model eski kod bilan chalg'imaydi.
    """
    if len(history_turns) <= 2:
        return history_turns

    compacted: List[Dict[str, str]] = []
    cutoff = len(history_turns) - 2
    for idx, turn in enumerate(history_turns):
        if idx < cutoff and turn.get("role") == "assistant":
            c = turn.get("content", "")
            def _shrink_block(m: re.Match) -> str:
                body = m.group(0)
                if len(body) < 350:
                    return body
                header = body.splitlines()[0]
                return f"{header}\n// [...oldingi versiya loyiha fayllariga saqlangan...]\n```"
            shrunk = re.sub(r"```[\s\S]*?```", _shrink_block, c)
            compacted.append({"role": "assistant", "content": shrunk})
        else:
            compacted.append(turn)
    return compacted


def _search_fusion_key(
    item: Dict[str, Any],
    *,
    seen_in_source: set[str],
    fallback_prefix: str,
    idx: int,
    transliterate_fn: Callable[[str], str],
) -> str:
    t_norm = re.sub(r"[^a-z0-9']+", " ", transliterate_fn(str(item.get("title") or "")).lower()).strip()
    if not t_norm:
        return f"{fallback_prefix}-{item.get('doc_key') or item.get('id') or idx}"
    s_norm = re.sub(r"[^a-z0-9']+", " ", transliterate_fn(str(item.get("section") or "")).lower()).strip()
    base_k = f"{t_norm}::{s_norm}" if s_norm else t_norm
    if base_k in seen_in_source:
        disc = str(item.get("doc_key") or item.get("id") or idx).strip().lower()
        return f"{base_k}#{disc}"
    return base_k


def execute_fused_knowledge_search(
    query: str,
    *,
    domain: Optional[str] = None,
    top_k: int = 3,
    fused_top_k: int = 4,
    fts_fn: Optional[Callable[..., List[Dict[str, Any]]]] = None,
    rag_engine: Optional[Any] = None,
) -> Dict[str, Any]:
    """FTS5 + Hybrid TF-IDF/BM25+ natijalarini RRF + MMR orqali yagona saralangan ro'yxatga birlashtiradi."""
    import time
    from ir_reranker import mmr_select, reciprocal_rank_fusion, transliterate_to_latin

    t0 = time.time()
    domain_list = [domain.strip()] if domain and domain.strip() else None
    resolved_fts = fts_fn or _KR_DEFAULTS["search_fts5_fn"] or search_fts5_knowledge
    if rag_engine is None and _KR_DEFAULTS["hybrid_rag_fn"] is not None:
        rag_engine = _KR_DEFAULTS["hybrid_rag_fn"]()
    if rag_engine is None:
        raise RuntimeError("hybrid_rag_fn sozlanmagan.")

    fts_hits = resolved_fts(query, top_k=top_k, domains=domain_list)
    rag_res = rag_engine.retrieve(query, top_k=top_k, relevance_threshold=0.16)
    rag_hits = rag_res.get("accepted_chunks", [])

    by_key: Dict[str, Dict[str, Any]] = {}
    fts_ids: List[str] = []
    rag_ids: List[str] = []
    fts_seen: set[str] = set()
    rag_seen: set[str] = set()
    for idx, item in enumerate(fts_hits):
        tkey = _search_fusion_key(item, seen_in_source=fts_seen, fallback_prefix="fts", idx=idx, transliterate_fn=transliterate_to_latin)
        fts_seen.add(tkey)
        fts_ids.append(tkey)
        if tkey not in by_key:
            by_key[tkey] = {**item, "retrieval_sources": ["fts5"]}
    for idx, item in enumerate(rag_hits):
        tkey = _search_fusion_key(item, seen_in_source=rag_seen, fallback_prefix="rag", idx=idx, transliterate_fn=transliterate_to_latin)
        rag_seen.add(tkey)
        rag_ids.append(tkey)
        if tkey in by_key:
            srcs = list(by_key[tkey].get("retrieval_sources") or [])
            if "hybrid_rag" not in srcs:
                srcs.append("hybrid_rag")
            by_key[tkey]["retrieval_sources"] = srcs
        else:
            by_key[tkey] = {**item, "retrieval_sources": ["hybrid_rag"]}

    rrf_scores = reciprocal_rank_fusion([(fts_ids, 1.15), (rag_ids, 1.0)], k=60)
    fused_candidates: List[Dict[str, Any]] = [
        {**doc, "fused_rrf_score": float(rrf_scores.get(k_id, 0.0))}
        for k_id, doc in by_key.items()
    ]
    fused_candidates.sort(key=lambda d: float(d.get("fused_rrf_score") or 0.0), reverse=True)
    fused_results = mmr_select(
        fused_candidates,
        top_k=fused_top_k,
        score_fn=lambda d: float(d.get("fused_rrf_score") or 0.0),
        text_fn=lambda d: f"{d.get('title', '')} {str(d.get('content', ''))[:400]}",
        lambda_param=0.80,
        hard_dedup_sim=0.84,
    )

    return {
        "query": query,
        "search_time_ms": round((time.time() - t0) * 1000, 2),
        "fts_results": fts_hits,
        "rag_results": rag_hits,
        "fused_results": fused_results,
    }
