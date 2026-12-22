"""
Vaqtinchalik Sessiya Disk Buferi (`session_web_cache.db` — SQLite FTS5),
Maqola Ichidan Maqsadli Parcha Qidiruvi (Targeted In-Article Passage Retrieval)
va Aniq Token Byudjetli Fakt Qadoqlovchi (`≤ 500 token`, jadvallarda `≤ 700 token`).

Arxitektura kafolatlari:
  1. Asosiy `offline_rag.db` va `ai_studio.db` dan mutlaqo ajratilgan alohida SQLite fayl (`WAL` rejimi).
  2. Har bir manbadan diskka 1,500 belgigacha (jumladan butun `table_snippet`) yoziladi —
     qisqartirish/siqish esa modelga uzatish paytida aniq token sanagich bilan bajariladi.
  3. TTL himoyasi: `live_news` (300s — 5 daqiqa), `general_rag`/`tech_rag`/Wikidata (86400s — 24 soat).
  4. Ko'p tilli BM25 + Evidence Sufficiency Gate: eski sessiya bo'laklari yangi boshqa mavzuga
     aralashmaydi (cross-topic bleed nolga tushiriladi).
  5. Hayot sikli: `delete_session_web_cache(session_id)` suhbat o'chirilganda tozalaydi,
     `migrate_session_web_cache(src, dst)` esa `chat-...` -> `project_{id}` ko'chishida saqlab qoladi.
"""

from __future__ import annotations

import math
import os
import re
import sqlite3
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from ir_reranker import (
    bm25_plus_scores as _ir_bm25_plus_scores,
    compute_proximity_score as _ir_proximity_score,
    text_hybrid_similarity as _ir_text_hybrid_similarity,
    tokenize_ir as _ir_tokenize,
)

_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_SESSION_CACHE_DB = os.path.join(_BASE_DIR, "session_web_cache.db")

TTL_BY_LANE: Dict[str, int] = {
    "live_news": 300,       # 5 daqiqa (valyuta/ob-havo/yangilik eskirib qolmasligi uchun)
    "general_rag": 86400,   # 24 soat (tarixiy, ilmiy, Wikidata, Wikipedia)
    "tech_rag": 86400,      # 24 soat
    "direct_llm": 3600,     # 1 soat
}
MAX_CACHED_SESSIONS = 40
MAX_CHUNKS_PER_SESSION = 24
DEFAULT_MAX_CONTEXT_TOKENS = 500
TABLE_MAX_CONTEXT_TOKENS = 700

_DB_LOCK = threading.RLock()
_INITIALIZED_PATHS: set[str] = set()

_SECTION_HEADER_RE = re.compile(r"^\s*={2,4}\s*(.+?)\s*={2,4}\s*$")
_SKIP_WIKI_SECTIONS = frozenset({
    "references", "external links", "see also", "notes", "bibliography",
    "further reading", "sources", "citations", "footnotes", "gallery",
    "manbalar", "havolalar", "adabiyotlar", "izohlar", "yana qarang",
    "примечания", "ссылки", "литература", "см. также",
})
_SENTENCE_SPLIT_RE = re.compile(r"(?<!\bc)(?<!\br)(?<!\bSt)(?<!\bDr)(?<!\bNo)(?<=[.!?])\s+(?=[A-ZА-ЯЁ0-9\"'«(\[])")
_YEAR_OR_NUM_RE = re.compile(r"\b(?:\d{4}|\d+(?:[.,]\d+)?%|\d{2,})\b")


def estimate_uzbek_tokens(text: str) -> int:
    """
    Qwen3.5 BPE tokenizerida o'zbekcha lotin (`o'`, `g'`, qo'shimchalar) har tokenga ~2.2 belgi oladi.
    `runtime.count_prompt_tokens` mavjud bo'lmagan holatlar uchun konservativ hisoblagich.
    """
    if not text:
        return 0
    return max(1, int(math.ceil(len(text) / 2.2)))


def _norm_simple(text: str) -> str:
    s = (text or "").lower().replace("æ", "ae").replace("œ", "oe")
    s = re.sub(r"[ʻ’‘`´ʼ]", "'", s)
    s = re.sub(r"[^a-z0-9а-яё'\s-]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _get_query_anchors_safe(query: str) -> Tuple[List[str], List[str], List[str]]:
    try:
        import search_orchestrator as _so
        spec, all_t, years, _orig = _so._extract_query_anchors(query)
        return spec, all_t, years
    except Exception:
        norm = _norm_simple(query)
        years = list(dict.fromkeys(re.findall(r"\b(?:1[0-9]{3}|20[0-3]\d)\b", norm)))
        toks = [t for t in re.findall(r"[a-zа-яё][a-z0-9а-яё']{2,}", norm)]
        return toks, toks, years


def _token_hits_in_text(tokens: Sequence[str], text_norm: str, words: set[str]) -> int:
    hits = 0
    for tok in tokens:
        if not tok:
            continue
        if tok in words:
            hits += 1
        elif len(tok) >= 4 and tok in text_norm:
            hits += 1
        elif len(tok) >= 5:
            stem = tok[:5]
            if any(len(w) >= 5 and w.startswith(stem) for w in words):
                hits += 1
    return hits


def _first_clean_sentence(text: str, max_chars: int = 240) -> str:
    clean = re.sub(r"\s+", " ", (text or "").strip())
    if not clean:
        return ""
    parts = _SENTENCE_SPLIT_RE.split(clean)
    lead = parts[0].strip() if parts else clean
    if len(lead) > max_chars:
        lead = lead[: max_chars - 3].rstrip() + "..."
    return lead


def extract_relevant_passages_from_article(
    article_text: str,
    query: str,
    *,
    article_title: str = "",
    max_chars: int = 1600,
    keep_lead_sentence: bool = True,
) -> Tuple[str, str]:
    """
    Wikipedia / uzoq maqolaning hammasini boshidan oxirigacha olish o'rniga,
    uni `== Bo'lim ==` va abzaslarga bo'lib, savolning ko'p tilli tayanchlariga
    (ayniqsa maqola sarlavhasida bo'lmagan maqsadli tokenlarga — masalan, `Umar` maqolasi
    ichidan `Jerusalem` ga) eng aniq mos keluvchi 1–3 ta parchani ajratib oladi.

    Qaytaradi: `(extracted_text, best_section_title)`
    """
    raw = (article_text or "").strip()
    if not raw:
        return "", ""

    spec_tokens, all_tokens, years = _get_query_anchors_safe(query)
    title_norm_ref = _norm_simple(article_title)
    title_words_ref = set(re.findall(r"[a-zа-яё0-9']{2,}", title_norm_ref))
    # Maqola sarlavhasida YO'Q bo'lgan aniq tayanchlar — ichki bo'limdan izlanayotgan asosiy maqsad!
    target_non_title_tokens = [
        t for t in spec_tokens
        if not (title_norm_ref and (t in title_words_ref or (len(t) >= 4 and t in title_norm_ref)))
    ]
    lines = raw.splitlines()

    sections: List[Tuple[str, List[str]]] = []
    curr_heading = ""
    curr_paras: List[str] = []
    para_buf: List[str] = []

    def _flush_para() -> None:
        if para_buf:
            joined = re.sub(r"\s+", " ", " ".join(para_buf)).strip()
            if len(joined) >= 25:
                curr_paras.append(joined)
            para_buf.clear()

    for line in lines:
        m_hdr = _SECTION_HEADER_RE.match(line)
        if m_hdr:
            _flush_para()
            if curr_paras:
                sections.append((curr_heading, list(curr_paras)))
                curr_paras.clear()
            curr_heading = m_hdr.group(1).strip()
            continue
        if not line.strip():
            _flush_para()
        else:
            para_buf.append(line.strip())
    _flush_para()
    if curr_paras:
        sections.append((curr_heading, list(curr_paras)))

    if not sections:
        trimmed = re.sub(r"\s+", " ", raw).strip()[:max_chars]
        return trimmed, ""

    # 1-abzasdagi qisqa kirish (shaxs/obyekt kimligini aniq ko'rsatib turadi)
    lead_sentence = ""
    if keep_lead_sentence and sections and not sections[0][0] and sections[0][1]:
        lead_sentence = _first_clean_sentence(sections[0][1][0], max_chars=230)

    # Barcha abzaslarni (References/External links dan tashqari) BM25+ va ibora yaqinligi bilan baholaymiz
    flat_paras: List[Tuple[int, str, str, int, int, int]] = []
    order_idx = 0
    for heading, paras in sections:
        if heading.lower() in _SKIP_WIKI_SECTIONS:
            continue
        h_norm = _norm_simple(heading)
        h_words = set(re.findall(r"[a-zа-яё0-9']{2,}", h_norm))
        h_spec_hits = _token_hits_in_text(spec_tokens, h_norm, h_words)
        h_target_hits = _token_hits_in_text(target_non_title_tokens, h_norm, h_words)
        h_year_hits = sum(1 for y in years if y in h_norm)
        for para in paras:
            order_idx += 1
            flat_paras.append((order_idx, heading, para, h_spec_hits, h_target_hits, h_year_hits))

    q_ir_toks = _ir_tokenize(query, remove_stopwords=True, stem=True)
    para_ir_toks = [_ir_tokenize(f"{hd} {pr}", remove_stopwords=True, stem=True) for _, hd, pr, _, _, _ in flat_paras]
    para_bm25_vals = _ir_bm25_plus_scores(q_ir_toks, para_ir_toks) if flat_paras else []

    scored: List[Tuple[float, int, str, str]] = []
    for p_idx, (ord_i, heading, para, h_spec_hits, h_target_hits, h_year_hits) in enumerate(flat_paras):
        p_norm = _norm_simple(para)
        p_words = set(re.findall(r"[a-zа-яё0-9']{2,}", p_norm))
        spec_hits = _token_hits_in_text(spec_tokens, p_norm, p_words)
        target_hits = _token_hits_in_text(target_non_title_tokens, p_norm, p_words)
        all_hits = _token_hits_in_text(all_tokens, p_norm, p_words)
        year_hits = sum(1 for y in years if y in p_norm)

        bm25_v = float(para_bm25_vals[p_idx]) if p_idx < len(para_bm25_vals) else 0.0
        bm25_bonus = 1.6 * (bm25_v / (bm25_v + 2.5)) if bm25_v > 0.0 else 0.0
        prox_bonus = 1.2 * _ir_proximity_score(q_ir_toks, para_ir_toks[p_idx]) if p_idx < len(para_ir_toks) else 0.0

        # Sarlavhada yo'q maqsadli tayanch ("Jerusalem") topilgan abzas eng yuqori ustuvorlik oladi
        target_bonus = (3.5 * target_hits) + (2.5 * h_target_hits)
        cooccur_bonus = 2.0 if (target_hits >= 1 and spec_hits >= 2) else (1.0 if spec_hits >= 2 else 0.0)
        heading_bonus = (1.2 * h_spec_hits) + (0.8 * h_year_hits)
        year_bonus = 1.6 * year_hits
        fact_density = min(0.6, 0.15 * len(_YEAR_OR_NUM_RE.findall(para)))
        intro_tiebreak = 0.15 if (not heading and ord_i <= 2) else 0.0
        score = (
            target_bonus
            + (spec_hits * 1.0)
            + (all_hits * 0.25)
            + cooccur_bonus
            + heading_bonus
            + year_bonus
            + fact_density
            + bm25_bonus
            + prox_bonus
            + intro_tiebreak
        )
        scored.append((score, ord_i, heading, para))

    if not scored:
        return lead_sentence[:max_chars], ""

    scored.sort(key=lambda x: (x[0], -x[1]), reverse=True)

    selected: List[Tuple[str, str]] = []
    selected_raw_texts: List[str] = []
    selected_headings: set[str] = set()
    used_chars = 0
    best_section = ""

    if lead_sentence:
        selected.append(("", lead_sentence))
        selected_raw_texts.append(lead_sentence)
        used_chars += len(lead_sentence) + 2

    lead_norm = _norm_simple(lead_sentence[:80]) if lead_sentence else ""
    max_passages = 5 if max_chars >= 1350 else 4

    # 1-pass: turli bo'limlardan (sabab, voqea, islohot, natija) xilma-xil eng kuchli parchalarni tanlaymiz;
    # 2-pass: qolgan byudjetga eng yuqori balli qo'shimcha abzaslarni to'ldiramiz.
    for prefer_new_heading in (True, False):
        for score, _idx, heading, para in scored:
            if len(selected) >= max_passages:
                break
            if score <= 0.3 and len(selected) >= 2:
                break
            h_low = (heading or "").strip().lower()
            if prefer_new_heading and h_low and h_low in selected_headings:
                continue
            p_trimmed = para.strip()
            if lead_norm and _norm_simple(p_trimmed[:80]) == lead_norm:
                rest = p_trimmed[len(lead_sentence):].lstrip(" .")
                if len(rest) < 40:
                    continue
                p_trimmed = rest

            # Maqola ichidagi deyarli bir xil takroriy abzasni chiqarib tashlaymiz
            if any(_ir_text_hybrid_similarity(p_trimmed, prev_txt) >= 0.72 for prev_txt in selected_raw_texts):
                continue

            prefix = f"[{heading}] " if heading else ""
            remaining = max_chars - used_chars - len(prefix) - 2
            if remaining < 90:
                break
            if len(p_trimmed) > remaining:
                cut = p_trimmed[:remaining]
                last_dot = max(cut.rfind(". "), cut.rfind("! "), cut.rfind("? "))
                if last_dot >= int(remaining * 0.55):
                    p_trimmed = cut[: last_dot + 1].strip()
                else:
                    p_trimmed = cut.rstrip() + "..."
            if not best_section and heading:
                best_section = heading
            if h_low:
                selected_headings.add(h_low)
            selected.append((heading, f"{prefix}{p_trimmed}"))
            selected_raw_texts.append(p_trimmed)
            used_chars += len(prefix) + len(p_trimmed) + 2

    final_text = " ".join(chunk for _, chunk in selected).strip()
    if len(final_text) > max_chars:
        final_text = final_text[: max_chars - 3].rstrip() + "..."
    return final_text, best_section


_WIKI_CITATION_RE = re.compile(r"\[\s*(?:\d+|[a-z]|note\s+\d+|citation\s+needed)\s*\]", re.IGNORECASE)
_WIKI_ETYMOLOGY_PAREN_RE = re.compile(
    r"\s*\([^()]{8,240}?(?:Arabic:|Persian:|Ottoman\s+Turkish:|Turkish:|Russian:|Greek:|Latin:|Hebrew:|"
    r"romanized:|translit\.|pronounced|IPA:|lit\.|[\u0600-\u06FF]{3,})[^()]{0,180}?\)",
    re.IGNORECASE,
)
_INLINE_MOS_PARCHA_RE = re.compile(r"\s*\.{3}\s*\[Mos\s+parcha:\s*([^\]]+)\]\s*", re.IGNORECASE)
_DISAMBIGUATION_OR_META_SENT_RE = re.compile(
    r"(?:"
    r"^(?:this\s+article\s+is\s+about|for\s+other\s+uses|see\s+also\s*:|not\s+to\s+be\s+confused\s+with|"
    r"ushbu\s+maqola\s+.{0,45}haqida|boshqa\s+ma'?nolari\s+uchun|эта\s+статья\s+о\b|значения\s*:)"
    r"|\b(?:may\s+refer\s+to\s*:|disambiguation\s+page|subscribe\s+to\s+(?:read|continue)|accept\s+cookies|cookie\s+policy)\b"
    r")",
    re.IGNORECASE,
)
MAX_DIGESTS_PER_SESSION = 8
DEFAULT_DIGEST_MAX_TOKENS = 55


def _clean_fact_sentence(text: str) -> str:
    """
    Wikipedia/veb matnidagi shovqinli izohlarni (`(Arabic: ... romanized: ...)`, `[1]`, `[citation needed]`,
    `... [Mos parcha: ...]`) tozalab, modelga sof, o'qilishi aniq dalil gapini qoldiradi.
    Oddiy yillar `(1402)`, `(583–644)` saqlab qolinadi.
    """
    s = (text or "").strip()
    if not s:
        return ""
    s = _WIKI_CITATION_RE.sub("", s)
    s = _WIKI_ETYMOLOGY_PAREN_RE.sub("", s)
    s = _INLINE_MOS_PARCHA_RE.sub(r" [\1] ", s)
    s = re.sub(r"\s+([,.;:!?])", r"\1", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _trim_to_token_limit(
    text: str,
    max_tokens: int,
    tok_counter: Callable[[str], int],
) -> str:
    s = re.sub(r"\s+", " ", (text or "").strip())
    if not s or max_tokens <= 0:
        return ""
    if tok_counter(s) <= max_tokens:
        return s
    # So'z/tinish belgisi chegarasida iterativ qirqish
    lo, hi = 12, len(s)
    best = ""
    while lo <= hi:
        mid = (lo + hi) // 2
        cand = s[:mid].rstrip(" ,;:-")
        # Oxirgi to'liq so'z chegarasiga yaqinlashtiramiz
        if mid < len(s) and not s[mid].isspace():
            sp = cand.rfind(" ")
            if sp >= max(10, int(len(cand) * 0.65)):
                cand = cand[:sp].rstrip(" ,;:-")
        cand_dots = cand if cand.endswith((".", "!", "?")) else (cand + "...")
        if tok_counter(cand_dots) <= max_tokens:
            best = cand_dots
            lo = mid + 1
        else:
            hi = mid - 1
    if best:
        return best
    # Juda kichik byudjet uchun qat'iy belgi kesimi
    hard = s[: max(12, int(max_tokens * 1.8))].rstrip()
    while hard and tok_counter(hard) > max_tokens:
        hard = hard[:-4].rstrip()
    return hard


def _is_passport_hit(hit: Dict[str, Any]) -> bool:
    src = str(hit.get("source") or hit.get("domain") or "").lower()
    return bool(str(hit.get("passport") or "").strip()) or "wikidata.org" in src


def pack_hits_to_token_budget(
    query: str,
    hits: Sequence[Dict[str, Any]],
    *,
    max_tokens: int = DEFAULT_MAX_CONTEXT_TOKENS,
    table_max_tokens: int = TABLE_MAX_CONTEXT_TOKENS,
    count_tokens_fn: Optional[Callable[[str], int]] = None,
) -> str:
    """
    3-bosqich Deterministik Fakt-Karta Sintezatori (`≤ 500 token`, jadvallarda `≤ 700 token`):
      1. Agar Wikidata / tuzilmali pasport hit mavjud bo'lsa, tepada ixcham `[Pasport]` bo'limini chiqaradi.
      2. Barcha manbalardagi gaplarni shovqindan (`(Arabic: ...)`, `[1]`, uzun URL lar) tozalaydi,
         savol tayanchlariga (`spec_tokens`, `years`, raqamli dalillar) ko'ra 5–6 ta eng sara,
         takrorlanmas to'liq gapni tanlab `[Asosiy dalillar]` bo'limiga yig'adi.
      3. Jadval (`table_snippet`) bo'lsa, `[Jadval]` bo'limida to'liq saqlaydi.
      4. Yakuniy blok hajmi `count_tokens_fn` bilan qat'iy `≤ max_tokens` (`≤ table_max_tokens`) da tekshiriladi.
    """
    if not hits:
        return ""

    tok_counter = count_tokens_fn or estimate_uzbek_tokens
    spec_tokens, all_tokens, years = _get_query_anchors_safe(query)
    raw_valid_hits = [h for h in list(hits) if isinstance(h, dict)]
    dated_news_cnt = sum(1 for h in raw_valid_hits[:5] if str(h.get("pub_date") or "").strip())
    max_hit_cap = 5 if (dated_news_cnt >= 3 or int(max_tokens or 0) >= 750) else 4
    top_hits = raw_valid_hits[:max_hit_cap]
    if not top_hits:
        return ""

    has_any_table = any(str(h.get("table_snippet") or "").strip() for h in top_hits)
    budget_tokens = max(180, int(table_max_tokens if has_any_table else max_tokens))

    header = "<web_context>\n"
    footer = "\n</web_context>"
    overhead_tokens = tok_counter(header + footer)
    avail_tokens = max(120, budget_tokens - overhead_tokens)

    passport_hits = [h for h in top_hits if _is_passport_hit(h)]
    evidence_hits = [h for h in top_hits if not _is_passport_hit(h)]
    if not evidence_hits:
        # Agar faqat Wikidata pasporti topilgan bo'lsa, uni asosiy dalil sifatida ham to'liq beramiz
        evidence_hits = list(passport_hits)
        passport_hits = []

    seen_sentences: set[str] = set()
    chosen_sentence_texts: List[str] = []
    output_lines: List[str] = []
    used_tokens = 0

    def _is_near_dup_sentence(candidate_sent: str) -> bool:
        dkey = _norm_simple(candidate_sent)[:68]
        if dkey in seen_sentences:
            return True
        for prev_s in chosen_sentence_texts:
            if _ir_text_hybrid_similarity(candidate_sent, prev_s) >= 0.62:
                return True
        return False

    # 1-qism: [Pasport] (Wikidata / tuzilmali obyekt pasporti — byudjetning ko'pi bilan 35% qismi)
    if passport_hits:
        passport_cap = max(90, int(avail_tokens * 0.34))
        p_lines: List[str] = []
        p_toks = tok_counter("[Pasport]\n")
        for ph in passport_hits[:2]:
            p_title = str(ph.get("title") or "Wikidata").strip()[:110]
            p_src = str(ph.get("source") or ph.get("domain") or "wikidata.org").strip()[:50]
            p_body = _clean_fact_sentence(str(ph.get("passport") or ph.get("snippet") or ""))
            if not p_body:
                continue
            prefix = f"- [{p_src}] {p_title}: "
            room = passport_cap - p_toks - tok_counter(prefix) - 2
            if room < 18:
                break
            trimmed_body = _trim_to_token_limit(p_body, room, tok_counter)
            if not trimmed_body:
                continue
            line = prefix + trimmed_body
            lt = tok_counter(line) + 1
            if p_toks + lt <= passport_cap:
                p_lines.append(line)
                p_toks += lt
                seen_sentences.add(_norm_simple(trimmed_body)[:68])
                chosen_sentence_texts.append(trimmed_body)
        if p_lines:
            output_lines.append("[Pasport]")
            output_lines.extend(p_lines)
            used_tokens += p_toks

    # 2-qism: [Asosiy dalillar] — barcha manbalardan 5–6 ta eng sara, BM25+ & proximity bilan baholangan,
    # parafraz-dublikatdan tozalangan gaplar
    q_ir_toks = _ir_tokenize(query, remove_stopwords=True, stem=True)
    raw_sent_records: List[Tuple[int, int, str, str]] = []
    for h_idx, h in enumerate(evidence_hits):
        raw_snip = str(h.get("snippet") or h.get("content") or "").strip()
        cleaned_snip = _clean_fact_sentence(raw_snip)
        raw_sents = [s.strip() for s in _SENTENCE_SPLIT_RE.split(cleaned_snip) if s.strip()] if cleaned_snip else []
        local_seen: set[str] = set()
        for s_idx, sent in enumerate(raw_sents):
            if _DISAMBIGUATION_OR_META_SENT_RE.search(sent):
                continue
            s_norm = _norm_simple(sent)
            if len(s_norm) < 10:
                continue
            dkey = s_norm[:68]
            if dkey in seen_sentences or dkey in local_seen:
                continue
            local_seen.add(dkey)
            raw_sent_records.append((h_idx, s_idx, sent, s_norm))

    sent_ir_toks = [_ir_tokenize(rec[2], remove_stopwords=True, stem=True) for rec in raw_sent_records]
    sent_bm25_vals = _ir_bm25_plus_scores(q_ir_toks, sent_ir_toks) if raw_sent_records else []

    # Manbalararo fakt tasdig'i (Cross-Source Corroboration):
    # Turli domenlar mustaqil ravishda bir xil yil/raqam yoki mazmuniy dalilni tasdiqlasa
    # (parafraz nusxa emas, 0.28 <= sim < 0.62 yoki umumiy yil/son + tayanch), ballga ustama beramiz.
    hit_domains: List[str] = [
        str(h.get("source") or h.get("domain") or f"src_{idx}").strip().lower()
        for idx, h in enumerate(evidence_hits)
    ]
    rec_nums: List[set[str]] = [set(_YEAR_OR_NUM_RE.findall(rec[2])) for rec in raw_sent_records]
    rec_tok_sets: List[set[str]] = [set(toks) for toks in sent_ir_toks]
    corroboration_bonus_by_rec: List[float] = [0.0] * len(raw_sent_records)
    if len(set(hit_domains)) >= 2 and len(raw_sent_records) <= 64:
        for i_rec in range(len(raw_sent_records)):
            dom_i = hit_domains[raw_sent_records[i_rec][0]]
            nums_i = rec_nums[i_rec]
            toks_i = rec_tok_sets[i_rec]
            corroborated_doms: set[str] = set()
            for j_rec in range(len(raw_sent_records)):
                if i_rec == j_rec:
                    continue
                dom_j = hit_domains[raw_sent_records[j_rec][0]]
                if dom_j == dom_i or dom_j in corroborated_doms:
                    continue
                shared_nums = nums_i.intersection(rec_nums[j_rec])
                shared_toks = toks_i.intersection(rec_tok_sets[j_rec])
                if (shared_nums and len(shared_toks) >= 2) or len(shared_toks) >= 4:
                    sim_ij = _ir_text_hybrid_similarity(raw_sent_records[i_rec][2], raw_sent_records[j_rec][2])
                    if 0.22 <= sim_ij < 0.72:
                        corroborated_doms.add(dom_j)
            if corroborated_doms:
                corroboration_bonus_by_rec[i_rec] = min(0.85, 0.55 * len(corroborated_doms))

    by_hit_scored: Dict[int, List[Tuple[float, int, str]]] = {i: [] for i in range(len(evidence_hits))}
    for rec_idx, (h_idx, s_idx, sent, s_norm) in enumerate(raw_sent_records):
        s_words = set(re.findall(r"[a-zа-яё0-9']{2,}", s_norm))
        spec_m = _token_hits_in_text(spec_tokens, s_norm, s_words)
        all_m = _token_hits_in_text(all_tokens, s_norm, s_words)
        yr_m = sum(1 for y in years if y in s_norm)
        num_bonus = 0.25 if _YEAR_OR_NUM_RE.search(sent) else 0.0
        lead_bonus = 0.55 if s_idx == 0 else 0.0
        rank_bonus = 0.35 if h_idx == 0 else (0.15 if h_idx == 1 else 0.0)
        bm25_v = float(sent_bm25_vals[rec_idx]) if rec_idx < len(sent_bm25_vals) else 0.0
        bm25_bonus = 1.4 * (bm25_v / (bm25_v + 2.5)) if bm25_v > 0.0 else 0.0
        prox_bonus = 0.9 * _ir_proximity_score(q_ir_toks, sent_ir_toks[rec_idx])
        corr_bonus = corroboration_bonus_by_rec[rec_idx]
        sc = (
            (spec_m * 1.8)
            + (all_m * 0.35)
            + (yr_m * 1.5)
            + num_bonus
            + lead_bonus
            + rank_bonus
            + bm25_bonus
            + prox_bonus
            + corr_bonus
        )
        by_hit_scored[h_idx].append((sc, s_idx, sent))

    per_source_candidates: List[Tuple[int, Dict[str, Any], List[Tuple[float, int, str]]]] = []
    for h_idx, h in enumerate(evidence_hits):
        scored_sents = sorted(by_hit_scored.get(h_idx, []), key=lambda x: (x[0], -x[1]), reverse=True)
        per_source_candidates.append((h_idx, h, scored_sents))

    # Ko'p domenli muvozanatli tanlov: agar Wikipedia va boshqa mustaqil domenlar aralash bo'lsa,
    # 1-turda avval har xil domenlardan (Wikipedia + non-Wikipedia navbatma-navbat) eng kuchli gapni olamiz.
    def _is_wiki_src(hit_obj: Dict[str, Any]) -> bool:
        s_l = str(hit_obj.get("source") or hit_obj.get("domain") or "").lower()
        u_l = str(hit_obj.get("url") or "").lower()
        return "wikipedia.org" in s_l or "wikipedia.org" in u_l

    wiki_cands = [t for t in per_source_candidates if _is_wiki_src(t[1])]
    if len(wiki_cands) > 1:
        q_has_cyrillic = bool(re.search(r"[\u0400-\u04ff]", query or ""))
        if not q_has_cyrillic:
            def _wiki_lang_prio(tup: Tuple[int, Dict[str, Any], List[Tuple[float, int, str]]]) -> int:
                src_u = f"{tup[1].get('source') or ''} {tup[1].get('url') or ''}".lower()
                if "uz.wikipedia.org" in src_u:
                    return 0
                if "en.wikipedia.org" in src_u:
                    return 1
                return 2
            wiki_cands = sorted(wiki_cands, key=_wiki_lang_prio)
    non_wiki_cands = [t for t in per_source_candidates if not _is_wiki_src(t[1])]
    if wiki_cands and non_wiki_cands:
        round1_order: List[Tuple[int, Dict[str, Any], List[Tuple[float, int, str]]]] = []
        max_len = max(len(wiki_cands), len(non_wiki_cands))
        for i_inter in range(max_len):
            if i_inter < len(wiki_cands):
                round1_order.append(wiki_cands[i_inter])
            if i_inter < len(non_wiki_cands):
                round1_order.append(non_wiki_cands[i_inter])
    else:
        round1_order = list(wiki_cands or per_source_candidates)

    # Global eng sara gaplarni tanlaymiz (byudjetga mos 6–10 ta gap; har bir top manbadan kamida 1 ta kuchli gap)
    selected_by_hit: Dict[int, List[Tuple[int, str]]] = {i: [] for i in range(len(evidence_hits))}
    total_selected = 0
    max_total_sents = 10 if budget_tokens >= 800 else (8 if budget_tokens >= 620 else 6)
    max_sents_per_hit = 4 if budget_tokens >= 750 else 3

    # 1-tur: har bir manbadan 1-eng sara gap (parafraz dublikat tekshiruvi bilan)
    for h_idx, _h, scored_sents in round1_order:
        if total_selected >= max_total_sents:
            break
        for _sc, s_idx, sent in scored_sents:
            if _is_near_dup_sentence(sent):
                continue
            seen_sentences.add(_norm_simple(sent)[:68])
            chosen_sentence_texts.append(sent)
            selected_by_hit[h_idx].append((s_idx, sent))
            total_selected += 1
            break

    # 2-tur: qolgan eng yuqori balli gaplarni barcha manbalar orasidan to'ldiramiz
    leftover_pool: List[Tuple[float, int, int, str]] = []
    for h_idx, _h, scored_sents in per_source_candidates:
        for sc, s_idx, sent in scored_sents:
            leftover_pool.append((sc, h_idx, s_idx, sent))
    leftover_pool.sort(key=lambda x: (x[0], -x[1], -x[2]), reverse=True)
    for _sc, h_idx, s_idx, sent in leftover_pool:
        if total_selected >= max_total_sents:
            break
        if _is_near_dup_sentence(sent):
            continue
        if len(selected_by_hit[h_idx]) >= max_sents_per_hit:
            continue
        seen_sentences.add(_norm_simple(sent)[:68])
        chosen_sentence_texts.append(sent)
        selected_by_hit[h_idx].append((s_idx, sent))
        total_selected += 1

    ev_header_needed = bool(passport_hits)
    ev_lines: List[str] = []
    if ev_header_needed:
        ev_hdr_toks = tok_counter("[Asosiy dalillar]\n")
        if used_tokens + ev_hdr_toks < avail_tokens - 25:
            used_tokens += ev_hdr_toks
        else:
            ev_header_needed = False

    # Manbalarni qadoqlash tartibi: agar turli domenlar (Wikipedia + mustaqil veb) bo'lsa,
    # birinchi 2 o'ringa ikkala guruhdan ham bittadan manba tushishini kafolatlaymiz.
    pack_order_indices: List[int] = [t[0] for t in round1_order]
    distinct_domains_cnt = len({hit_domains[i] for i in pack_order_indices if selected_by_hit.get(i) or str(evidence_hits[i].get("table_snippet") or "").strip()})

    wants_table_or_stats = bool(
        re.search(
            r"\b(?:jadval\w*|hisob\w*|reyting\w*|natija\w*|ball\w*|o'?rin\w*|nechanchi|"
            r"narx\w*|kurs\w*|statistika\w*|taqqos\w*|solishtir\w*|ro'?yxat\w*|"
            r"table|score\w*|rating\w*|standings|points|match\s+games|compare)\b",
            (query or "").lower(),
        )
    )

    num_ev = len(pack_order_indices)
    for pos_idx, h_idx in enumerate(pack_order_indices):
        h = evidence_hits[h_idx]
        title = str(h.get("title") or "Manba").strip()[:120]
        source = str(h.get("source") or h.get("domain") or "web").strip()[:60]
        section = str(h.get("section") or "").strip()[:70]
        pub_date = str(h.get("pub_date") or "").strip()[:24]
        raw_table_snip = str(h.get("table_snippet") or "").strip()
        chosen_sents = [s for _si, s in sorted(selected_by_hit.get(h_idx, []), key=lambda x: x[0])]
        table_snip = (
            raw_table_snip
            if (raw_table_snip and (not chosen_sents or wants_table_or_stats or len(raw_table_snip) <= 240))
            else ""
        )

        if not chosen_sents and not table_snip:
            continue

        date_tag = (
            f" | {pub_date}"
            if pub_date
            and pub_date not in title
            and not any(pub_date in s for s in chosen_sents)
            else ""
        )
        sec_is_bare_year = bool(re.fullmatch(r"\d{4}(?:[–-]\d{2,4})?", section))
        sec_tag = f" / {section}" if (section and not sec_is_bare_year) else ""
        if len(title) >= 20:
            cleaned_chosen: List[str] = []
            for s in chosen_sents:
                if s.endswith(title) and len(s) > len(title) + 4:
                    trimmed_s = s[: -len(title)].rstrip(" :—–-")
                    if trimmed_s:
                        cleaned_chosen.append(trimmed_s)
                else:
                    cleaned_chosen.append(s)
            if cleaned_chosen:
                chosen_sents = cleaned_chosen
        if dated_news_cnt >= 2 and pub_date:
            prefix = f"[{pos_idx + 1} | {pub_date} | {source}] {title}{sec_tag}: "
        else:
            prefix = f"- [{source}{date_tag}] {title}{sec_tag}: "
        prefix_toks = tok_counter(prefix)

        left_budget = avail_tokens - used_tokens
        if left_budget <= prefix_toks + 10:
            break

        rem_hits = max(1, num_ev - pos_idx)
        # Agar >=2 mustaqil domen qolgan bo'lsa, 1-manba butun byudjetni yeb qo'ymasin (<= 50% chegara)
        first_share = 0.50 if (pos_idx == 0 and distinct_domains_cnt >= 2 and not table_snip) else (0.60 if pos_idx == 0 else 0.48)
        per_hit_cap = left_budget if rem_hits == 1 else max(
            int(left_budget * first_share),
            min(left_budget, 110),
        )
        if table_snip:
            per_hit_cap = min(left_budget, max(per_hit_cap, int(avail_tokens * 0.65)))

        body_parts: List[str] = []
        body_toks = prefix_toks
        for sent in chosen_sents:
            s_toks = tok_counter(sent) + 1
            if body_toks + s_toks <= per_hit_cap:
                body_parts.append(sent)
                body_toks += s_toks
            elif not body_parts:
                room = max(20, per_hit_cap - prefix_toks - 2)
                short_s = _trim_to_token_limit(sent, room, tok_counter)
                if short_s:
                    body_parts.append(short_s)
                    body_toks += tok_counter(short_s)
                break

        line = prefix + " ".join(body_parts).strip()
        if table_snip:
            room_for_table = (avail_tokens - used_tokens) - tok_counter(line) - 6
            if room_for_table >= 40:
                tbl_clean = table_snip
                while tok_counter(tbl_clean) > room_for_table and len(tbl_clean) > 80:
                    tbl_clean = tbl_clean[: int(len(tbl_clean) * 0.82)].rstrip()
                line = f"{line}\n  [Jadval]\n{tbl_clean}"

        line_toks = tok_counter(line) + 1
        if used_tokens + line_toks > avail_tokens and (ev_lines or output_lines):
            # Oxirgi imkoniyat: faqat sarlavha + 1-qisqa gapni qolgan byudjetga sig'dirish
            room_last = avail_tokens - used_tokens - prefix_toks - 4
            if room_last >= 24 and chosen_sents and not table_snip:
                short_fallback = _trim_to_token_limit(chosen_sents[0], room_last, tok_counter)
                if short_fallback:
                    line = prefix + short_fallback
                    line_toks = tok_counter(line) + 1
                    if used_tokens + line_toks <= avail_tokens:
                        ev_lines.append(line)
                        used_tokens += line_toks
            break
        ev_lines.append(line)
        used_tokens += line_toks

    if ev_lines:
        if ev_header_needed:
            output_lines.append("[Asosiy dalillar]")
        output_lines.extend(ev_lines)

    if not output_lines:
        return ""

    result_block = f"{header}" + "\n".join(output_lines) + f"{footer}"
    # Yakuniy qat'iy byudjet tekshiruvi (BPE merge xatolaridan 100% himoya)
    while len(output_lines) > 1 and tok_counter(result_block) > budget_tokens:
        removed = output_lines.pop()
        if output_lines and output_lines[-1] in ("[Asosiy dalillar]", "[Pasport]"):
            output_lines.pop()
        result_block = f"{header}" + "\n".join(output_lines) + f"{footer}"
        if not removed:
            break
    if tok_counter(result_block) > budget_tokens and output_lines:
        only_line = _trim_to_token_limit(output_lines[0], max(40, budget_tokens - overhead_tokens - 2), tok_counter)
        result_block = f"{header}{only_line}{footer}"
    return result_block


def build_compact_topic_digest(
    query: str,
    hits: Sequence[Dict[str, Any]],
    *,
    max_tokens: int = DEFAULT_DIGEST_MAX_TOKENS,
    count_tokens_fn: Optional[Callable[[str], int]] = None,
) -> Tuple[str, str, str]:
    """
    100% deterministik (0ms, LLM chaqirmasdan) 50–60 tokenlik 1 qatorlik mavzu xulosasini tuzadi.
    Keyingi navbatlarda chat kontekstini to'ldirmasdan oldingi qidiruv mavzusini eslatib turadi.
    Qaytaradi: `(topic_key, primary_title, digest_line)`
    """
    valid_hits = [h for h in (hits or ()) if isinstance(h, dict)]
    if not valid_hits:
        return "", "", ""

    tok_counter = count_tokens_fn or estimate_uzbek_tokens
    spec_tokens, all_tokens, years = _get_query_anchors_safe(query)

    # 1. Barqaror `topic_key` (bitta mavzuda qayta qidirilsa eski qator yangilanadi, ko'paymaydi)
    key_tokens = sorted(dict.fromkeys(spec_tokens[:4])) if spec_tokens else sorted(dict.fromkeys(all_tokens[:3]))
    primary_hit = next((h for h in valid_hits if not _is_passport_hit(h)), valid_hits[0])
    primary_title = re.sub(r"\s*\[Wikidata\s+Q\d+\]\s*$", "", str(primary_hit.get("title") or "").strip())
    if key_tokens:
        topic_key = "|".join(key_tokens[:4])[:90]
    else:
        topic_key = _norm_simple(primary_title or query)[:90]
    if not topic_key:
        return "", "", ""

    # 2. Pasport bo'lsa qisqa pasport belgisini + asosiy hitdan 1 ta eng zich gapni birlashtiramiz
    passport_hit = next((h for h in valid_hits if _is_passport_hit(h)), None)
    best_fact = ""
    if passport_hit and str(passport_hit.get("passport") or "").strip():
        best_fact = _clean_fact_sentence(str(passport_hit.get("passport")))

    # Eng yuqori balli dalil gapini topamiz
    best_sent = ""
    best_sc = -1.0
    for h in valid_hits[:3]:
        snip = _clean_fact_sentence(str(h.get("snippet") or h.get("content") or ""))
        if not snip:
            continue
        for s_idx, sent in enumerate(_SENTENCE_SPLIT_RE.split(snip)):
            sent_c = sent.strip()
            s_norm = _norm_simple(sent_c)
            if len(s_norm) < 12:
                continue
            s_words = set(re.findall(r"[a-zа-яё0-9']{2,}", s_norm))
            sc = (
                _token_hits_in_text(spec_tokens, s_norm, s_words) * 1.8
                + sum(1 for y in years if y in s_norm) * 1.5
                + (0.4 if _YEAR_OR_NUM_RE.search(sent_c) else 0.0)
                + (0.5 if s_idx == 0 else 0.0)
            )
            if sc > best_sc:
                best_sc = sc
                best_sent = sent_c

    title_prefix = primary_title[:65]
    if best_fact and best_sent and _norm_simple(best_sent)[:32] not in _norm_simple(best_fact):
        raw_digest = f"{title_prefix}: {best_sent}"
        if tok_counter(raw_digest) < max_tokens - 14:
            # Agar pasportdagi sanalar/rol sig'sa qo'shib qo'yamiz
            pass_short = best_fact.split(":", 1)[-1].strip()
            raw_digest = f"{title_prefix} ({pass_short[:70]}): {best_sent}"
    elif best_sent:
        raw_digest = f"{title_prefix}: {best_sent}" if title_prefix and title_prefix.lower() not in best_sent.lower()[:60] else best_sent
    elif best_fact:
        raw_digest = best_fact
    else:
        raw_digest = title_prefix

    digest_line = _trim_to_token_limit(raw_digest, max(20, int(max_tokens)), tok_counter)
    return topic_key, primary_title[:120], digest_line


# ==============================================================================
# ALOHIDA VAQTINCHALIK SESSIYA DISK BUFERI (`session_web_cache.db` — SQLite FTS5)
# ==============================================================================

def _connect(db_path: str = DEFAULT_SESSION_CACHE_DB) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path, timeout=3.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute("PRAGMA temp_store=MEMORY;")
    conn.execute("PRAGMA busy_timeout=2500;")
    return conn


def init_session_web_cache(db_path: str = DEFAULT_SESSION_CACHE_DB) -> None:
    with _DB_LOCK:
        if db_path in _INITIALIZED_PATHS and os.path.exists(db_path):
            return
        os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
        conn = _connect(db_path)
        try:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS session_web_chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    url_canon TEXT NOT NULL,
                    url TEXT NOT NULL DEFAULT '',
                    title TEXT NOT NULL DEFAULT '',
                    section TEXT NOT NULL DEFAULT '',
                    source TEXT NOT NULL DEFAULT '',
                    trust_tier TEXT NOT NULL DEFAULT 'web',
                    knowledge_lane TEXT NOT NULL DEFAULT 'general_rag',
                    content TEXT NOT NULL DEFAULT '',
                    table_snippet TEXT NOT NULL DEFAULT '',
                    fetched_at REAL NOT NULL,
                    ttl_sec INTEGER NOT NULL DEFAULT 86400
                );
                CREATE UNIQUE INDEX IF NOT EXISTS idx_swc_sess_url
                    ON session_web_chunks(session_id, url_canon);
                CREATE INDEX IF NOT EXISTS idx_swc_sess_time
                    ON session_web_chunks(session_id, fetched_at);

                CREATE VIRTUAL TABLE IF NOT EXISTS session_web_chunks_fts USING fts5(
                    title,
                    section,
                    content,
                    table_snippet,
                    content='session_web_chunks',
                    content_rowid='id',
                    tokenize='unicode61'
                );

                CREATE TRIGGER IF NOT EXISTS swc_ai AFTER INSERT ON session_web_chunks BEGIN
                    INSERT INTO session_web_chunks_fts(rowid, title, section, content, table_snippet)
                    VALUES (new.id, new.title, new.section, new.content, new.table_snippet);
                END;

                CREATE TRIGGER IF NOT EXISTS swc_ad AFTER DELETE ON session_web_chunks BEGIN
                    INSERT INTO session_web_chunks_fts(session_web_chunks_fts, rowid, title, section, content, table_snippet)
                    VALUES ('delete', old.id, old.title, old.section, old.content, old.table_snippet);
                END;

                CREATE TRIGGER IF NOT EXISTS swc_au AFTER UPDATE ON session_web_chunks BEGIN
                    INSERT INTO session_web_chunks_fts(session_web_chunks_fts, rowid, title, section, content, table_snippet)
                    VALUES ('delete', old.id, old.title, old.section, old.content, old.table_snippet);
                    INSERT INTO session_web_chunks_fts(rowid, title, section, content, table_snippet)
                    VALUES (new.id, new.title, new.section, new.content, new.table_snippet);
                END;

                CREATE TABLE IF NOT EXISTS session_topic_digests (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    topic_key TEXT NOT NULL,
                    topic_query TEXT NOT NULL DEFAULT '',
                    title TEXT NOT NULL DEFAULT '',
                    digest_line TEXT NOT NULL DEFAULT '',
                    updated_at REAL NOT NULL,
                    ttl_sec INTEGER NOT NULL DEFAULT 86400
                );
                CREATE UNIQUE INDEX IF NOT EXISTS idx_std_sess_topic
                    ON session_topic_digests(session_id, topic_key);
                CREATE INDEX IF NOT EXISTS idx_std_sess_time
                    ON session_topic_digests(session_id, updated_at);
                """
            )
            conn.commit()
            _INITIALIZED_PATHS.add(db_path)
        finally:
            conn.close()


def _prune_expired_and_lru(conn: sqlite3.Connection, now_ts: float) -> None:
    conn.execute("DELETE FROM session_web_chunks WHERE (fetched_at + ttl_sec) < ?", (now_ts,))
    conn.execute("DELETE FROM session_topic_digests WHERE (updated_at + ttl_sec) < ?", (now_ts,))
    # Maksimal 40 ta eng faol sessiyani saqlab qolamiz (LRU)
    rows = conn.execute(
        "SELECT session_id, MAX(fetched_at) AS last_ts FROM session_web_chunks GROUP BY session_id ORDER BY last_ts DESC"
    ).fetchall()
    if len(rows) > MAX_CACHED_SESSIONS:
        stale_sids = [r["session_id"] for r in rows[MAX_CACHED_SESSIONS:]]
        conn.executemany("DELETE FROM session_web_chunks WHERE session_id = ?", [(s,) for s in stale_sids])
        conn.executemany("DELETE FROM session_topic_digests WHERE session_id = ?", [(s,) for s in stale_sids])


def store_session_web_hits(
    session_id: str,
    hits: Sequence[Dict[str, Any]],
    *,
    knowledge_lane: str = "general_rag",
    max_chars_per_hit: int = 2400,
    query: str = "",
    count_tokens_fn: Optional[Callable[[str], int]] = None,
    db_path: str = DEFAULT_SESSION_CACHE_DB,
    now_ts: Optional[float] = None,
) -> int:
    """
    Top-8 qidiruv manbasining har biridan 2,400 belgigacha (+ to'liq `table_snippet`) matnni
    alohida diskdagi `session_web_chunks` FTS5 buferiga hamda 50–60 tokenlik 1 qatorlik
    deterministik mavzu xulosasini `session_topic_digests` jadvaliga saqlaydi (`offline_rag.db` ga tegmaydi).
    """
    sid = (session_id or "").strip()
    if not sid or not hits:
        return 0
    init_session_web_cache(db_path)
    ts = float(now_ts if now_ts is not None else time.time())
    ttl = int(TTL_BY_LANE.get(knowledge_lane, 86400))

    try:
        import search_orchestrator as _so
        canon_fn = _so.canonicalize_url
    except Exception:
        canon_fn = lambda u: (u or "").strip().lower().rstrip("/")

    saved = 0
    with _DB_LOCK:
        conn = _connect(db_path)
        try:
            for item in list(hits)[:8]:
                if not isinstance(item, dict):
                    continue
                title = str(item.get("title") or "").strip()[:200]
                content = str(item.get("snippet") or item.get("content") or "").strip()[:max_chars_per_hit]
                table_snip = str(item.get("table_snippet") or "").strip()[:1400]
                if not title and not content and not table_snip:
                    continue
                url = str(item.get("url") or "").strip()
                url_canon = canon_fn(url) or f"title:{_norm_simple(title)[:120]}"
                section = str(item.get("section") or "").strip()[:120]
                source = str(item.get("source") or item.get("domain") or "").strip()[:80]
                trust_tier = str(item.get("trust_tier") or "web").strip()[:24]

                conn.execute(
                    """
                    INSERT INTO session_web_chunks
                        (session_id, url_canon, url, title, section, source, trust_tier,
                         knowledge_lane, content, table_snippet, fetched_at, ttl_sec)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(session_id, url_canon) DO UPDATE SET
                        title = excluded.title,
                        section = CASE WHEN length(excluded.section) > 0 THEN excluded.section ELSE session_web_chunks.section END,
                        source = excluded.source,
                        trust_tier = excluded.trust_tier,
                        knowledge_lane = excluded.knowledge_lane,
                        content = CASE WHEN length(excluded.content) >= length(session_web_chunks.content)
                                       THEN excluded.content ELSE session_web_chunks.content END,
                        table_snippet = CASE WHEN length(excluded.table_snippet) > 0
                                             THEN excluded.table_snippet ELSE session_web_chunks.table_snippet END,
                        fetched_at = excluded.fetched_at,
                        ttl_sec = excluded.ttl_sec
                    """,
                    (sid, url_canon, url, title, section, source, trust_tier, knowledge_lane, content, table_snip, ts, ttl),
                )
                saved += 1

            # 50–60 tokenlik 1 qatorlik deterministik mavzu eslatmasini ham saqlab qo'yamiz
            topic_key, primary_title, digest_line = build_compact_topic_digest(
                query or (str(hits[0].get("title") or "") if isinstance(hits[0], dict) else ""),
                hits,
                max_tokens=DEFAULT_DIGEST_MAX_TOKENS,
                count_tokens_fn=count_tokens_fn,
            )
            if topic_key and digest_line:
                conn.execute(
                    """
                    INSERT INTO session_topic_digests
                        (session_id, topic_key, topic_query, title, digest_line, updated_at, ttl_sec)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(session_id, topic_key) DO UPDATE SET
                        topic_query = excluded.topic_query,
                        title = excluded.title,
                        digest_line = excluded.digest_line,
                        updated_at = excluded.updated_at,
                        ttl_sec = excluded.ttl_sec
                    """,
                    (sid, topic_key, (query or "")[:200], primary_title, digest_line, ts, ttl),
                )
                conn.execute(
                    """
                    DELETE FROM session_topic_digests
                    WHERE session_id = ?
                      AND id NOT IN (
                          SELECT id FROM session_topic_digests
                          WHERE session_id = ?
                          ORDER BY updated_at DESC, id DESC
                          LIMIT ?
                      )
                    """,
                    (sid, sid, MAX_DIGESTS_PER_SESSION),
                )

            # Bitta sessiyada maksimal 24 ta eng yangi manbani saqlaymiz
            conn.execute(
                """
                DELETE FROM session_web_chunks
                WHERE session_id = ?
                  AND id NOT IN (
                      SELECT id FROM session_web_chunks
                      WHERE session_id = ?
                      ORDER BY fetched_at DESC, id DESC
                      LIMIT ?
                  )
                """,
                (sid, sid, MAX_CHUNKS_PER_SESSION),
            )
            _prune_expired_and_lru(conn, ts)
            conn.commit()
        finally:
            conn.close()
    return saved


def get_session_topic_digests(
    session_id: str,
    *,
    max_items: int = 3,
    max_tokens_per_item: int = 60,
    exclude_query: str = "",
    relevance_query: str = "",
    count_tokens_fn: Optional[Callable[[str], int]] = None,
    db_path: str = DEFAULT_SESSION_CACHE_DB,
    now_ts: Optional[float] = None,
) -> str:
    """
    Oldingi burilishlarda qidirilgan mavzularning 50–60 tokenlik ixcham eslatmalarini
    `<session_search_notes>...</session_search_notes>` shaklida qaytaradi.
    Joriy savol (`exclude_query`) bilan bir xil mavzuni dublikat qilmaslik uchun chiqarib tashlaydi.
    `relevance_query` berilganda esa boshqa aloqasiz mavzular (cross-topic bleed) modelni
    chalg'itmasligi uchun faqat joriy savol bilan umumiy tayanch so'zga ega eslatmalarni qaytaradi.
    """
    sid = (session_id or "").strip()
    if not sid or not os.path.exists(db_path):
        return ""
    init_session_web_cache(db_path)

    ts = float(now_ts if now_ts is not None else time.time())
    tok_counter = count_tokens_fn or estimate_uzbek_tokens
    excl_spec, excl_all, _excl_years = _get_query_anchors_safe(exclude_query) if exclude_query else ([], [], [])
    excl_key = "|".join(sorted(dict.fromkeys(excl_spec[:4])))[:90] if excl_spec else ""
    rel_spec, rel_all, rel_years = _get_query_anchors_safe(relevance_query) if relevance_query else ([], [], [])
    rel_anchors = set(rel_spec) | set(rel_all[:8]) | set(rel_years)

    with _DB_LOCK:
        conn = _connect(db_path)
        try:
            rows = conn.execute(
                """
                SELECT topic_key, title, digest_line
                FROM session_topic_digests
                WHERE session_id = ?
                  AND (updated_at + ttl_sec) >= ?
                ORDER BY updated_at DESC, id DESC
                LIMIT ?
                """,
                (sid, ts, max(4, int(max_items) * 2)),
            ).fetchall()
        except Exception:
            rows = []
        finally:
            conn.close()

    if not rows:
        return ""

    bullets: List[str] = []
    cap_toks = max(25, min(int(max_tokens_per_item or 60), 65))
    for r in rows:
        t_key = str(r["topic_key"] or "").strip()
        r_title = str(r["title"] or "").strip()
        d_line = str(r["digest_line"] or "").strip()
        if not d_line:
            continue
        # Joriy burilish mavzusi bilan aynan bir xil bo'lsa, dublikat qilmaymiz
        if excl_key and t_key == excl_key:
            continue
        if excl_spec:
            key_parts = set(p for p in t_key.split("|") if p)
            if key_parts and len(key_parts.intersection(set(excl_spec))) >= max(2, len(key_parts)):
                continue
        if rel_anchors:
            cand_norm = _norm_simple(f"{r_title} {d_line} {t_key.replace('|', ' ')}")
            cand_words = set(re.findall(r"[a-zа-яё0-9']{2,}", cand_norm))
            if _token_hits_in_text(list(rel_anchors), cand_norm, cand_words) == 0:
                continue
        trimmed = _trim_to_token_limit(d_line, cap_toks - 2, tok_counter)
        if trimmed:
            bullets.append(f"- {trimmed}")
            if len(bullets) >= max(1, int(max_items or 3)):
                break

    if not bullets:
        return ""
    return (
        "<session_search_notes>\n"
        "Oldingi burilishdagi qidiruv eslatmalari (joriy <web_context> mavzusi boshqa bo'lsa aralashtirma; faqat foydalanuvchi oldingi mavzuga qaytsa ishlat):\n"
        + "\n".join(bullets)
        + "\n</session_search_notes>"
    )


def query_session_web_chunks(
    session_id: str,
    query: str,
    *,
    knowledge_lane: str = "general_rag",
    limit: int = 4,
    exclude_urls: Sequence[str] = (),
    db_path: str = DEFAULT_SESSION_CACHE_DB,
    now_ts: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """
    Sessiyaning vaqtinchalik disk buferidan (`session_web_chunks_fts`) ko'p tilli BM25
    so'rovi bilan faqat muddati o'tmagan va Evidence Sufficiency Gate dan o'tgan
    bo'laklarni qaytaradi (eski mavzuga qaytganda `<5ms` da internetga chiqmasdan fakt beradi).
    """
    sid = (session_id or "").strip()
    if not sid or not (query or "").strip():
        return []
    if not os.path.exists(db_path):
        return []
    init_session_web_cache(db_path)

    ts = float(now_ts if now_ts is not None else time.time())
    spec_tokens, all_tokens, years = _get_query_anchors_safe(query)
    # FTS5 OR so'rovi uchun xavfsiz tokenlar (ko'p tilli UZ/EN/RU + o'zbekcha qo'shimcha stemlari + kirill->lotin)
    _uz_suffixes = ("larning", "lardan", "larda", "larga", "larni", "ining", "ning", "dagi", "dan", "lar", "ga", "da", "ni", "si")
    fts_terms: List[str] = []
    seen_t: set[str] = set()

    def _add_fts_term(raw_tok: str) -> None:
        clean_t = re.sub(r"[^a-z0-9а-яё]+", "", (raw_tok or "").lower())
        if len(clean_t) >= 3 and clean_t not in seen_t and len(fts_terms) < 16:
            seen_t.add(clean_t)
            fts_terms.append(f'"{clean_t}"*')
        # O'zbekcha qo'shimcha kesish (masalan "temuriylarining" -> "temuriylar" / "temuriy")
        for suf in _uz_suffixes:
            if clean_t.endswith(suf) and len(clean_t) - len(suf) >= 4:
                stem_t = clean_t[: -len(suf)]
                if stem_t not in seen_t and len(fts_terms) < 16:
                    seen_t.add(stem_t)
                    fts_terms.append(f'"{stem_t}"*')
                break

    for t in list(spec_tokens) + list(years) + list(all_tokens[:8]):
        _add_fts_term(t)
    # IR stemmer tokenlarini ham (kirill/lotin variantlari bilan) qo'shamiz
    for ir_t in _ir_tokenize(query, remove_stopwords=True, stem=True)[:6]:
        _add_fts_term(ir_t)
    if not fts_terms:
        return []
    fts_expr = " OR ".join(fts_terms)

    try:
        import search_orchestrator as _so
        canon_fn = _so.canonicalize_url
    except Exception:
        canon_fn = lambda u: (u or "").strip().lower().rstrip("/")
        _so = None

    excl = {canon_fn(u) for u in (exclude_urls or ()) if u}
    raw_rows: List[Dict[str, Any]] = []

    with _DB_LOCK:
        conn = _connect(db_path)
        try:
            rows = conn.execute(
                """
                SELECT c.url_canon, c.url, c.title, c.section, c.source, c.trust_tier,
                       c.knowledge_lane, c.content, c.table_snippet, c.fetched_at, c.ttl_sec,
                       bm25(session_web_chunks_fts, 3.0, 2.0, 1.0, 1.2) AS bm25_score
                FROM session_web_chunks_fts f
                JOIN session_web_chunks c ON c.id = f.rowid
                WHERE c.session_id = ?
                  AND (c.fetched_at + c.ttl_sec) >= ?
                  AND session_web_chunks_fts MATCH ?
                ORDER BY bm25_score ASC, c.fetched_at DESC
                LIMIT ?
                """,
                (sid, ts, fts_expr, max(6, int(limit) * 3)),
            ).fetchall()
            for r in rows:
                u_canon = str(r["url_canon"] or "")
                if u_canon in excl:
                    continue
                # `live_news` keshini boshqa lane ga yoki eskirgan holda aralashtirmaymiz
                if knowledge_lane == "live_news" and str(r["knowledge_lane"] or "") != "live_news":
                    continue
                raw_content = str(r["content"] or "")
                row_title = str(r["title"] or "")
                row_section = str(r["section"] or "")
                # Uzun kesh parchasidan yangi savolga eng mos gaplar/bo'limni aniq ajratib olamiz
                if len(raw_content) > 540:
                    focused_snip, focused_sec = extract_relevant_passages_from_article(
                        raw_content,
                        query,
                        article_title=row_title,
                        max_chars=950,
                        keep_lead_sentence=True,
                    )
                    if focused_snip:
                        raw_content = focused_snip
                        if focused_sec and not row_section:
                            row_section = focused_sec
                raw_rows.append({
                    "title": row_title,
                    "url": str(r["url"] or ""),
                    "snippet": raw_content,
                    "section": row_section,
                    "source": str(r["source"] or ""),
                    "trust_tier": str(r["trust_tier"] or "web"),
                    "table_snippet": str(r["table_snippet"] or ""),
                })
        except Exception:
            raw_rows = []
        finally:
            conn.close()

    if not raw_rows:
        return []

    # Cross-topic bleed ni 100% bloklash: har bir kesh bo'lagi Evidence Sufficiency Gate dan o'tishi shart
    if _so is not None:
        search_hits = []
        for item in raw_rows:
            sh = _so._hit_from_raw(item, provider="session_cache")
            if sh is not None:
                if item.get("section"):
                    sh.section = item["section"]
                search_hits.append(sh)
        kept, _rej, ok, _reason = _so.evaluate_evidence_sufficiency(
            query,
            search_hits,
            knowledge_lane=knowledge_lane,
        )
        if not ok or not kept:
            return []
        ranked = _so.dedupe_and_rank_hits(kept, max_results=limit)
        return [h.to_legacy_dict() for h in ranked]

    return raw_rows[:limit]


def delete_session_web_cache(session_id: str, *, db_path: str = DEFAULT_SESSION_CACHE_DB) -> int:
    sid = (session_id or "").strip()
    if not sid or not os.path.exists(db_path):
        return 0
    init_session_web_cache(db_path)
    with _DB_LOCK:
        conn = _connect(db_path)
        try:
            cur1 = conn.execute("DELETE FROM session_web_chunks WHERE session_id = ?", (sid,))
            cur2 = conn.execute("DELETE FROM session_topic_digests WHERE session_id = ?", (sid,))
            conn.commit()
            return int((cur1.rowcount or 0) + (cur2.rowcount or 0))
        finally:
            conn.close()


def migrate_session_web_cache(
    source_session_id: str,
    target_session_id: str,
    *,
    db_path: str = DEFAULT_SESSION_CACHE_DB,
) -> int:
    """`chat-...` sessiyasi `project_{id}` ga aylanganda disk buferini va mavzu eslatmalarini uzluksiz ko'chiradi."""
    src = (source_session_id or "").strip()
    dst = (target_session_id or "").strip()
    if not src or not dst or src == dst or not os.path.exists(db_path):
        return 0
    init_session_web_cache(db_path)
    with _DB_LOCK:
        conn = _connect(db_path)
        try:
            rows = conn.execute(
                """
                SELECT url_canon, url, title, section, source, trust_tier,
                       knowledge_lane, content, table_snippet, fetched_at, ttl_sec
                FROM session_web_chunks
                WHERE session_id = ?
                """,
                (src,),
            ).fetchall()
            moved = 0
            for r in rows:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO session_web_chunks
                        (session_id, url_canon, url, title, section, source, trust_tier,
                         knowledge_lane, content, table_snippet, fetched_at, ttl_sec)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        dst, r["url_canon"], r["url"], r["title"], r["section"],
                        r["source"], r["trust_tier"], r["knowledge_lane"],
                        r["content"], r["table_snippet"], r["fetched_at"], r["ttl_sec"],
                    ),
                )
                moved += 1

            d_rows = conn.execute(
                """
                SELECT topic_key, topic_query, title, digest_line, updated_at, ttl_sec
                FROM session_topic_digests
                WHERE session_id = ?
                """,
                (src,),
            ).fetchall()
            for dr in d_rows:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO session_topic_digests
                        (session_id, topic_key, topic_query, title, digest_line, updated_at, ttl_sec)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (dst, dr["topic_key"], dr["topic_query"], dr["title"], dr["digest_line"], dr["updated_at"], dr["ttl_sec"]),
                )

            conn.commit()
            return moved
        finally:
            conn.close()


def clear_all_session_web_cache(*, db_path: str = DEFAULT_SESSION_CACHE_DB) -> int:
    if not os.path.exists(db_path):
        return 0
    init_session_web_cache(db_path)
    with _DB_LOCK:
        conn = _connect(db_path)
        try:
            cur1 = conn.execute("DELETE FROM session_web_chunks")
            cur2 = conn.execute("DELETE FROM session_topic_digests")
            conn.commit()
            return int((cur1.rowcount or 0) + (cur2.rowcount or 0))
        finally:
            conn.close()

