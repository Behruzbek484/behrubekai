"""
Data Science va Information Retrieval (IR) Reytinglash, Filtrlash va Diversifikatsiya Moduli.

100% oflayn, deterministik va tezkor (<3ms CPU) algoritmlar to'plami:
1. Ko'p tilli normalizatsiya (O'zbek lotin/kirill, ingliz, rus) + harf 3-gramma (shingle) fuzzy moslik.
2. Okapi BM25+ (`k1=1.5`, `b=0.75`, `delta=0.5`) — noyob atamalarga yuqori IDF vazni.
3. Ibora yaqinligi va aniq ketma-ketlik baholash (Term Proximity & Exact Phrase Window).
4. Weighted Reciprocal Rank Fusion (RRF, k=60) — turli shkala signallarini muvozanatli birlashtirish.
5. Maximal Marginal Relevance (MMR) — takroriy/parafraz bo'laklarni chiqarib, xilma-xil faktlarni tanlash.
6. Boilerplate / past axborot entropiyasi filtri — shovqinli SEO/cookie matnlarini pasaytirish.
7. Oflayn IR sifat metrikalari (`MRR`, `Precision@K`, `Recall@K`, `nDCG@K`).
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

_CYRILLIC_TO_LATIN: Dict[str, str] = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "yo", "ж": "j",
    "з": "z", "и": "i", "й": "y", "к": "k", "л": "l", "м": "m", "н": "n", "о": "o",
    "п": "p", "р": "r", "с": "s", "т": "t", "у": "u", "ф": "f", "х": "x", "ц": "ts",
    "ч": "ch", "ш": "sh", "щ": "shch", "ъ": "'", "ы": "i", "ь": "", "э": "e", "ю": "yu",
    "я": "ya", "ў": "o'", "қ": "q", "ғ": "g'", "ҳ": "h",
}
_HAS_CYRILLIC_RE = re.compile(r"[\u0400-\u04ff]")
_APOSTROPHE_RE = re.compile(r"[ʻ’‘`´ʼ]")
_DIACRITIC_FOLDS: Dict[str, str] = {
    "æ": "ae", "œ": "oe", "ö": "o", "ü": "u", "ä": "a", "ë": "e", "ï": "i",
    "ş": "sh", "ç": "ch", "ğ": "g", "ı": "i", "ñ": "n", "é": "e", "è": "e",
    "ê": "e", "á": "a", "à": "a", "â": "a", "í": "i", "ó": "o", "ú": "u",
}
_TOKEN_RE = re.compile(r"[a-z0-9']{2,}")
_FACT_NUMBER_RE = re.compile(r"\b(?:\d{4}|\d+(?:[.,]\d+)?%|\d{2,})\b")

_IR_STOPWORDS: Set[str] = {
    "va", "ham", "hamda", "yoki", "uchun", "bilan", "haqida", "bo'yicha", "boyicha",
    "nima", "kim", "qaysi", "qanday", "qachon", "qayerda", "qancha", "necha", "nega",
    "edi", "ekan", "bu", "shu", "o'sha", "osha", "bir", "bor", "yo'q", "yoq", "emas",
    "the", "and", "for", "with", "about", "from", "that", "this", "what", "who",
    "when", "where", "which", "how", "was", "were", "are", "is", "in", "on", "of",
    "to", "by", "at", "as", "it", "an", "or", "be",
    # Transliterated Russian stopwords (safe, zero collision with UZ/EN tech terms)
    "kak", "chto", "takoye", "takoe", "eto", "etogo", "etomu", "etom", "eti", "etix",
    "dlya", "kto", "gde", "kogda", "pochemu", "zachem", "kakoy", "kakaya", "kakiye", "kakie",
    "ili", "bez", "pri", "cherez", "posle", "pered", "mezhdu", "mozhno", "nuzhno", "nado",
    "yesli", "esli", "chtobi", "chtoby", "kotoriy", "kotoryy", "kotoraya", "kotoriye", "kotorye",
    "rabotayet", "rabotaet", "rabotayut", "sdelat", "napisat", "obyasni", "obyasnite",
    "rasskazhi", "rasskazhite", "pokazhi", "pokazhite", "pomogi", "pomogite", "pozhaluysta",
    "izbezhat", "nastroit", "ispolzovat", "zashititsya", "zashchititsya", "seychas", "takzhe",
    "tozhe", "tolko", "ochen", "samiy", "samyy", "luchshe", "vse", "vsex", "privet",
    "zdravstvuy", "zdravstvuyte", "spasibo", "poka", "takoy", "takaya", "takiye", "takie",
}

_BOILERPLATE_PHRASES: Tuple[str, ...] = (
    "accept all cookies",
    "cookie policy",
    "privacy policy",
    "terms of service",
    "terms of use",
    "all rights reserved",
    "subscribe to our newsletter",
    "sign up for free",
    "click here to read",
    "enable javascript",
    "skip to main content",
    "log in or sign up",
    "follow us on",
    "share this article",
    "barcha huquqlar himoyalangan",
    "obuna bo'ling",
    "cookie fayllar",
)

_UZ_SUFFIXES: Tuple[str, ...] = (
    "larining", "laridan", "larida", "lariga", "larini", "lardagi",
    "lardan", "larda", "larni", "larga", "lari", "dagi", "gacha",
    "ning", "dan", "lar", "ni", "da", "ga", "si",
)


def transliterate_to_latin(text: str) -> str:
    """Kirill va diakritik harflarni yagona lotin qidiruv ko'rinishiga o'tkazadi."""
    s = (text or "").lower()
    if not s:
        return ""
    if s.isascii():
        return s.replace("`", "'") if "`" in s else s
    s = _APOSTROPHE_RE.sub("'", s)
    for src, dst in _DIACRITIC_FOLDS.items():
        if src in s:
            s = s.replace(src, dst)
    if _HAS_CYRILLIC_RE.search(s):
        s = "".join(_CYRILLIC_TO_LATIN.get(ch, ch) for ch in s)
    return s


def stem_ir_token(token: str) -> str:
    """Yengil ko'p tilli o'zak ajratuvchi (o'zbek kelishiklari + ingliz ko'plik/fe'l qo'shimchalari)."""
    t = (token or "").strip("'-")
    n = len(t)
    if n <= 3:
        return t
    if n >= 5 and t.endswith(_UZ_SUFFIXES):
        for suf in _UZ_SUFFIXES:
            if t.endswith(suf) and n - len(suf) >= 3:
                return t[: -len(suf)]
    if n >= 6 and t.endswith("ing"):
        return t[:-3]
    if n >= 5 and t.endswith("ies"):
        return t[:-3] + "y"
    if n >= 5 and t.endswith("ed") and not t.endswith("eed"):
        return t[:-2]
    if n >= 5 and t.endswith("s") and not t.endswith(("ss", "us", "is")):
        return t[:-1]
    return t


def tokenize_ir(text: str, *, remove_stopwords: bool = True, stem: bool = True) -> List[str]:
    """Matndan toza, lotinlashgan va o'zaklashgan IR tokenlar ro'yxatini qaytaradi."""
    norm = transliterate_to_latin(text)
    raw = _TOKEN_RE.findall(norm)
    out: List[str] = []
    for tok in raw:
        clean = tok.strip("'")
        if len(clean) < 2:
            continue
        if remove_stopwords and clean in _IR_STOPWORDS:
            continue
        final_t = stem_ir_token(clean) if stem else clean
        if len(final_t) < 2:
            final_t = clean
        if remove_stopwords and final_t in _IR_STOPWORDS:
            continue
        out.append(final_t)
    return out


def char_trigrams(text: str) -> Set[str]:
    """Transliteratsiya va kichik imlo farqlariga chidamli 3-belgili shingle to'plami."""
    clean = re.sub(r"[^a-z0-9]+", " ", transliterate_to_latin(text)).strip()
    if len(clean) < 3:
        return {clean} if clean else set()
    padded = f" {clean} "
    return {padded[i : i + 3] for i in range(len(padded) - 2)}


def word_shingles(text: str, n: int = 2) -> Set[str]:
    """So'z n-grammalari to'plami (parafraz va qisman ko'chirma dublikatlarni aniqlash uchun)."""
    toks = tokenize_ir(text, remove_stopwords=True, stem=True)
    if not toks:
        return set()
    if len(toks) < n:
        return {" ".join(toks)}
    return {" ".join(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def dice_coefficient(a: Set[str], b: Set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return (2.0 * inter) / float(len(a) + len(b))


def jaccard_similarity(a: Set[str], b: Set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    union = len(a | b)
    return inter / float(union) if union else 0.0


def _phonetic_skeleton(token: str) -> str:
    """
    O'zbek/ingliz/rus transliteratsiya farqlari uchun yengil undosh skeleti:
    Timur/Temur -> tmr, Bukhara/Buxoro -> bxr, Khwarizmi/Xorazmiy -> xrzm,
    Samarqand/Samarkand -> smrknd, Suleyman/Sulaymon -> slmn, Toshkent/Tashkent -> tshknt.
    """
    t = transliterate_to_latin(token).strip("'-")
    if len(t) < 5:
        return ""
    t = t.replace("khw", "x").replace("kh", "x").replace("gh", "g").replace("ph", "f")
    t = t.replace("q", "k").replace("w", "v")
    # Undoshlarni saqlaymiz (bosh harf unli bo'lsa ham saqlanadi), ketma-ket bir xil harflarni qisqartiramiz
    vowels = set("aeiouy'")
    chars: List[str] = [t[0]]
    for ch in t[1:]:
        if ch in vowels or not ch.isalpha():
            continue
        if ch != chars[-1]:
            chars.append(ch)
    skel = "".join(chars)
    return skel if len(skel) >= 3 else ""


def fuzzy_token_match(
    query_token: str,
    doc_words: Set[str],
    doc_norm: str = "",
    *,
    min_dice: float = 0.72,
) -> bool:
    """
    Aniq moslik + prefiks o'zak + fonetik skelet + harf 3-gramma Dice o'xshashligi.
    Transliteratsiya variantlarini ("Timur"~"Temur", "Bukhara"~"Buxoro", "Khwarizmi"~"Xorazmiy") tutadi.
    """
    qt = transliterate_to_latin(query_token).strip("'-")
    if not qt or len(qt) < 2:
        return False
    qt_stem = stem_ir_token(qt)
    latin_doc_words = {transliterate_to_latin(w).strip("'-") for w in doc_words if w} if doc_words else set()
    latin_doc_norm = transliterate_to_latin(doc_norm) if doc_norm else ""

    if qt in latin_doc_words or qt_stem in latin_doc_words:
        return True
    if latin_doc_norm and len(qt) >= 4 and qt in latin_doc_norm:
        return True
    if len(qt_stem) >= 5:
        pref = qt_stem[:5]
        for w in latin_doc_words:
            if len(w) >= 5 and w.startswith(pref):
                return True
    # Transliteratsiya / imlo farqi uchun fonetik undosh skeleti + 3-gramma Dice (>=5 belgili so'zlar)
    if len(qt) >= 5 and latin_doc_words:
        q_skel = _phonetic_skeleton(qt)
        q_tri = char_trigrams(qt)
        q_len = len(qt)
        for w in latin_doc_words:
            if abs(len(w) - q_len) > 2 or len(w) < 5:
                continue
            # Tezkor 1-harf filtri (juda tez ishlashi uchun)
            if w[0] != qt[0] and not ({w[0], qt[0]} <= {"x", "k", "h", "c", "q"}):
                continue
            if q_skel and _phonetic_skeleton(w) == q_skel:
                return True
            if dice_coefficient(q_tri, char_trigrams(w)) >= min_dice:
                return True
    return False


def text_hybrid_similarity(text_a: str, text_b: str) -> float:
    """
    Ikki matn orasidagi gibrid leksik o'xshashlik [0.0..1.0]:
    So'z unigramma Jaccard (45%) + so'z bigramma Jaccard (25%) + harf 3-gramma Dice (30%).
    So'z tartibi o'zgargan parafraz dublikatlarni ham aniq tutadi.
    """
    toks_a = set(tokenize_ir(text_a, remove_stopwords=True, stem=True))
    toks_b = set(tokenize_ir(text_b, remove_stopwords=True, stem=True))
    if not toks_a or not toks_b:
        return 0.0
    uni_sim = jaccard_similarity(toks_a, toks_b)
    if uni_sim < 0.08:
        return uni_sim * 0.5
    bi_sim = jaccard_similarity(word_shingles(text_a, 2), word_shingles(text_b, 2))
    tri_sim = dice_coefficient(char_trigrams(text_a[:400]), char_trigrams(text_b[:400]))
    return min(1.0, 0.45 * uni_sim + 0.25 * bi_sim + 0.30 * tri_sim)


def bm25_plus_scores(
    query_tokens: Sequence[str],
    docs_tokens: Sequence[Sequence[str]],
    *,
    k1: float = 1.5,
    b: float = 0.75,
    delta: float = 0.5,
) -> List[float]:
    """
    Okapi BM25+ (Lv & Zhai):
    - Korpus ichidagi IDF noyob obyekt/atamalarga avtomatik yuqori vazn beradi.
    - `delta=0.5` uzun hujjatlar haddan tashqari jazolanmasligini ta'minlaydi.
    """
    n_docs = len(docs_tokens)
    if n_docs == 0 or not query_tokens:
        return [0.0] * n_docs

    q_unique = list(dict.fromkeys(t for t in query_tokens if t))
    if not q_unique:
        return [0.0] * n_docs

    doc_lens = [len(dt) for dt in docs_tokens]
    avgdl = max(1.0, sum(doc_lens) / float(n_docs))

    df: Counter[str] = Counter()
    tf_maps: List[Counter[str]] = []
    for dt in docs_tokens:
        cnt = Counter(dt)
        tf_maps.append(cnt)
        for term in q_unique:
            if cnt.get(term, 0) > 0:
                df[term] += 1

    idf: Dict[str, float] = {}
    for term in q_unique:
        d_freq = df.get(term, 0)
        # Silliq Robertson-Sparck Jones IDF (> 0 doimiy)
        idf[term] = math.log(((n_docs - d_freq + 0.5) / (d_freq + 0.5)) + 1.0)

    scores: List[float] = []
    for idx, cnt in enumerate(tf_maps):
        dl = doc_lens[idx]
        if dl == 0:
            scores.append(0.0)
            continue
        norm_len = 1.0 - b + b * (dl / avgdl)
        s = 0.0
        for term in q_unique:
            tf = cnt.get(term, 0)
            if tf <= 0:
                continue
            tf_component = ((tf * (k1 + 1.0)) / (tf + k1 * norm_len)) + delta
            s += idf[term] * tf_component
        scores.append(round(s, 6))
    return scores


def compute_proximity_score(
    query_tokens: Sequence[str],
    doc_tokens: Sequence[str],
) -> float:
    """
    So'rov so'zlarining hujjatda bir-biriga yaqin (tor oyna ichida) va aniq bigramma
    tartibida uchrashini [0.0..1.0] oralig'ida baholaydi.
    """
    q_unique = list(dict.fromkeys(t for t in query_tokens if t))
    if not q_unique or not doc_tokens:
        return 0.0

    # Har bir so'rov atamasining hujjatdagi pozitsiyalari
    pos_map: Dict[str, List[int]] = {}
    q_set = set(q_unique)
    for idx, tok in enumerate(doc_tokens):
        if tok in q_set:
            pos_map.setdefault(tok, []).append(idx)

    matched_terms = list(pos_map.keys())
    if not matched_terms:
        return 0.0
    if len(matched_terms) == 1:
        return 0.25 if len(q_unique) == 1 else 0.12

    # Eng qisqa qamrov oynasini (minimum span) ikki ko'rsatkichli usul bilan topamiz
    occurrences: List[Tuple[int, str]] = []
    for term, positions in pos_map.items():
        for p in positions[:12]:
            occurrences.append((p, term))
    occurrences.sort(key=lambda x: x[0])

    need = len(matched_terms)
    window_counts: Dict[str, int] = {}
    have = 0
    left = 0
    best_span = len(doc_tokens) + 1

    for right in range(len(occurrences)):
        pos_r, term_r = occurrences[right]
        window_counts[term_r] = window_counts.get(term_r, 0) + 1
        if window_counts[term_r] == 1:
            have += 1
        while have == need:
            pos_l, term_l = occurrences[left]
            span = pos_r - pos_l + 1
            if span < best_span:
                best_span = span
            window_counts[term_l] -= 1
            if window_counts[term_l] == 0:
                have -= 1
            left += 1

    coverage = len(matched_terms) / float(max(1, min(len(q_unique), 6)))
    tightness = min(1.0, len(matched_terms) / float(max(len(matched_terms), best_span)))

    # Aniq ketma-ket bigramma mosligi bonusi ("amir temur", "anqara jang", "event loop")
    q_bigrams = {(query_tokens[i], query_tokens[i + 1]) for i in range(len(query_tokens) - 1)}
    bigram_bonus = 0.0
    if q_bigrams and len(doc_tokens) >= 2:
        doc_bigrams = {(doc_tokens[i], doc_tokens[i + 1]) for i in range(len(doc_tokens) - 1)}
        matched_bg = len(q_bigrams & doc_bigrams)
        if matched_bg > 0:
            bigram_bonus = min(0.30, 0.20 * (matched_bg / float(len(q_bigrams))) + 0.10)

    return round(min(1.0, 0.45 * coverage + 0.35 * tightness + bigram_bonus), 6)


def reciprocal_rank_fusion(
    rankings: Sequence[Tuple[Sequence[str], float]],
    *,
    k: int = 60,
) -> Dict[str, float]:
    """
    Weighted Reciprocal Rank Fusion (Cormack, Clarke & Buettcher):
    Har xil shkaladagi reytinglar ro'yxatini (`[(ordered_doc_ids, weight), ...]`)
    barqaror RRF balliga birlashtiradi.
    """
    fused: Dict[str, float] = {}
    safe_k = max(1, int(k))
    for doc_ids, weight in rankings:
        w = float(weight)
        if w <= 0.0:
            continue
        seen_local: Set[str] = set()
        rank = 0
        for doc_id in doc_ids:
            if doc_id in seen_local:
                continue
            seen_local.add(doc_id)
            rank += 1
            fused[doc_id] = fused.get(doc_id, 0.0) + (w / float(safe_k + rank))
    return {doc_id: round(sc, 6) for doc_id, sc in fused.items()}


def mmr_select(
    items: Sequence[Any],
    *,
    top_k: int,
    score_fn: Callable[[Any], float],
    text_fn: Callable[[Any], str],
    lambda_param: float = 0.78,
    hard_dedup_sim: float = 0.84,
) -> List[Any]:
    """
    Maximal Marginal Relevance (Carbonell & Goldstein):
    Top-K natijalarni tanlashda yuqori dolzarblik (`lambda_param`) va past takrorlanish
    (`1 - lambda_param`) muvozanatini ta'minlaydi. `hard_dedup_sim` dan yuqori deyarli
    bir xil parafraz bo'laklar chiqarib tashlanadi.
    """
    cand_list = list(items)
    k = max(1, int(top_k or 1))
    if len(cand_list) <= 1:
        return cand_list[:k]

    lam = max(0.2, min(1.0, float(lambda_param)))
    raw_scores = [float(score_fn(it)) for it in cand_list]
    max_s = max(raw_scores) if raw_scores else 1.0
    min_s = min(raw_scores) if raw_scores else 0.0
    span_s = max(1e-9, max_s - min_s)
    norm_scores = [
        (s - min_s) / span_s if max_s > min_s else 1.0
        for s in raw_scores
    ]
    texts = [str(text_fn(it) or "") for it in cand_list]
    # Har bir nomzod uchun unigramma/bigrammani 1 marta, 3-grammani esa faqat kerak bo'lganda (lazy) hisoblaymiz
    feat_uni: List[Set[str]] = []
    feat_bi: List[Set[str]] = []
    feat_tri: List[Optional[Set[str]]] = [None] * len(texts)
    for txt in texts:
        toks = tokenize_ir(txt[:420], remove_stopwords=True, stem=True)
        feat_uni.append(set(toks))
        if len(toks) >= 2:
            feat_bi.append({f"{toks[m]} {toks[m + 1]}" for m in range(len(toks) - 1)})
        else:
            feat_bi.append(set(toks))

    selected_indices: List[int] = []
    remaining = list(range(len(cand_list)))

    # 1-o'rin doim eng yuqori dolzarb nomzodga beriladi
    best_first = max(remaining, key=lambda idx: raw_scores[idx])
    selected_indices.append(best_first)
    remaining.remove(best_first)

    sim_cache: Dict[Tuple[int, int], float] = {}

    def _get_tri(idx: int) -> Set[str]:
        val = feat_tri[idx]
        if val is None:
            val = char_trigrams(texts[idx][:280])
            feat_tri[idx] = val
        return val

    def _pair_sim(i: int, j: int) -> float:
        key = (i, j) if i < j else (j, i)
        if key not in sim_cache:
            ua, ub = feat_uni[i], feat_uni[j]
            if not ua or not ub:
                sim_cache[key] = 0.0
            else:
                uni_s = jaccard_similarity(ua, ub)
                if uni_s < 0.08:
                    sim_cache[key] = uni_s * 0.5
                else:
                    bi_s = jaccard_similarity(feat_bi[i], feat_bi[j])
                    tri_s = dice_coefficient(_get_tri(i), _get_tri(j))
                    sim_cache[key] = min(1.0, 0.45 * uni_s + 0.25 * bi_s + 0.30 * tri_s)
        return sim_cache[key]

    while remaining and len(selected_indices) < k:
        best_idx: Optional[int] = None
        best_mmr = -1e9
        for idx in remaining:
            max_sim = max(_pair_sim(idx, s_idx) for s_idx in selected_indices)
            if max_sim >= hard_dedup_sim:
                continue
            mmr_val = lam * norm_scores[idx] - (1.0 - lam) * max_sim
            if mmr_val > best_mmr:
                best_mmr = mmr_val
                best_idx = idx
        if best_idx is None:
            break
        selected_indices.append(best_idx)
        remaining.remove(best_idx)

    return [cand_list[i] for i in selected_indices]


def score_snippet_information_quality(text: str) -> Dict[str, Any]:
    """
    Veb/RAG parchasining axborot sifatini baholaydi:
    - Boilerplate/SEO spam iboralari jarimasi
    - Leksik xilma-xillik (unique token ratio / entropy)
    - Factual density (sanalar, raqamlar, aniq birliklar)
    Qaytaradi: `{"quality_score": 0.0..1.0, "is_boilerplate": bool, "lexical_diversity": float, "fact_hits": int}`
    """
    raw = re.sub(r"\s+", " ", (text or "").strip())
    if not raw:
        return {"quality_score": 0.0, "is_boilerplate": True, "lexical_diversity": 0.0, "fact_hits": 0}

    low = raw.lower()
    bp_hits = sum(1 for marker in _BOILERPLATE_PHRASES if marker in low)
    toks = tokenize_ir(raw, remove_stopwords=False, stem=False)
    n_toks = len(toks)
    if n_toks == 0:
        return {"quality_score": 0.0, "is_boilerplate": True, "lexical_diversity": 0.0, "fact_hits": 0}

    lexical_div = len(set(toks)) / float(n_toks)
    fact_hits = len(_FACT_NUMBER_RE.findall(raw))
    fact_bonus = min(0.20, 0.06 * fact_hits)

    # Juda qisqa parcha yoki navigatsiya menyusi ("Home | News | Sport | Video")
    pipe_cnt = raw.count(" | ") + raw.count(" • ")
    nav_penalty = 0.35 if (pipe_cnt >= 3 and n_toks < 35) else 0.0
    bp_penalty = min(0.65, bp_hits * 0.35)
    rep_penalty = 0.30 if (n_toks >= 12 and lexical_div < 0.32) else 0.0
    short_penalty = 0.25 if len(raw) < 35 else 0.0

    quality = max(0.0, min(1.0, 0.55 + 0.30 * lexical_div + fact_bonus - nav_penalty - bp_penalty - rep_penalty - short_penalty))
    is_bp = bool(bp_hits >= 2 or (bp_hits >= 1 and len(raw) < 180) or (nav_penalty > 0 and fact_hits == 0))
    return {
        "quality_score": round(quality, 4),
        "is_boilerplate": is_bp,
        "lexical_diversity": round(lexical_div, 4),
        "fact_hits": fact_hits,
    }


def adaptive_elbow_filter(
    scored_items: Sequence[Tuple[float, Any]],
    *,
    min_keep: int = 1,
    max_keep: int = 4,
    relative_ratio: float = 0.48,
    abs_floor: float = 0.0,
) -> List[Any]:
    """
    Nisbiy pasayish (elbow) filtri: 1-o'rindagi natijadan keskin past tushgan
    shovqinli dum (tail) nomzodlarni avtomatik kesib tashlaydi.
    """
    if not scored_items:
        return []
    ordered = sorted(scored_items, key=lambda x: x[0], reverse=True)
    top_score = float(ordered[0][0])
    if top_score < abs_floor:
        return []

    kept: List[Any] = []
    cutoff = max(abs_floor, top_score * max(0.1, min(0.95, float(relative_ratio))))
    for idx, (sc, item) in enumerate(ordered):
        if len(kept) >= max_keep:
            break
        if idx < min_keep:
            kept.append(item)
            continue
        if float(sc) >= cutoff:
            kept.append(item)
        else:
            break
    return kept


def evaluate_ir_metrics(
    retrieved_ids: Sequence[str],
    relevant_ids: Set[str],
    *,
    k: int = 3,
) -> Dict[str, float]:
    """
    Oflayn IR sifatini o'lchash uchun standart Data Science metrikalari:
    `precision_at_k`, `recall_at_k`, `mrr`, `ndcg_at_k`.
    """
    top = list(retrieved_ids)[: max(1, int(k))]
    if not relevant_ids:
        return {"precision_at_k": 0.0, "recall_at_k": 0.0, "mrr": 0.0, "ndcg_at_k": 0.0}

    hits = 0
    mrr = 0.0
    dcg = 0.0
    for rank_idx, doc_id in enumerate(top, start=1):
        if doc_id in relevant_ids:
            hits += 1
            if mrr == 0.0:
                mrr = 1.0 / float(rank_idx)
            dcg += 1.0 / math.log2(rank_idx + 1.0)

    ideal_hits = min(len(relevant_ids), max(1, int(k)))
    idcg = sum(1.0 / math.log2(r + 1.0) for r in range(1, ideal_hits + 1))
    ndcg = (dcg / idcg) if idcg > 0 else 0.0

    return {
        "precision_at_k": round(hits / float(max(1, len(top))), 4),
        "recall_at_k": round(hits / float(len(relevant_ids)), 4),
        "mrr": round(mrr, 4),
        "ndcg_at_k": round(ndcg, 4),
    }
