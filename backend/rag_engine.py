"""
Fact-First Precision Hybrid Uzbek Morphological RAG Engine.
Combines:
1. Word-Stem + Bilingual Concept TF-IDF
2. Character N-Gram TF-IDF (typo & suffix resistant)
3. Exact/Concept Title Precision Boost + Strict Topic Verification Gate (Zero-Noise)
4. Live Workspace Code/Decision Fact Search (exact file + line attribution)
"""

import os
import re
import threading
from typing import List, Dict, Any, Optional, Set
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from uzbek_nlp import (
    analyze_uzbek_query,
    expand_uzbek_search_terms,
    normalize_uzbek_text,
    UZBEK_STOPWORDS,
)
from ir_reranker import (
    bm25_plus_scores,
    compute_proximity_score,
    mmr_select,
    reciprocal_rank_fusion,
    tokenize_ir,
    transliterate_to_latin,
)

KB_PATH = os.path.join(os.path.dirname(__file__), "knowledge_base.txt")

# Generic words that alone must NOT trigger a factual KB match (prevents noise stuffing)
GENERIC_TOPIC_TERMS: Set[str] = {
    "dasturlash", "dastur", "kod", "code", "funksiya", "function", "tizim", "loyiha",
    "masala", "usul", "qoida", "fakt", "faktlar", "aniq", "farq", "farqi", "asosiy",
    "yaxshi", "yomon", "nima", "qanday", "misol", "tushuntir", "maslahat", "tavsiya",
    "hujjat", "qism", "python", "javascript", "js", "ts", "web", "ilova", "xato",
    "muammo", "yechim", "afzallik", "kamchilik", "ishlash", "ishlaydi", "kerak",
    "arxitektura", "arxitekturasi", "architecture", "mezon", "tanlash", "asos",
    "qisqa", "jumla", "jumlada", "jamoa", "kichik", "katta",
}


class HybridUzbekRAGEngine:
    def __init__(self, kb_path: str = KB_PATH):
        self.kb_path = kb_path
        self.chunks: List[Dict[str, Any]] = []
        self.stem_vectorizer: Optional[TfidfVectorizer] = None
        self.char_vectorizer: Optional[TfidfVectorizer] = None
        self.stem_matrix = None
        self.char_matrix = None
        self._kb_mtime: float = 0.0
        self._lock = threading.RLock()
        self.reload_index()

    def ensure_fresh_index(self) -> None:
        with self._lock:
            try:
                if os.path.exists(self.kb_path):
                    cur_mtime = os.path.getmtime(self.kb_path)
                    if cur_mtime != self._kb_mtime:
                        self.reload_index()
            except Exception:
                pass

    @staticmethod
    def chunk_text_smart(text: str, chunk_size: int = 650, overlap: int = 90) -> List[str]:
        cleaned = re.sub(r"\n{3,}", "\n\n", (text or "").strip())
        if not cleaned:
            return []
        if len(cleaned) <= chunk_size:
            return [cleaned]
        paragraphs = [p.strip() for p in cleaned.split("\n\n") if p.strip()]
        chunks: List[str] = []
        buf = ""
        for p in paragraphs:
            if len(p) > chunk_size:
                if buf:
                    chunks.append(buf)
                    buf = ""
                start = 0
                while start < len(p):
                    end = min(len(p), start + chunk_size)
                    piece = p[start:end].strip()
                    if piece:
                        chunks.append(piece)
                    if end >= len(p):
                        break
                    start = max(start + 1, end - overlap)
            elif len(buf) + len(p) + 2 <= chunk_size:
                buf = (buf + "\n\n" + p).strip() if buf else p
            else:
                if buf:
                    chunks.append(buf)
                buf = p
        if buf:
            chunks.append(buf)
        return chunks

    @staticmethod
    def _extract_topic_terms(text: str) -> Set[str]:
        nlp = analyze_uzbek_query(text)
        terms: Set[str] = set()
        for t in nlp.get("stems", []):
            if len(t) >= 2 and t not in UZBEK_STOPWORDS:
                terms.add(t)
        for tok in nlp.get("tokens", []):
            norm_t = tok.get("normalized", "")
            if len(norm_t) >= 2 and norm_t not in UZBEK_STOPWORDS:
                terms.add(norm_t)
        for c in expand_uzbek_search_terms(text):
            if len(c) >= 2 and c not in UZBEK_STOPWORDS:
                terms.add(c)
        return terms

    def parse_knowledge_base(self, raw_text: str) -> List[Dict[str, Any]]:
        """
        Splits knowledge_base.txt by semantic block headers:
        === [ID: ...] | [KATEGORIYA: ...] | [MAVZU: ...] ===
        or fallback double-newline paragraphs.
        """
        pattern = re.compile(
            r"===\s*\[ID:\s*(?P<id>[^\]]+)\]\s*\|\s*\[KATEGORIYA:\s*(?P<cat>[^\]]+)\]\s*\|\s*\[MAVZU:\s*(?P<title>[^\]]+)\](?:\s*\|\s*\[MANBA:\s*(?P<src>[^\]]+)\])?(?:\s*\|\s*\[DOMEN:\s*(?P<dom>[^\]]+)\])?\s*===",
            re.MULTILINE,
        )
        matches = list(pattern.finditer(raw_text))
        parsed: List[Dict[str, Any]] = []

        if matches:
            for idx, match in enumerate(matches):
                start = match.end()
                end = matches[idx + 1].start() if idx + 1 < len(matches) else len(raw_text)
                body = raw_text[start:end].strip()
                if not body:
                    continue
                chunk_id = match.group("id").strip()
                category = match.group("cat").strip()
                title = match.group("title").strip()
                source_ref = (match.groupdict().get("src") or "Tasdiqlangan Oflayn Baza").strip()
                domain_tag = (match.groupdict().get("dom") or "curated").strip()
                # Repeat title once in indexed text to naturally weight topic identity
                full_for_index = f"{title} {category} {title} {body}"
                nlp_info = analyze_uzbek_query(full_for_index)
                concepts = expand_uzbek_search_terms(f"{title} {category} {body}")
                stemmed_with_concepts = (nlp_info["stemmed_query_str"] + " " + " ".join(concepts)).strip()
                parsed.append(
                    {
                        "id": chunk_id,
                        "category": category,
                        "title": title,
                        "source_ref": source_ref,
                        "domain": domain_tag,
                        "content": body,
                        "stemmed_text": stemmed_with_concepts,
                        "normalized_text": normalize_uzbek_text(full_for_index).lower(),
                        "title_terms": self._extract_topic_terms(f"{title} {category}"),
                        "body_terms": self._extract_topic_terms(body),
                        "ir_tokens": tokenize_ir(full_for_index, remove_stopwords=True, stem=True),
                        "word_count": len(body.split()),
                    }
                )
        else:
            blocks = [b.strip() for b in raw_text.split("\n\n") if len(b.strip()) > 20]
            for idx, block in enumerate(blocks):
                title_guess = block.splitlines()[0][:60]
                nlp_info = analyze_uzbek_query(block)
                concepts = expand_uzbek_search_terms(block)
                parsed.append(
                    {
                        "id": f"KB-{idx+1:02d}",
                        "category": "Umumiy Bilimlar",
                        "title": title_guess,
                        "content": block,
                        "stemmed_text": (nlp_info["stemmed_query_str"] + " " + " ".join(concepts)).strip(),
                        "normalized_text": normalize_uzbek_text(block).lower(),
                        "title_terms": self._extract_topic_terms(title_guess),
                        "body_terms": self._extract_topic_terms(block),
                        "ir_tokens": tokenize_ir(block, remove_stopwords=True, stem=True),
                        "word_count": len(block.split()),
                    }
                )

        return parsed

    def reload_index(self) -> Dict[str, Any]:
        with self._lock:
            if not os.path.exists(self.kb_path):
                with open(self.kb_path, "w", encoding="utf-8") as f:
                    f.write("")

            try:
                self._kb_mtime = os.path.getmtime(self.kb_path)
            except Exception:
                self._kb_mtime = 0.0

            with open(self.kb_path, "r", encoding="utf-8") as f:
                raw_text = f.read()

            self.chunks = self.parse_knowledge_base(raw_text)
            if not self.chunks:
                self.stem_matrix = None
                self.char_matrix = None
                return {"chunk_count": 0, "total_words": 0}

            stemmed_corpus = [c["stemmed_text"] for c in self.chunks]
            norm_corpus = [c["normalized_text"] for c in self.chunks]

            # 1. Word-stem + bilingual concept TF-IDF (captures exact root morphology & Uzbek<->EN concepts)
            self.stem_vectorizer = TfidfVectorizer(
                ngram_range=(1, 2),
                sublinear_tf=True,
                token_pattern=r"(?u)\b[a-z0-9o'g'\-\_]{2,}\b",
            )
            self.stem_matrix = self.stem_vectorizer.fit_transform(stemmed_corpus)

            # 2. Character N-gram TF-IDF (captures sub-word roots & resists typos/suffixes)
            self.char_vectorizer = TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(3, 5),
                sublinear_tf=True,
            )
            self.char_matrix = self.char_vectorizer.fit_transform(norm_corpus)

            return {
                "chunk_count": len(self.chunks),
                "total_words": sum(c["word_count"] for c in self.chunks),
            }

    def retrieve(
        self,
        query: str,
        top_k: int = 2,
        relevance_threshold: float = 0.20,
    ) -> Dict[str, Any]:
        """
        Fact-First Precision Hybrid IR Retrieval:
        Combines Uzbek Stem+Concept TF-IDF + Char N-gram TF-IDF + Okapi BM25+ + Term Proximity +
        Weighted Reciprocal Rank Fusion (RRF) + Maximal Marginal Relevance (MMR) diversity,
        guarded by Strict Topic Verification & Entity Specificity Gates (Zero-Noise).
        """
        with self._lock:
            self.ensure_fresh_index()
            if not self.chunks or self.stem_matrix is None or self.char_matrix is None:
                return {"accepted_chunks": [], "rejected_chunks": [], "query_analysis": {}}

            effective_query = (
                transliterate_to_latin(query)
                if re.search(r"[\u0400-\u04ff]", query or "")
                else (query or "")
            )
            nlp = analyze_uzbek_query(effective_query)
            expanded = nlp.get("expanded_concepts") or expand_uzbek_search_terms(effective_query)
            stemmed_q = (nlp["stemmed_query_str"] + " " + " ".join(expanded)).strip()
            norm_q = nlp["normalized_query"].lower()

            if not stemmed_q:
                return {"accepted_chunks": [], "rejected_chunks": [], "query_analysis": nlp}

            # Extract specific (non-generic) topic stems from the user's query
            raw_q_terms = set(nlp.get("stems", [])) | {
                t.get("normalized", "") for t in nlp.get("tokens", []) if len(t.get("normalized", "")) >= 2
            }
            expanded_q_terms = raw_q_terms | set(expanded)
            specific_raw_terms = {
                t for t in raw_q_terms if len(t) >= 2 and t not in UZBEK_STOPWORDS and t not in GENERIC_TOPIC_TERMS
            }
            specific_expanded_terms = {
                t for t in expanded_q_terms if len(t) >= 2 and t not in UZBEK_STOPWORDS and t not in GENERIC_TOPIC_TERMS
            }

            if not specific_expanded_terms:
                return {"accepted_chunks": [], "rejected_chunks": [], "query_analysis": nlp}

            q_stem_vec = self.stem_vectorizer.transform([stemmed_q])
            q_char_vec = self.char_vectorizer.transform([norm_q])

            stem_scores = cosine_similarity(q_stem_vec, self.stem_matrix).flatten()
            char_scores = cosine_similarity(q_char_vec, self.char_matrix).flatten()
            chunks_snapshot = list(self.chunks)

        # Okapi BM25+ (IDF-weighted) + Term Proximity + Weighted RRF
        q_ir_tokens = tokenize_ir(effective_query, remove_stopwords=True, stem=True)
        docs_ir_tokens = [
            c.get("ir_tokens") or tokenize_ir(f"{c.get('title', '')} {c.get('content', '')}", remove_stopwords=True, stem=True)
            for c in chunks_snapshot
        ]
        bm25_raw = bm25_plus_scores(q_ir_tokens, docs_ir_tokens)
        prox_scores = [compute_proximity_score(q_ir_tokens, dt) for dt in docs_ir_tokens]

        stem_rank = [str(i) for i in np.argsort(-stem_scores) if float(stem_scores[i]) > 0.01]
        char_rank = [str(i) for i in np.argsort(-char_scores) if float(char_scores[i]) > 0.02]
        bm25_rank = [
            str(i)
            for i in sorted(range(len(chunks_snapshot)), key=lambda j: bm25_raw[j], reverse=True)
            if bm25_raw[i] > 0.01
        ]
        prox_rank = [
            str(i)
            for i in sorted(range(len(chunks_snapshot)), key=lambda j: prox_scores[j], reverse=True)
            if prox_scores[i] > 0.01
        ]
        rrf_map = reciprocal_rank_fusion(
            [(stem_rank, 1.3), (char_rank, 0.8), (bm25_rank, 1.2), (prox_rank, 0.9)],
            k=60,
        )

        scored_entries = []
        for idx, chunk in enumerate(chunks_snapshot):
            stem_s = float(stem_scores[idx])
            char_s = float(char_scores[idx])
            bm25_v = float(bm25_raw[idx])
            # Hyperbolic saturation prevents a lone weak match from inflating to 1.0
            bm25_n = (bm25_v / (bm25_v + 2.5)) if bm25_v > 0.0 else 0.0
            prox_s = float(prox_scores[idx])
            rrf_s = float(rrf_map.get(str(idx), 0.0))

            title_terms: Set[str] = chunk.get("title_terms", set())
            body_terms: Set[str] = chunk.get("body_terms", set())

            title_hits = specific_expanded_terms & title_terms
            body_hits = specific_expanded_terms & body_terms
            direct_raw_hits = specific_raw_terms & (title_terms | body_terms)

            # Precision Topic Gate: require genuine non-generic concept overlap
            denom = max(1, min(len(specific_raw_terms) or len(specific_expanded_terms), 4))
            title_ratio = min(1.0, len(title_hits) / denom)
            final_score = (
                0.45 * stem_s
                + 0.22 * char_s
                + 0.13 * title_ratio
                + 0.12 * bm25_n
                + 0.08 * prox_s
            )

            topic_verified = bool(
                (len(title_hits) >= 1 and (len(direct_raw_hits) >= 1 or stem_s >= 0.14))
                or (len(body_hits) >= 2 and (stem_s >= 0.18 or bm25_n >= 0.55))
                or (len(specific_raw_terms) == 1 and len(direct_raw_hits) == 1 and final_score >= relevance_threshold)
            )
            scored_entries.append(
                (final_score, rrf_s, stem_s, char_s, bm25_v, prox_s, title_ratio, topic_verified, len(direct_raw_hits), chunk)
            )

        scored_entries.sort(key=lambda x: (x[0] + 0.6 * x[1], x[0]), reverse=True)

        from pipeline_router import evaluate_rag_entity_specificity

        passing_candidates: List[Dict[str, Any]] = []
        rejected: List[Dict[str, Any]] = []

        for score, rrf_s, stem_s, char_s, bm25_v, prox_s, title_ratio, topic_verified, raw_hit_cnt, chunk in scored_entries:
            entity_spec = evaluate_rag_entity_specificity(
                effective_query,
                title=str(chunk.get("title") or ""),
                content=str(chunk.get("content") or ""),
            )
            entity_mismatch = bool(entity_spec.get("entity_mismatch"))
            effective_score = round(score * 0.15, 4) if entity_mismatch else round(score, 4)
            effective_verified = bool(topic_verified and not entity_mismatch)

            item = {
                "id": chunk["id"],
                "category": chunk["category"],
                "title": chunk["title"],
                "source_ref": chunk.get("source_ref", "Tasdiqlangan Oflayn Baza"),
                "domain": chunk.get("domain", "curated"),
                "content": chunk["content"],
                "word_count": chunk["word_count"],
                "hybrid_score": effective_score,
                "stem_score": round(stem_s, 4),
                "char_ngram_score": round(char_s, 4),
                "bm25_score": round(bm25_v, 4),
                "proximity_score": round(prox_s, 4),
                "rrf_score": round(rrf_s, 6),
                "title_match_ratio": round(title_ratio, 3),
                "topic_verified": effective_verified,
                "entity_mismatch": entity_mismatch,
            }
            if entity_mismatch:
                item["confidence"] = min(20, int(entity_spec.get("confidence_cap") or 18))
                item["entity_mismatch_reason"] = entity_spec.get("reason")

            passes_secondary_gate = True
            if passing_candidates:
                top_score = passing_candidates[0]["hybrid_score"]
                if effective_score < top_score * 0.52 or (raw_hit_cnt == 0 and title_ratio < 0.5):
                    passes_secondary_gate = False

            if effective_verified and passes_secondary_gate and effective_score >= relevance_threshold:
                passing_candidates.append(item)
            elif (score > 0.03 or entity_mismatch) and len(rejected) < 3:
                rejected.append(item)

        # MMR diversifikatsiyasi: deyarli bir xil takroriy/parafraz bo'laklar Top-K ni band qilmasin
        accepted = mmr_select(
            passing_candidates,
            top_k=max(1, int(top_k or 2)),
            score_fn=lambda it: float(it.get("hybrid_score") or 0.0) + 0.6 * float(it.get("rrf_score") or 0.0),
            text_fn=lambda it: f"{it.get('title', '')} {str(it.get('content', ''))[:500]}",
            lambda_param=0.78,
            hard_dedup_sim=0.84,
        )

        return {
            "accepted_chunks": accepted,
            "rejected_chunks": rejected,
            "threshold_used": relevance_threshold,
            "query_analysis": nlp,
        }

    def search_workspace_facts(
        self,
        query: str,
        workspace_files: Optional[Dict[str, str]],
        plan_markdown: str = "",
        top_k: int = 2,
    ) -> List[Dict[str, Any]]:
        """
        Searches active project files & architecture decisions for exact verified code/spec facts
        with exact file path and line numbers — never fabricates symbols.
        """
        if not workspace_files and not plan_markdown:
            return []
        nlp = analyze_uzbek_query(query)
        terms = {
            t for t in (set(nlp.get("stems", [])) | {tok.get("normalized", "") for tok in nlp.get("tokens", [])})
            if len(t) >= 3 and t not in UZBEK_STOPWORDS and t not in GENERIC_TOPIC_TERMS
        }
        if not terms:
            return []

        hits: List[Dict[str, Any]] = []
        for fname, content in sorted((workspace_files or {}).items()):
            if not isinstance(content, str) or not content.strip():
                continue
            lines = content.splitlines()
            best_score = 0
            best_line_idx = -1
            for idx, ln in enumerate(lines):
                low_ln = ln.lower()
                matched = sum(1 for t in terms if t in low_ln)
                if matched > best_score:
                    best_score = matched
                    best_line_idx = idx
            if best_score >= 1 and best_line_idx >= 0:
                start = max(0, best_line_idx - 2)
                end = min(len(lines), best_line_idx + 5)
                snippet = "\n".join(f"{i + 1}: {lines[i]}" for i in range(start, end))
                hits.append({
                    "title": f"Loyiha fayli: {fname} (qator {start + 1}-{end})",
                    "category": "Joriy Loyiha Kodi",
                    "content": snippet[:520],
                    "score": best_score,
                    "source": "workspace",
                })

        if plan_markdown and plan_markdown.strip():
            low_plan = plan_markdown.lower()
            plan_matches = sum(1 for t in terms if t in low_plan)
            if plan_matches >= 1:
                hits.append({
                    "title": "Loyiha Arxitektura Qarorlari",
                    "category": "Loyiha Xotirasi",
                    "content": plan_markdown.strip()[:450],
                    "score": plan_matches,
                    "source": "workspace_plan",
                })

        hits.sort(key=lambda h: h["score"], reverse=True)
        return hits[:top_k]

    def append_chunk(self, category: str, title: str, content: str, *, replace_existing: bool = True) -> Dict[str, Any]:
        with self._lock:
            self.ensure_fresh_index()
            pieces = self.chunk_text_smart(content, chunk_size=650, overlap=90)
            if not pieces:
                return {"new_ids": [], "chunk_count": len(self.chunks)}
            new_ids: List[str] = []
            max_existing = 0
            for c in self.chunks:
                m = re.match(r"^KB-(\d+)$", str(c.get("id", "")).strip(), flags=re.IGNORECASE)
                if m:
                    max_existing = max(max_existing, int(m.group(1)))
            base_num = max(max_existing, len(self.chunks))
            blocks_to_write: List[str] = []
            clean_cat = (category or "Hujjat").strip()
            clean_title = (title or "Hujjat").strip()
            if replace_existing and clean_title:
                self.remove_chunks_by_title(clean_title, clean_cat)
            for idx, piece in enumerate(pieces):
                chunk_id = f"KB-{base_num + idx + 1:02d}"
                new_ids.append(chunk_id)
                sub_title = f"{clean_title} (Qism {idx + 1}/{len(pieces)})" if len(pieces) > 1 else clean_title
                blocks_to_write.append(
                    f"\n\n=== [ID: {chunk_id}] | [KATEGORIYA: {clean_cat}] | [MAVZU: {sub_title}] ===\n{piece}\n"
                )
            with open(self.kb_path, "a", encoding="utf-8") as f:
                f.write("".join(blocks_to_write))
            stats = self.reload_index()
            return {"new_id": new_ids[0], "new_ids": new_ids, **stats}

    def remove_chunks_by_title(self, title: str, category: str = "") -> Dict[str, Any]:
        """Deletes matching KB blocks (including all sibling (Qism N/M) chunks) by title and optional category from knowledge_base.txt and reloads TF-IDF index."""
        raw_target = (title or "").strip().lower()
        target_title = re.sub(r"\s*\(qism\s+\d+(?:/\d+)?\)\s*$", "", raw_target, flags=re.IGNORECASE).strip()
        target_cat = (category or "").strip().lower()
        if not target_title or not os.path.exists(self.kb_path):
            return {"removed": 0, "chunk_count": len(self.chunks)}
        with self._lock:
            with open(self.kb_path, "r", encoding="utf-8") as f:
                raw = f.read()
            blocks = re.split(r"(?====\s*\[ID:)", raw)
            kept: List[str] = []
            removed = 0
            for blk in blocks:
                if not blk.strip():
                    continue
                m_head = re.match(
                    r"===\s*\[ID:\s*[^\]]+\]\s*\|\s*\[KATEGORIYA:\s*([^\]]+)\]\s*\|\s*\[MAVZU:\s*([^\]]+)\](?:\s*\|\s*\[[^\]]+\])*\s*===",
                    blk.strip(),
                )
                if m_head:
                    b_cat = m_head.group(1).strip().lower()
                    b_title_raw = m_head.group(2).strip().lower()
                    b_title = re.sub(r"\s*\(qism\s+\d+(?:/\d+)?\)\s*$", "", b_title_raw, flags=re.IGNORECASE).strip()
                    title_matches = (
                        b_title == target_title
                        or b_title_raw == raw_target
                        or b_title_raw.startswith(target_title + " (qism ")
                    )
                    cat_matches = (not target_cat) or (b_cat == target_cat)
                    if title_matches and cat_matches:
                        removed += 1
                        continue
                kept.append(blk.strip())
            if removed > 0:
                with open(self.kb_path, "w", encoding="utf-8") as f:
                    f.write("\n\n".join(kept) + ("\n" if kept else ""))
                stats = self.reload_index()
                return {"removed": removed, **stats}
            return {"removed": 0, "chunk_count": len(self.chunks)}

    def get_raw_text(self) -> str:
        with self._lock:
            with open(self.kb_path, "r", encoding="utf-8") as f:
                return f.read()

    def save_raw_text(self, raw_text: str) -> Dict[str, Any]:
        with self._lock:
            with open(self.kb_path, "w", encoding="utf-8") as f:
                f.write(raw_text.strip() + "\n")
            return self.reload_index()

    def search_tech_docs(
        self,
        query: str,
        *,
        categories: Optional[List[str]] = None,
        top_k: int = 2,
        max_chars: int = 1400,
        candidate_limit: Optional[int] = None,
        allow_category_fallback: bool = True,
        db_path_override: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Diskdagi `offline_rag.db` -> `tech_docs_fts` dan 0 qo'shimcha RAM bilan (<5ms)
        texnik (backend/frontend/security/devops) bilim qidiruvi.
        """
        from offline_rag_db import search_tech_docs_fts
        return search_tech_docs_fts(
            query,
            categories=categories,
            top_k=top_k,
            max_chars=max_chars,
            candidate_limit=candidate_limit,
            allow_category_fallback=allow_category_fallback,
            db_path_override=db_path_override,
        )

    def import_tech_doc(
        self,
        *,
        title: str,
        category: str,
        content: str,
        tags: str = "",
        source: str = "Custom Tech Import",
        replace_existing: bool = True,
        db_path_override: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Yangi texnik hujjatni `tech_docs` + `tech_docs_fts` ga qo'shadi/yangilaydi."""
        from offline_rag_db import import_tech_document
        return import_tech_document(
            title=title,
            category=category,
            content=content,
            tags=tags,
            source=source,
            replace_existing=replace_existing,
            db_path_override=db_path_override,
        )

    def update_tech_doc(
        self,
        item_id: int,
        *,
        title: Optional[str] = None,
        category: Optional[str] = None,
        content: Optional[str] = None,
        tags: Optional[str] = None,
        source: Optional[str] = None,
        db_path_override: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Mavjud texnik hujjatni ID bo'yicha yangilaydi."""
        from offline_rag_db import update_tech_document
        return update_tech_document(
            item_id,
            title=title,
            category=category,
            content=content,
            tags=tags,
            source=source,
            db_path_override=db_path_override,
        )

    def delete_tech_doc(
        self,
        item_id: Optional[int] = None,
        *,
        doc_key: Optional[str] = None,
        title: Optional[str] = None,
        category: Optional[str] = None,
        delete_all_chunks: bool = True,
        db_path_override: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Texnik hujjat va uning barcha bo'laklarini `tech_docs` + `tech_docs_fts` dan o'chiradi."""
        from offline_rag_db import delete_tech_document
        return delete_tech_document(
            item_id=item_id,
            doc_key=doc_key,
            title=title,
            category=category,
            delete_all_chunks=delete_all_chunks,
            db_path_override=db_path_override,
        )

