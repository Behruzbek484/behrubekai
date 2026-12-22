"""
Phase 2.1 — RAG Retrieval Quality & Index Hygiene verification tests.
Covers:
  1. Query filtering fix (greeting-prefixed substantive queries vs pure greetings)
  2. Safe non-destructive Tech RAG DB migration (4-col -> 5-col stemmed_text + parent_key)
  3. Tech RAG configurable candidate_limit, stemmed_text, cross-category fallback, adaptive elbow
  4. General RAG & Corpus upsert + full-chunk deletion (and standalone doc preservation)
  5. Tech RAG upsert, update (PUT /api/rag/tech/{id}), and full-chunk delete (DELETE /api/rag/tech/{id})
  6. RRF fusion key preserving same-title different-section docs + non-duplicate entity filter execution
  7. Multilingual EN/UZ/RU & mixed queries without Uzbek NLP regressions
"""

from __future__ import annotations

import json
import os
import sqlite3
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

import import_rag_corpus as irc
import offline_rag_db as odb
import pipeline_router as pr
from rag_engine import HybridUzbekRAGEngine
from uzbek_nlp import (
    RUSSIAN_STOPWORDS,
    UZBEK_STOPWORDS,
    analyze_uzbek_query,
    is_trivial_greeting_or_noise,
    lookup_russian_tech_synonyms,
    uzbek_stem_token,
)


class TestPhase21RAGQualityHygiene(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="phase21_rag_")
        self.db_path = os.path.join(self._tmp.name, "test_offline_rag.db")
        odb.init_offline_rag_db(db_path_override=self.db_path, seed_curated=True)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    # ------------------------------------------------------------------
    # 1. Query filtering: greeting-prefixed substantive vs pure greeting
    # ------------------------------------------------------------------
    def test_greeting_prefixed_queries_are_not_skipped_while_pure_greetings_are(self) -> None:
        substantive = [
            "Salom, SQLite FTS5 qanday ishlaydi?",
            "Salom, Amir Temur qachon tug'ilgan?",
            "Bilasanmi, JWT autentifikatsiya qanday ishlaydi?",
            "Salom, как работает React useEffect va stale closure?",
            "Assalomu alaykum, PostgreSQL va SQLite farqi nima?",
        ]
        for q in substantive:
            skip, reason = pr.should_skip_rag(q)
            self.assertFalse(skip, f"Substantive query was wrongly skipped ({reason}): {q}")
            self.assertFalse(is_trivial_greeting_or_noise(q), f"Substantive query flagged as pure greeting: {q}")

        # Verify actual retrieval works for greeting-prefixed queries
        fts_hits = odb.search_offline_rag(
            "Salom, SQLite FTS5 qanday ishlaydi?",
            top_k=2,
            db_path_override=self.db_path,
        )
        self.assertGreaterEqual(len(fts_hits), 1)
        self.assertTrue(any("sqlite" in h["title"].lower() for h in fts_hits))

        temur_hits = odb.search_offline_rag(
            "Salom, Amir Temur qachon tug'ilgan?",
            top_k=2,
            db_path_override=self.db_path,
        )
        self.assertGreaterEqual(len(temur_hits), 1)
        self.assertTrue(any("amir temur" in h["title"].lower() for h in temur_hits))

        pure_greetings = [
            "Salom",
            "Salom, qalaysan?",
            "Assalomu alaykum",
            "Привет",
            "Привет, как дела?",
            "Здравствуйте",
            "Rahmat",
        ]
        for g in pure_greetings:
            skip, _ = pr.should_skip_rag(g)
            self.assertTrue(skip, f"Pure greeting should be skipped: {g}")

    # ------------------------------------------------------------------
    # 2. Safe non-destructive legacy Tech RAG migration
    # ------------------------------------------------------------------
    def test_safe_nondestructive_tech_docs_migration(self) -> None:
        legacy_db = os.path.join(self._tmp.name, "legacy_4col.db")
        conn = sqlite3.connect(legacy_db)
        conn.executescript(
            """
            CREATE TABLE tech_docs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                doc_key TEXT UNIQUE NOT NULL,
                category TEXT NOT NULL,
                title TEXT NOT NULL,
                tags TEXT DEFAULT '',
                content TEXT NOT NULL,
                source TEXT DEFAULT '',
                content_hash TEXT DEFAULT '',
                created_at TEXT DEFAULT ''
            );
            CREATE VIRTUAL TABLE tech_docs_fts USING fts5(
                category,
                title,
                tags,
                content,
                tokenize='unicode61'
            );
            INSERT INTO tech_docs (id, doc_key, category, title, tags, content, source, content_hash, created_at)
            VALUES (
                1,
                'CUSTOM-LEGACY-01',
                'backend',
                'Keshlash Strategiyasi va Redis',
                'redis cache ttl',
                'Redis yordamida malumotlarni keshlash javob vaqtini keskin kamaytiradi va yuklamani pasaytiradi.',
                'Legacy User Doc',
                'deadbeef01',
                '2026-01-01 00:00'
            );
            INSERT INTO tech_docs_fts (rowid, category, title, tags, content)
            VALUES (
                1,
                'backend',
                'Keshlash Strategiyasi va Redis',
                'redis cache ttl',
                'Redis yordamida malumotlarni keshlash javob vaqtini keskin kamaytiradi va yuklamani pasaytiradi.'
            );
            """
        )
        conn.commit()
        conn.close()

        # Run non-destructive migration
        odb.init_offline_rag_db(db_path_override=legacy_db, seed_curated=False)

        conn = sqlite3.connect(legacy_db)
        conn.row_factory = sqlite3.Row
        try:
            cols = {r[1] for r in conn.execute("PRAGMA table_info(tech_docs);").fetchall()}
            self.assertIn("parent_key", cols)
            self.assertIn("stemmed_text", cols)

            fts_cols = [r[1] for r in conn.execute("PRAGMA table_info(tech_docs_fts);").fetchall()]
            self.assertEqual(fts_cols, ["category", "title", "tags", "content", "stemmed_text"])

            row = conn.execute("SELECT * FROM tech_docs WHERE doc_key = 'CUSTOM-LEGACY-01'").fetchone()
            self.assertIsNotNone(row, "Custom legacy row must NOT be lost during migration")
            self.assertTrue(str(row["stemmed_text"]).strip(), "stemmed_text must be backfilled")
            self.assertTrue(str(row["parent_key"]).strip(), "parent_key must be backfilled")
        finally:
            conn.close()

        # Inflected Uzbek query should find migrated custom row via stemmed_text
        hits = odb.search_tech_docs_fts(
            "Redis bilan keshlashni qanday sozlash kerak?",
            categories=("backend",),
            top_k=2,
            db_path_override=legacy_db,
        )
        self.assertGreaterEqual(len(hits), 1)
        self.assertEqual(hits[0]["doc_key"], "CUSTOM-LEGACY-01")

    # ------------------------------------------------------------------
    # 3. Tech RAG: candidate_limit, cross-category fallback, adaptive elbow
    # ------------------------------------------------------------------
    def test_tech_rag_candidate_limit_fallback_and_elbow(self) -> None:
        # Cross-category fallback: query is DevOps (Docker multi-stage build + healthcheck) while category filter is backend
        fb_hits = odb.search_tech_docs_fts(
            "Docker multi-stage build va healthcheck",
            categories=("backend",),
            top_k=2,
            allow_category_fallback=True,
            candidate_limit=18,
            db_path_override=self.db_path,
        )
        self.assertGreaterEqual(len(fb_hits), 1)
        self.assertTrue(
            any(h.get("category") == "devops" and h.get("category_fallback") for h in fb_hits),
            f"Expected cross-category DevOps fallback hit, got: {[(h.get('category'), h.get('title')) for h in fb_hits]}",
        )

        # Strict category isolation when allow_category_fallback=False
        strict_hits = odb.search_tech_docs_fts(
            "Docker multi-stage build va healthcheck",
            categories=("backend",),
            top_k=2,
            allow_category_fallback=False,
            db_path_override=self.db_path,
        )
        self.assertTrue(all(h.get("category") == "backend" for h in strict_hits))

        # Adaptive elbow keeps both cards on dual-topic query
        dual_hits = odb.search_tech_docs_fts(
            "SQL injection va Path Traversal zaifligi",
            categories=("security",),
            top_k=2,
            db_path_override=self.db_path,
        )
        self.assertEqual(len(dual_hits), 2)
        titles_low = " ".join(h["title"].lower() for h in dual_hits)
        self.assertIn("sql injection", titles_low)
        self.assertIn("path traversal", titles_low)

        # Adaptive elbow trims 1-hit tail noise on single-topic query
        single_hits = odb.search_tech_docs_fts(
            "Bilasanmi, JWT autentifikatsiya qanday ishlaydi?",
            categories=("backend",),
            top_k=2,
            db_path_override=self.db_path,
        )
        self.assertEqual(len(single_hits), 1)
        self.assertIn("jwt", single_hits[0]["title"].lower())

        # Warm latency check (< 5.0ms)
        t0 = time.perf_counter()
        _ = odb.search_tech_docs_fts(
            "SQL injection va Path Traversal zaifligi",
            categories=("security",),
            top_k=2,
            db_path_override=self.db_path,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.assertLess(elapsed_ms, 5.0, f"Warm search_tech_docs_fts exceeded 5ms: {elapsed_ms:.2f}ms")

    # ------------------------------------------------------------------
    # 4. General RAG & Corpus index integrity (upsert + full-chunk delete)
    # ------------------------------------------------------------------
    def test_general_rag_upsert_and_full_chunk_delete(self) -> None:
        long_text_v1 = "\n\n".join(
            [
                f"Bo'lim {i}: Kvant hisoblash qubit superpozitsiya va chigallik haqida batafsil ilmiy ma'lumot. "
                + ("Kvant algoritmlari murakkab masalalarni tez yechadi. " * 6)
                for i in range(1, 7)
            ]
        )
        long_text_v2 = long_text_v1.replace("tez yechadi", "samarali va aniq yechadi")

        conn = sqlite3.connect(self.db_path)
        base_cnt = conn.execute("SELECT COUNT(*) FROM rag_documents").fetchone()[0]
        conn.close()

        # First ingest (multi-chunk)
        n1 = odb.ingest_offline_document(
            title="Kvant Hisoblash Asoslari",
            category="Fizika",
            full_text=long_text_v1,
            domain="custom_user",
            db_path_override=self.db_path,
        )
        self.assertGreaterEqual(n1, 2)

        # Identical re-import -> idempotent (returns active chunk count, 0 duplicate rows added in DB)
        n_dup = odb.ingest_offline_document(
            title="Kvant Hisoblash Asoslari",
            category="Fizika",
            full_text=long_text_v1,
            domain="custom_user",
            db_path_override=self.db_path,
        )
        self.assertEqual(n_dup, n1)
        conn = sqlite3.connect(self.db_path)
        cnt_after_dup = conn.execute("SELECT COUNT(*) FROM rag_documents").fetchone()[0]
        conn.close()
        self.assertEqual(cnt_after_dup, base_cnt + n1)

        # Modified re-import -> upsert replaces stale chunks cleanly
        n2 = odb.ingest_offline_document(
            title="Kvant Hisoblash Asoslari",
            category="Fizika",
            full_text=long_text_v2,
            domain="custom_user",
            db_path_override=self.db_path,
        )
        self.assertGreaterEqual(n2, 2)
        conn = sqlite3.connect(self.db_path)
        cnt_after_upd = conn.execute("SELECT COUNT(*) FROM rag_documents").fetchone()[0]
        kv_rows = conn.execute(
            "SELECT id, title, content FROM rag_documents WHERE title LIKE 'Kvant Hisoblash Asoslari%' ORDER BY id ASC"
        ).fetchall()
        conn.close()
        self.assertEqual(cnt_after_upd, base_cnt + n2)
        self.assertTrue(all("samarali va aniq yechadi" in r[2] for r in kv_rows))

        # Deleting ANY single chunk of multi-chunk doc deletes ALL sibling chunks in both tables
        mid_id = int(kv_rows[len(kv_rows) // 2][0])
        deleted = odb.delete_offline_document(mid_id, db_path_override=self.db_path)
        self.assertIsNotNone(deleted)
        self.assertEqual(deleted["deleted_chunks"], len(kv_rows))
        self.assertEqual(deleted["base_title"], "Kvant Hisoblash Asoslari")

        conn = sqlite3.connect(self.db_path)
        rem_docs = conn.execute(
            "SELECT COUNT(*) FROM rag_documents WHERE title LIKE 'Kvant Hisoblash Asoslari%'"
        ).fetchone()[0]
        rem_fts = conn.execute(
            "SELECT COUNT(*) FROM rag_fts WHERE title MATCH 'Kvant'"
        ).fetchone()[0]
        conn.close()
        self.assertEqual(rem_docs, 0)
        self.assertEqual(rem_fts, 0)

        # Standalone distinct-body duplicate titles still stay separate & delete only target ID
        id_a = odb.add_offline_document(
            "Dup Standalone", "Test", "k1", "First standalone unique content alpha 111.", db_path_override=self.db_path
        )
        id_b = odb.add_offline_document(
            "Dup Standalone", "Test", "k2", "Second standalone unique content beta 222.", db_path_override=self.db_path
        )
        self.assertNotEqual(id_a, id_b)
        del_a = odb.delete_offline_document(id_a, db_path_override=self.db_path)
        self.assertEqual(del_a["deleted_chunks"], 1)
        conn = sqlite3.connect(self.db_path)
        rem_b = conn.execute("SELECT id FROM rag_documents WHERE id = ?", (id_b,)).fetchone()
        conn.close()
        self.assertIsNotNone(rem_b)

    def test_corpus_reimport_dedup_and_upsert(self) -> None:
        jsonl_path = os.path.join(self._tmp.name, "corpus.jsonl")
        article_body = (
            "Samarqand rasadxonasi XV asrda Mirzo Ulug'bek tomonidan qurilgan mashhur ilmiy markazdir. "
            * 18
        )
        with open(jsonl_path, "w", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    {
                        "title": "Samarqand Rasadxonasi Tahlili",
                        "section": "Tarix",
                        "domain": "facts_uz",
                        "category": "Tarix",
                        "text": article_body,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

        s1 = irc.import_rag_corpus(input_path=jsonl_path, db_path=self.db_path, seed_curated=False)
        self.assertEqual(s1["articles_accepted"], 1)
        self.assertGreaterEqual(s1["chunks_inserted"], 2)

        # Exact re-import -> 0 chunks inserted, skipped_duplicate == 1
        s2 = irc.import_rag_corpus(input_path=jsonl_path, db_path=self.db_path, seed_curated=False)
        self.assertEqual(s2["chunks_inserted"], 0)
        self.assertEqual(s2["skipped_duplicate"], 1)

        # Updated article -> old chunks replaced atomically, no accumulation
        with open(jsonl_path, "w", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    {
                        "title": "Samarqand Rasadxonasi Tahlili",
                        "section": "Tarix",
                        "domain": "facts_uz",
                        "category": "Tarix",
                        "text": article_body.replace("ilmiy markazdir", "astronomik ilmiy markazdir"),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
        s3 = irc.import_rag_corpus(input_path=jsonl_path, db_path=self.db_path, seed_curated=False)
        self.assertEqual(s3["articles_updated"], 1)
        self.assertEqual(s3["chunks_replaced"], s1["chunks_inserted"])
        self.assertEqual(s3["chunks_inserted"], s1["chunks_inserted"])

    def test_hybrid_rag_engine_upsert_and_sibling_delete(self) -> None:
        kb_file = os.path.join(self._tmp.name, "kb.txt")
        with open(kb_file, "w", encoding="utf-8") as f:
            f.write("=== [ID: KB-05] | [KATEGORIYA: Umumiy] | [MAVZU: Kirish] ===\nDastlabki matn.\n")
        rag = HybridUzbekRAGEngine(kb_path=kb_file)
        long_doc = ("Graf qidiruv algoritmlari BFS va DFS tuzilishi haqida muhim qoidalar. " * 22).strip()
        r1 = rag.append_chunk("Algo", "Graf Qidiruv", long_doc)
        self.assertEqual(r1["new_id"], "KB-06")
        cnt1 = r1["chunk_count"]
        self.assertGreaterEqual(len(r1["new_ids"]), 2)

        # Re-appending same (title, category) replaces old blocks without growing chunk count
        r2 = rag.append_chunk("Algo", "Graf Qidiruv", long_doc + " Yangilangan eslatma.")
        self.assertEqual(r2["chunk_count"], cnt1)

        # Passing "(Qism 2/N)" title removes ALL sibling chunks
        rem = rag.remove_chunks_by_title("Graf Qidiruv (Qism 2/2)", "Algo")
        self.assertGreaterEqual(rem["removed"], 2)
        self.assertEqual(rem["chunk_count"], 1)

    # ------------------------------------------------------------------
    # 5. Tech RAG upsert, update, and full-chunk delete (+ FastAPI routes)
    # ------------------------------------------------------------------
    def test_tech_rag_upsert_update_and_delete_lifecycle(self) -> None:
        md_v1 = (
            "## Part 1: Rate Limit\n"
            + ("Token bucket algoritmi HTTP 429 cheklovini aniq boshqaradi. " * 14)
            + "\n\n## Part 2: Redis Sliding Window\n"
            + ("Sliding window log yordamida burst trafik nazorat qilinadi. " * 14)
        )
        r1 = odb.import_tech_document(
            title="Custom Rate Limit Playbook",
            category="security",
            content=md_v1,
            tags="rate-limit redis 429",
            db_path_override=self.db_path,
        )
        self.assertGreaterEqual(r1["imported_chunks"], 2)

        # Identical re-import -> 0 imported, skipped_duplicates == chunk count
        r_dup = odb.import_tech_document(
            title="Custom Rate Limit Playbook",
            category="security",
            content=md_v1,
            tags="rate-limit redis 429",
            db_path_override=self.db_path,
        )
        self.assertEqual(r_dup["imported_chunks"], 0)
        self.assertEqual(r_dup["skipped_duplicates"], r1["imported_chunks"])

        # Modified re-import -> replaces old chunks (upsert)
        md_v2 = md_v1.replace("Token bucket", "Leaky bucket")
        r_upd = odb.import_tech_document(
            title="Custom Rate Limit Playbook",
            category="security",
            content=md_v2,
            tags="rate-limit leaky-bucket 429",
            db_path_override=self.db_path,
        )
        self.assertEqual(r_upd["replaced_chunks"], r1["imported_chunks"])
        self.assertGreaterEqual(r_upd["imported_chunks"], 2)

        # Direct update_tech_document syncs both tech_docs and tech_docs_fts
        target_id = r_upd["doc_ids"][0]
        upd = odb.update_tech_document(
            target_id,
            tags="zelkova-unique-tag rate-limit",
            content="ZelkovaMaxTokenBucket algoritmi maxsus test yozuvi sifatida yangilandi.",
            db_path_override=self.db_path,
        )
        self.assertIsNotNone(upd)
        found_after_upd = odb.search_tech_docs_fts(
            "ZelkovaMaxTokenBucket",
            categories=("security",),
            top_k=2,
            db_path_override=self.db_path,
        )
        self.assertEqual(len(found_after_upd), 1)
        self.assertEqual(found_after_upd[0]["id"], target_id)

        # Full-chunk delete removes ALL sibling chunks from tech_docs and tech_docs_fts
        deleted = odb.delete_tech_document(item_id=target_id, delete_all_chunks=True, db_path_override=self.db_path)
        self.assertIsNotNone(deleted)
        self.assertEqual(deleted["deleted_chunks"], len(r_upd["doc_ids"]))

        found_after_del = odb.search_tech_docs_fts(
            "ZelkovaMaxTokenBucket",
            categories=("security",),
            top_k=2,
            db_path_override=self.db_path,
        )
        self.assertEqual(found_after_del, [])

        # FastAPI PUT/DELETE/SEARCH endpoint verification (against isolated temp DB, zero httpx needed)
        import app as app_mod
        from fastapi import HTTPException

        with patch.object(odb, "get_rag_db_path", return_value=self.db_path):
            imp_res = odb.import_tech_document(
                title="API Lifecycle Tech Card",
                category="devops",
                tags="systemd health",
                content="Systemd watchdog service monitoring qoidalari va avtomatik qayta ishga tushirish.",
                db_path_override=self.db_path,
            )
            doc_id = imp_res["doc_ids"][0]

            put_res = app_mod.api_update_tech_rag(
                doc_id,
                app_mod.TechDocUpdateRequest(
                    tags="systemd watchdog-v2",
                    content="Yangilangan WatchdogV2Sentinel systemd monitoring hujjati va healthcheck qoidasi.",
                ),
            )
            self.assertTrue(put_res["ok"])
            self.assertEqual(put_res["document"]["id"], doc_id)

            search_res = app_mod.api_search_tech_rag(q="WatchdogV2Sentinel", category="devops")
            self.assertTrue(search_res["ok"])
            self.assertEqual(search_res["count"], 1)

            del_res = app_mod.api_delete_tech_rag(doc_id)
            self.assertTrue(del_res["ok"])
            self.assertEqual(del_res["deleted"]["deleted_chunks"], 1)

            with self.assertRaises(HTTPException) as ctx:
                app_mod.api_delete_tech_rag(doc_id)
            self.assertEqual(ctx.exception.status_code, 404)

    # ------------------------------------------------------------------
    # 6. RRF fusion key preserves same-title different-section docs +
    #    apply_rag_entity_specificity_filter runs once (no duplicate work)
    # ------------------------------------------------------------------
    def test_rrf_fusion_preserves_same_title_sections_and_avoids_duplicate_entity_filter(self) -> None:
        import app as app_mod

        fake_fts_hits = [
            {
                "id": 101,
                "doc_key": "DOC-UZ-SEC1",
                "title": "O'zbekiston Ensiklopediyasi",
                "section": "Tarix",
                "category": "Tarix",
                "domain": "facts_uz",
                "source": "Docs",
                "content": "O'zbekiston tarixi qadimgi Movarounnahr va Buyuk Ipak yo'li bilan bog'liq.",
                "_match_count": 4,
                "parent_key": "ozbekiston-ensiklopediyasi",
                "_parent_article_key": "ozbekiston-ensiklopediyasi",
            },
            {
                "id": 102,
                "doc_key": "DOC-UZ-SEC2",
                "title": "O'zbekiston Ensiklopediyasi",
                "section": "Geografiya",
                "category": "Geografiya",
                "domain": "facts_uz",
                "source": "Docs",
                "content": "O'zbekiston geografiyasi Markaziy Osiyo markazida Amudaryo va Sirdaryo oralig'ida joylashgan.",
                "_match_count": 3,
                "parent_key": "ozbekiston-ensiklopediyasi",
                "_parent_article_key": "ozbekiston-ensiklopediyasi",
            },
        ]
        fake_rag_res = {"accepted_chunks": []}

        eval_calls = 0
        orig_eval = pr.evaluate_rag_entity_specificity

        def _counting_eval(*args, **kwargs):
            nonlocal eval_calls
            eval_calls += 1
            return orig_eval(*args, **kwargs)

        with (
            patch.object(app_mod, "search_fts5_knowledge", return_value=fake_fts_hits),
            patch.object(app_mod.hybrid_rag, "retrieve", return_value=fake_rag_res),
            patch.object(pr, "evaluate_rag_entity_specificity", side_effect=_counting_eval),
        ):
            fused = app_mod.retrieve_hybrid_knowledge(
                "O'zbekiston tarixi va geografiyasi",
                top_k=2,
            )
            self.assertEqual(len(fused), 2, "Same-title different-section docs must NOT collapse in RRF fusion")
            sections = {d.get("section") for d in fused}
            self.assertEqual(sections, {"Tarix", "Geografiya"})

            calls_after_retrieve = eval_calls
            self.assertEqual(calls_after_retrieve, 2)

            # Passing fused results to filter_and_pack_rag_results must NOT re-run entity filter
            packed, _packed_txt = pr.filter_and_pack_rag_results(
                fused,
                query="O'zbekiston tarixi va geografiyasi",
                max_docs=2,
            )
            self.assertEqual(len(packed), 2)
            self.assertEqual(
                eval_calls,
                calls_after_retrieve,
                "apply_rag_entity_specificity_filter ran twice on already-evaluated items!",
            )

    # ------------------------------------------------------------------
    # 7. Multilingual EN/UZ/RU queries + Uzbek NLP non-regression
    # ------------------------------------------------------------------
    def test_multilingual_ru_uz_en_retrieval_and_uzbek_nlp_integrity(self) -> None:
        # Zero collision between Russian stopwords and core Uzbek words
        for uz_word in ("ona", "ota", "aka", "pod", "pro", "net", "tut", "est"):
            self.assertNotIn(uz_word, RUSSIAN_STOPWORDS)

        # Uzbek stemming remains intact
        self.assertEqual(uzbek_stem_token("kitoblarimizdan"), "kitob")
        self.assertEqual(uzbek_stem_token("dasturlashning"), "dasturlash")
        self.assertIn("injection", lookup_russian_tech_synonyms("in'ektsii"))
        self.assertIn("binary", lookup_russian_tech_synonyms("dvoichniy"))

        # Russian & mixed technical queries
        ru_tech_cases = [
            ("Как защититься от SQL инъекции в FastAPI?", "security", "sql injection"),
            ("Как работает хеширование паролей в бэкенде?", "security", "parol xeshlash"),
            ("Как настроить обратный прокси без буферизации?", "devops", "reverse proxy"),
            ("Как избежать проблем с N+1 запросами в базе данных?", "backend", "n+1"),
            ("Salom, как работает React useEffect va stale closure?", "frontend", "useeffect"),
        ]
        for q, expected_cat, expected_title_sub in ru_tech_cases:
            dec = pr.route_user_request(q)
            self.assertEqual(dec.rag_target, "tech", f"Wrong rag_target for: {q}")
            self.assertIn(expected_cat, dec.tech_categories, f"Expected {expected_cat} in {dec.tech_categories} for: {q}")
            hits = odb.search_tech_docs_fts(
                q,
                categories=dec.tech_categories,
                top_k=2,
                db_path_override=self.db_path,
            )
            self.assertGreaterEqual(len(hits), 1, f"No tech hits for: {q}")
            self.assertIn(
                expected_title_sub,
                hits[0]["title"].lower(),
                f"Expected '{expected_title_sub}' in top hit '{hits[0]['title']}' for: {q}",
            )

        # Russian general CS query hits offline general RAG
        cs_hits = odb.search_offline_rag(
            "Что такое двоичный поиск и сложность алгоритма?",
            top_k=2,
            db_path_override=self.db_path,
        )
        self.assertGreaterEqual(len(cs_hits), 1)
        self.assertTrue(
            any("binary search" in h["title"].lower() or "ikkilik qidiruv" in h["title"].lower() for h in cs_hits),
            f"Unexpected CS hits: {[h['title'] for h in cs_hits]}",
        )

    # ------------------------------------------------------------------
    # 8. P1-1 Regression: Russian CS/algorithm queries in E2E retrieve_hybrid_knowledge
    # ------------------------------------------------------------------
    def test_p1_1_russian_cs_retrieve_hybrid_knowledge_and_historical_isolation(self) -> None:
        import app as app_mod

        with patch.object(odb, "get_rag_db_path", return_value=self.db_path):
            # Audit reproduction: Russian binary search query must return Binary Search (tech_official), NOT Al-Khwarizmi
            ru_bs = app_mod.retrieve_hybrid_knowledge(
                "Что такое двоичный поиск и сложность алгоритма?",
                top_k=2,
            )
            self.assertGreaterEqual(len(ru_bs), 1)
            self.assertTrue(
                any("binary search" in d["title"].lower() or "ikkilik qidiruv" in d["title"].lower() for d in ru_bs),
                f"Expected Binary Search in E2E retrieve_hybrid_knowledge, got: {[(d.get('domain'), d.get('title')) for d in ru_bs]}",
            )
            self.assertNotIn("al-xorazmiy", ru_bs[0]["title"].lower())

            # Additional Russian CS/algorithm queries (including inflected 'Дейкстры' -> 'dijkstra' & linked list)
            odb.add_offline_document(
                "Dijkstra Eng Qisqa Yo'l Algoritmi",
                "Algoritmlar",
                "dijkstra graf graph shortest path algoritm",
                "Dijkstra algoritmi vaznli graflarda eng qisqa yo'lni topish uchun ishlatiladi. "
                "Dijkstra priority queue (min-heap) bilan O((V+E) log V) murakkablikda ishlaydi.",
                domain="tech_official",
                db_path_override=self.db_path,
            )
            ru_dijk = app_mod.retrieve_hybrid_knowledge("Как работает алгоритм Дейкстры?", top_k=2)
            self.assertTrue(
                any("dijkstra" in d["title"].lower() for d in ru_dijk),
                f"Expected Dijkstra card for Russian query, got: {[d.get('title') for d in ru_dijk]}",
            )
            ru_ll = app_mod.retrieve_hybrid_knowledge("Что такое связный список?", top_k=2)
            self.assertTrue(
                any("linked list" in d["title"].lower() or "bog'langan" in d["title"].lower() for d in ru_ll),
                f"Expected Linked List card for Russian query, got: {[d.get('title') for d in ru_ll]}",
            )

            # English & Uzbek CS non-regression
            for cs_q in ("Binary Search qanday ishlaydi?", "What is binary search time complexity?"):
                hits = app_mod.retrieve_hybrid_knowledge(cs_q, top_k=2)
                self.assertTrue(
                    any("binary search" in d["title"].lower() or "ikkilik qidiruv" in d["title"].lower() for d in hits),
                    f"Expected Binary Search for {cs_q!r}, got: {[d.get('title') for d in hits]}",
                )

            # Historical Russian queries with everyday words ('события', 'память', 'Амир Темур') must NOT bleed tech_official
            for hist_q in (
                "Кто такой Амир Темур?",
                "Исторические события Узбекистана",
                "В память об Алишере Навои",
                "Salom, Amir Temur qachon tug'ilgan?",
            ):
                h_hits = app_mod.retrieve_hybrid_knowledge(hist_q, top_k=2)
                self.assertTrue(
                    all(str(d.get("domain") or "").lower() != "tech_official" for d in h_hits),
                    f"Historical query {hist_q!r} bled tech_official docs: {[(d.get('domain'), d.get('title')) for d in h_hits]}",
                )

    # ------------------------------------------------------------------
    # 9. P1-2 Regression: Multi-chunk tech update keeps sibling group synced & delete leaves zero orphans
    # ------------------------------------------------------------------
    def test_p1_2_multichunk_tech_update_syncs_siblings_and_delete_leaves_no_orphans(self) -> None:
        md = (
            "## Section A\n"
            + ("AlphaGroupTokenA backend caching and rate policy specification details. " * 18)
            + "\n\n## Section B\n"
            + ("BetaGroupTokenB backend quota and burst limit specification details. " * 18)
        )

        # Case A: Updating title on chunk 1 syncs ALL sibling parent_keys & FTS5; full delete removes ALL chunks
        imp_a = odb.import_tech_document(
            title="Rate Policy",
            category="backend",
            content=md,
            tags="rate-policy",
            db_path_override=self.db_path,
        )
        all_a_ids = list(imp_a["doc_ids"])
        self.assertGreaterEqual(len(all_a_ids), 2)
        id1 = all_a_ids[0]

        upd_a = odb.update_tech_document(id1, title="Rate Policy Renamed", db_path_override=self.db_path)
        self.assertIsNotNone(upd_a)
        self.assertEqual(upd_a["updated_chunks"], len(all_a_ids))

        ph_a = ",".join("?" for _ in all_a_ids)
        conn = sqlite3.connect(self.db_path)
        rows_a = conn.execute(
            f"SELECT id, category, parent_key FROM tech_docs WHERE id IN ({ph_a}) ORDER BY id",
            tuple(all_a_ids),
        ).fetchall()
        conn.close()
        self.assertEqual(len({r[2] for r in rows_a}), 1, f"Sibling parent_keys diverged after title update: {rows_a}")

        del_a = odb.delete_tech_document(item_id=id1, delete_all_chunks=True, db_path_override=self.db_path)
        self.assertIsNotNone(del_a)
        self.assertEqual(del_a["deleted_chunks"], len(all_a_ids))

        conn = sqlite3.connect(self.db_path)
        rem_docs_a = conn.execute(f"SELECT id FROM tech_docs WHERE id IN ({ph_a})", tuple(all_a_ids)).fetchall()
        rem_fts_a = conn.execute(f"SELECT rowid FROM tech_docs_fts WHERE rowid IN ({ph_a})", tuple(all_a_ids)).fetchall()
        conn.close()
        self.assertEqual(rem_docs_a, [])
        self.assertEqual(rem_fts_a, [])

        # Case B: Updating category on chunk 1 moves ALL sibling chunks in both tech_docs and tech_docs_fts
        imp_b = odb.import_tech_document(
            title="Cat Policy",
            category="backend",
            content=md.replace("AlphaGroupTokenA", "CatMoveAlphaX").replace("BetaGroupTokenB", "CatMoveBetaY"),
            tags="cat-policy",
            db_path_override=self.db_path,
        )
        all_b_ids = list(imp_b["doc_ids"])
        self.assertGreaterEqual(len(all_b_ids), 2)
        c1 = all_b_ids[0]

        # Invalid category must fail cleanly and roll back without mutating siblings
        with self.assertRaises(ValueError):
            odb.update_tech_document(c1, category="not_a_category", db_path_override=self.db_path)

        upd_b = odb.update_tech_document(c1, category="security", db_path_override=self.db_path)
        self.assertIsNotNone(upd_b)
        self.assertEqual(upd_b["updated_chunks"], len(all_b_ids))

        ph_b = ",".join("?" for _ in all_b_ids)
        conn = sqlite3.connect(self.db_path)
        rows_b = conn.execute(
            f"SELECT id, category, parent_key FROM tech_docs WHERE id IN ({ph_b}) ORDER BY id",
            tuple(all_b_ids),
        ).fetchall()
        conn.close()
        self.assertEqual({r[1] for r in rows_b}, {"security"})
        self.assertEqual(len({r[2] for r in rows_b}), 1)

        # Sibling chunk in Section B must now be searchable under security and NOT under strict backend
        sec_hits = odb.search_tech_docs_fts(
            "CatMoveBetaY",
            categories=("security",),
            allow_category_fallback=False,
            db_path_override=self.db_path,
        )
        self.assertGreaterEqual(len(sec_hits), 1)
        self.assertTrue(all(h["id"] in all_b_ids[1:] for h in sec_hits))
        old_cat_hits = odb.search_tech_docs_fts(
            "CatMoveBetaY",
            categories=("backend",),
            allow_category_fallback=False,
            db_path_override=self.db_path,
        )
        self.assertEqual(old_cat_hits, [])

        del_b = odb.delete_tech_document(item_id=c1, delete_all_chunks=True, db_path_override=self.db_path)
        self.assertEqual(del_b["deleted_chunks"], len(all_b_ids))
        conn = sqlite3.connect(self.db_path)
        rem_b = conn.execute(f"SELECT id FROM tech_docs WHERE id IN ({ph_b})", tuple(all_b_ids)).fetchall()
        rem_fts_b = conn.execute(f"SELECT rowid FROM tech_docs_fts WHERE rowid IN ({ph_b})", tuple(all_b_ids)).fetchall()
        conn.execute("INSERT INTO tech_docs_fts(tech_docs_fts) VALUES('integrity-check')")
        conn.close()
        self.assertEqual(rem_b, [])
        self.assertEqual(rem_fts_b, [])

    # ------------------------------------------------------------------
    # 10. P1-3 Regression: Replaced legacy DB file (new inode, in-place overwrite, & FTS recovery)
    # ------------------------------------------------------------------
    def test_p1_3_replaced_legacy_db_triggers_safe_migration_and_recovery(self) -> None:
        import shutil

        def _create_legacy_4col_db(path: str, marker_key: str, marker_token: str) -> None:
            conn = sqlite3.connect(path)
            conn.executescript(
                """
                CREATE TABLE tech_docs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    doc_key TEXT UNIQUE NOT NULL,
                    category TEXT NOT NULL,
                    title TEXT NOT NULL,
                    tags TEXT,
                    content TEXT NOT NULL,
                    source TEXT,
                    content_hash TEXT,
                    created_at TEXT
                );
                CREATE VIRTUAL TABLE tech_docs_fts USING fts5(
                    category, title, tags, content, tokenize='unicode61'
                );
                """
            )
            conn.execute(
                "INSERT INTO tech_docs (doc_key, category, title, tags, content, source, content_hash, created_at) "
                "VALUES (?, 'backend', ?, ?, ?, NULL, NULL, NULL)",
                (marker_key, f"Legacy Redis {marker_token}", marker_token.lower(), f"{marker_token} redis keshlash strategiyasi."),
            )
            rid = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
            conn.execute(
                "INSERT INTO tech_docs_fts (rowid, category, title, tags, content) VALUES (?, 'backend', ?, ?, ?)",
                (rid, f"Legacy Redis {marker_token}", marker_token.lower(), f"{marker_token} redis keshlash strategiyasi."),
            )
            # Pad DB well above 4096 bytes so size check alone cannot trigger migration
            for i in range(40):
                conn.execute(
                    "INSERT INTO tech_docs (doc_key, category, title, tags, content) VALUES (?, 'backend', ?, 'pad', ?)",
                    (f"PAD-{marker_key}-{i}", f"Padding Doc {i}", "Legacy padding body text " * 16),
                )
                pid = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
                conn.execute(
                    "INSERT INTO tech_docs_fts (rowid, category, title, tags, content) VALUES (?, 'backend', ?, 'pad', ?)",
                    (pid, f"Padding Doc {i}", "Legacy padding body text " * 16),
                )
            conn.commit()
            conn.close()

        swap_db = os.path.join(self._tmp.name, "swap_runtime.db")
        odb.init_offline_rag_db(db_path_override=swap_db, seed_curated=False)
        self.assertIn(os.path.abspath(swap_db), odb._INITIALIZED_PATHS)

        # Case A: Replace file on disk (new inode) with >4KB legacy 4-col DB while path is cached
        os.remove(swap_db)
        _create_legacy_4col_db(swap_db, "LEG-INODE-01", "InodeSwapSentinel")
        self.assertGreater(os.path.getsize(swap_db), 4096)

        hits_a = odb.search_tech_docs_fts(
            "InodeSwapSentinel keshlash",
            categories=("backend",),
            db_path_override=swap_db,
        )
        self.assertGreaterEqual(len(hits_a), 1)
        self.assertEqual(hits_a[0]["doc_key"], "LEG-INODE-01")

        # Case B: In-place overwrite (shutil.copyfile keeps the SAME inode) with another >4KB legacy 4-col DB
        src_legacy = os.path.join(self._tmp.name, "src_inplace_legacy.db")
        _create_legacy_4col_db(src_legacy, "LEG-INPLACE-02", "InplaceCopySentinel")
        inode_before = os.stat(swap_db).st_ino
        shutil.copyfile(src_legacy, swap_db)
        self.assertEqual(os.stat(swap_db).st_ino, inode_before)

        hits_b = odb.search_tech_docs_fts(
            "InplaceCopySentinel keshlash",
            categories=("backend",),
            db_path_override=swap_db,
        )
        self.assertGreaterEqual(len(hits_b), 1)
        self.assertEqual(hits_b[0]["doc_key"], "LEG-INPLACE-02")

        # Case C: Direct _run_fts_query schema-mismatch recovery even if signature cache matches legacy DB
        rec_db = os.path.join(self._tmp.name, "recovery_legacy.db")
        _create_legacy_4col_db(rec_db, "LEG-RECOVER-03", "DirectRecoverSentinel")
        abs_rec = os.path.abspath(rec_db)
        odb._INITIALIZED_PATHS.add(abs_rec)
        odb._INITIALIZED_PATH_SIGS[abs_rec] = odb._get_db_file_sig(abs_rec)

        hits_c = odb.search_tech_docs_fts(
            "DirectRecoverSentinel keshlash",
            categories=("backend",),
            db_path_override=rec_db,
        )
        self.assertGreaterEqual(len(hits_c), 1)
        self.assertEqual(hits_c[0]["doc_key"], "LEG-RECOVER-03")

        # Case D: Repeated migrations preserve custom legacy rows & full FTS5 integrity
        for _ in range(3):
            odb.init_offline_rag_db(db_path_override=rec_db, seed_curated=False)
        conn = sqlite3.connect(rec_db)
        row_c = conn.execute("SELECT doc_key, parent_key, stemmed_text FROM tech_docs WHERE doc_key = 'LEG-RECOVER-03'").fetchone()
        integrity = conn.execute("PRAGMA integrity_check").fetchone()[0]
        conn.execute("INSERT INTO tech_docs_fts(tech_docs_fts) VALUES('integrity-check')")
        conn.close()
        self.assertIsNotNone(row_c)
        self.assertTrue(str(row_c[1]).strip())
        self.assertTrue(str(row_c[2]).strip())
        self.assertEqual(integrity, "ok")


if __name__ == "__main__":
    unittest.main()
