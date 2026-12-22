import os
import sys
import tempfile
import time
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import offline_rag_db as orag
import pipeline_router as pr
import search_orchestrator as so
import session_web_cache as swc
import web_search as ws
from seed_tech_rag import TECH_RAG_SEED_DOCS


class TestCoderRagMultidomainEphemeralFast(unittest.TestCase):
    def test_01_expanded_coder_rag_cards_and_fast_fts5_lookup(self):
        self.assertGreaterEqual(len(TECH_RAG_SEED_DOCS), 60)
        keys = [doc[0] for doc in TECH_RAG_SEED_DOCS]
        self.assertEqual(len(keys), len(set(keys)), "Barcha tech_docs doc_key lar unikal bo'lishi shart")

        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "test_coder_rag.db")
            orag.init_offline_rag_db(db_path_override=db_path, seed_curated=True)
            stats = orag.get_tech_rag_stats(db_path_override=db_path)
            self.assertEqual(stats["total_docs"], len(TECH_RAG_SEED_DOCS))
            self.assertGreaterEqual(stats["by_category"].get("frontend", 0), 19)
            self.assertGreaterEqual(stats["by_category"].get("backend", 0), 21)
            self.assertGreaterEqual(stats["by_category"].get("security", 0), 16)
            self.assertGreaterEqual(stats["by_category"].get("devops", 0), 8)

            # Tezlik (< 5ms) va aniq karta qidiruvi tekshiruvi
            cases = [
                ("standalone preview localStorage fetch /api", ["frontend"], "localStorage"),
                ("CSS Grid min-w-0 overflow-x layout", ["frontend"], "min-width: 0"),
                ("SQLAlchemy 2.0 selectinload ORM session", ["backend"], "selectinload"),
                ("Express.js middleware error handler json limit", ["backend"], "express.json"),
                ("Command Injection subprocess shell False", ["security"], "subprocess.run"),
                ("Docker Compose depends_on service_healthy", ["devops"], "service_healthy"),
            ]
            # Warm-up query (OS page cache)
            orag.search_tech_docs_fts("FastAPI", categories=["backend"], top_k=2, db_path_override=db_path)

            for query, cats, expected_sub in cases:
                t0 = time.perf_counter()
                hits = orag.search_tech_docs_fts(query, categories=cats, top_k=2, db_path_override=db_path)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                self.assertTrue(hits, f"'{query}' uchun tech_docs natija qaytishi kerak")
                self.assertLess(elapsed_ms, 5.0, f"'{query}' qidiruvi juda sekin: {elapsed_ms:.2f}ms")
                combined = "\n".join(h.get("content", "") for h in hits)
                self.assertIn(expected_sub, combined, f"'{query}' natijasida '{expected_sub}' topilmadi")

    def test_02_new_coder_domain_routing(self):
        self.assertEqual(pr.classify_rag_domain("SQLAlchemy selectinload bilan N+1 ni qanday tuzatamiz?"), ("tech", ("backend",)))
        self.assertEqual(pr.classify_rag_domain("CSS Grid overflow-x va min-w-0 qanday ishlaydi?"), ("tech", ("frontend",)))
        self.assertEqual(pr.classify_rag_domain("Python subprocess bilan command injection dan qanday himoyalanamiz?"), ("tech", ("security",)))
        self.assertEqual(pr.classify_rag_domain("Docker Compose healthcheck va git bisect qanday ishlatiladi?"), ("tech", ("devops",)))

    def test_03_anti_wikipedia_monopoly_in_web_search_and_orchestrator(self):
        # 1) web_search._rank_and_dedupe_results: 3 ta Wikipedia + 2 ta mustaqil manba -> max 2 Wikipedia, non-Wiki saqlanadi
        raw_items = [
            {
                "title": "Python (programming language) - UZ",
                "url": "https://uz.wikipedia.org/wiki/Python",
                "snippet": "Python yuqori darajali dasturlash tili bo'lib, Guido van Rossum tomonidan yaratilgan.",
                "source": "uz.wikipedia.org",
                "domain": "uz.wikipedia.org",
            },
            {
                "title": "Python (programming language) - EN",
                "url": "https://en.wikipedia.org/wiki/Python_(programming_language)",
                "snippet": "Python is a high-level general-purpose programming language created by Guido van Rossum.",
                "source": "en.wikipedia.org",
                "domain": "en.wikipedia.org",
            },
            {
                "title": "Python - RU",
                "url": "https://ru.wikipedia.org/wiki/Python",
                "snippet": "Python — высокоуровневый язык программирования общего назначения.",
                "source": "ru.wikipedia.org",
                "domain": "ru.wikipedia.org",
            },
            {
                "title": "Python Documentation Official Tutorial",
                "url": "https://docs.python.org/3/tutorial/",
                "snippet": "Python is an easy to learn, powerful programming language with efficient high-level data structures.",
                "source": "docs.python.org",
                "domain": "docs.python.org",
            },
            {
                "title": "Real Python Asyncio Guide",
                "url": "https://realpython.com/async-io-python/",
                "snippet": "Python programming language async guide and practical patterns for developers.",
                "source": "realpython.com",
                "domain": "realpython.com",
            },
        ]
        ranked_ws = ws._rank_and_dedupe_results(
            raw_items,
            max_results=4,
            prefer_encyclopedia=True,
            query="Python dasturlash tili haqida",
        )
        self.assertEqual(len(ranked_ws), 4)
        ws_wiki_cnt = sum(1 for r in ranked_ws if "wikipedia.org" in str(r.get("source") or ""))
        ws_non_wiki_cnt = len(ranked_ws) - ws_wiki_cnt
        self.assertLessEqual(ws_wiki_cnt, 2, f"Wikipedia monopoliyasi saqlanib qoldi: {ranked_ws}")
        self.assertGreaterEqual(ws_non_wiki_cnt, 2, "Kamida 2 ta non-Wikipedia manba bo'lishi kerak")

        # 2) search_orchestrator.dedupe_and_rank_hits: 4 ta alohida Wikipedia + 2 ta non-Wikipedia -> max 2 Wikipedia
        orch_hits = [
            so.SearchHit(
                title="Rust (programming language)",
                url="https://en.wikipedia.org/wiki/Rust_(programming_language)",
                snippet="Rust is a general-purpose programming language emphasizing performance, type safety, and concurrency.",
                source="en.wikipedia.org",
                trust_tier="encyclopedia",
                relevance_score=0.94,
            ),
            so.SearchHit(
                title="Cargo (package manager)",
                url="https://uz.wikipedia.org/wiki/Cargo_rust",
                snippet="Cargo paket boshqaruvchisi bog'liqliklarni yuklaydi, loyihalarni kompilyatsiya qiladi va testlarni ishga tushiradi.",
                source="uz.wikipedia.org",
                trust_tier="encyclopedia",
                relevance_score=0.92,
            ),
            so.SearchHit(
                title="Rust Foundation",
                url="https://ru.wikipedia.org/wiki/Rust_Foundation",
                snippet="Некоммерческая организация, поддерживающая инфраструктуру, гранты и развитие экосистемы компилятора.",
                source="ru.wikipedia.org",
                trust_tier="encyclopedia",
                relevance_score=0.90,
            ),
            so.SearchHit(
                title="Servo (software)",
                url="https://de.wikipedia.org/wiki/Servo_(Browser-Engine)",
                snippet="Servo ist eine parallele Browser-Engine für sicheres Layout und schnelles Rendering moderner Webseiten.",
                source="de.wikipedia.org",
                trust_tier="encyclopedia",
                relevance_score=0.89,
            ),
            so.SearchHit(
                title="The Rust Programming Language Book",
                url="https://doc.rust-lang.org/book/",
                snippet="Official Rust book covering ownership, borrowing, lifetimes and zero-cost abstractions.",
                source="doc.rust-lang.org",
                trust_tier="official_docs",
                relevance_score=0.80,
            ),
            so.SearchHit(
                title="MDN WebAssembly with Rust",
                url="https://developer.mozilla.org/en-US/docs/WebAssembly/Rust_to_Wasm",
                snippet="Compiling Rust code to WebAssembly for high-performance browser modules.",
                source="developer.mozilla.org",
                trust_tier="official_docs",
                relevance_score=0.78,
            ),
        ]
        ranked_so = so.dedupe_and_rank_hits(orch_hits, max_results=4)
        self.assertEqual(len(ranked_so), 4)
        so_wiki_cnt = sum(1 for h in ranked_so if "wikipedia.org" in h.source)
        so_non_wiki_cnt = len(ranked_so) - so_wiki_cnt
        self.assertLessEqual(so_wiki_cnt, 2)
        self.assertGreaterEqual(so_non_wiki_cnt, 2)

        # 3) Faqat Wikipedia bo'lsa ham normal to'ldiradi (hech narsa buzilmaydi)
        only_wiki = orch_hits[:3]
        ranked_only_wiki = so.dedupe_and_rank_hits(only_wiki, max_results=4)
        self.assertEqual(len(ranked_only_wiki), 3)

    def test_04_orchestrator_diversifies_wikipedia_only_live_results(self):
        eph_called = []

        def fake_live(query, max_results=4, timeout=2.0):
            return {
                "ok": True,
                "results": [
                    {
                        "title": "PostgreSQL",
                        "url": "https://en.wikipedia.org/wiki/PostgreSQL",
                        "snippet": "PostgreSQL is a free and open-source relational database management system emphasizing SQL compliance.",
                        "source": "en.wikipedia.org",
                    }
                ],
            }

        def fake_ephemeral(query, max_results=4, timeout_sec=2.0):
            eph_called.append(query)
            return {
                "ok": True,
                "results": [
                    {
                        "title": "PostgreSQL Official Documentation",
                        "url": "https://www.postgresql.org/docs/current/",
                        "snippet": "PostgreSQL official manuals cover MVCC, JSONB indexing, transactions, and replication.",
                        "source": "postgresql.org",
                    }
                ],
            }

        orch = so.SearchOrchestrator(
            live_web_fn=fake_live,
            ephemeral_enrich_fn=fake_ephemeral,
        )
        res = orch.search(
            "PostgreSQL ma'lumotlar bazasi haqida",
            knowledge_lane="general_rag",
            allow_ephemeral_enrich=True,
            use_token_budget_packer=True,
        )
        self.assertTrue(res.ok)
        self.assertEqual(len(eph_called), 1, "Wikipedia-only natijada non-Wikipedia boyitish chaqirilishi kerak")
        sources = {h.source for h in res.hits}
        self.assertIn("en.wikipedia.org", sources)
        self.assertIn("postgresql.org", sources)
        self.assertIn("postgresql.org", res.web_context)

    def test_05_ephemeral_rag_multidomain_packing_corroboration_and_uzbek_recall(self):
        # 1) Multi-domain balanced packing + cross-source corroboration within <=500 token budget
        hits = [
            {
                "title": "Amir Temur",
                "url": "https://uz.wikipedia.org/wiki/Amir_Temur",
                "source": "uz.wikipedia.org",
                "snippet": (
                    "Amir Temur 1336-yilda Shahrisabz yaqinidagi Xo'ja Ilg'or qishlog'ida tug'ilgan. "
                    "U 1370-yilda Movarounnahrda markazlashgan Temuriylar davlatiga asos solgan va Samarqandni poytaxt qilgan. "
                    "Uning hukmronligi davrida ilm-fan, me'morchilik va savdo jadal rivojlangan. "
                    "Samarqandda Bibixonim masjidi va Go'ri Amir maqbarasi bunyod etilgan."
                ),
            },
            {
                "title": "Timur | Biography & Empire",
                "url": "https://www.britannica.com/biography/Timur",
                "source": "britannica.com",
                "snippet": (
                    "Timur founded the Timurid Empire in 1370 with Samarkand as his imperial capital and conquered vast territories across Central Asia. "
                    "In 1402 Timur defeated Ottoman Sultan Bayezid I at the Battle of Ankara."
                ),
            },
            {
                "title": "Timurid architecture archive",
                "url": "https://archnet.org/timurid",
                "source": "archnet.org",
                "snippet": (
                    "Timurid Samarkand after 1370 became a celebrated hub of turquoise-domed monuments and astronomy."
                ),
            },
        ]
        packed = swc.pack_hits_to_token_budget(
            "Amir Temur 1370 Samarqand va Anqara jangi",
            hits,
            max_tokens=500,
        )
        self.assertIn("uz.wikipedia.org", packed)
        self.assertIn("britannica.com", packed, "Mustaqil non-Wikipedia manba 500 token byudjetida saqlanishi kerak")
        self.assertIn("1370", packed)
        self.assertIn("1402", packed)
        self.assertLessEqual(swc.estimate_uzbek_tokens(packed), 500)

        # 2) Uzbek-stemmed FTS5 recall + targeted passage extraction on long cached chunks
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_db = os.path.join(tmpdir, "session_cache.db")
            long_article = (
                "Amir Temur 1336-yilda tug'ilgan buyuk sarkarda va davlat arbobi. "
                + ("Samarqand shahrining bog'lari va hunarmandchilik mahallalari haqida umumiy tasvir. " * 9)
                + "\n\n== Anqara jangi ==\n"
                + "1402-yil 20-iyulda Anqara yaqinida Amir Temur va Usmonli sultoni Boyazid I qo'shinlari o'rtasida hal qiluvchi jang bo'lib o'tdi. "
                + "Bu jangda Temuriylar qo'shini g'alaba qozondi."
            )
            saved = swc.store_session_web_hits(
                "sess-uz-1",
                [
                    {
                        "title": "Amir Temur tarixi",
                        "url": "https://britannica.com/biography/Timur",
                        "source": "britannica.com",
                        "snippet": long_article,
                    }
                ],
                knowledge_lane="general_rag",
                query="Amir Temur",
                db_path=cache_db,
            )
            self.assertEqual(saved, 1)

            recalled = swc.query_session_web_chunks(
                "sess-uz-1",
                "Temuriylarning Anqara jangida 1402-yilda kim g'alaba qozongan?",
                knowledge_lane="general_rag",
                limit=2,
                db_path=cache_db,
            )
            self.assertTrue(recalled, "O'zbekcha qo'shimchali follow-up so'rov keshdan topilishi kerak")
            self.assertIn("1402", recalled[0]["snippet"])
            self.assertIn("Boyazid", recalled[0]["snippet"])

            # Cross-topic bleed tekshiruvi: mutlaqo boshqa mavzu qaytmasligi shart
            unrelated = swc.query_session_web_chunks(
                "sess-uz-1",
                "Quantum computing qubit decoherence error correction",
                knowledge_lane="general_rag",
                limit=2,
                db_path=cache_db,
            )
            self.assertEqual(unrelated, [])

    def test_06_natural_uzbek_style_and_preview_self_containment_prompts(self):
        self.assertLessEqual(len(pr.STATIC_LAYER1_SYSTEM_PROMPT), 1850)
        self.assertIn("shablon kirish", pr.STATIC_LAYER1_SYSTEM_PROMPT)
        self.assertIn("tabiiy o'zbek tilida", pr.STATIC_LAYER1_SYSTEM_PROMPT)
        self.assertNotIn("<file", pr.STATIC_LAYER1_SYSTEM_PROMPT.lower())
        self.assertNotIn("json", pr.STATIC_LAYER1_SYSTEM_PROMPT.lower())

        # Oldingi standart prompt avtomatik yangilanishi kerak
        prev_default = (
            "Sen Senior dasturchi va aniq bilim beruvchi yordamchisan. "
            "O'zbekcha sof lotin imlosida javob ber. 4. Toza yakuniy javob: Manba tekshiruvi"
        )
        self.assertEqual(pr.sanitize_system_prompt(prev_default), pr.STATIC_LAYER1_SYSTEM_PROMPT)

        # Workspace edit rule previewda /api/... ga fetch() qilmasdan localStorage ishlatishni o'rgatadi
        self.assertIn("localStorage", pr.LAYER2_WORKSPACE_EDIT_RULE)
        self.assertIn("/api/...", pr.LAYER2_WORKSPACE_EDIT_RULE)


if __name__ == "__main__":
    unittest.main()
